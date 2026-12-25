// Lossless HiDraft (arXiv:2612.14420) host page store, middle-layer page scorer,
// contiguous logical GPU K/V staging and RoPE re-positioning.

#include "hidraft.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

static constexpr int HD_PAGE = GGML_HIDRAFT_PAGE_TOKENS;
static constexpr int HD_H    = GGML_HIDRAFT_N_KV_HEADS;
static constexpr int HD_D    = GGML_HIDRAFT_HEAD_DIM;
static constexpr int HD_L    = GGML_HIDRAFT_N_LAYERS;
static constexpr int HD_Q    = GGML_HIDRAFT_Q_RING;
static constexpr int HD_QH   = GGML_HIDRAFT_Q_HEADS;
static constexpr int HD_TOK_ELEMS = HD_L * 2 * HD_H * HD_D; // half elements per token
static constexpr size_t HD_TOKEN_BYTES = (size_t) HD_TOK_ELEMS * sizeof(half);
static constexpr size_t HD_PAGE_BYTES  = (size_t) HD_PAGE * HD_TOKEN_BYTES;
static constexpr int HD_BPAD = GGML_HIDRAFT_B_PAD;
static constexpr int HD_CTX  = GGML_HIDRAFT_CONTEXT_TOKENS;
static constexpr int HD_LOCAL = GGML_HIDRAFT_LOCAL_TOKENS;
static constexpr int HD_TOP  = GGML_HIDRAFT_TOP_PAGES;
static constexpr int HD_BLOCK = GGML_HIDRAFT_BLOCK_SIZE;
static constexpr int HD_Q_TAP = 64; // staging ring keyed by pos & 63
static constexpr int HD_SEG_PAGES = 128;
static constexpr int64_t HD_HOST_RAM_KEEP = (int64_t) 6 * 1024 * 1024 * 1024; // never let Win11 swap

// a part of the host pages, pinned at the first use because pinning much memory takes long
struct hidraft_segment {
    uint16_t * host = nullptr; // pinned, mapped
    half     * dev  = nullptr;
    bool failed = false;
};

struct hidraft_state {
    int device = -1;
    int64_t max_positions = 0;
    int32_t page_cap = 0;
    std::vector<hidraft_segment> segments; // [ceil(page_cap/HD_SEG_PAGES)]
    std::vector<int32_t> page_tag;
    int32_t * page_tags_ptr = nullptr;

    float * q_ring_f32 = nullptr; // [HD_Q][HD_QH][HD_D] F32
    int32_t * q_pos_dev = nullptr; // [HD_Q]
    float * q_tap_dev = nullptr;   // [HD_Q_TAP][HD_QH][HD_D]
    int32_t * q_tap_pos_dev = nullptr; // [HD_Q_TAP]

    int32_t * cell_pos_dev = nullptr;
    int32_t cell_pos_cap = 0;
    int32_t * pos_to_cell_dev = nullptr;
    int32_t pos_to_cell_cap = 0;
    int32_t * tmp_pos_tgt_dev = nullptr;
    int32_t tmp_pos_tgt_cap = 0;
    int32_t * tmp_pos_dft_dev = nullptr;
    int32_t tmp_pos_dft_cap = 0;
    int32_t ring_pos_host[HD_Q] = {};

    float * parts_m = nullptr;
    float * parts_l = nullptr;
    int32_t parts_chunks_cap = 0;
    float * final_m = nullptr;
    float * final_l = nullptr;
    float * page_scores_dev = nullptr;
    int32_t page_scores_cap = 0;

    uint16_t * mask_host = nullptr; // pinned [HD_BLOCK][HD_BPAD] F16
    std::vector<int32_t> tmp_qpos_host;
    std::vector<float> tmp_scores_host;
};

static bool hd_ensure(int32_t ** ptr, int32_t & cap, int32_t need, const char * what) {
    (void) what;
    if (need <= cap) {
        return true;
    }
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        cap = 0;
    }
    const int32_t new_cap = std::max(need, 1024);
    if (cudaMalloc((void **) ptr, (size_t) new_cap * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    cap = new_cap;
    return true;
}

static bool hd_ensure_f32(float ** ptr, int32_t & cap, int32_t need) {
    if (need <= cap) {
        return true;
    }
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        cap = 0;
    }
    const int32_t new_cap = std::max(need, 1024);
    if (cudaMalloc((void **) ptr, (size_t) new_cap * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    cap = new_cap;
    return true;
}

static int64_t hd_available_host_ram() {
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return (int64_t) st.ullAvailPhys;
    }
    return 0;
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page  = sysconf(_SC_PAGESIZE);
    return pages > 0 && page > 0 ? (int64_t) pages * page : 0;
#endif
}

static int32_t hd_segment_pages(const hidraft_state * st, int32_t i) {
    return std::min(HD_SEG_PAGES, st->page_cap - i * HD_SEG_PAGES);
}

// host stays nullptr if the segment can not be allocated
static void hd_ensure_segment(hidraft_state * st, int32_t i) {
    hidraft_segment & seg = st->segments[i];
    if (seg.host || seg.failed) {
        return;
    }
    const size_t size = (size_t) hd_segment_pages(st, i) * HD_PAGE_BYTES;
    if (hd_available_host_ram() < (int64_t) size + HD_HOST_RAM_KEEP ||
        cudaHostAlloc((void **) &seg.host, size, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        seg.host   = nullptr;
        seg.failed = true;
        GGML_LOG_WARN("%s: failed to allocate host pages, HiDraft is not used for them\n", __func__);
        return;
    }
    void * dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, seg.host, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        dev_ptr = seg.host; // UVA fallback
    }
    seg.dev = (half *) dev_ptr;
}

// the page must have a tag
static const uint16_t * hd_host_page(const hidraft_state * st, int32_t page) {
    const int32_t slot = page % st->page_cap;
    return st->segments[slot / HD_SEG_PAGES].host + (size_t) (slot % HD_SEG_PAGES) * HD_PAGE * HD_TOK_ELEMS;
}

void * ggml_backend_cuda_hidraft_create(ggml_backend_t backend, int64_t max_positions) {
    if (backend == nullptr || max_positions <= 0) {
        return nullptr;
    }
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);

    const int64_t avail = hd_available_host_ram();
    const int64_t budget_cap = std::max<int64_t>(0, avail - HD_HOST_RAM_KEEP);
    const int64_t default_bytes = (int64_t) 12288 * 1024 * 1024;
    int64_t want_bytes = default_bytes;
    const char * env_mb = getenv("GLIMMER_HIDRAFT_HOST_MB");
    if (env_mb != nullptr && strcmp(env_mb, "auto") == 0) {
        want_bytes = std::max<int64_t>(default_bytes, max_positions * (int64_t) HD_TOKEN_BYTES);
    } else if (env_mb != nullptr && env_mb[0]) {
        const int v = atoi(env_mb);
        if (v > 0) {
            want_bytes = (int64_t) v * 1024 * 1024;
        }
    }
    // never let Win11 swap: cap to available host RAM minus 6 GiB
    const int64_t cap_bytes = std::min(want_bytes, budget_cap);
    if (cap_bytes < (int64_t) 8 * HD_PAGE_BYTES) {
        return nullptr;
    }

    hidraft_state * st = new hidraft_state();
    st->device = ctx.device;
    st->max_positions = max_positions;
    st->page_cap = (int32_t) (cap_bytes / (int64_t) HD_PAGE_BYTES);
    if (st->page_cap < 8) {
        delete st;
        return nullptr;
    }
    st->segments.resize((st->page_cap + HD_SEG_PAGES - 1) / HD_SEG_PAGES);
    st->page_tag.assign((size_t) st->page_cap, -1);
    st->page_tags_ptr = st->page_tag.data();

    auto alloc = [&](void ** p, size_t bytes) -> bool {
        if (cudaMalloc(p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    bool ok = true;
    ok = ok && alloc((void **) &st->q_ring_f32, (size_t) HD_Q * HD_QH * HD_D * sizeof(float));
    ok = ok && alloc((void **) &st->q_pos_dev, (size_t) HD_Q * sizeof(int32_t));
    ok = ok && alloc((void **) &st->q_tap_dev, (size_t) HD_Q_TAP * HD_QH * HD_D * sizeof(float));
    ok = ok && alloc((void **) &st->q_tap_pos_dev, (size_t) HD_Q_TAP * sizeof(int32_t));
    ok = ok && alloc((void **) &st->final_m, (size_t) HD_Q * HD_QH * sizeof(float));
    ok = ok && alloc((void **) &st->final_l, (size_t) HD_Q * HD_QH * sizeof(float));
    st->page_scores_cap = std::max<int32_t>(1024, (int32_t) (max_positions / HD_PAGE + 64));
    ok = ok && alloc((void **) &st->page_scores_dev, (size_t) st->page_scores_cap * sizeof(float));
    ok = ok && alloc((void **) &st->cell_pos_dev, (size_t) (max_positions + 1024) * sizeof(int32_t));
    if (!ok) {
        ggml_backend_cuda_hidraft_destroy(st);
        return nullptr;
    }
    st->cell_pos_cap = (int32_t) (max_positions + 1024);
    st->pos_to_cell_cap = (int32_t) (max_positions + 1024);
    if (!alloc((void **) &st->pos_to_cell_dev, (size_t) st->pos_to_cell_cap * sizeof(int32_t))) {
        ggml_backend_cuda_hidraft_destroy(st);
        return nullptr;
    }
    if (cudaMallocHost((void **) &st->mask_host, (size_t) HD_BLOCK * HD_BPAD * sizeof(uint16_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        ggml_backend_cuda_hidraft_destroy(st);
        return nullptr;
    }
    // initialize invalid state
    st->tmp_qpos_host.assign(HD_Q_TAP, -1);
    if (cudaMemset(st->q_tap_pos_dev, 0xFF, (size_t) HD_Q_TAP * sizeof(int32_t)) != cudaSuccess ||
        cudaMemset(st->q_pos_dev, 0xFF, (size_t) HD_Q * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        ggml_backend_cuda_hidraft_destroy(st);
        return nullptr;
    }
    (void) cudaStreamSynchronize(ctx.stream());
    return st;
}

void ggml_backend_cuda_hidraft_destroy(void * h) {
    hidraft_state * st = (hidraft_state *) h;
    if (!st) {
        return;
    }
    for (hidraft_segment & seg : st->segments) {
        if (seg.host) {
            (void) cudaFreeHost(seg.host);
        }
    }
    if (st->mask_host) {
        (void) cudaFreeHost(st->mask_host);
    }
    if (st->q_ring_f32) cudaFree(st->q_ring_f32);
    if (st->q_pos_dev) cudaFree(st->q_pos_dev);
    if (st->q_tap_dev) cudaFree(st->q_tap_dev);
    if (st->q_tap_pos_dev) cudaFree(st->q_tap_pos_dev);
    if (st->final_m) cudaFree(st->final_m);
    if (st->final_l) cudaFree(st->final_l);
    if (st->page_scores_dev) cudaFree(st->page_scores_dev);
    if (st->cell_pos_dev) cudaFree(st->cell_pos_dev);
    if (st->pos_to_cell_dev) cudaFree(st->pos_to_cell_dev);
    if (st->tmp_pos_tgt_dev) cudaFree(st->tmp_pos_tgt_dev);
    if (st->tmp_pos_dft_dev) cudaFree(st->tmp_pos_dft_dev);
    if (st->parts_m) cudaFree(st->parts_m);
    if (st->parts_l) cudaFree(st->parts_l);
    delete st;
}

int32_t * ggml_backend_cuda_hidraft_page_tags(void * h, int32_t * page_cap) {
    hidraft_state * st = (hidraft_state *) h;
    if (!st) {
        if (page_cap) *page_cap = 0;
        return nullptr;
    }
    if (page_cap) *page_cap = st->page_cap;
    return st->page_tags_ptr;
}

void ggml_backend_cuda_hidraft_reset(ggml_backend_t backend, void * h) {
    hidraft_state * st = (hidraft_state *) h;
    if (!st || !backend) return;
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);
    std::fill(st->page_tag.begin(), st->page_tag.end(), -1);
    for (hidraft_segment & seg : st->segments) {
        seg.failed = false; // try again
    }
    (void) cudaMemsetAsync(st->q_tap_pos_dev, 0xFF, (size_t) HD_Q_TAP * sizeof(int32_t), ctx.stream());
    (void) cudaMemsetAsync(st->q_pos_dev, 0xFF, (size_t) HD_Q * sizeof(int32_t), ctx.stream());
    (void) cudaStreamSynchronize(ctx.stream());
}

// raw unrotated K/V capture into one segment of the host pinned page store (token-major F16)
__global__ void hidraft_capture_kv_kernel(
        const float * __restrict__ k, int64_t k_nb1, int64_t k_nb2,
        const float * __restrict__ v, int64_t v_nb1, int64_t v_nb2,
        const int32_t * __restrict__ positions, int n_tokens,
        int layer, half * __restrict__ seg_pages, int seg_first, int seg_count, int page_cap) {
    const int bid = blockIdx.x;
    const int t = bid / HD_H;
    const int h = bid % HD_H;
    if (t >= n_tokens) return;
    const int pos = positions[t];
    if (pos < 0) return;
    const int d = threadIdx.x;
    if (d >= HD_D) return;
    const int page_id = pos / HD_PAGE;
    const int slot = page_id % page_cap - seg_first;
    if (slot < 0 || slot >= seg_count) return;
    const int inpage = pos % HD_PAGE;
    const float * ksrc = (const float *) ((const char *) k + (int64_t) t * k_nb2 + (int64_t) h * k_nb1);
    const float * vsrc = (const float *) ((const char *) v + (int64_t) t * v_nb2 + (int64_t) h * v_nb1);
    const size_t tok_off = ((size_t) slot * HD_PAGE + (size_t) inpage) * (size_t) HD_TOK_ELEMS;
    const size_t lay_off = (size_t) layer * (2 * HD_H * HD_D);
    half * dst = seg_pages + tok_off + lay_off + (size_t) h * HD_D + d;
    dst[0] = __float2half_rn(ksrc[d]);
    dst[HD_H * HD_D] = __float2half_rn(vsrc[d]);
}

static thread_local ggml_cuda_hidraft_q_tap g_hidraft_q_tap = {};

ggml_cuda_hidraft_q_tap ggml_cuda_hidraft_get_q_tap() {
    return g_hidraft_q_tap;
}

void ggml_backend_cuda_hidraft_prepare_q_tap(ggml_backend_t backend, void * h,
        const int32_t * positions, int32_t n_tokens) {
    g_hidraft_q_tap = {};
    hidraft_state * st = (hidraft_state *) h;
    if (!st || !backend || !positions || n_tokens <= 0) return;
    int32_t max_pos = -1;
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (positions[i] > max_pos) max_pos = positions[i];
    }
    if (max_pos < 0) return;
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);
    if (!hd_ensure(&st->tmp_pos_tgt_dev, st->tmp_pos_tgt_cap, n_tokens, "tmp_pos_tgt")) return;
    (void) cudaMemcpyAsync(st->tmp_pos_tgt_dev, positions, (size_t) n_tokens * sizeof(int32_t),
            cudaMemcpyHostToDevice, ctx.stream());
    g_hidraft_q_tap.q_tap_dev     = st->q_tap_dev;
    g_hidraft_q_tap.q_tap_pos_dev = st->q_tap_pos_dev;
    g_hidraft_q_tap.row_pos_dev   = st->tmp_pos_tgt_dev;
    g_hidraft_q_tap.n_rows        = n_tokens;
    g_hidraft_q_tap.min_pos       = std::max<int32_t>(0, max_pos - (HD_Q_TAP - 1));
}

void ggml_backend_cuda_hidraft_clear_q_tap(void) {
    g_hidraft_q_tap = {};
}

void ggml_backend_cuda_hidraft_capture_kv(ggml_backend_t backend, void * h,
        const ggml_tensor * k, const ggml_tensor * v, int32_t layer,
        const int32_t * positions, int32_t n_tokens) {
    hidraft_state * st = (hidraft_state *) h;
    if (!st || !backend || !k || !v || !k->data || !v->data || !positions || n_tokens <= 0) return;
    if (k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32) return;
    if (layer < 0 || layer >= HD_L) return;
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);
    if (!hd_ensure(&st->tmp_pos_dft_dev, st->tmp_pos_dft_cap, n_tokens, "tmp_pos_dft")) return;
    (void) cudaMemcpyAsync(st->tmp_pos_dft_dev, positions, (size_t) n_tokens * sizeof(int32_t),
            cudaMemcpyHostToDevice, ctx.stream());
    std::vector<int32_t> segments;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t pos = positions[i];
        if (pos < 0) continue;
        const int32_t page_id = pos / HD_PAGE;
        const int32_t slot = page_id % st->page_cap;
        const int32_t i_seg = slot / HD_SEG_PAGES;
        if (std::find(segments.begin(), segments.end(), i_seg) == segments.end()) {
            segments.push_back(i_seg);
            hd_ensure_segment(st, i_seg);
        }
        st->page_tag[slot] = st->segments[i_seg].host ? page_id : -1;
    }
    for (const int32_t i_seg : segments) {
        if (!st->segments[i_seg].host) continue;
        hidraft_capture_kv_kernel<<<dim3((unsigned) (n_tokens * HD_H)), 128, 0, ctx.stream()>>>(
                (const float *) k->data, k->nb[1], k->nb[2],
                (const float *) v->data, v->nb[1], v->nb[2],
                st->tmp_pos_dft_dev, n_tokens, layer, st->segments[i_seg].dev, i_seg * HD_SEG_PAGES, hd_segment_pages(st, i_seg), st->page_cap);
    }
    (void) cudaGetLastError();
}

__global__ void hidraft_tap_q_kernel(
        const float * __restrict__ q, int64_t q_nb1, int64_t q_nb2,
        const int32_t * __restrict__ positions, int n_tokens, int max_pos,
        float * __restrict__ q_tap, int32_t * __restrict__ q_tap_pos) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= n_tokens || d >= HD_D) return;
    const int pos = positions[t];
    if (pos < 0 || pos < max_pos - (HD_Q_TAP - 1)) return;
    const int slot = pos & (HD_Q_TAP - 1);
    const char * base = (const char *) q + (int64_t) t * q_nb2;
    for (int h = 0; h < HD_QH; ++h) {
        const float val = ((const float *) (base + (int64_t) h * q_nb1))[d];
        q_tap[((size_t) slot * HD_QH + h) * HD_D + d] = val;
    }
    if (d == 0) {
        q_tap_pos[slot] = pos;
    }
}

void ggml_backend_cuda_hidraft_tap_q(ggml_backend_t backend, void * h,
        const ggml_tensor * q, const int32_t * positions, int32_t n_tokens) {
    hidraft_state * st = (hidraft_state *) h;
    if (!st || !backend || !q || !q->data || !positions || n_tokens <= 0) return;
    if (q->type != GGML_TYPE_F32) return;
    int32_t max_pos = -1;
    for (int32_t i = 0; i < n_tokens; ++i) {
        if (positions[i] > max_pos) max_pos = positions[i];
    }
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);
    if (!hd_ensure(&st->tmp_pos_tgt_dev, st->tmp_pos_tgt_cap, n_tokens, "tmp_pos_tgt")) return;
    (void) cudaMemcpyAsync(st->tmp_pos_tgt_dev, positions, (size_t) n_tokens * sizeof(int32_t),
            cudaMemcpyHostToDevice, ctx.stream());
    hidraft_tap_q_kernel<<<n_tokens, 128, 0, ctx.stream()>>>(
            (const float *) q->data, q->nb[1], q->nb[2], st->tmp_pos_tgt_dev, n_tokens, max_pos,
            st->q_tap_dev, st->q_tap_pos_dev);
    (void) cudaGetLastError();
}

void ggml_backend_cuda_hidraft_commit_q(ggml_backend_t backend, void * h, int64_t valid_tokens) {
    hidraft_state * st = (hidraft_state *) h;
    if (!st || !backend) return;
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();

    std::vector<int32_t> qp(HD_Q_TAP, -1);
    (void) cudaMemcpyAsync(qp.data(), st->q_tap_pos_dev, (size_t) HD_Q_TAP * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream);
    (void) cudaStreamSynchronize(stream);

    struct item { int32_t pos; int32_t slot; };
    std::vector<item> items;
    for (int32_t s = 0; s < HD_Q_TAP; ++s) {
        if (qp[s] >= 0 && (int64_t) qp[s] < valid_tokens) {
            items.push_back({ qp[s], s });
        }
    }
    std::sort(items.begin(), items.end(), [](const item & a, const item & b) {
        if (a.pos != b.pos) return a.pos < b.pos;
        return a.slot < b.slot;
    });
    if ((int32_t) items.size() > HD_Q) {
        items.erase(items.begin(), items.end() - HD_Q);
    }
    // keep the ring sorted ascending by position; unused slots stay -1
    for (int32_t k = 0; k < HD_Q; ++k) {
        st->ring_pos_host[k] = -1;
    }
    const int32_t n = (int32_t) items.size();
    const int32_t start = HD_Q - n;
    for (int32_t k = 0; k < n; ++k) {
        st->ring_pos_host[start + k] = items[k].pos;
        const float * src = st->q_tap_dev + (size_t) items[k].slot * HD_QH * HD_D;
        float * dst = st->q_ring_f32 + (size_t) (start + k) * HD_QH * HD_D;
        (void) cudaMemcpyAsync(dst, src, (size_t) HD_QH * HD_D * sizeof(float),
                cudaMemcpyDeviceToDevice, stream);
    }
    (void) cudaMemcpyAsync(st->q_pos_dev, st->ring_pos_host, (size_t) HD_Q * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream);
    (void) cudaGetLastError();
}

static __device__ __forceinline__ void hd_dequant_block(const char * p, int type, float out[32]) {
    if (type == 0) { // q8_0: half d + int8 qs[32], 34 bytes
        const float d = __half2float(((const half *) p)[0]);
        const int8_t * qs = (const int8_t *) (p + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            out[j] = (float) qs[j] * d;
        }
    } else { // q4_1: half d, half m + uint8 qs[16], 20 bytes
        const float d = __half2float(((const half *) p)[0]);
        const float m = __half2float(((const half *) p)[1]);
        const uint8_t * qs = (const uint8_t *) (p + 4);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = (float) (qs[j] & 0x0F) * d + m;
            out[j + 16] = (float) (qs[j] >> 4) * d + m;
        }
    }
}

// 1-pass warp-parallel page LSE kernel: each block scores one 64-token page across all 8 Q x 32 heads.
// Warps 0..7 own query q=0..7; each warp loops over 32 Q heads with float4 Q resident in registers and
// warp-reduces the 128-dim dot product over 32 lanes (4 dims/lane), computing exact per-page (m, l).
__global__ void __launch_bounds__(256) hidraft_score_pages_lse(
        const float * __restrict__ qring, const int32_t * __restrict__ qpos,
        int64_t valid_tokens, const char * __restrict__ k, int k_type, int64_t k_row_bytes,
        const int32_t * __restrict__ pos_to_cell, int32_t map_len, float scale, int n_pages,
        float * __restrict__ parts_m, float * __restrict__ parts_l) {
    __shared__ half sK[HD_PAGE][2][HD_D];
    __shared__ int32_t sCell[HD_PAGE];
    __shared__ int32_t sPos[HD_PAGE];
    const int b = blockIdx.x;
    if (b >= n_pages) return;
    const int tid = threadIdx.x;
    if (tid < HD_PAGE) {
        const int pos = b * HD_PAGE + tid;
        sPos[tid] = pos;
        sCell[tid] = (pos < map_len) ? pos_to_cell[pos] : -1;
    }
    __syncthreads();
    const int blk_bytes = k_type == 0 ? 34 : 20;
    // 64 tokens * 2 kv heads * 4 blocks = 512 blocks, 2 per thread
    for (int blk = tid; blk < HD_PAGE * 8; blk += 256) {
        const int cell = blk >> 3;
        const int rem  = blk & 7;
        const int kvi  = rem >> 2;
        const int bi   = rem & 3;
        float tmp[32];
        const int ci = sCell[cell];
        if (ci >= 0) {
            const char * p = k + (int64_t) ci * k_row_bytes + (int64_t) (kvi * 4 + bi) * blk_bytes;
            hd_dequant_block(p, k_type, tmp);
        } else {
#pragma unroll
            for (int j = 0; j < 32; ++j) tmp[j] = 0.0f;
        }
        half * dst = &sK[cell][kvi][bi * 32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            dst[j] = __float2half_rn(tmp[j]);
        }
    }
    __syncthreads();

    const int q    = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31 -> dims 4*lane .. 4*lane+3
    const int qp   = qpos[q];
    if (qp < 0 || (int64_t) qp >= valid_tokens) {
        if (lane < HD_QH) {
            parts_m[(size_t) b * 256 + q * HD_QH + lane] = -1e30f;
            parts_l[(size_t) b * 256 + q * HD_QH + lane] = 0.0f;
        }
        return;
    }
    for (int h = 0; h < HD_QH; ++h) {
        const int kv = h >> 4;
        const float4 q4 = ((const float4 *) (qring + ((size_t) q * HD_QH + h) * HD_D))[lane];
        float m = -1e30f;
        float l = 0.0f;
        for (int t = 0; t < HD_PAGE; ++t) {
            const int pos = sPos[t];
            if (pos > qp || sCell[t] < 0) continue;
            const half2 * kp = (const half2 *) (&sK[t][kv][lane * 4]);
            const float2 k0 = __half22float2(kp[0]);
            const float2 k1 = __half22float2(kp[1]);
            float dot = q4.x * k0.x + q4.y * k0.y + q4.z * k1.x + q4.w * k1.y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, o);
            }
            if (lane == 0) {
                const float logit = dot * scale;
                const float nm = fmaxf(m, logit);
                l = l * expf(m - nm) + expf(logit - nm);
                m = nm;
            }
        }
        if (lane == 0) {
            parts_m[(size_t) b * 256 + q * HD_QH + h] = m;
            parts_l[(size_t) b * 256 + q * HD_QH + h] = l;
        }
    }
}

__global__ void __launch_bounds__(256) hidraft_score_merge(
        const float * __restrict__ parts_m, const float * __restrict__ parts_l, int n_chunks,
        float * __restrict__ final_m, float * __restrict__ final_l) {
    const int tid = threadIdx.x;
    float m = -1e30f;
    float l = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float mc = parts_m[(size_t) c * 256 + tid];
        const float lc = parts_l[(size_t) c * 256 + tid];
        if (lc <= 0.0f || !isfinite(lc)) continue;
        const float nm = fmaxf(m, mc);
        l = l * expf(m - nm) + lc * expf(mc - nm);
        m = nm;
    }
    final_m[tid] = m;
    final_l[tid] = l;
}

__global__ void __launch_bounds__(256) hidraft_score_finalize(
        const float * __restrict__ parts_m, const float * __restrict__ parts_l,
        const float * __restrict__ final_m, const float * __restrict__ final_l,
        int n_far, float * __restrict__ scores) {
    __shared__ float sRed[256];
    const int b = blockIdx.x;
    if (b >= n_far) return;
    const int tid = threadIdx.x;
    const float mp = parts_m[(size_t) b * 256 + tid];
    const float lp = parts_l[(size_t) b * 256 + tid];
    const float fm = final_m[tid];
    const float fl = final_l[tid];
    float mass = 0.0f;
    if (lp > 0.0f && fl > 0.0f && isfinite(mp) && isfinite(fm)) {
        mass = lp * expf(mp - fm) / fl;
    }
    sRed[tid] = mass;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sRed[tid] += sRed[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        scores[b] = sRed[0];
    }
}

__global__ void hidraft_build_pos_map(
        const int32_t * __restrict__ cell_pos, int64_t n_cells, int64_t valid_tokens,
        int32_t * __restrict__ pos_to_cell, int32_t map_len) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;
    const int32_t pos = cell_pos[c];
    if (pos >= 0 && (int64_t) pos < valid_tokens && pos < map_len) {
        pos_to_cell[pos] = (int32_t) c;
    }
}

bool ggml_backend_cuda_hidraft_score(ggml_backend_t backend, void * h, const ggml_tensor * kstore,
        const int32_t * cell_pos, int32_t n_cells, int64_t valid_tokens,
        int32_t n_q_heads, int32_t n_kv_heads, float scale, float * scores_host, int32_t * n_far_out) {
    if (n_far_out) *n_far_out = 0;
    hidraft_state * st = (hidraft_state *) h;
    if (!st || !backend || !kstore || !cell_pos || !scores_host || n_cells <= 0 || valid_tokens <= 0) {
        return false;
    }
    if (n_q_heads != HD_QH || n_kv_heads != 2 || kstore->ne[0] != n_kv_heads * HD_D) {
        return false;
    }
    int k_type = -1;
    if (kstore->type == GGML_TYPE_Q8_0) k_type = 0;
    else if (kstore->type == GGML_TYPE_Q4_1) k_type = 1;
    else return false;

    const int64_t local_start = valid_tokens > HD_LOCAL ? valid_tokens - HD_LOCAL : 0;
    const int32_t n_far = (int32_t) (local_start / HD_PAGE);
    if (n_far <= 0) {
        return true;
    }
    const int32_t n_pages = (int32_t) ((valid_tokens + HD_PAGE - 1) / HD_PAGE);
    const int32_t map_len = (int32_t) valid_tokens;

    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();

    if (!hd_ensure(&st->cell_pos_dev, st->cell_pos_cap, n_cells, "cell_pos")) return false;
    bool ok = hd_ensure(&st->pos_to_cell_dev, st->pos_to_cell_cap, map_len, "pos_to_cell");
    if (ok) ok = hd_ensure_f32(&st->page_scores_dev, st->page_scores_cap, n_far);
    if (ok && n_pages > st->parts_chunks_cap) {
        if (st->parts_m) { cudaFree(st->parts_m); st->parts_m = nullptr; }
        if (st->parts_l) { cudaFree(st->parts_l); st->parts_l = nullptr; }
        const int32_t new_cap = std::max(n_pages, 256);
        if (cudaMalloc((void **) &st->parts_m, (size_t) new_cap * 256 * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void **) &st->parts_l, (size_t) new_cap * 256 * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (st->parts_m) { cudaFree(st->parts_m); st->parts_m = nullptr; }
            if (st->parts_l) { cudaFree(st->parts_l); st->parts_l = nullptr; }
            st->parts_chunks_cap = 0;
            return false;
        }
        st->parts_chunks_cap = new_cap;
    }
    if (!ok) return false;

    (void) cudaMemcpyAsync(st->cell_pos_dev, cell_pos, (size_t) n_cells * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream);
    (void) cudaMemsetAsync(st->pos_to_cell_dev, 0xFF, (size_t) map_len * sizeof(int32_t), stream);
    hidraft_build_pos_map<<<dim3((unsigned) ((n_cells + 255) / 256)), 256, 0, stream>>>(
            st->cell_pos_dev, n_cells, valid_tokens, st->pos_to_cell_dev, map_len);

    const int64_t row_bytes = kstore->nb[1];
    hidraft_score_pages_lse<<<dim3((unsigned) n_pages), 256, 0, stream>>>(
            st->q_ring_f32, st->q_pos_dev, valid_tokens, (const char *) kstore->data, k_type,
            row_bytes, st->pos_to_cell_dev, map_len, scale, n_pages, st->parts_m, st->parts_l);
    hidraft_score_merge<<<1, 256, 0, stream>>>(st->parts_m, st->parts_l, n_pages, st->final_m, st->final_l);
    hidraft_score_finalize<<<dim3((unsigned) n_far), 256, 0, stream>>>(
            st->parts_m, st->parts_l, st->final_m, st->final_l, n_far, st->page_scores_dev);
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    (void) cudaMemcpyAsync(scores_host, st->page_scores_dev, (size_t) n_far * sizeof(float),
            cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (n_far_out) *n_far_out = n_far;
    return true;
}

static __device__ __forceinline__ float hd_rope_yarn_ramp(float low, float high, int i0) {
    const float y = ((float) (i0 / 2) - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

__global__ void __launch_bounds__(256) hidraft_rope_context_kernel(
        half * __restrict__ kv, ggml_hidraft_rope_params rp, float corr0, float corr1, int slot_offset) {
    const int slot = slot_offset + blockIdx.x;
    if (slot >= HD_CTX) return;
    if (rp.n_rot <= 0 || rp.n_rot > HD_D) return;
    const int half_rot = rp.n_rot / 2;
    const int total_pairs = HD_L * HD_H * half_rot;
    const float theta_scale = powf(rp.freq_base, -2.0f / (float) rp.n_rot);
    for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        const int pair  = idx % half_rot;
        const int tmp   = idx / half_rot;
        const int head  = tmp % HD_H;
        const int layer = tmp / HD_H;
        const float theta_extrap = (float) slot * powf(theta_scale, (float) pair);
        float mscale = rp.attn_factor;
        float theta = rp.freq_scale * theta_extrap;
        if (rp.ext_factor != 0.0f) {
            const float ramp = hd_rope_yarn_ramp(corr0, corr1, 2 * pair) * rp.ext_factor;
            theta = (rp.freq_scale * theta_extrap) * (1.0f - ramp) + theta_extrap * ramp;
            mscale *= 1.0f + 0.1f * logf(1.0f / rp.freq_scale);
        }
        const float c = cosf(theta) * mscale;
        const float s = sinf(theta) * mscale;
        half * dst = kv + (size_t) slot * HD_TOK_ELEMS + (size_t) layer * (2 * HD_H * HD_D) + (size_t) head * HD_D;
        int d0, d1;
        if ((rp.type & GGML_ROPE_TYPE_NEOX) != 0) {
            d0 = pair;
            d1 = pair + half_rot;
        } else {
            d0 = 2 * pair;
            d1 = 2 * pair + 1;
        }
        if (d0 >= HD_D || d1 >= HD_D) continue;
        const float x0 = __half2float(dst[d0]);
        const float x1 = __half2float(dst[d1]);
        dst[d0] = __float2half_rn(x0 * c - x1 * s);
        dst[d1] = __float2half_rn(x0 * s + x1 * c);
    }
}

static void hd_rope_corr_dims(const ggml_hidraft_rope_params & rp, float out[2]) {
    out[0] = 0.0f;
    out[1] = 0.0f;
    if (rp.ext_factor == 0.0f || rp.n_ctx_orig <= 0 || rp.freq_base <= 0.0f || rp.n_rot <= 0) {
        return;
    }
    auto corr_dim = [&](float n_rot_scale) -> float {
        return (float) rp.n_rot * logf((float) rp.n_ctx_orig / (n_rot_scale * 2.0f * 3.14159265358979323846f)) /
               (2.0f * logf(rp.freq_base));
    };
    const float start = corr_dim(rp.beta_fast);
    const float end   = corr_dim(rp.beta_slow);
    out[0] = fmaxf(0.0f, start);
    out[1] = fminf((float) rp.n_rot - 1.0f, end);
}

bool ggml_backend_cuda_hidraft_stage(ggml_backend_t backend, void * h,
        const ggml_tensor * kv_dev, const ggml_tensor * mask_dev,
        const ggml_hidraft_rope_params * rope, const int32_t * pages, int32_t n_selected,
        int64_t valid_tokens, int32_t block_tokens, bool causal_block, bool far_unchanged) {
    hidraft_state * st = (hidraft_state *) h;
    if (!st || !backend || !kv_dev || !mask_dev || !rope || !pages) return false;
    if (n_selected < 0 || n_selected > HD_TOP || block_tokens <= 0 || block_tokens > HD_BLOCK) return false;
    if (valid_tokens < HD_LOCAL) return false;
    if (kv_dev->type != GGML_TYPE_F16 || mask_dev->type != GGML_TYPE_F16) return false;
    ggml_backend_cuda_context & ctx = *(ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();

    const int64_t local_start = valid_tokens - HD_LOCAL;
    const int64_t local_end   = valid_tokens;
    // make sure every local / selected page is present in the host ring
    for (int64_t page = local_start / HD_PAGE; page <= (local_end - 1) / HD_PAGE; ++page) {
        if (st->page_tag[page % st->page_cap] != page) return false;
    }
    for (int32_t s = 0; s < n_selected; ++s) {
        const int32_t page = pages[s];
        if (page < 0 || st->page_tag[page % st->page_cap] != page) return false;
    }

    // mask: first block_tokens rows of [HD_BPAD, HD_BLOCK]
    const uint16_t deny = 0xFC00;
    const uint16_t allow = 0x0000;
    for (int32_t row = 0; row < block_tokens; ++row) {
        uint16_t * m = st->mask_host + (size_t) row * HD_BPAD;
        for (int32_t col = 0; col < HD_BPAD; ++col) {
            bool ok = false;
            if (col < GGML_HIDRAFT_SELECTED_TOKENS) {
                ok = (col / HD_PAGE) < n_selected;
            } else if (col < HD_CTX) {
                ok = true; // full 512 local tokens
            } else if (col < HD_CTX + HD_BLOCK) {
                const int32_t j = col - HD_CTX;
                ok = j < block_tokens && (!causal_block || j <= row);
            }
            m[col] = ok ? allow : deny;
        }
    }
    (void) cudaMemcpyAsync(mask_dev->data, st->mask_host, (size_t) block_tokens * HD_BPAD * sizeof(uint16_t),
            cudaMemcpyHostToDevice, stream);

    char * kv_dst = (char *) kv_dev->data;
    // 23 selected pages in original position order: skip H2D + RoPE when far pages are already staged
    if (!far_unchanged) {
        for (int32_t s = 0; s < n_selected; ++s) {
            const int32_t page = pages[s];
            const uint16_t * src = hd_host_page(st, page);
            char * dst = kv_dst + (size_t) s * HD_PAGE * HD_TOKEN_BYTES;
            (void) cudaMemcpyAsync(dst, src, HD_PAGE_BYTES, cudaMemcpyHostToDevice, stream);
        }
    }
    // 512 local tokens at slots 1472..1983
    int64_t pos = local_start;
    while (pos < local_end) {
        const int32_t page = (int32_t) (pos / HD_PAGE);
        const int32_t inpage = (int32_t) (pos % HD_PAGE);
        const int32_t take = (int32_t) std::min<int64_t>(HD_PAGE - inpage, local_end - pos);
        const uint16_t * src = hd_host_page(st, page) + (size_t) inpage * HD_TOK_ELEMS;
        char * dst = kv_dst + (size_t) (GGML_HIDRAFT_SELECTED_TOKENS + (pos - local_start)) * HD_TOKEN_BYTES;
        (void) cudaMemcpyAsync(dst, src, (size_t) take * HD_TOKEN_BYTES, cudaMemcpyHostToDevice, stream);
        pos += take;
    }
    float corr[2];
    hd_rope_corr_dims(*rope, corr);
    const int rope_off = far_unchanged ? GGML_HIDRAFT_SELECTED_TOKENS : 0;
    const int rope_cnt = HD_CTX - rope_off;
    hidraft_rope_context_kernel<<<rope_cnt, 256, 0, stream>>>((half *) kv_dev->data, *rope, corr[0], corr[1], rope_off);
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}
