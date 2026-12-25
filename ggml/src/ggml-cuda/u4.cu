#include "u4.cuh"
#include "u4-kernels.cuh"

#include <algorithm>
#include <climits>
#include <cstring>

// Accuracy reference: FP32 products with compensated sums, one block per tile of 16 rows and column.
static __global__ void u4_mul_mat_ref(const char * w, const int tiles, const int nu, const float * x, const int64_t stride, float * dst) {
    const int tile = blockIdx.x, col = blockIdx.y, i = threadIdx.x;
    const int j = i/64, hi = (i/32)%2, k = i%32;
    const int64_t    size = (int64_t) tiles*nu*16;
    const uint8_t  * xq = (const uint8_t *) w + ((int64_t) tile*nu*128 + j*32 + (k%16)/4)*16 + (k/16)*8 + k%4;
    const half2    * xd = (const half2   *) (w + size*128) + (int64_t) tile*nu*16;
    const uint8_t  * xm = (const uint8_t *) (w + size*132) + (int64_t) tile*nu*16;

    float sum[16] = {}, comp[16] = {};
    for (int u = 0; u < nu; u++) {
        const float xi = x[col*stride + u*256 + i];
#pragma unroll
        for (int r = 0; r < 16; r++) {
            const int   q  = ((xq[(int64_t) u*2048 + (r%8)*64 + (r/8)*4] >> 4*hi) & 15) ^ 8;
            const half2 dm = xd[u*16 + r];
            const float y  = fmaf(__low2float(dm), (float) q, -__high2float(dm)*(float) xm[u*16 + r])*xi - comp[r];
            const float t  = sum[r] + y;
            comp[r] = (t - sum[r]) - y;
            sum[r]  = t;
        }
    }
    __shared__ double s[16][256];
    for (int r = 0; r < 16; r++) {
        s[r][i] = (double) sum[r] - (double) comp[r];
    }
    __syncthreads();
    if (i < 16) {
        double total = 0.0;
        for (int n = 0; n < 256; n++) {
            total += s[i][n];
        }
        dst[((int64_t) col*tiles + tile)*16 + i] = (float) total;
    }
}

int ggml_cuda_u4_planes() {
    static const int planes = [] {
        const char * env = getenv("GGML_CUDA_U4_BITS");
        return env != nullptr && atoi(env) == 16 ? 4 : 3;
    }();
    return planes;
}

template <int P>
struct u4_kernel {
    void (*fn)(u4_mats, const u4_act<P> *, const float *, float, int, int);
    int ncg;
    int tiles;
    int warps;
    int nbytes_shared;
};

template <int P, int ncg, int nt, int nw, int nv, bool clamp, bool swiglu, bool lora, bool part = false>
static u4_kernel<P> u4_get_kernel() {
    static const u4_kernel<P> k = [] {
        u4_kernel<P> r = { u4_mul_mat<P, ncg, nt, nw, nv, clamp, swiglu, lora, part>, ncg, (swiglu ? nt/2 : nt)*nv, nw*nv,
            std::max(1, (nw - 1)*nv*nt*ncg*4*32)*(int) sizeof(float) };
        CUDA_CHECK(cudaFuncSetAttribute(r.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, r.nbytes_shared));
        return r;
    }();
    return k;
}

static int u4_ncg8_force() { // 0: off, 1: auto, 2: force on
    static const int force = [] {
        const char * e = getenv("GLIMMER_U4_NCG8");
        if (e == nullptr || !e[0]) {
            return 1;
        }
        const int v = atoi(e);
        if (v == 0) {
            return 0;
        }
        if (v == 2) {
            return 2;
        }
        return 1;
    }();
    return force;
}

// GLIMMER_U4_S8:
//   unset/empty/auto/1 -> auto: S8 for ncol in [25, 32] and ncol >= 64 (default)
//                          (25..32 covers the 31-token warm suffix and 32-column verify;
//                           ncol=24 is excluded because legacy u4_ncg returns 3 there)
//   0 -> P=3 exact
//   2 -> S8 for ncol >= 32
//   3 -> S8 for ncol >= 16
//   4 -> S8 for ncol >= 64 only (strict old-behavior A/B)
static bool u4_s8_enabled_for(const int ncol) {
    static const int mode = [] {
        const char * e = getenv("GLIMMER_U4_S8");
        if (e == nullptr || !e[0] || strcmp(e, "auto") == 0) {
            return 1;
        }
        const int v = atoi(e);
        if (v == 0 || v == 2 || v == 3 || v == 4) {
            return v;
        }
        return 1;
    }();
    switch (mode) {
        case 0: return false;
        case 2: return ncol >= 32;
        case 3: return ncol >= 16;
        case 4: return ncol >= 64;
        default: return ncol >= 33;
    }
}

// GLIMMER_U4_S8_NCG: 0/auto = ncg=8 (64 cols/set) for ncol > 64, 4 = force ncg=4, 8 = force ncg=8.
static int u4_s8_ncg_pref() {
    static const int pref = [] {
        const char * e = getenv("GLIMMER_U4_S8_NCG");
        if (e == nullptr || !e[0]) {
            return 0;
        }
        const int v = atoi(e);
        return v == 4 || v == 8 ? v : 0;
    }();
    return pref;
}

// Up to 64 columns one set must hold them all: the fused smallops producers write set 0 only.
static int u4_s8_ncg(const int ncol) {
    if (ncol < 16) {
        return 0;
    }
    if (ncol <= 16) {
        return 2;
    }
    if (ncol <= 32) {
        return 4;
    }
    if (ncol <= 64) {
        return 8;
    }
    const int pref = u4_s8_ncg_pref();
    return pref == 4 ? 4 : 8;
}



static int u4_s8_groups(const int ncol, const int ncg) {
    return (ncol + 8*ncg - 1)/(8*ncg)*ncg;
}

static int u4_ncg(const int ncol, const bool swiglu, const bool lora = false) {
    if (ncol <= 32) {
        return (ncol + 7)/8;
    }
    if (ggml_cuda_u4_planes() == 3) {
        if (lora) {
            return 4;
        }
        const int force = u4_ncg8_force();
        if (force == 0) {
            return 4;
        }
        if (force == 2) {
            return 8;
        }
        if (ncol > 128) {
            return 4;
        }
        // ncg=8 only where it helps: S8 handles the larger column counts
        return u4_s8_enabled_for(ncol) ? 4 : 8;
    }
    return swiglu ? 4 : 8;
}

bool ggml_cuda_u4_s8_wants(const ggml_cuda_u4_plan & plan) {
    if (plan.lora_a || plan.mats.n_units || plan.ncol <= 0) {
        return false;
    }
    if (!u4_s8_enabled_for(plan.ncol)) {
        return false;
    }
    const int ncg = u4_s8_ncg(plan.ncol);
    if (ncg <= 0) {
        return false;
    }
    const size_t need = (size_t) plan.nu*u4_s8_groups(plan.ncol, ncg)*sizeof(u4_act_s8);
    return need <= ggml_cuda_u4_act_size(plan);
}

int ggml_cuda_u4_s8_ncg(const int ncol) {
    return u4_s8_ncg(ncol);
}

static thread_local bool g_u4_act_is_s8 = false;
// GLIMMER_U4_P2 mode of the act buffer: 0 = none, 1 = P=2,G=4, 2 = P=2,G=1.
static thread_local int g_u4_act_pg_mode = 0;

void ggml_cuda_u4_set_act_format(const bool is_s8) {
    g_u4_act_is_s8 = is_s8;
    g_u4_act_pg_mode = 0;
}

struct u4_s8_kernel {
    void (*fn)(u4_mats, const u4_act_s8 *, int, int);
    int ncg;
    int tiles;
    int warps;
    int nbytes_shared;
};

template <int ncg, int nt, int nv, bool swiglu, bool dbuf, int mb = 3>
static u4_s8_kernel u4_get_s8_kernel() {
    static const u4_s8_kernel k = [] {
        u4_s8_kernel r = { u4_mul_mat_s8<ncg, nt, nv, swiglu, dbuf, mb>, ncg, (swiglu ? nt/2 : nt)*nv, nv,
            ncg*(int) sizeof(u4_act_s8)*(dbuf ? 2 : 1) };
        CUDA_CHECK(cudaFuncSetAttribute(r.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, r.nbytes_shared));
        return r;
    }();
    return k;
}

// GLIMMER_U4_S8_NV8: default 0 = nv=8 disabled (opt in with a non-zero value).
// Gated off after measurement on an RTX 3090: the non-swiglu instantiation spills
// 4 bytes at the 128-register cap of mb=2, and nv=8 does not beat nv=4 at M=512
// on test-q4u-w8a8 (swiglu 1.93 vs 1.81 ms, down 1.27 vs 1.23 ms). Read on every
// call so A/B runs in one process see env toggles.
static bool u4_s8_nv8_enabled() {
    const char * e = getenv("GLIMMER_U4_S8_NV8");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

// ncg=4, nt=4: 128 threads, 256 rows/block (128 swiglu), double buffered 18,688 B
// ncg=8, nt=2: 128 threads, 128 rows/block (64 swiglu), single buffer 18,688 B
// ncg=8, nt=2, nv=8, mb=2: 256 threads, 256 rows/block (128 swiglu), single buffer
static u4_s8_kernel u4_select_s8(const int ncol, const bool swiglu, const int tiles = 0) {
    const int ncg = u4_s8_ncg(ncol);
    // blocks8: total blocks the nv=8, nt=2 config would launch, i.e. column sets
    // (ceil(ncol / (8*ncg)), 64 columns per set for ncg=8) times gridDim.y blocks
    // for the aggregated tiles (tiles per block: 8 swiglu (nr=1), 16 otherwise).
    // Doubling nv halves the activation loads per unit (8 warps share one staged
    // copy instead of 4) once there are enough blocks to keep 82 SMs fed at
    // 2 blocks/SM (mb=2): M=128..512 gives 2..8 sets, M<=64 stays on nv=4.
    const int nsets8  = ncg == 8 && ncol > 0 ? (ncol + 63)/64 : 0;
    const int blocks8 = tiles > 0 ? nsets8*((tiles + ((swiglu ? 8 : 16) - 1))/(swiglu ? 8 : 16)) : 0;
    const bool use_nv8 = ncg == 8 && blocks8 >= 96 && u4_s8_nv8_enabled();
    if (swiglu) {
        switch (ncg) {
            case 2:  return u4_get_s8_kernel<2, 4, 2, true, true>();
            case 4:  return u4_get_s8_kernel<4, 4, 4, true, true>();
            // 124 regs and single buffer fit 4 blocks/SM (16 warps), so the 312 blocks of a 64-column decode run in one wave
            default: return use_nv8 ? u4_get_s8_kernel<8, 2, 8, true, false, 2>() :
                                      u4_get_s8_kernel<8, 2, 4, true, false, 4>();
        }
    }
    switch (ncg) {
        case 2:  return u4_get_s8_kernel<2, 4, 2, false, true>();
        case 4:
            if (ncol <= 32) {
                return u4_get_s8_kernel<4, 1, 4, false, false>();
            }
            return u4_get_s8_kernel<4, 4, 4, false, true>();
        default:
            if (use_nv8) {
                return u4_get_s8_kernel<8, 2, 8, false, false, 2>();
            }
            if (ncol <= 64) {
                if (tiles > 4096) {
                    return u4_get_s8_kernel<8, 2, 4, false, false>(); // large output projections favor fewer blocks
                }
                return u4_get_s8_kernel<8, 1, 4, false, false>();
            }
            return u4_get_s8_kernel<8, 2, 4, false, false>();
    }
}

// Native m16n8k64.s4 with grouped activation scales, u4_mul_mat_g<P, G>.
// GLIMMER_U4_P2: 0 = legacy S8 (lossless), 1 = P=2,G=4 (per-64 scales),
// 2 = P=2,G=1 (per-256 scales), 3 = hybrid: P2G1 on smooth projections
// (QKV, O, Gate/Up SwiGLU) and higher-precision P2G4 on down_proj
// (!swiglu and K > N, i.e. nu*256 > output rows). Unset defaults to 0 (S8
// lossless): measured GPQA 60/80 = 75.00% vs v0.4.1 56/80, while P2G4=1
// was 53/80 and P2G1=2 was 54/80. The mode is read on every call so A/B
// runs in one process see env toggles. The mode applies from ncol >= 64
// by default: an explicit GLIMMER_U4_P2=1/2/3 does NOT lower that
// threshold, because decode/spec-verify batches of ncol 16..32 are much
// slower on the prefill P2 kernels.
// GLIMMER_U4_P2_MIN_M overrides the threshold.
template <int P, int G>
struct u4_pg_kernel {
    void (*fn)(u4_mats, const u4_act_g<P, G> *, int, int);
    int ncg;
    int tiles;
    int warps;
    int nbytes_shared;
};

template <int P, int G, int ncg, int nt, int nv, bool swiglu, bool dbuf, int mb = 3>
static u4_pg_kernel<P, G> u4_get_pg_kernel() {
    static const u4_pg_kernel<P, G> k = [] {
        u4_pg_kernel<P, G> r = { u4_mul_mat_g<P, G, ncg, nt, nv, swiglu, dbuf, mb>, ncg, (swiglu ? nt/2 : nt)*nv, nv,
            ncg*(int) sizeof(u4_act_g<P, G>)*(dbuf ? 2 : 1) };
        CUDA_CHECK(cudaFuncSetAttribute(r.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, r.nbytes_shared));
        return r;
    }();
    return k;
}

static int u4_p2_mode() {
    const char * e = getenv("GLIMMER_U4_P2");
    if (e == nullptr || !e[0]) {
        return 0; // S8 lossless default; explicit 1/2/3 opt in to P2 modes
    }
    const int v = atoi(e);
    return v == 1 || v == 2 || v == 3 ? v : 0;
}

static int u4_p2_min_m() {
    const char * e = getenv("GLIMMER_U4_P2_MIN_M");
    if (e != nullptr && e[0]) {
        return atoi(e);
    }
    // Always 64 unless GLIMMER_U4_P2_MIN_M is explicitly set: an explicit
    // GLIMMER_U4_P2=1/2/3 selects the mode, it must not drop the threshold
    // to 16 and hijack decode/spec-verify batches (ncol 16..32).
    return 64;
}

static int u4_pg_ncg(const int ncol) {
    return ncol < 16 ? (ncol + 7)/8 : u4_s8_ncg(ncol);
}

static int u4_pg_groups(const int ncol, const int ncg) {
    return (ncol + 8*ncg - 1)/(8*ncg)*ncg;
}

// Hybrid mode 3: down_proj is the only non-SwiGLU projection with
// K > N (input hidden 19968 vs output intermediate 6656 on the target
// model) and is outlier-prone, so it keeps per-64 P2G4 scales. Every
// other projection (QKV, O, Gate/Up) takes the faster per-256 P2G1.
// There is no n_out field: N is 16 rows per tile, summed over the
// planned matrices (u4_mats.tiles[]/n, set by u4_add); K = nu*256
// (u4_set_x). swiglu plans fuse Gate+Up, so they are never "down".
static bool u4_is_down_proj(const ggml_cuda_u4_plan & plan) {
    if (plan.swiglu || plan.mats.n <= 0) {
        return false;
    }
    long long n_out = 0;
    for (int i = 0; i < plan.mats.n; ++i) {
        n_out += (long long) plan.mats.tiles[i]*16;
    }
    return (long long) plan.nu*256 > n_out;
}

template <int G>
static bool u4_pg_wants_g(const ggml_cuda_u4_plan & plan, const int mode) {
    const bool wants = mode == (G == 4 ? 1 : 2) ||
        (mode == 3 && (G == 4) == u4_is_down_proj(plan));
    if (!wants || plan.lora_a || plan.mats.n_units || plan.ncol < u4_p2_min_m()) {
        return false;
    }
    const int ncg = u4_pg_ncg(plan.ncol);
    if (ncg <= 0) {
        return false;
    }
    const size_t need = (size_t) plan.nu*u4_pg_groups(plan.ncol, ncg)*sizeof(u4_act_g<2, G>);
    return need <= ggml_cuda_u4_act_size(plan);
}

// P=2, G=4: NC=1 weight fragment per group, so nt=4 fits in registers at
// ncg=4 and ncg=2, as in the S8 selection. dbuf is on where the double
// buffer is 18,432 B (ncg=4) and off for the single-buffer 18,432 B
// ncg=8 case, the same occupancy class as S8.
static u4_pg_kernel<2, 4> u4_select_p2g4(const int ncol, const bool swiglu, const int tiles = 0) {
    (void) tiles;
    const int ncg = u4_pg_ncg(ncol);
    if (swiglu) {
        switch (ncg) {
            case 1:  return u4_get_pg_kernel<2, 4, 1, 2, 2, true, false>();
            case 2:  return u4_get_pg_kernel<2, 4, 2, 4, 2, true, true>();
            case 4:  return u4_get_pg_kernel<2, 4, 4, 4, 4, true, true>();
            default: return u4_get_pg_kernel<2, 4, 8, 2, 4, true, false>();
        }
    }
    switch (ncg) {
        case 1:  return u4_get_pg_kernel<2, 4, 1, 2, 4, false, false>();
        case 2:  return u4_get_pg_kernel<2, 4, 2, 4, 2, false, true>();
        case 4:
            return ncol <= 32 ? u4_get_pg_kernel<2, 4, 4, 2, 4, false, false>() :
                                u4_get_pg_kernel<2, 4, 4, 4, 4, false, true>();
        default:
            return ncol <= 64 ? u4_get_pg_kernel<2, 4, 8, 1, 4, false, false>() :
                                u4_get_pg_kernel<2, 4, 8, 2, 4, false, false>();
    }
}

// P=2, G=1: NC=4 weight fragments per group, so nt is capped at 2 to keep
// the xa[nt][4] + bw[2][4] fragments inside the register budget.
static u4_pg_kernel<2, 1> u4_select_p2g1(const int ncol, const bool swiglu, const int tiles = 0) {
    (void) tiles;
    const int ncg = u4_pg_ncg(ncol);
    if (swiglu) {
        switch (ncg) {
            case 1:  return u4_get_pg_kernel<2, 1, 1, 2, 2, true, false>();
            case 2:  return u4_get_pg_kernel<2, 1, 2, 2, 2, true, true>();
            case 4:  return u4_get_pg_kernel<2, 1, 4, 2, 4, true, true>();
            // mb=2: nt=2, NC=4 needs >168 registers; mb=3 spilled 72 B.
            default: return u4_get_pg_kernel<2, 1, 8, 2, 4, true, false, 2>();
        }
    }
    switch (ncg) {
        case 1:  return u4_get_pg_kernel<2, 1, 1, 2, 4, false, false>();
        case 2:  return u4_get_pg_kernel<2, 1, 2, 2, 2, false, true>();
        case 4:
            return ncol <= 32 ? u4_get_pg_kernel<2, 1, 4, 2, 4, false, false>() :
                                u4_get_pg_kernel<2, 1, 4, 2, 4, false, true>();
        default:
            return ncol <= 64 ? u4_get_pg_kernel<2, 1, 8, 1, 4, false, false>() :
                                u4_get_pg_kernel<2, 1, 8, 2, 4, false, false, 2>();
    }
}

template <int P, int G>
static void u4_launch_pg(ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, const void * act,
                         const u4_pg_kernel<P, G> & k) {
    const int nsets = (plan.ncol + 8*k.ncg - 1)/(8*k.ncg);
    int blocks = 0;
    for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
        blocks += (plan.mats.tiles[i] + k.tiles - 1)/k.tiles;
    }
    k.fn<<<dim3(nsets, blocks), dim3(32, k.warps), k.nbytes_shared, ctx.stream()>>>(
        plan.mats, (const u4_act_g<P, G> *) act, plan.nu, plan.ncol);
    CUDA_CHECK(cudaGetLastError());
}

// fastest configurations on an RTX 3090
template <int P>
static u4_kernel<P> u4_select(const int ncol, const bool swiglu, const bool lora) {
    constexpr bool p3 = P == 3;
    if (swiglu) {
        switch (u4_ncg(ncol, swiglu)) {
            case 1:  return u4_get_kernel<P, 1, 2, p3 ? 2 : 4, 1, false, true, false>();
            case 2:  return u4_get_kernel<P, 2, 4, 2, 1, true,  true, false>();
            case 3:  return u4_get_kernel<P, 3, 4, 2, 1, true,  true, false>();
            case 8:
                if constexpr (p3) {
                    return u4_get_kernel<P, 8, 2, 2, 2, true, true, false>();
                } else {
                    return ncol > 32 ? u4_get_kernel<P, 4, 4, 1, 4, false, true, false>() :
                                       u4_get_kernel<P, 4, p3 ? 4 : 2, p3 ? 2 : 3, 1, p3, true, false>();
                }
            default: return ncol > 32 ? u4_get_kernel<P, 4, 4, 1, 4, false, true, false>() :
                                        u4_get_kernel<P, 4, p3 ? 4 : 2, p3 ? 2 : 3, 1, p3, true, false>();
        }
    }
    if (lora) {
        switch (u4_ncg(ncol, swiglu, lora)) {
            case 1:  return u4_get_kernel<P, 1, p3 ? 1 : 2, p3 ? 2 : 4, 1, false, false, true>();
            case 2:  return u4_get_kernel<P, 2, 2, p3 ? 3 : 4, 1, !p3,   false, true>();
            case 3:  return u4_get_kernel<P, 3, 2, 4, 1, true,  false, true>();
            case 4:
                if (ncol <= 32) {
                    return u4_get_kernel<P, 4, p3 ? 3 : 2, 4, 1, true, false, true>();
                }
                [[fallthrough]];
            default: return u4_get_kernel<P, p3 ? 4 : 8, p3 ? 3 : 2, p3 ? 1 : 2, p3 ? 4 : 2, p3, false, true>();
        }
    }
    switch (u4_ncg(ncol, swiglu)) {
        case 1:  return u4_get_kernel<P, 1, 1, 2, 1, false, false, false>();
        case 2:  return u4_get_kernel<P, 2, p3 ? 2 : 4, p3 ? 3 : 4, 1, !p3, false, false>();
        case 3:  return u4_get_kernel<P, 3, 4, 4, 1, true,  false, false>();
        case 4:
            if (ncol <= 32) {
                return u4_get_kernel<P, 4, p3 ? 2 : 4, p3 ? 3 : 4, 1, p3, false, false>();
            }
            return u4_get_kernel<P, p3 ? 4 : 8, p3 ? 3 : 2, p3 ? 1 : 2, p3 ? 4 : 2, p3, false, false>();
        case 8:
            if constexpr (p3) {
                return u4_get_kernel<P, 8, 2, 2, 2, true, false, false>();
            } else {
                return u4_get_kernel<P, 8, 2, 2, 2, false, false, false>();
            }
        default: return u4_get_kernel<P, p3 ? 4 : 8, p3 ? 3 : 2, p3 ? 1 : 2, p3 ? 4 : 2, p3, false, false>();
    }
}

template <int P>
static u4_kernel<P> u4_select(const ggml_cuda_u4_plan & plan) {
    return plan.mats.n_units ? u4_get_kernel<P, 2, 4, 4, 1, true, false, false, true>() : u4_select<P>(plan.ncol, plan.swiglu, plan.lora_a != nullptr);
}

bool ggml_cuda_u4_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    return op->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_Q4_U && w->view_src == nullptr && w->ne[1] % 16 == 0 && w->ne[2]*w->ne[3] == 1 &&
        op->src[2] == nullptr && op->src[3] == nullptr &&
        x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && (x->ne[2]*x->ne[3] == 1 || ggml_is_contiguous(x)) &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
}

void ggml_cuda_u4_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, const void * act) {
    if (g_u4_act_pg_mode == 1) {
        u4_launch_pg(ctx, plan, act, u4_select_p2g4(plan.ncol, plan.swiglu));
        return;
    }
    if (g_u4_act_pg_mode == 2) {
        u4_launch_pg(ctx, plan, act, u4_select_p2g1(plan.ncol, plan.swiglu));
        return;
    }
    if (g_u4_act_is_s8 && ggml_cuda_u4_s8_wants(plan)) {
        int tiles = 0;
        for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
            tiles += plan.mats.tiles[i];
        }
        const auto k = u4_select_s8(plan.ncol, plan.swiglu, tiles);
        const int nsets = (plan.ncol + 8*k.ncg - 1)/(8*k.ncg);
        int blocks = 0;
        for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
            blocks += (plan.mats.tiles[i] + k.tiles - 1)/k.tiles;
        }
        k.fn<<<dim3(nsets, blocks), dim3(32, k.warps), k.nbytes_shared, ctx.stream()>>>(
            plan.mats, (const u4_act_s8 *) act, plan.nu, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_u4_dispatch(act, [&](auto * a, auto planes) {
        const auto k = u4_select<planes()>(plan);
        const int nsets = (plan.ncol + 8*k.ncg - 1)/(8*k.ncg);
        int blocks = 0;
        for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
            blocks += (plan.mats.tiles[i] + k.tiles - 1)/k.tiles;
        }
        k.fn<<<dim3(nsets, blocks), dim3(32, k.warps), k.nbytes_shared, ctx.stream()>>>(
            plan.mats, a, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
    });
}

u4_first ggml_cuda_u4_first(const ggml_cuda_u4_plan & plan, int & lines) {
    static const int limit = [] { const char * env = getenv("GGML_CUDA_U4_PREFETCH"); return env ? atoi(env) : 2048; }();
    u4_first f = { plan.mats, plan.swiglu, 0, 0, plan.nu };
    ggml_cuda_u4_dispatch(nullptr, [&](auto *, auto planes) {
        f.units = u4_select<planes()>(plan).warps; // they split the units
    });
    for (int i = 0; i < plan.mats.n; ++i) {
        f.tiles += plan.mats.tiles[i];
    }
    f.tiles = std::min(f.tiles, limit/(2*f.units));
    lines   = f.tiles*f.units*(2048/U4_LINE);
    return f;
}

static void u4_set_x(ggml_cuda_u4_plan & plan, const ggml_tensor * x) {
    plan.x    = x;
    plan.nu   = x->ne[0]/256;
    plan.ncol = ggml_nrows(x);
    plan.ncg  = plan.mats.n_units ? 2 : u4_ncg(plan.ncol, plan.swiglu, plan.lora_a != nullptr);
}

static int u4_groups(const ggml_cuda_u4_plan & plan) { // groups of 8 columns in all sets
    return (plan.ncol + 8*plan.ncg - 1)/(8*plan.ncg)*plan.ncg;
}

size_t ggml_cuda_u4_act_size(const ggml_cuda_u4_plan & plan) {
    return (size_t) plan.nu*u4_groups(plan)*(ggml_cuda_u4_planes() == 3 ? sizeof(u4_act<3>) : sizeof(u4_act<4>));
}

// The activations are quantized before dst is written, so dst can overlap src1.
static void u4_run(ggml_backend_cuda_context & ctx, ggml_cuda_u4_plan & plan, const ggml_cuda_u4_source * source = nullptr) {
    if (glimmer_prefill_w8a8_try(ctx, plan, source)) {
        return;
    }
    ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_act_size(plan));
    const int pg_mode = source ? 0 : u4_p2_mode();
    // Mode 3 routes inside u4_pg_wants_g: exactly one of the two branches
    // below fires, and g_u4_act_pg_mode stays 1 (P2G4) or 2 (P2G1) so
    // ggml_cuda_u4_launch dispatches on the quantized format, not the env.
    if (source) {
        (*source)(act.get(), plan.nu, plan.ncg, u4_groups(plan));
        g_u4_act_is_s8 = false;
        g_u4_act_pg_mode = 0;
    } else if ((pg_mode == 1 || pg_mode == 3) && u4_pg_wants_g<4>(plan, pg_mode)) {
        const int ncg    = u4_pg_ncg(plan.ncol);
        const int groups = u4_pg_groups(plan.ncol, ncg);
        u4_quantize_g<2, 4><<<dim3(plan.nu, groups), dim3(32, 8), 0, ctx.stream()>>>(
            (const float *) plan.x->data, plan.x->nb[1]/sizeof(float), (u4_act_g<2, 4> *) act.get(), plan.nu, ncg, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
        g_u4_act_is_s8 = false;
        g_u4_act_pg_mode = 1;
    } else if ((pg_mode == 2 || pg_mode == 3) && u4_pg_wants_g<1>(plan, pg_mode)) {
        const int ncg    = u4_pg_ncg(plan.ncol);
        const int groups = u4_pg_groups(plan.ncol, ncg);
        u4_quantize_g<2, 1><<<dim3(plan.nu, groups), dim3(32, 8), 0, ctx.stream()>>>(
            (const float *) plan.x->data, plan.x->nb[1]/sizeof(float), (u4_act_g<2, 1> *) act.get(), plan.nu, ncg, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
        g_u4_act_is_s8 = false;
        g_u4_act_pg_mode = 2;
    } else if (ggml_cuda_u4_s8_wants(plan)) {
        const int ncg    = u4_s8_ncg(plan.ncol);
        const int groups = u4_s8_groups(plan.ncol, ncg);
        u4_quantize_s8<<<dim3(plan.nu, groups), dim3(32, 8), 0, ctx.stream()>>>(
            (const float *) plan.x->data, plan.x->nb[1]/sizeof(float), (u4_act_s8 *) act.get(), plan.nu, ncg, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
        g_u4_act_is_s8 = true;
        g_u4_act_pg_mode = 0;
    } else {
        ggml_cuda_u4_dispatch(act.get(), [&](auto * a, auto planes) {
            u4_quantize<planes()><<<dim3(plan.nu, u4_groups(plan)), dim3(32, 8), 0, ctx.stream()>>>(
                (const float *) plan.x->data, plan.x->nb[1]/sizeof(float), plan.lora_a, a, plan.nu, plan.ncg, plan.ncol);
        });
        CUDA_CHECK(cudaGetLastError());
        g_u4_act_is_s8 = false;
        g_u4_act_pg_mode = 0;
    }
    ggml_cuda_u4_launch(ctx, plan, act.get());
}

static void u4_add(u4_mats & mats, const ggml_tensor * mm, const ggml_tensor * dst) {
    mats.w    [mats.n] = (const char *) mm->src[0]->data;
    mats.dst  [mats.n] = (float *) dst->data;
    mats.tiles[mats.n] = mm->src[0]->ne[1]/16;
    mats.n++;
}

void ggml_cuda_u4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_u4_source * source) {
    if (ggml_get_op_params_i32(dst, 2) != 0) {
        return; // done by the DFlash2 lattice op, see ggml_dflash2_lattice_set_partial
    }
    static const bool ref = getenv("GGML_CUDA_U4_REF") != nullptr; // accuracy checks, set GGML_CUDA_U4_FUSION=0 with it
    if (ref && !source) {
        const ggml_tensor * w = dst->src[0];
        const ggml_tensor * x = dst->src[1];
        u4_mul_mat_ref<<<dim3(w->ne[1]/16, ggml_nrows(x)), 256, 0, ctx.stream()>>>((const char *) w->data, w->ne[1]/16, w->ne[0]/256,
            (const float *) x->data, x->nb[1]/sizeof(float), (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_u4_plan plan;
    u4_add(plan.mats, dst, dst);
    u4_set_x(plan, dst->src[1]);
    u4_run(ctx, plan, source);
}

void ggml_cuda_u4_mul_vec(cudaStream_t stream, const ggml_tensor * w, const float * x, float * y) {
    const int nu    = w->ne[0]/256;
    const int tiles = w->ne[1]/16;
    u4_mats mats{};
    mats.w    [0] = (const char *) w->data;
    mats.dst  [0] = y;
    mats.tiles[0] = tiles;
    mats.n = 1;

    char * act;
    CUDA_CHECK(cudaMalloc(&act, nu*sizeof(u4_act<4>)));
    ggml_cuda_u4_dispatch(act, [&](auto * a, auto planes) {
        const auto k = u4_select<planes()>(1, false, false);
        u4_quantize<planes()><<<dim3(nu, 1), dim3(32, 8), 0, stream>>>(x, w->ne[0], nullptr, a, nu, 1, 1);
        k.fn<<<dim3(1, (tiles + k.tiles - 1)/k.tiles), dim3(32, k.warps), k.nbytes_shared, stream>>>(mats, a, nullptr, 0.0f, nu, 1);
    });
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(act));
}

void ggml_cuda_u4_mul_mat_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const uint32_t units, const u4_row * rows, const float * coef, u4_max * maxima) {
    GGML_ASSERT(ggml_nrows(dst) <= 16);
    ggml_cuda_u4_plan plan;
    u4_add(plan.mats, dst, dst);
    plan.mats.maxima = maxima;
    plan.mats.rows   = rows;
    plan.mats.coef   = coef;
    for (int u = 0; u < dst->src[0]->ne[0]/256; ++u) {
        if (units >> u & 1) {
            plan.mats.units[plan.mats.n_units++] = u;
        }
    }
    u4_set_x(plan, dst->src[1]);
    u4_run(ctx, plan);
}

static bool u4_fusion_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_U4_FUSION");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

bool ggml_cuda_u4_is_mm(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_Q4_U && ggml_get_op_params_i32(t, 2) == 0;
}

static bool u4_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    return (char *) a->data < (char *) b->data + ggml_nbytes(b) && (char *) b->data < (char *) a->data + ggml_nbytes(a);
}

bool ggml_cuda_u4_make_plan(const ggml_cgraph * cgraph, const int i, ggml_cuda_u4_plan & plan) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!ggml_cuda_u4_is_mm(mm) || !u4_fusion_enabled()) {
        return false;
    }
    u4_mats & mats = plan.mats;

    const ggml_op ops_glu[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int out_glu = i + 2;
    if (ggml_can_fuse_subgraph(cgraph, i, 3, ops_glu, &out_glu, 1)) {
        const ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        if (up != nullptr && ggml_cuda_u4_is_mm(gate) && ggml_cuda_u4_is_mm(up) && gate != up && gate->src[1] == up->src[1] && ggml_are_same_shape(gate, up) &&
                ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu)) {
            u4_add(mats, gate, glu);
            u4_add(mats, up,   glu);
            plan.swiglu  = true;
            plan.n_reads = 2;
            plan.last    = out_glu;
            // Opportunistically attach immediately-following ffn_down when glu has no other consumer.
            const ggml_op ops_glu_down[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT };
            const int out_down = i + 3;
            if (out_down < cgraph->n_nodes && ggml_can_fuse_subgraph(cgraph, i, 4, ops_glu_down, &out_down, 1)) {
                const ggml_tensor * down = cgraph->nodes[out_down];
                if (ggml_cuda_u4_is_mm(down) && down->src[1] == glu && down->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(down) && down->src[0]->ne[0] == glu->ne[0] &&
                        (down->src[0]->ne[0] % 256) == 0 && (down->src[0]->ne[1] % 16) == 0) {
                    plan.down_w     = (const char *) down->src[0]->data;
                    plan.down_dst   = (float *) down->data;
                    plan.down_tiles = (int) (down->src[0]->ne[1] / 16);
                    plan.down_node  = out_down;
                }
            }
            u4_set_x(plan, mm->src[1]);
            return true;
        }
    }

    // build_lora_mm: ADD(w*x, SCALE(b*(a*x)))
    const ggml_op ops_lora[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_ADD };
    const int out_lora = i + 4;
    if (ggml_can_fuse_subgraph(cgraph, i, 5, ops_lora, &out_lora, 1)) {
        const ggml_tensor * ax    = cgraph->nodes[i + 1];
        const ggml_tensor * bax   = cgraph->nodes[i + 2];
        const ggml_tensor * scale = cgraph->nodes[i + 3];
        const ggml_tensor * add   = cgraph->nodes[i + 4];
        const ggml_tensor * a = ax->src[0];
        const ggml_tensor * b = bax->src[0];
        if (add->src[0] == mm && add->src[1] == scale && scale->src[0] == bax && bax->src[1] == ax && ax->src[1] == mm->src[1] &&
                ggml_get_op_params_f32(scale, 1) == 0.0f && ggml_are_same_shape(add, mm) && ggml_is_contiguous(add) && add->type == GGML_TYPE_F32 &&
                a->type == GGML_TYPE_F32 && a->ne[1] == 1 && ggml_is_contiguous(a) && b->type == GGML_TYPE_F32 && b->ne[0] == 1 && ggml_is_contiguous(b)) {
            plan.lora_a     = (const float *) a->data;
            plan.lora_b     = (const float *) b->data;
            plan.lora_scale = ggml_get_op_params_f32(scale, 0);
            plan.n_reads    = 2;
            plan.last       = out_lora;
            u4_add(mats, mm, add);
            u4_set_x(plan, mm->src[1]);
            return true;
        }
    }

    int last = i;
    const ggml_tensor * group[U4_MAX_MATS];
    for (int j = i; j < cgraph->n_nodes && mats.n < U4_MAX_MATS; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (!ggml_cuda_u4_is_mm(node) || node->src[1] != mm->src[1] ||
                std::any_of(group, group + mats.n, [&](const ggml_tensor * t) { return u4_overlap(t, node); })) {
            break;
        }
        group[mats.n] = node;
        u4_add(mats, node, node);
        last = j;
    }
    plan.n_reads = mats.n;
    plan.last    = last;
    u4_set_x(plan, mm->src[1]);
    return true;
}

int ggml_cuda_u4_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_cuda_u4_source * source) {
    ggml_cuda_u4_plan plan;
    if (!ggml_cuda_u4_make_plan(cgraph, i, plan) || plan.last == i || (source && plan.lora_a)) {
        return 0;
    }
    u4_run(ctx, plan, source);
    return plan.last - i;
}

void ggml_cuda_u4_gather(ggml_cgraph * cgraph) {
    if (!u4_fusion_enabled()) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * mm = cgraph->nodes[i];
        if (!ggml_cuda_u4_is_mm(mm)) {
            continue;
        }
        const ggml_tensor * x = mm->src[1];
        for (int j = i + 1, n = 1; j < std::min(cgraph->n_nodes, i + 64) && n < U4_MAX_MATS; ++j) {
            const ggml_tensor * node = cgraph->nodes[j];
            if (node->view_src != nullptr && (node->view_src == x || node->view_src == x->view_src) && !ggml_cuda_is_view_or_noop(node)) {
                break; // written in place
            }
            if (ggml_cuda_u4_is_mm(node) && node->src[1] == x) {
                std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
                i++, n++;
            }
        }
    }
}
