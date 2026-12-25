#include "llama-hidraft-state.h"

#include "llama-context.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-kv-cache-iswa.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

template <typename Fn>
static Fn hd_get_proc(ggml_backend_t backend, const char * name) {
    if (backend == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return nullptr;
    }
    return (Fn) ggml_backend_reg_get_proc_address(reg, name);
}

bool llama_hidraft::init(llama_context * ctx_tgt, llama_context * ctx_dft) {
    tgt = ctx_tgt;
    dft = ctx_dft;
    if (!tgt || !dft || !llama_hidraft_env_allowed()) {
        return false;
    }

    // Draft must be the all-SWA 5-layer Glimmer DFlash2 drafter.
    const llama_model & m_dft = dft->model;
    const llama_model & m_tgt = tgt->model;
    const auto & dh = m_dft.hparams;
    const bool all_swa = llama_model_n_swa(&m_dft) > 1 &&
            llama_model_n_layer(&m_dft) == llama_model_n_layer_swa(&m_dft);
    if (!all_swa || dh.n_layer() != GGML_HIDRAFT_N_LAYERS ||
            dh.n_head_kv(0) != GGML_HIDRAFT_N_KV_HEADS ||
            dh.n_embd_head_k(0) != GGML_HIDRAFT_HEAD_DIM) {
        return false;
    }

    // Target middle global layer: 7th of 13 global (!is_swa) layers.
    const auto & th = m_tgt.hparams;
    int32_t chosen = -1;
    const char * env_layer = getenv("GLIMMER_HIDRAFT_SCORE_LAYER");
    if (env_layer != nullptr && env_layer[0]) {
        const int32_t v = atoi(env_layer);
        if (v >= 0 && v < (int32_t) th.n_layer() && !th.is_swa((uint32_t) v)) {
            chosen = v;
        }
    }
    if (chosen < 0) {
        int32_t n_global = 0;
        int32_t global_ids[LLAMA_MAX_LAYERS] = {};
        for (int32_t il = 0; il < (int32_t) th.n_layer(); ++il) {
            if (!th.is_swa((uint32_t) il)) {
                global_ids[n_global++] = il;
            }
        }
        if (n_global <= 0) {
            return false;
        }
        chosen = n_global >= 7 ? global_ids[6] : global_ids[n_global / 2];
    }
    score_layer = chosen;
    n_q_heads = (int32_t) th.n_head((uint32_t) score_layer);
    n_kv_heads = (int32_t) th.n_head_kv((uint32_t) score_layer);
    head_dim = (int32_t) th.n_embd_head_k((uint32_t) score_layer);
    if (n_q_heads != GGML_HIDRAFT_Q_HEADS || n_kv_heads != 2 || head_dim != GGML_HIDRAFT_HEAD_DIM) {
        return false;
    }
    kq_scale = th.f_attention_scale != 0.0f ? th.f_attention_scale : 1.0f / sqrtf((float) head_dim);

    backend_tgt = tgt->backend_from_dev(m_tgt.dev_output());
    backend_dft = dft->backend_from_dev(m_dft.dev_output());
    if (!backend_tgt || !backend_dft) {
        return false;
    }

    p_create     = hd_get_proc<create_fn>    (backend_tgt, "ggml_backend_cuda_hidraft_create");
    p_destroy    = hd_get_proc<destroy_fn>   (backend_tgt, "ggml_backend_cuda_hidraft_destroy");
    p_page_tags  = hd_get_proc<page_tags_fn> (backend_tgt, "ggml_backend_cuda_hidraft_page_tags");
    p_reset      = hd_get_proc<reset_fn>     (backend_dft, "ggml_backend_cuda_hidraft_reset");
    p_capture_kv = hd_get_proc<capture_kv_fn>(backend_dft, "ggml_backend_cuda_hidraft_capture_kv");
    p_tap_q         = hd_get_proc<tap_q_fn>        (backend_tgt, "ggml_backend_cuda_hidraft_tap_q");
    p_prepare_q_tap = hd_get_proc<prepare_q_tap_fn>(backend_tgt, "ggml_backend_cuda_hidraft_prepare_q_tap");
    p_clear_q_tap   = hd_get_proc<clear_q_tap_fn>  (backend_tgt, "ggml_backend_cuda_hidraft_clear_q_tap");
    p_commit_q      = hd_get_proc<commit_q_fn>     (backend_tgt, "ggml_backend_cuda_hidraft_commit_q");
    p_score      = hd_get_proc<score_fn>     (backend_tgt, "ggml_backend_cuda_hidraft_score");
    p_stage      = hd_get_proc<stage_fn>     (backend_dft, "ggml_backend_cuda_hidraft_stage");
    if (!p_create || !p_destroy || !p_page_tags || !p_reset || !p_capture_kv ||
            !p_tap_q || !p_commit_q || !p_score || !p_stage) {
        return false;
    }

    // Allocate the contiguous layer-major-strided logical GPU K/V buffer in ctx_dft.
    dft->ctx_hidraft_dev.reset();
    dft->buf_hidraft_dev.reset();
    dft->hidraft_kv_dev = nullptr;
    dft->hidraft_mask_dev = nullptr;
    {
        ggml_init_params params = {
            /*.mem_size   =*/ 2 * ggml_tensor_overhead() + 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        dft->ctx_hidraft_dev.reset(ggml_init(params));
        const int64_t n_kv_elems = (int64_t) GGML_HIDRAFT_B_PAD * GGML_HIDRAFT_N_LAYERS *
                GGML_HIDRAFT_SIDES * GGML_HIDRAFT_N_KV_HEADS * GGML_HIDRAFT_HEAD_DIM;
        dft->hidraft_kv_dev = ggml_new_tensor_1d(dft->ctx_hidraft_dev.get(), GGML_TYPE_F16, n_kv_elems);
        dft->hidraft_mask_dev = ggml_new_tensor_2d(dft->ctx_hidraft_dev.get(), GGML_TYPE_F16,
                GGML_HIDRAFT_B_PAD, GGML_HIDRAFT_BLOCK_SIZE);
        ggml_set_name(dft->hidraft_kv_dev, "hidraft_kv_dev");
        ggml_set_name(dft->hidraft_mask_dev, "hidraft_mask_dev");
        ggml_backend_dev_t dev = m_dft.dev_output();
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
        dft->buf_hidraft_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(dft->ctx_hidraft_dev.get(), buft));
        if (!dft->buf_hidraft_dev) {
            dft->hidraft_kv_dev = nullptr;
            dft->hidraft_mask_dev = nullptr;
            dft->ctx_hidraft_dev.reset();
            return false;
        }
    }

    max_positions = (int64_t) tgt->cparams.n_ctx + 256;
    store = p_create(backend_tgt, max_positions);
    if (!store) {
        dft->buf_hidraft_dev.reset();
        dft->ctx_hidraft_dev.reset();
        dft->hidraft_kv_dev = nullptr;
        dft->hidraft_mask_dev = nullptr;
        return false;
    }
    page_tags = p_page_tags(store, &page_cap);
    if (page_tags == nullptr || page_cap < 16) {
        p_destroy(store);
        store = nullptr;
        return false;
    }

    valid_tokens = 0;
    min_captured = INT64_MAX;
    complete = false;

    // Attach to both contexts. The target Q tap is active from the start so the last
    // committed queries at the switchover (pos >= 4096) are already in the ring.
    tgt->hidraft_state = this;
    dft->hidraft_state = this;
    tgt->hidraft_score_layer = score_layer;
    tgt->hidraft_tap_q = true;
    dft->hidraft_capture = true;
    dft->hidraft_decode = false;

    reset();
    LLAMA_LOG_INFO("%s: HiDraft enabled: score_layer=%d, host_pages=%d (%.1f MiB), Q=%d, KV=%d, D=%d\n",
            __func__, score_layer, page_cap, (double) page_cap * GGML_HIDRAFT_PAGE_BYTES / 1024.0 / 1024.0,
            n_q_heads, n_kv_heads, head_dim);
    return true;
}

void llama_hidraft::free_context_links() {
    if (tgt && tgt->hidraft_state == this) {
        tgt->hidraft_state = nullptr;
        tgt->hidraft_tap_q = false;
        tgt->hidraft_score_layer = -1;
    }
    if (dft && dft->hidraft_state == this) {
        dft->hidraft_state = nullptr;
        dft->hidraft_capture = false;
        dft->hidraft_decode = false;
        dft->buf_hidraft_dev.reset();
        dft->ctx_hidraft_dev.reset();
        dft->hidraft_kv_dev = nullptr;
        dft->hidraft_mask_dev = nullptr;
    }
}

void llama_hidraft::reset() {
    valid_tokens = 0;
    min_captured = INT64_MAX;
    complete = false;
    seq_id = -1;
    planned_count = 0;
    last_scored_valid = -1;
    far_staged = false;
    if (store && p_reset && backend_dft) {
        p_reset(backend_dft, store);
    }
    if (tgt) tgt->hidraft_score_layer = score_layer;
    if (dft) dft->hidraft_decode = false;
}

void llama_hidraft::begin(int32_t seq, int64_t prompt_tokens) {
    if (!store) return;
    if (seq_id != seq) {
        // a new sequence can only be complete if its prompt was captured from pos 0
        seq_id = seq;
        complete = min_captured == 0;
        far_staged = false;
        last_scored_valid = -1;
    }
    valid_tokens = std::max<int64_t>(0, prompt_tokens);
    complete = (min_captured == 0);
    if (complete && p_commit_q && backend_tgt) {
        p_commit_q(backend_tgt, store, valid_tokens);
    }
}

void llama_hidraft::note_capture(int32_t seq, int64_t min_pos, int64_t max_pos) {
    (void) max_pos;
    if (!store) return;
    if (seq_id < 0) {
        seq_id = seq;
    }
    if (seq != seq_id) {
        return;
    }
    if (min_pos >= 0) {
        min_captured = std::min(min_captured, min_pos);
    }
    if (min_captured == 0) {
        complete = true;
    }
}

void llama_hidraft::accept(int32_t seq, int32_t n_accepted) {
    if (!store) return;
    if (seq_id != seq) {
        seq_id = seq;
    }
    if (!complete) {
        return;
    }
    // the sampled token plus n_accepted draft tokens were committed
    valid_tokens += (int64_t) n_accepted + 1;
    if (p_commit_q && backend_tgt) {
        p_commit_q(backend_tgt, store, valid_tokens);
    }
}

bool llama_hidraft::can_prepare(int32_t seq, int64_t pos0) const {
    if (!store || !complete || seq != seq_id) return false;
    if (!llama_hidraft_pos_eligible(pos0)) return false;
    if (pos0 < GGML_HIDRAFT_LOCAL_TOKENS) return false;
    return true;
}

bool llama_hidraft::prepare(int32_t seq, int64_t pos0, int32_t block_tokens, bool causal) {
    if (!can_prepare(seq, pos0)) return false;
    if (seq_id != seq) return false;
    valid_tokens = pos0;
    static const int64_t refresh_tokens = [] {
        const char * e = getenv("GLIMMER_HIDRAFT_REFRESH_TOKS");
        const int v = (e && e[0]) ? atoi(e) : 64;
        return (int64_t) std::max(1, v);
    }();
    const bool need_rescore = !far_staged || last_scored_valid < 0 ||
            valid_tokens < last_scored_valid ||
            (valid_tokens - last_scored_valid) >= refresh_tokens;
    bool far_unchanged = false;

    if (need_rescore) {
        if (p_commit_q && backend_tgt) {
            p_commit_q(backend_tgt, store, valid_tokens);
        }

        auto * kv_iswa = dynamic_cast<llama_kv_cache_iswa *>(tgt->memory.get());
        if (!kv_iswa) {
            return false;
        }
        llama_kv_cache * base = kv_iswa->get_base();
        if (!base) {
            return false;
        }
        ggml_tensor * kstore = base->get_k_storage(score_layer);
        if (!kstore || (kstore->type != GGML_TYPE_Q4_1 && kstore->type != GGML_TYPE_Q8_0)) {
            return false;
        }
        if (kstore->ne[0] != (int64_t) n_kv_heads * head_dim) {
            return false;
        }
        const llama_kv_cells & cells = base->get_cells(seq);
        const uint32_t n_cells = std::min<uint32_t>((uint32_t) cells.size(), cells.used_max_p1());
        if (n_cells == 0) {
            return false;
        }
        cell_pos.resize(n_cells);
        cells.get_seq_pos(seq, cell_pos.data(), n_cells);
        const int64_t local_start = llama_hidraft_local_start(valid_tokens);
        const int32_t far_limit = (int32_t) (local_start / GGML_HIDRAFT_PAGE_TOKENS);
        if ((int32_t) scores.size() < far_limit) {
            scores.assign((size_t) far_limit, 0.0f);
        }
        int32_t n_far = 0;
        if (far_limit > 0) {
            const bool ok = p_score(backend_tgt, store, kstore, cell_pos.data(), (int32_t) n_cells,
                    valid_tokens, n_q_heads, n_kv_heads, kq_scale, scores.data(), &n_far);
            if (!ok) return false;
        }
        int32_t new_pages[GGML_HIDRAFT_TOP_PAGES] = {};
        const int32_t new_count = llama_hidraft_select_top_pages(scores.data(), n_far, page_tags, page_cap,
                valid_tokens, new_pages);
        if (far_staged && new_count == planned_count &&
                std::memcmp(new_pages, planned_pages, (size_t) new_count * sizeof(int32_t)) == 0) {
            far_unchanged = true;
        } else {
            planned_count = new_count;
            std::memcpy(planned_pages, new_pages, (size_t) new_count * sizeof(int32_t));
        }
        last_scored_valid = valid_tokens;
    } else {
        far_unchanged = true;
    }

    ggml_hidraft_rope_params rp = {};
    const llama_rope_params r = dft->model.get_rope_params(dft->cparams, 0);
    rp.freq_base = r.freq_base;
    rp.freq_scale = r.freq_scale;
    rp.ext_factor = r.ext_factor;
    rp.attn_factor = r.attn_factor;
    rp.beta_fast = r.beta_fast;
    rp.beta_slow = r.beta_slow;
    rp.type = r.type;
    rp.n_rot = r.n_rot;
    rp.n_ctx_orig = r.n_ctx_orig;

    const bool staged = p_stage(backend_dft, store, dft->hidraft_kv_dev, dft->hidraft_mask_dev,
            &rp, planned_pages, planned_count, valid_tokens, block_tokens, causal, far_unchanged);
    if (!staged) {
        far_staged = false;
        return false;
    }
    far_staged = true;
    dft->hidraft_decode = true;
    return true;
}

void llama_hidraft::set_decode(bool active) {
    if (dft) {
        dft->hidraft_decode = active;
    }
}

void llama_hidraft::pre_compute(llama_context * self, const llama_ubatch & ubatch) {
    if (!store || ubatch.n_tokens == 0 || ubatch.pos == nullptr) return;
    if (self == tgt && tgt && tgt->hidraft_tap_q && p_prepare_q_tap) {
        std::vector<int32_t> positions(ubatch.n_tokens);
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            positions[i] = (int32_t) ubatch.pos[i];
        }
        p_prepare_q_tap(backend_tgt, store, positions.data(), (int32_t) ubatch.n_tokens);
    }
}

void llama_hidraft::post_compute(llama_context * self, llm_graph_result * res, const llama_ubatch & ubatch) {
    if (self == tgt && p_clear_q_tap) {
        p_clear_q_tap();
    }
    if (!res || !store || ubatch.n_tokens == 0 || ubatch.pos == nullptr) return;
    std::vector<int32_t> positions(ubatch.n_tokens);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        positions[i] = (int32_t) ubatch.pos[i];
    }
    if (self == tgt && tgt && tgt->hidraft_tap_q && res->t_hidraft_q != nullptr && p_tap_q) {
        p_tap_q(backend_tgt, store, res->t_hidraft_q, positions.data(), (int32_t) ubatch.n_tokens);
    }
    if (self == dft && dft && dft->hidraft_capture && p_capture_kv) {
        const size_t n = res->t_hidraft_k.size();
        for (size_t il = 0; il < n; ++il) {
            if (res->t_hidraft_k[il] != nullptr && res->t_hidraft_v[il] != nullptr) {
                p_capture_kv(backend_dft, store, res->t_hidraft_k[il], res->t_hidraft_v[il],
                        (int32_t) il, positions.data(), (int32_t) ubatch.n_tokens);
            }
        }
    }
}

struct llama_hidraft * llama_hidraft_init(struct llama_context * ctx_tgt, struct llama_context * ctx_dft) {
    llama_hidraft * h = new llama_hidraft();
    if (!h->init(ctx_tgt, ctx_dft)) {
        h->free_context_links();
        delete h;
        return nullptr;
    }
    return h;
}

void llama_hidraft_free(struct llama_hidraft * h) {
    if (!h) return;
    h->free_context_links();
    if (h->store && h->p_destroy) {
        h->p_destroy(h->store);
        h->store = nullptr;
    }
    delete h;
}

void llama_hidraft_reset(struct llama_hidraft * h) {
    if (h) h->reset();
}

void llama_hidraft_begin(struct llama_hidraft * h, int32_t seq_id, int64_t prompt_tokens) {
    if (h) h->begin(seq_id, prompt_tokens);
}

void llama_hidraft_accept(struct llama_hidraft * h, int32_t seq_id, int32_t n_accepted) {
    if (h) h->accept(seq_id, n_accepted);
}

void llama_hidraft_note_capture(struct llama_hidraft * h, int32_t seq_id, int64_t min_pos, int64_t max_pos) {
    if (h) h->note_capture(seq_id, min_pos, max_pos);
}

bool llama_hidraft_can_prepare(const struct llama_hidraft * h, int32_t seq_id, int64_t pos0) {
    return h && h->can_prepare(seq_id, pos0);
}

bool llama_hidraft_prepare(struct llama_hidraft * h, int32_t seq_id, int64_t pos0, int32_t block_tokens, bool causal_block) {
    return h && h->prepare(seq_id, pos0, block_tokens, causal_block);
}

void llama_hidraft_set_decode(struct llama_hidraft * h, bool active) {
    if (h) h->set_decode(active);
}

int32_t llama_hidraft_planned_pages(const struct llama_hidraft * h, int32_t * out_pages, int32_t max_pages) {
    if (!h || !out_pages || max_pages <= 0) return 0;
    const int32_t n = std::min(h->planned_count, max_pages);
    for (int32_t i = 0; i < n; ++i) {
        out_pages[i] = h->planned_pages[i];
    }
    return h->planned_count;
}
