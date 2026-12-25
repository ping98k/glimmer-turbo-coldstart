#pragma once

// Runtime state for Lossless HiDraft in llama.cpp's context layer.
// Owned by common/speculative.cpp and attached to both the target and draft contexts.

#include "llama-hidraft.h"

#include <cstdint>
#include <vector>

struct llama_context;
struct llm_graph_result;
struct llama_ubatch;
struct ggml_tensor;

struct llama_hidraft {
    using create_fn        = void * (*)(ggml_backend_t, int64_t);
    using destroy_fn       = void   (*)(void *);
    using page_tags_fn     = int32_t * (*)(void *, int32_t *);
    using reset_fn         = void   (*)(ggml_backend_t, void *);
    using capture_kv_fn    = void   (*)(ggml_backend_t, void *, const ggml_tensor *, const ggml_tensor *, int32_t, const int32_t *, int32_t);
    using tap_q_fn         = void   (*)(ggml_backend_t, void *, const ggml_tensor *, const int32_t *, int32_t);
    using prepare_q_tap_fn = void   (*)(ggml_backend_t, void *, const int32_t *, int32_t);
    using clear_q_tap_fn   = void   (*)(void);
    using commit_q_fn      = void   (*)(ggml_backend_t, void *, int64_t);
    using score_fn         = bool   (*)(ggml_backend_t, void *, const ggml_tensor *, const int32_t *, int32_t, int64_t, int32_t, int32_t, float, float *, int32_t *);
    using stage_fn         = bool   (*)(ggml_backend_t, void *, const ggml_tensor *, const ggml_tensor *, const ggml_hidraft_rope_params *, const int32_t *, int32_t, int64_t, int32_t, bool, bool);

    llama_context * tgt = nullptr;
    llama_context * dft = nullptr;
    ggml_backend_t  backend_tgt = nullptr;
    ggml_backend_t  backend_dft = nullptr;

    void * store = nullptr;
    int32_t * page_tags = nullptr;
    int32_t page_cap = 0;
    int64_t max_positions = 0;

    int32_t seq_id = -1;
    int64_t valid_tokens = 0;
    int64_t min_captured = INT64_MAX;
    bool complete = false;

    int32_t score_layer = -1;
    int32_t n_q_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    float   kq_scale = 0.0f;

    std::vector<float> scores;
    std::vector<int32_t> cell_pos;
    int32_t planned_pages[GGML_HIDRAFT_TOP_PAGES] = {};
    int32_t planned_count = 0;
    int64_t last_scored_valid = -1;
    bool    far_staged = false;

    create_fn     p_create = nullptr;
    destroy_fn    p_destroy = nullptr;
    page_tags_fn  p_page_tags = nullptr;
    reset_fn      p_reset = nullptr;
    capture_kv_fn p_capture_kv = nullptr;
    tap_q_fn         p_tap_q = nullptr;
    prepare_q_tap_fn p_prepare_q_tap = nullptr;
    clear_q_tap_fn   p_clear_q_tap = nullptr;
    commit_q_fn      p_commit_q = nullptr;
    score_fn      p_score = nullptr;
    stage_fn      p_stage = nullptr;

    bool init(llama_context * ctx_tgt, llama_context * ctx_dft);
    void reset();
    void begin(int32_t seq, int64_t prompt_tokens);
    void note_capture(int32_t seq, int64_t min_pos, int64_t max_pos);
    void accept(int32_t seq, int32_t n_accepted);
    bool can_prepare(int32_t seq, int64_t pos0) const;
    bool prepare(int32_t seq, int64_t pos0, int32_t block_tokens, bool causal);
    void set_decode(bool active);
    void pre_compute(llama_context * self, const llama_ubatch & ubatch);
    void post_compute(llama_context * self, llm_graph_result * res, const llama_ubatch & ubatch);
    void free_context_links();
};
