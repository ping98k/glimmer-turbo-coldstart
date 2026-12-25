#pragma once

// Lossless HiDraft (arXiv:2612.14420) CUDA backend entry points.
// This header is shared by the CUDA backend (hidraft.cu), the llama context
// glue (src/llama-hidraft.cpp) and the CPU reference test.

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_HIDRAFT_PAGE_TOKENS      64
#define GGML_HIDRAFT_N_LAYERS          5
#define GGML_HIDRAFT_N_KV_HEADS        8
#define GGML_HIDRAFT_HEAD_DIM        128
#define GGML_HIDRAFT_SIDES             2
#define GGML_HIDRAFT_TOP_PAGES        23
#define GGML_HIDRAFT_SELECTED_TOKENS  (23 * 64)
#define GGML_HIDRAFT_LOCAL_TOKENS    512
#define GGML_HIDRAFT_CONTEXT_TOKENS   (23 * 64 + 512)
#define GGML_HIDRAFT_BLOCK_SIZE       16
#define GGML_HIDRAFT_B_PAD           (23 * 64 + 512 + 16 + 16)
#define GGML_HIDRAFT_Q_RING            8
#define GGML_HIDRAFT_Q_HEADS          32
#define GGML_HIDRAFT_TOKEN_LAYER_BYTES (2 * 8 * 128 * 2)
#define GGML_HIDRAFT_TOKEN_BYTES      (5 * GGML_HIDRAFT_TOKEN_LAYER_BYTES)
#define GGML_HIDRAFT_PAGE_BYTES       (64 * GGML_HIDRAFT_TOKEN_BYTES)

struct ggml_hidraft_rope_params {
    float   freq_base;
    float   freq_scale;
    float   ext_factor;
    float   attn_factor;
    float   beta_fast;
    float   beta_slow;
    int32_t type;       // GGML_ROPE_TYPE_NORMAL or GGML_ROPE_TYPE_NEOX
    int32_t n_rot;
    int32_t n_ctx_orig;
};

void * ggml_backend_cuda_hidraft_create(ggml_backend_t backend, int64_t max_positions);
void   ggml_backend_cuda_hidraft_destroy(void * h);
int32_t * ggml_backend_cuda_hidraft_page_tags(void * h, int32_t * page_cap);
void   ggml_backend_cuda_hidraft_reset(ggml_backend_t backend, void * h);
void   ggml_backend_cuda_hidraft_capture_kv(ggml_backend_t backend, void * h, const struct ggml_tensor * k, const struct ggml_tensor * v,
        int32_t layer, const int32_t * positions, int32_t n_tokens);
void   ggml_backend_cuda_hidraft_tap_q(ggml_backend_t backend, void * h, const struct ggml_tensor * q,
        const int32_t * positions, int32_t n_tokens);
void   ggml_backend_cuda_hidraft_prepare_q_tap(ggml_backend_t backend, void * h,
        const int32_t * positions, int32_t n_tokens);
void   ggml_backend_cuda_hidraft_clear_q_tap(void);
void   ggml_backend_cuda_hidraft_commit_q(ggml_backend_t backend, void * h, int64_t valid_tokens);
bool   ggml_backend_cuda_hidraft_score(ggml_backend_t backend, void * h, const struct ggml_tensor * kstore,
        const int32_t * cell_pos, int32_t n_cells, int64_t valid_tokens,
        int32_t n_q_heads, int32_t n_kv_heads, float scale, float * scores_host, int32_t * n_far_out);
bool   ggml_backend_cuda_hidraft_stage(ggml_backend_t backend, void * h,
        const struct ggml_tensor * kv_dev, const struct ggml_tensor * mask_dev,
        const struct ggml_hidraft_rope_params * rope, const int32_t * pages, int32_t n_selected,
        int64_t valid_tokens, int32_t block_tokens, bool causal_block, bool far_unchanged);

#ifdef __cplusplus
}
#endif
