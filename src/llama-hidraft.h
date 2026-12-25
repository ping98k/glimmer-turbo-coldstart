#pragma once

// Shared HiDraft constants and CPU-only planning/verification helpers.
// The CUDA kernels in ggml/src/ggml-cuda/hidraft.cu implement the same layout.

#include "ggml-hidraft.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// GGML_HIDRAFT: unset/empty/auto -> auto on for eligible DFlash2 at >= 4K,
// 0 -> off, nonzero -> on (still requires the eligible single-stream all-SWA case).
static inline int llama_hidraft_env_mode() {
    const char * e = std::getenv("GLIMMER_HIDRAFT");
    if (e == nullptr || e[0] == '\0' || std::strcmp(e, "auto") == 0) {
        return 0;
    }
    return std::atoi(e) != 0 ? 1 : -1;
}

static inline bool llama_hidraft_env_allowed() {
    return llama_hidraft_env_mode() >= 0;
}

// The attention-mode switchover threshold. Below it the existing SWA draft path is used.
static inline bool llama_hidraft_pos_eligible(int64_t pos) {
    return pos >= 4096;
}

static inline int32_t llama_hidraft_page_end(int32_t page_id) {
    return page_id * GGML_HIDRAFT_PAGE_TOKENS + GGML_HIDRAFT_PAGE_TOKENS - 1;
}

static inline int64_t llama_hidraft_local_start(int64_t valid_tokens) {
    return std::max<int64_t>(0, valid_tokens - GGML_HIDRAFT_LOCAL_TOKENS);
}

// Select up to 23 fully-valid far pages, highest attention-mass score first, then return
// them in original position order (arXiv:2612.14420 section 3.1 re-positioning).
// page_tags implements the host page ring: page b is present iff page_tags[b % page_cap] == b.
// page_tags == nullptr means all pages are present (used by the standalone CPU test).
static inline int32_t llama_hidraft_select_top_pages(
        const float * page_scores, int32_t n_far_pages,
        const int32_t * page_tags, int32_t page_cap,
        int64_t valid_tokens, int32_t * out_pages) {
    if (page_scores == nullptr || out_pages == nullptr || n_far_pages <= 0 || valid_tokens <= 0) {
        return 0;
    }
    const int64_t local_start = llama_hidraft_local_start(valid_tokens);
    const int32_t far_limit = (int32_t) (local_start / GGML_HIDRAFT_PAGE_TOKENS);
    const int32_t n = std::min(n_far_pages, far_limit);

    struct cand {
        float score;
        int32_t page;
    };
    std::vector<cand> cands;
    cands.reserve((size_t) n);
    for (int32_t b = 0; b < n; ++b) {
        if (llama_hidraft_page_end(b) >= valid_tokens || llama_hidraft_page_end(b) >= local_start) {
            continue;
        }
        if (page_tags != nullptr && page_cap > 0 && page_tags[b % page_cap] != b) {
            continue;
        }
        const float s = page_scores[b];
        if (!std::isfinite(s) || s < 0.0f) {
            continue;
        }
        cands.push_back({ s, b });
    }
    std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.page < b.page;
    });
    if ((int32_t) cands.size() > GGML_HIDRAFT_TOP_PAGES) {
        cands.resize(GGML_HIDRAFT_TOP_PAGES);
    }
    std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
        return a.page < b.page;
    });
    for (size_t i = 0; i < cands.size(); ++i) {
        out_pages[i] = cands[i].page;
    }
    return (int32_t) cands.size();
}

// Build the F16 hi-draft attention mask [n_tokens][GGML_HIDRAFT_B_PAD] (row-major per query row).
// Layout of the logical K/V buffer:
//   [0, 1472)   selected pages in original position order (up to 23 * 64 tokens)
//   [1472, 1984) local newest 512 tokens
//   [1984, 2000) draft noise block (16 trained positions)
//   [2000, 2016) padding, always masked
// 0x0000 = allowed (mask value 0), 0xFC00 = F16 -inf.
static inline void llama_hidraft_build_mask(
        uint16_t * dst, int32_t n_tokens, int32_t n_selected, int32_t n_local,
        int32_t block_tokens, bool causal_block) {
    if (dst == nullptr) {
        return;
    }
    if (n_tokens > GGML_HIDRAFT_BLOCK_SIZE) {
        n_tokens = GGML_HIDRAFT_BLOCK_SIZE;
    }
    const uint16_t allow = 0x0000;
    const uint16_t deny  = 0xFC00;
    for (int32_t row = 0; row < n_tokens; ++row) {
        uint16_t * m = dst + (size_t) row * GGML_HIDRAFT_B_PAD;
        for (int32_t col = 0; col < GGML_HIDRAFT_B_PAD; ++col) {
            bool ok = false;
            if (col < GGML_HIDRAFT_SELECTED_TOKENS) {
                ok = (col / GGML_HIDRAFT_PAGE_TOKENS) < n_selected;
            } else if (col < GGML_HIDRAFT_CONTEXT_TOKENS) {
                ok = (col - GGML_HIDRAFT_SELECTED_TOKENS) < n_local;
            } else if (col < GGML_HIDRAFT_CONTEXT_TOKENS + GGML_HIDRAFT_BLOCK_SIZE) {
                const int32_t j = col - GGML_HIDRAFT_CONTEXT_TOKENS;
                ok = j < block_tokens && (!causal_block || j <= row);
            }
            m[col] = ok ? allow : deny;
        }
    }
}

// Reference scalar page score for one (query, head) pair:
//   s_b = sum_{q,h} sum_{j in page b} softmax_j(Q_q,h . K_j * scale)
// This CPU helper is also used by the standalone reference test.
static inline float llama_hidraft_ref_page_weight(
        float logit, float max_logit, float sum_exp) {
    return std::exp(logit - max_logit) / sum_exp;
}

// Host RAM budget in bytes for the pinned page store.
// GLIMMER_HIDRAFT_HOST_MB default 12288; "auto" uses target tokens; always reserve 6 GiB.
static inline int64_t llama_hidraft_host_budget_bytes(int64_t max_positions, int64_t avail_ram_bytes) {
    const int64_t reserve = (int64_t) 6 * 1024 * 1024 * 1024;
    const int64_t default_mb = 12288;
    const char * e = std::getenv("GLIMMER_HIDRAFT_HOST_MB");
    int64_t want = 0;
    if (e != nullptr && std::strcmp(e, "auto") == 0) {
        want = max_positions * (int64_t) GGML_HIDRAFT_TOKEN_BYTES;
    } else if (e != nullptr && e[0] != '\0') {
        const int v = std::atoi(e);
        want = (int64_t) (v > 0 ? v : default_mb) * 1024 * 1024;
    } else {
        want = default_mb * 1024 * 1024;
    }
    const int64_t cap = avail_ram_bytes > reserve ? avail_ram_bytes - reserve : 0;
    return std::min(want, cap);
}
