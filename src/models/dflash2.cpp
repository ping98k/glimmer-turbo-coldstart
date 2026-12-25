#include "models.h"

#include "llama-impl.h"
#include "ggml-lprof.h"

#include <algorithm>
#include <utility>
#include <vector>

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

// Maximal contiguous runs of one sequence in ubatch row order, from the
// primary seq_id of each row (runs: (beg, len)).  `uniform` is true only
// when the runs are exactly n_seqs_unq equal-length runs, which is what
// the batched [.., tokens_per_block, n_blocks] reshapes require;
// n_tokens % n_blocks == 0 alone is NOT sufficient (e.g. runs {16, 1, 7}
// give 24 % 3 == 0 yet would convolve / score across sequence
// boundaries).  Missing seq_id metadata degrades to a single run, whose
// per-run path is always exact.  Shared by build_dflash2_conv() and
// build_dflash2_selector().
struct dflash2_seq_runs {
    std::vector<std::pair<int64_t, int64_t>> runs; // (beg, len)
    bool uniform = false;
};

static dflash2_seq_runs dflash2_find_seq_runs(const llama_ubatch & ubatch, int64_t n_tokens) {
    dflash2_seq_runs out;
    const int64_t n_blocks = ubatch.n_seqs_unq;
    if (ubatch.seq_id != nullptr && ubatch.n_seq_id != nullptr) {
        for (int64_t i = 0; i < n_tokens; ++i) {
            if (ubatch.n_seq_id[i] < 1 || ubatch.seq_id[i] == nullptr) {
                out.runs.clear();
                break;
            }
            const llama_seq_id seq = ubatch.seq_id[i][0];
            if (!out.runs.empty() && ubatch.seq_id[out.runs.back().first][0] == seq) {
                ++out.runs.back().second;
            } else {
                out.runs.emplace_back(i, 1);
            }
        }
    }
    if (out.runs.empty()) {
        out.runs.emplace_back(0, n_tokens);
    }
    out.uniform = n_blocks > 0 && n_tokens % n_blocks == 0 &&
        (int64_t) out.runs.size() == n_blocks &&
        std::all_of(out.runs.begin(), out.runs.end(), [&](const std::pair<int64_t, int64_t> & r) {
            return r.second == n_tokens / n_blocks;
        });
    return out;
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side,
        ggml_tensor * res) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(hidden != nullptr && dynamic != nullptr && base != nullptr && side >= 0 && side < 2);
    GGML_ASSERT(n_tokens > 0 && kernel_size > 0 && group_size > 0 && hidden_size % group_size == 0);

    ggml_context * ctx0 = g.ctx0;

    const auto seq_runs = dflash2_find_seq_runs(g.ubatch, n_tokens);
    const auto & runs   = seq_runs.runs;
    const bool   uniform = seq_runs.uniform;

    // Tap path over `n_blocks` contiguous blocks of `block_len` columns
    // each (h: [hidden_size, block_len * n_blocks], d: [d0, block_len *
    // n_blocks], both contiguous 2d).  Each block's first tap-1 positions
    // read left zero padding, so no tap ever reads another block.
    auto conv_path = [&](ggml_tensor * h, ggml_tensor * d, int64_t block_len, int64_t blocks_n) -> ggml_tensor * {
        const int64_t n_tok = block_len * blocks_n;
        ggml_tensor * blocks = ggml_reshape_3d(ctx0, h, hidden_size, block_len, blocks_n);
        ggml_tensor * coeffs = ggml_reshape_4d(ctx0, d, n_groups, kernel_size, 2, n_tok);
        ggml_tensor * coeffs_side = ggml_view_4d(ctx0, coeffs, 1, n_groups, kernel_size, n_tok,
                coeffs->nb[0], coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

        ggml_tensor * coeff_all = ggml_repeat_4d(ctx0, coeffs_side, group_size, n_groups, kernel_size, n_tok);

        ggml_tensor * base_side = ggml_reshape_4d(ctx0,
                ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
                group_size, n_groups, kernel_size, 1);

        ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

        // taps at or past block_len only read the left padding and add nothing
        const int64_t n_taps = std::min(kernel_size, block_len);

        ggml_tensor * result = nullptr;
        for (int64_t tap = 0; tap < n_taps; ++tap) {
            ggml_tensor * values = blocks;
            if (tap > 0) {
                ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_len - tap, blocks_n,
                        blocks->nb[1], blocks->nb[2], 0);
                values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
            }
            values = ggml_reshape_2d(ctx0, values, hidden_size, n_tok);

            ggml_tensor * weight = ggml_view_2d(ctx0, weight_all, hidden_size, n_tok,
                    weight_all->nb[3], tap * weight_all->nb[2]);

            ggml_tensor * term = ggml_mul(ctx0, weight, values);
            result = result ? ggml_add(ctx0, result, term) : term;
        }
        return result;
    };

    if (uniform) {
        const int64_t block_size = n_tokens / n_blocks;
        if ((ggml_draftopt() & 1) && ggml_is_contiguous(hidden) && ggml_is_contiguous(dynamic)) {
            return ggml_dflash2_conv(ctx0, hidden, dynamic, base, res, (int) block_size, side);
        }
        // ggml_cont copies even when the tensor is already contiguous
        if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
            hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
        }
        if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
            dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
        }
        ggml_tensor * result = conv_path(hidden, dynamic, block_size, n_blocks);
        return res ? ggml_add(ctx0, result, res) : result;
    }

    // Uneven / non-contiguous multi-sequence ubatch: convolve each run
    // separately (single block, own left padding) and concatenate along
    // the token axis, so causality never crosses a sequence boundary.
    // The residual is added once, after the concat.
    if (!ggml_is_contiguous(hidden)) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic)) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    ggml_tensor * out = nullptr;
    for (const auto & run : runs) {
        const int64_t beg = run.first;
        const int64_t len = run.second;
        ggml_tensor * hidden_run = ggml_cont_2d(ctx0,
                ggml_view_2d(ctx0, hidden, hidden_size, len, hidden->nb[1], beg * hidden->nb[1]),
                hidden_size, len);
        ggml_tensor * dynamic_run = ggml_cont_2d(ctx0,
                ggml_view_2d(ctx0, dynamic, dynamic->ne[0], len, dynamic->nb[1], beg * dynamic->nb[1]),
                dynamic->ne[0], len);
        ggml_tensor * term = (ggml_draftopt() & 1)
            ? ggml_dflash2_conv(ctx0, hidden_run, dynamic_run, base, nullptr, (int) len, side)
            : conv_path(hidden_run, dynamic_run, len, 1);
        out = out ? ggml_concat(ctx0, out, term, 1) : term;
    }
    return res ? ggml_add(ctx0, out, res) : out;
}

// the selector only needs the top-k logits: the output matrix is read in 12 of the 26 units of 256 columns, the rest is estimated first and
// then computed for the rows that can get there, see ggml_dflash2_lattice_set_partial. The margin is dflash2_min_groups in dflash2.cu
#include "dflash2-shortlist.inc"

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, bool partial) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k = hparams.dflash_selector_top_k;
    const int64_t rank  = hparams.dflash_selector_rank;

    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    if (!tokens || n_tokens <= 0) {
        return;
    }

    const int64_t row_used = top_k + top_k * top_k;

    // Selector over one slice: `logits` / `gate` / `tokens` are contiguous
    // and span exactly tokens_per_block * n_blocks columns, with the block
    // position varying fastest and sequences the outer dimension.  Returns
    // [n_embd, block_size * n_blocks] where
    // block_size = min(tokens_per_block, dflash_block_size): position 0 of
    // each block is the zero anchor row, and a predecessor is always read
    // from the same block, so a slice never sees another sequence.  A
    // single-token slice (tokens_per_block == 1) yields just its anchor
    // row.  `partial` (shortlist) is only valid for the whole-graph
    // single call, never per run.
    auto build_slice = [&](ggml_tensor * logits, ggml_tensor * gate, ggml_tensor * toks,
                           int64_t tokens_per_block, int64_t n_blocks, bool partial_slice) -> ggml_tensor * {
        const int64_t n_tok      = tokens_per_block * n_blocks;
        const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);

        if (ggml_draftopt() & 2) {
            const float cap = hparams.dflash_softcap_post ? hparams.f_final_logit_softcapping : 0.0f;
            ggml_tensor * lattice = ggml_dflash2_lattice(ctx0, logits, gate,
                    model.dflash_selector_prev, model.dflash_selector_next, toks, (int) tokens_per_block, (int) top_k, (int) n_embd, cap);
            if (partial_slice) {
                ggml_dflash2_lattice_set_partial(lattice, k_units, k_columns);
            }
            if (block_size < tokens_per_block) {
                lattice = ggml_cont_2d(ctx0, ggml_view_3d(ctx0, lattice, n_embd, block_size, n_blocks, lattice->nb[1],
                        tokens_per_block*lattice->nb[1], 0), n_embd, block_size*n_blocks);
            }
            return lattice;
        }

        ggml_tensor * candidates  = ggml_top_k(ctx0, logits, (int) top_k);
        ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, logits, 1, logits->ne[0], n_tok);
        ggml_tensor * unary       = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tok);

        // Everything below indexes [.., tokens_per_block, n_blocks]: the block
        // position varies fastest, sequences are the outer dimension.
        ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
        ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
        ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

        // a position's score reads only the candidate sets at pos-1 and pos, so a run
        // of positions has no internal dependency and scores in one batched matmul
        auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
            ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
            ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                        unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
            ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                        gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

            const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

            ggml_tensor * successor = ggml_reshape_4d(ctx0,
                    ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                    rank, top_k, n_pos, n_blocks);
            ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                    ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                    rank, n_pred, n_pos, n_blocks);

            ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
            ggml_tensor * cond  = ggml_mul(ctx0, predecessor, gate_bcast);
            ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
            if (n_pred == 1) {
                score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
            }
            ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
            score = ggml_add(ctx0, score, unary_bcast);
            if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
                const float cap = hparams.f_final_logit_softcapping;
                score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
            }

            ggml_tensor * row = ggml_concat(ctx0,
                    ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                    ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
            return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
        };

        ggml_tensor * packed = ggml_fill(ctx0,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

        if (block_size > 1) {
            // Position 1 alone: its predecessor is the anchor token, one id per
            // sequence rather than a candidate set.
            ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                    ggml_view_2d(ctx0, toks, 1, n_blocks, tokens_per_block * toks->nb[0], 0), n_blocks);
            packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
        }
        if (block_size > 2) {
            ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                    ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                            cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                    top_k * (block_size - 2) * n_blocks);
            packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
        }

        return ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    };

    const auto seq_runs = dflash2_find_seq_runs(g.ubatch, n_tokens);
    ggml_tensor * packed = nullptr;
    if (seq_runs.uniform) {
        // Uniform equal-length contiguous blocks: the original single
        // batched call over the whole ubatch, zero extra work.
        packed = build_slice(res->t_logits, g.build_lora_mm(model.dflash_selector_hidden, res->t_embd),
                tokens, n_tokens / g.ubatch.n_seqs_unq, g.ubatch.n_seqs_unq, partial);
    } else {
        // Uneven or non-contiguous: build each contiguous run as a single
        // block (tokens_per_block == run length) and concatenate along the
        // token axis.  The gate matmul runs once; only its slice is used.
        // `partial` is disabled per run: the shortlist rewrite targets the
        // single whole-graph lattice op, not several slice ops.
        ggml_tensor * gate = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);
        for (const auto & run : seq_runs.runs) {
            const int64_t off = run.first;
            const int64_t len = run.second;
            ggml_tensor * logits_run = ggml_cont_2d(ctx0,
                    ggml_view_2d(ctx0, res->t_logits, res->t_logits->ne[0], len,
                            res->t_logits->nb[1], (size_t) (off * res->t_logits->nb[1])),
                    res->t_logits->ne[0], len);
            ggml_tensor * gate_run = ggml_cont_2d(ctx0,
                    ggml_view_2d(ctx0, gate, gate->ne[0], len, gate->nb[1], (size_t) (off * gate->nb[1])),
                    gate->ne[0], len);
            ggml_tensor * tokens_run = ggml_cont_1d(ctx0,
                    ggml_view_1d(ctx0, tokens, len, (size_t) (off * tokens->nb[0])), len);
            ggml_tensor * term = build_slice(logits_run, gate_run, tokens_run, len, 1, false);
            packed = packed ? ggml_concat(ctx0, packed, term, 1) : term;
        }
    }
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

// a draft block is the anchor followed by mask tokens: the host looks up only these two embeddings and uploads them once
class llm_graph_input_block_rows : public llm_graph_input_i {
public:
    static bool fits(const llama_ubatch & ubatch) {
        const llama_token * t = ubatch.token;
        return t && ubatch.n_tokens > 2 && std::all_of(t, t + ubatch.n_tokens, [t](llama_token x) { return x == t[0] || x == t[1]; });
    }

    void set_input(const llama_ubatch * ubatch) override {
        std::vector<int32_t> idx(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            idx[i] = ubatch->token[i] != ubatch->token[0];
        }
        ggml_backend_tensor_set(ids,  ubatch->token, 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(rows, idx.data(),    0, ggml_nbytes(rows));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens == rows->ne[0] && fits(params.ubatch);
    }

    ggml_tensor * ids  = nullptr; // I32 [2], the anchor and the mask token
    ggml_tensor * rows = nullptr; // I32 [n_tokens], index into ids
};

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * inp_embd   = nullptr;
    if ((ggml_draftopt() & 8) && llm_graph_input_block_rows::fits(ubatch)) {
        auto inp = std::make_unique<llm_graph_input_block_rows>();
        inp->ids  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 2);
        inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->ids);
        ggml_set_input(inp->rows);
        inp_embd = ggml_get_rows(ctx0, ggml_get_rows(ctx0, get_tok_embd(*this, model), inp->ids), inp->rows);
        res->add_input(std::move(inp));
    }
    ggml_tensor * cur        = build_layers(inp_tokens, inp_embd);

    build_logits(cur);

    // only for the type and width this was measured with, one block, and if nobody else reads the logits
    const ggml_tensor * w = get_lm_head(*this, model);
    const bool partial = (ggml_draftopt() & 256) && w->type == GGML_TYPE_Q4_U && w->ne[0] == 6656 && n_tokens <= 16 && n_outputs == 0 &&
        res->t_logits->op == GGML_OP_MUL_MAT && res->t_logits->src[0] == w;

    build_dflash2_selector(*this, model, inp_tokens, partial);
}
