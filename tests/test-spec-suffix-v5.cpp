// Standalone CPU unit test for Phase 2A-2: ZE queue fix + PMI reshaping,
// SuffixDrafterV5, common_spec_budget_for_batch.
//   test-spec-suffix-v5.exe            run all checks, print ZE_TREE dump
//   test-spec-suffix-v5.exe --gen-pmi <path>  write a GPMI v1 fixture
// Driver runs the exe twice (with / without GLIMMER_SPEC_PMI_PATH) and
// diffs the ZE_TREE dumps: they must DIFFER now (PMI rescored q feeds
// ze_lw), while every deterministic ZE draw check passes in both runs.
#include "spec-ze.h"
#include "spec-dfork-pmi.h"
#include "spec-tree.h"
#include "spec-suffix-v5.h"
#include "speculative.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)
#define CHECK_NEAR(a, b, tol) do { const double _da = (double) (a), _db = (double) (b); if (!(std::fabs(_da - _db) <= (double) (tol))) { printf("FAIL %s:%d: %s=%.17g vs %s=%.17g tol=%g\n", __FILE__, __LINE__, #a, _da, #b, _db, (double) (tol)); ++failures; } } while (0)

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void unset_env(const char * name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// ---- GPMI fixture generation (mirrors common_pmi_table layout) ----
static bool gen_pmi(const char * path) {
    const uint32_t V = 64, cap2 = 64, cap_ab = 64, cap3 = 64;
    std::vector<uint64_t> storage(2u * (size_t) V + 2u * cap2 + 2u * cap_ab + 2u * cap3, 0);
    for (uint32_t i = 0; i < V; ++i) {
        const double v = std::log(1.0 / (double) V);
        uint64_t bits = 0; std::memcpy(&bits, &v, sizeof(bits));
        storage[i] = bits;
        storage[V + i] = 512 + 3 * i;
    }
    auto insert = [&](size_t keys_off, uint32_t cap, uint64_t key, uint64_t val) {
        const uint64_t mask = (uint64_t) cap - 1;
        uint64_t idx = key & mask;
        for (;;) {
            if (storage[keys_off + idx] == UINT64_MAX) {
                storage[keys_off + idx] = key;
                storage[keys_off + cap + idx] = val;
                return;
            }
            if (storage[keys_off + idx] == key) {
                storage[keys_off + idx] = val;
                return;
            }
            idx = (idx + 1) & mask;
        }
    };
    for (uint32_t i = 0; i < cap2; ++i) storage[2u * V + i] = UINT64_MAX;
    for (uint32_t i = 0; i < cap_ab; ++i) storage[2u * V + 2u * cap2 + i] = UINT64_MAX;
    for (uint32_t i = 0; i < cap3; ++i) storage[2u * V + 2u * cap2 + 2u * cap_ab + i] = UINT64_MAX;
    const size_t k2 = 2u * (size_t) V, kab = k2 + 2u * cap2, k3 = kab + 2u * cap_ab;
    insert(kab, cap_ab, common_pmi_hash_pair(10, 11), 200);
    insert(kab, cap_ab, common_pmi_hash_pair(20, 21), 50);
    insert(k2, cap2, common_pmi_hash_pair(11, 12), 180);
    insert(k2, cap2, common_pmi_hash_pair(21, 22), 40);
    insert(k3, cap3, common_pmi_hash_triple(10, 11, 12), 150);
    insert(k3, cap3, common_pmi_hash_triple(20, 21, 22), 40);
    insert(k3, cap3, common_pmi_hash_triple(1, 2, 3), 5);
    uint8_t header[64] = {};
    std::memcpy(header, "GPMI", 4);
    auto w32 = [&](size_t off, uint32_t v) { std::memcpy(header + off, &v, 4); };
    auto w64 = [&](size_t off, uint64_t v) { std::memcpy(header + off, &v, 8); };
    w32(4, 1); w32(8, V); w32(12, cap2); w32(16, cap_ab); w32(20, cap3);
    w64(24, (uint64_t) storage.size());
    FILE * f = fopen(path, "wb");
    if (!f) return false;
    const bool ok = std::fwrite(header, 1, 64, f) == 64 && std::fwrite(storage.data(), 8, storage.size(), f) == storage.size();
    std::fclose(f);
    return ok;
}

// Char-level reversible tokenizer doubles: token id == unsigned char.
static std::string piece_char(llama_token t) {
    std::string s;
    s += (char) (t & 0xFF);
    return s;
}
static std::vector<llama_token> tokenize_chars(const std::string & text) {
    std::vector<llama_token> out;
    for (const unsigned char c : text) {
        out.push_back((llama_token) c);
    }
    return out;
}
// Counting wrapper: proves shadow-off / numeric pre-check pay zero
// tokenize calls.
static int g_tokenize_calls = 0;
static std::vector<llama_token> tokenize_chars_counting(const std::string & text) {
    ++g_tokenize_calls;
    return tokenize_chars(text);
}
static std::vector<llama_token> toks(const char * s) { return tokenize_chars(std::string(s)); }
static std::string untoks(const std::vector<llama_token> & v) {
    std::string s;
    for (const llama_token t : v) s += (char) (t & 0xFF);
    return s;
}

int main(int argc, char ** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--gen-pmi") == 0) {
        return gen_pmi(argv[2]) ? 0 : 1;
    }

    // ---- (a) deterministic ZE draws: 100% exact vs manual argmax ----
    for (uint64_t seed = 0; seed < 3; ++seed) {
        for (int64_t pos = -2; pos < 200; ++pos) {
            for (uint64_t id = 0; id < 64; ++id) {
                const double u = common_ze_exp_race_u(seed * 1000003ULL + 7, pos, id);
                CHECK(u >= 1.0 / (double) (1ULL << 53) && u < 1.0);
                CHECK(u == common_ze_exp_race_u(seed * 1000003ULL + 7, pos, id));
            }
        }
    }
    {
        const llama_token_data cand[] = {
            { 3, 0.0f, 0.20f }, { 7, 0.0f, 0.0f }, { 12, 0.0f, 0.35f },
            { 1, 0.0f, -0.1f }, { 42, 0.0f, 0.10f }, { 99, 0.0f, 0.25f },
        };
        for (uint64_t seed : { 0ULL, 1ULL, 12345ULL, 0x9E3779B97F4A7C15ULL }) {
            for (int64_t pos : { 0, 1, 100, -3 }) {
                llama_token expected = LLAMA_TOKEN_NULL; double best = -INFINITY;
                for (const auto & e : cand) {
                    if (e.p <= 0.0f) continue;
                    const double s = common_ze_score(seed, pos, (uint64_t) e.id, (double) e.p);
                    if (s > best) { best = s; expected = e.id; }
                }
                CHECK(common_ze_exp_race_draw(cand, 6, seed, pos) == expected);
                for (int rep = 0; rep < 20; ++rep) {
                    CHECK(common_ze_exp_race_draw(cand, 6, seed, pos) == expected);
                }
            }
        }
    }

    // ---- (a) ZE draft-tree builder (fitted=false, as draft_tree() sets in ZE) ----
    const int K = 8, n_rows = 4;
    std::vector<float> lat((size_t) n_rows * K * (K + 1), 0.0f);
    for (int r = 0; r < n_rows; ++r) {
        float * row = lat.data() + (size_t) r * K * (K + 1);
        for (int k = 0; k < K; ++k) row[k] = (llama_token) (1 + k + 3 * r);
        for (int j = 0; j < K; ++j)
            for (int k = 0; k < K; ++k)
                row[K + j * K + k] = -0.35f * (float) k - 0.05f * (float) j - 0.1f * (float) r;
    }
    std::vector<llama_token> prompt;
    for (int i = 0; i < 20; ++i) prompt.push_back((llama_token) (5 + (i % 5)));
    const llama_token last = 9;
    auto make_opt = [] {
        common_draft_tree_builder::options opt;
        opt.n_nodes = 16; opt.fitted = false; opt.suffix = true; opt.draw = true;
        opt.depth_max = 99; opt.temp = 1.0f; opt.entropy = 0.3f;
        opt.ze = true; opt.ze_seed = 12345; opt.ze_abs_pos = 100; opt.ze_beta = 0.25f;
        return opt;
    };
    common_draft_tree_builder builder;
    bool draw_called = false;
    builder.set_history(prompt, last);
    auto tree1 = builder.build({ lat.data(), (size_t) K * (K + 1), n_rows, K }, make_opt(),
        [&](const std::vector<common_draft_tree::node> &, int32_t, const llama_token *, const float *, int32_t) {
            draw_called = true; return 0; });
    CHECK(!draw_called);
    CHECK(tree1.ze && tree1.ze_seed == 12345 && tree1.ze_abs_pos == 100 && tree1.ze_beta == 0.25f);
    CHECK(!tree1.empty() && tree1.nodes[0].id == last);
    for (const auto & n : tree1.nodes) { CHECK(n.drawn == -1); CHECK(n.q.empty()); }
    builder.set_history(prompt, last);
    auto tree2 = builder.build({ lat.data(), (size_t) K * (K + 1), n_rows, K }, make_opt(),
        [&](const std::vector<common_draft_tree::node> &, int32_t, const llama_token *, const float *, int32_t) {
            draw_called = true; return 0; });
    CHECK(!draw_called);
    CHECK(tree1.nodes.size() == tree2.nodes.size());
    if (tree1.nodes.size() == tree2.nodes.size()) {
        for (size_t i = 0; i < tree1.nodes.size(); ++i) {
            CHECK(tree1.nodes[i].id == tree2.nodes[i].id);
            CHECK(tree1.nodes[i].parent == tree2.nodes[i].parent);
            CHECK(tree1.nodes[i].depth == tree2.nodes[i].depth);
        }
    }
    // PMI presence is process-level (static load); the driver diffs the dump
    // between the two runs -- shape must differ, determinism must hold in both.
    const char * pmi_path = getenv("GLIMMER_SPEC_PMI_PATH");
    if (pmi_path != nullptr && pmi_path[0] != '\0') {
        CHECK(common_pmi_active() != nullptr);
    } else {
        CHECK(common_pmi_active() == nullptr);
    }
    printf("ZE_TREE ze=%d seed=%llu abs=%lld beta=%.9g nodes=%zu\n", tree1.ze ? 1 : 0,
        (unsigned long long) tree1.ze_seed, (long long) tree1.ze_abs_pos, (double) tree1.ze_beta, tree1.nodes.size());
    for (size_t i = 0; i < tree1.nodes.size(); ++i)
        printf("ZE_NODE %zu id=%d parent=%d depth=%d drawn=%d q=%zu\n", i,
            (int) tree1.nodes[i].id, (int) tree1.nodes[i].parent, (int) tree1.nodes[i].depth,
            (int) tree1.nodes[i].drawn, tree1.nodes[i].q.size());

    // ---- (a) PMI reshapes the ZE tree: root context (10,11), token 12 ----
    // The fixture gives pmi3(10,11,12) ~ +3.73 vs ~ -4.81 for the other
    // root candidates.  Without PMI the root's top ze_lw candidate is
    // token 1; with PMI rescoring of q (and ze_lw derived from q) it is
    // token 12.  ZE verification draws from target p only, so this
    // reshaping cannot change the deterministic draw sequence.
    {
        const int K2 = 4, rows2 = 2;
        std::vector<float> lat2((size_t) rows2 * K2 * (K2 + 1), 0.0f);
        float * r0 = lat2.data();
        const float ids0[4] = { 1, 2, 12, 3 };
        const float sc0[4] = { 0.0f, -0.5f, -1.0f, -0.5f };
        for (int k = 0; k < K2; ++k) r0[k] = ids0[k];
        for (int k = 0; k < K2; ++k) r0[K2 + k] = sc0[k]; // pred 0 only
        float * r1 = lat2.data() + (size_t) K2 * (K2 + 1);
        for (int k = 0; k < K2; ++k) r1[k] = (float) (21 + k);
        std::vector<llama_token> prompt2 = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        common_draft_tree_builder b2;
        b2.set_history(prompt2, 11);
        common_draft_tree_builder::options opt2;
        opt2.n_nodes = 8; opt2.fitted = false; opt2.suffix = false; opt2.draw = true;
        opt2.depth_max = 99; opt2.temp = 1.0f; opt2.entropy = 0.3f;
        opt2.ze = true; opt2.ze_seed = 0; opt2.ze_abs_pos = 2; opt2.ze_beta = 0.25f;
        bool drew = false;
        auto pmi_tree = b2.build({ lat2.data(), (size_t) K2 * (K2 + 1), rows2, K2 }, opt2,
            [&](const std::vector<common_draft_tree::node> &, int32_t, const llama_token *, const float *, int32_t) {
                drew = true; return 0; });
        CHECK(!drew);
        CHECK(pmi_tree.nodes.size() >= 2);
        printf("PMI_TREE pmi=%d nodes=%zu first_child=%d\n",
            (pmi_path != nullptr && pmi_path[0] != '\0') ? 1 : 0,
            pmi_tree.nodes.size(), pmi_tree.nodes.size() > 1 ? (int) pmi_tree.nodes[1].id : -1);
        if (pmi_path != nullptr && pmi_path[0] != '\0') {
            CHECK(pmi_tree.nodes.size() > 1 && pmi_tree.nodes[1].id == 12);
        } else {
            CHECK(pmi_tree.nodes.size() > 1 && pmi_tree.nodes[1].id == 1);
        }
    }

    // ---- (c) common_spec_budget_for_batch ----
    unset_env("GLIMMER_SPEC_DYNAMIC_KB");
    CHECK(spec_dynamic_kb_enabled());
    for (int32_t B = 1; B <= 64; ++B) {
        const auto b = common_spec_budget_for_batch(B);
        CHECK((int64_t) B * (int64_t) (b.k + 1) <= 64);
        CHECK(b.use_tree == (B == 1));
        CHECK(b.plain == (B >= 33));
        CHECK(b.suffix_only == (B >= 9 && B <= 32));
        if (B == 1) CHECK(b.k == 15 && b.use_tree);
        else if (B == 2) CHECK(b.k == 15 && !b.use_tree);
        else if (B <= 6) CHECK(b.k == 7);
        else if (B <= 8) CHECK(b.k == 3 && !b.suffix_only);
        else if (B <= 16) CHECK(b.k == 3 && b.suffix_only);
        else if (B <= 32) CHECK(b.k == 1 && b.suffix_only);
        else CHECK(b.k == 0 && b.plain);
    }
    set_env("GLIMMER_SPEC_DYNAMIC_KB", "0");
    CHECK(!spec_dynamic_kb_enabled());
    CHECK(common_spec_budget_for_batch(9).k == 15 && !common_spec_budget_for_batch(9).suffix_only);
    CHECK(common_spec_budget_for_batch(33).k == 15 && !common_spec_budget_for_batch(33).plain);
    set_env("GLIMMER_SPEC_DYNAMIC_KB", "1");
    CHECK(spec_dynamic_kb_enabled());
    unset_env("GLIMMER_SPEC_DYNAMIC_KB");

    // ---- (b) env gate ----
    unset_env("GLIMMER_SPEC_SFX_V5");
    CHECK(spec_suffix_v5_enabled());
    set_env("GLIMMER_SPEC_SFX_V5", "0");
    CHECK(!spec_suffix_v5_enabled());
    set_env("GLIMMER_SPEC_SFX_V5", "1");
    CHECK(spec_suffix_v5_enabled());
    unset_env("GLIMMER_SPEC_SFX_V5");

    // ---- (b) shadow gate: OFF by default, opt-in only ----
    unset_env("GLIMMER_SPEC_SFX_SHADOW");
    CHECK(!spec_suffix_shadow_enabled());
    set_env("GLIMMER_SPEC_SFX_SHADOW", "0");
    CHECK(!spec_suffix_shadow_enabled());
    set_env("GLIMMER_SPEC_SFX_SHADOW", "1");
    CHECK(spec_suffix_shadow_enabled());
    set_env("GLIMMER_SPEC_SFX_SHADOW", "true");
    CHECK(spec_suffix_shadow_enabled());
    set_env("GLIMMER_SPEC_SFX_SHADOW", "on");
    CHECK(spec_suffix_shadow_enabled());
    set_env("GLIMMER_SPEC_SFX_SHADOW", "yes");
    CHECK(spec_suffix_shadow_enabled());
    set_env("GLIMMER_SPEC_SFX_SHADOW", "2");
    CHECK(!spec_suffix_shadow_enabled());
    unset_env("GLIMMER_SPEC_SFX_SHADOW");

    // shadow OFF: ensure_sams() does no tokenize at all and stays < 2 ms,
    // and a raw-SAM hit does not fall through to shadow tokenize either.
    {
        g_tokenize_calls = 0;
        common_suffix_drafter_v5 d(piece_char, tokenize_chars_counting);
        std::vector<llama_token> prompt(4096, (llama_token) 'A');
        const std::string pat = "abcdefghijKLMNOPQRSTUVWXYZ";
        for (size_t i = 0; i < pat.size(); ++i) prompt[i] = (llama_token) pat[i];
        d.on_prefill(prompt);
        const auto t0 = std::chrono::steady_clock::now();
        d.ensure_sams();
        const auto t1 = std::chrono::steady_clock::now();
        const double ensure_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("shadow-off ensure_sams_ms=%.3f tokenize_calls=%d\n", ensure_ms, g_tokenize_calls);
        CHECK(ensure_ms < 2.0);
        CHECK(g_tokenize_calls == 0);
        CHECK(d.shadow_seq_ref().empty());
        std::vector<llama_token> hist(prompt.begin(), prompt.end());
        hist.insert(hist.end(), pat.begin(), pat.begin() + 10); // "abcdefghij"
        std::vector<llama_token> out;
        CHECK(d.draft16(hist, (llama_token) 'j', out));
        CHECK(untoks(out) == "KLMNOPQRSTUVWXY");
        CHECK(g_tokenize_calls == 0);
    }
    // numeric pre-check: digit-free tail => no detokenize/tokenize at all
    {
        g_tokenize_calls = 0;
        common_suffix_drafter_v5 d(piece_char, tokenize_chars_counting);
        d.on_prefill({});
        std::vector<llama_token> hist = toks("abcdefghijKLMNOPQRSTUVWXY");
        std::vector<llama_token> out;
        CHECK(!d.draft16(hist, (llama_token) 'Y', out));
        CHECK(g_tokenize_calls == 0);
    }

    // ---- (b) SAM ----
    {
        common_suffix_sam sam;
        sam.build({ 1, 2, 3, 1, 2, 4 });
        int32_t mlen = -1, cont = -1;
        CHECK(sam.query_longest({ 9, 1, 2 }, 2, &mlen, &cont));
        CHECK(mlen == 2 && cont == 2); // first token after the match is index 2
        CHECK(!sam.query_longest({ 9, 1, 2 }, 3, &mlen, &cont));
        CHECK(!sam.query_longest({ 9 }, 1, &mlen, &cont));
        CHECK(sam.query_longest({ 2, 4 }, 2, &mlen, &cont) && mlen == 2 && cont == 6);
    }

    // ---- (b) raw SAM draft16 + cursor lock-on / drop ----
    {
        common_suffix_drafter_v5 d(piece_char, tokenize_chars);
        d.on_prefill(toks("abcdefghijKLMNOPQRSTUVWXYZ"));
        std::vector<llama_token> hist = toks("abcdefghijKLMNOPQRSTUVWXYZabcdefghij");
        std::vector<llama_token> out;
        CHECK(d.draft16(hist, (llama_token) 'j', out));
        CHECK(untoks(out) == "KLMNOPQRSTUVWXY"); // first 15 continuation tokens
        // lock-on: 4 accepted, bonus = continuation[4] == 'O'
        d.on_accept(4, (llama_token) 'O');
        CHECK(d.cursor_is_locked());
        CHECK(d.draft16(hist, (llama_token) 'j', out));
        CHECK(untoks(out) == "PQRSTUVWXYZ");
        // < 4 accepted drops the cursor
        d.on_accept(3, (llama_token) 'Q');
        CHECK(!d.cursor_is_locked());
        // wrong bonus drops the cursor
        CHECK(d.draft16(hist, (llama_token) 'j', out));
        d.on_accept(4, (llama_token) 'X');
        CHECK(!d.cursor_is_locked());
        // sentinel bonus never locks
        CHECK(d.draft16(hist, (llama_token) 'j', out));
        d.on_accept(4, common_suffix_drafter_v5::SENTINEL);
        CHECK(!d.cursor_is_locked());
    }

    // ---- (b) shadow JSON view: 6 quotes raw-match <8, escaped match 12 ----
    {
        set_env("GLIMMER_SPEC_SFX_SHADOW", "1");
        common_suffix_drafter_v5 d(piece_char, tokenize_chars);
        d.on_prefill(toks("\"\"\"\"\"\"abcdef"));
        std::vector<llama_token> hist = toks("\"\"\"\"\"\"abcdef\"\"\"\"\"\"");
        std::vector<llama_token> out;
        CHECK(d.draft16(hist, (llama_token) '"', out));
        CHECK(untoks(out) == "abcdef");
        unset_env("GLIMMER_SPEC_SFX_SHADOW");
    }

    // ---- (b) shadow '+' / ' ' views ----
    {
        set_env("GLIMMER_SPEC_SFX_SHADOW", "1");
        common_suffix_drafter_v5 d(piece_char, tokenize_chars);
        d.on_prefill(toks("abcdefg\nXYZ\n"));
        // '+' integration: last line repeats, raw match 7 < 8, prefixed 8
        std::vector<llama_token> hist = toks("abcdefg\nXYZ\nabcdefg");
        std::vector<llama_token> out;
        CHECK(d.draft16(hist, (llama_token) 'g', out));
        CHECK(untoks(out) == "\n+XYZ");
        // direct shadow-SAM check of the ' ' view
        d.ensure_sams();
        const std::vector<llama_token> probe = tokenize_chars(
            common_suffix_drafter_v5::prefix_lines_text(untoks(hist), ' '));
        int32_t mlen = -1, cont = -1;
        CHECK(d.shadow_sam_ref().query_longest(probe, 8, &mlen, &cont));
        CHECK(mlen >= 8 && cont >= 0 && cont < (int32_t) d.shadow_seq_ref().size());
        // json_escape_text sanity
        CHECK(common_suffix_drafter_v5::json_escape_text("a\"b\\c\nd") == "a\\\"b\\\\c\\nd");
        CHECK(common_suffix_drafter_v5::prefix_lines_text("x\ny\n", '+') == "+x\n+y");
        unset_env("GLIMMER_SPEC_SFX_SHADOW");
    }

    // ---- (b) recent_lookup ----
    {
        common_suffix_drafter_v5 d(piece_char, tokenize_chars);
        std::vector<llama_token> hist = toks("0123456789ABCDE0123456789");
        std::vector<llama_token> out;
        CHECK(d.recent_lookup(hist, (llama_token) '9', out));
        CHECK(untoks(out) == "ABCDE");
        CHECK(!d.recent_lookup(toks("0123456789"), (llama_token) '9', out));
    }

    // ---- (b) poly_backtest ----
    {
        common_suffix_drafter_v5 d(piece_char, tokenize_chars);
        int64_t nxt = -1;
        CHECK(d.poly_backtest({ 1, 2, 3, 4, 5 }, nxt) && nxt == 6);
        CHECK(d.poly_backtest({ 0, 1, 4, 9, 16, 25 }, nxt) && nxt == 36);
        CHECK(d.poly_backtest({ 1, 8, 27, 64, 125, 216 }, nxt) && nxt == 343);
        CHECK(d.poly_backtest({ 5, 5, 5, 5 }, nxt) && nxt == 5);
        CHECK(d.poly_backtest({ 1, 3, 6, 10, 15, 21 }, nxt) && nxt == 28);
        CHECK(!d.poly_backtest({ 1, 2, 4, 8, 16 }, nxt));       // exponential: no low-degree fit
        CHECK(!d.poly_backtest({ 3, 1, 4, 1, 5, 9 }, nxt));     // random: 0 false positives
        CHECK(!d.poly_backtest({ 1, 2 }, nxt));
        CHECK(!d.poly_backtest({ 1, 2, 4 }, nxt));              // < 2 post-fit matches
        CHECK(!d.poly_backtest({ INT64_MAX - 2, INT64_MAX - 1, INT64_MAX }, nxt)); // overflow-guarded
        // numeric progression via draft16 (no SAMs prefilled)
        d.on_prefill({});
        std::vector<llama_token> hist = toks("fillerABCDEFGH1, 2, 3, 4");
        std::vector<llama_token> out;
        CHECK(d.draft16(hist, (llama_token) '4', out));
        CHECK(untoks(out) == "5");
        std::vector<llama_token> hist2 = toks("fillerABCDEFGH0, 1, 4, 9, 16, 25");
        CHECK(d.draft16(hist2, (llama_token) '5', out));
        CHECK(untoks(out) == "36");
    }

    // ---- (b) wide gating: 9 rejected, 10 accepted, never recent ----
    {
        common_suffix_drafter_v5 d(piece_char, tokenize_chars);
        d.on_prefill(toks("ABCDEFGHIzzzzzzzzzz"));
        std::vector<llama_token> hist9 = toks("ABCDEFGHIzzzzzzzzzzABCDEFGHI");
        std::vector<llama_token> out;
        CHECK(hist9.size() >= 24);
        CHECK(!d.draft_wide(hist9, (llama_token) 'I', out)); // 9 < 10
        CHECK(d.draft16(hist9, (llama_token) 'I', out));     // 9 >= 8
        CHECK(untoks(out) == "zzzzzzzzzz");

        common_suffix_drafter_v5 d2(piece_char, tokenize_chars);
        d2.on_prefill(toks("ABCDEFGHIJzzzzzzzzzz"));
        std::vector<llama_token> hist10 = toks("ABCDEFGHIJzzzzzzzzzzABCDEFGHIJ");
        CHECK(d2.draft_wide(hist10, (llama_token) 'J', out));
        CHECK(untoks(out) == "zzzzzzzzzz");

        // no SAMs at all: draft16 may use recent, draft_wide must not
        common_suffix_drafter_v5 d3(piece_char, tokenize_chars);
        d3.on_prefill({});
        std::vector<llama_token> hist = toks("0123456789ABCDE0123456789");
        CHECK(hist.size() >= 24);
        CHECK(d3.draft16(hist, (llama_token) '9', out));
        CHECK(untoks(out) == "ABCDE");
        CHECK(!d3.draft_wide(hist, (llama_token) '9', out));
    }

    // ---- (b) 524K: tail-anchored SAMs, O(1) per-step probes ----
    // Filler 'A' everywhere, except the same 12-token prefix at position
    // 100 (head continuation 220..) and 2000 tokens before the end (tail
    // continuation 230..).  A head-anchored SAM would return 220..; the
    // tail-anchored SAM must return 230.., and per-step drafts must stay
    // < 100 us because probes are sliced to the last 64 eff tokens.
    {
        const size_t N = 524288;
        std::vector<llama_token> prefix;
        for (int i = 0; i < 12; ++i) prefix.push_back((llama_token) (201 + i));
        std::vector<llama_token> head_cont, tail_cont;
        for (int i = 0; i < 8; ++i) head_cont.push_back((llama_token) (220 + i));
        for (int i = 0; i < 10; ++i) tail_cont.push_back((llama_token) (230 + i));
        std::vector<llama_token> big(N, (llama_token) 'A');
        auto put = [&](size_t pos, const std::vector<llama_token> & seq) {
            for (size_t i = 0; i < seq.size(); ++i) big[pos + i] = seq[i];
        };
        put(100, prefix);
        put(100 + prefix.size(), head_cont);
        const size_t tail_pos = N - 2000;
        put(tail_pos, prefix);
        put(tail_pos + prefix.size(), tail_cont);

        common_suffix_drafter_v5 d(piece_char, tokenize_chars);
        d.on_prefill(big);
        const auto t0 = std::chrono::steady_clock::now();
        d.ensure_sams();
        const auto t1 = std::chrono::steady_clock::now();
        const double ensure_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("524K ensure_sams_ms=%.3f raw_seq=%zu shadow_seq=%zu\n",
            ensure_ms, d.raw_seq_ref().size(), d.shadow_seq_ref().size());
        CHECK(ensure_ms < 1000.0);
        CHECK(d.raw_seq_ref().size() == 16384);       // tail window only (RAW_MAX)
        CHECK(d.shadow_seq_ref().size() <= 16384);    // bounded shadow window (0 when shadow off)
        // raw_seq_ must start at the tail (position N-16384 is filler),
        // not at the head (position 100 holds the head prefix).
        CHECK(d.raw_seq_ref().front() == (llama_token) 'A');

        std::vector<llama_token> hist = big;
        hist.insert(hist.end(), prefix.begin(), prefix.end());
        std::vector<llama_token> out;
        CHECK(d.draft_wide(hist, prefix.back(), out));
        CHECK(out.size() == 31);
        CHECK(out.size() >= tail_cont.size());
        for (size_t i = 0; i < tail_cont.size() && i < out.size(); ++i) CHECK(out[i] == tail_cont[i]);
        CHECK(!out.empty() && out[0] == (llama_token) 230); // tail, not head 220
        CHECK(d.draft16(hist, prefix.back(), out));
        CHECK(out.size() == 15);
        for (size_t i = 0; i < tail_cont.size() && i < out.size(); ++i) CHECK(out[i] == tail_cont[i]);

        // anchor-append path: history stops one token before the anchor
        std::vector<llama_token> hist2 = big;
        hist2.insert(hist2.end(), prefix.begin(), prefix.end() - 1);
        CHECK(d.draft_wide(hist2, prefix.back(), out));
        CHECK(out.size() >= tail_cont.size());
        for (size_t i = 0; i < tail_cont.size() && i < out.size(); ++i) CHECK(out[i] == tail_cont[i]);

        // per-step latency at 524K: 100 calls each, warm SAMs cached
        auto bench = [&](bool wide) {
            std::vector<llama_token> sink;
            for (int i = 0; i < 5; ++i) {
                if (wide) d.draft_wide(hist, prefix.back(), sink);
                else d.draft16(hist, prefix.back(), sink);
            }
            const auto b0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) {
                if (wide) d.draft_wide(hist, prefix.back(), sink);
                else d.draft16(hist, prefix.back(), sink);
            }
            const auto b1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(b1 - b0).count() / 100.0;
        };
        const double wide_us = bench(true);
        const double d16_us = bench(false);
        printf("524K draft_wide_avg_us=%.2f draft16_avg_us=%.2f\n", wide_us, d16_us);
        CHECK(wide_us < 100.0);
        CHECK(d16_us < 100.0);
    }

    if (failures) { printf("FAILED %d checks\n", failures); return 1; }
    printf("ALL CHECKS PASSED\n");
    return 0;
}
