#pragma once

// Suffix drafter V5: prompt SAM + shadow (transformed-text) SAM + recent
// n-gram continuation + numeric-progression extrapolation, with a locked
// cursor that only advances on a validated bonus token.
//
// MSVC-safe C++17, zero external dependencies.  No __int128, no VLAs:
// numeric extrapolation uses int64_t with explicit overflow guards.
//
// Views for the shadow SAM are built from the prompt text under three
// transforms -- JSON escaping, per-line '+' prefix and per-line ' ' prefix --
// concatenated in that order and separated by SENTINEL.  Build and query
// apply the same transform, so a shadow match is always in the same
// transformed token space.  The raw SAM is built over the raw prompt
// tokens.

#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

inline bool spec_suffix_v5_enabled() {
    const char * e = getenv("GLIMMER_SPEC_SFX_V5");
    if (e == nullptr || e[0] == '\0') {
        return true; // unset or empty counts as enabled
    }
    // only an explicit disable switches V5 off; "1"/"true"/... enable it
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
        std::strcmp(e, "no") == 0 || std::strcmp(e, "off") == 0) {
        return false;
    }
    return true;
}

// Shadow SAMs (JSON-escaped / per-line '+' / ' ' transformed views) are OFF
// by default: building them detokenizes and re-tokenizes the prompt tail
// three times, and every try_shadow() probe pays three tokenize calls per
// miss.  Opt in explicitly with GLIMMER_SPEC_SFX_SHADOW=1 ("true"/"on"/
// "yes" also enable it); unset/empty/anything else keeps the raw SAM,
// recent-gen and numeric paths only, with zero shadow tokenize calls.
inline bool spec_suffix_shadow_enabled() {
    const char * e = getenv("GLIMMER_SPEC_SFX_SHADOW");
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    return std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
        std::strcmp(e, "on") == 0 || std::strcmp(e, "yes") == 0;
}

// Linear-time (amortized, with flat-vector transitions) suffix automaton.
// `first_end` is the end index, in the built sequence, of the first
// occurrence recorded for the substrings represented by the state; clones
// inherit it from the state they split.  Transitions live in a compact
// std::vector<std::pair<llama_token, int32_t>>: SAM state degree is small,
// so linear search beats an RB-tree node allocation per edge and keeps
// the state cache-local.
struct common_suffix_sam {
    struct state {
        int32_t len       = 0;
        int32_t link      = -1;
        int32_t first_end = -1;
        std::vector<std::pair<llama_token, int32_t>> next;
    };

    std::vector<state> st;

    void clear() { st.clear(); }

    bool empty() const { return st.size() <= 1; }

    int32_t find_next(int32_t v, llama_token c) const {
        for (const auto & e : st[(size_t) v].next) {
            if (e.first == c) {
                return e.second;
            }
        }
        return -1;
    }

    void set_next(int32_t v, llama_token c, int32_t to) {
        auto & next = st[(size_t) v].next;
        for (auto & e : next) {
            if (e.first == c) {
                e.second = to;
                return;
            }
        }
        next.emplace_back(c, to);
    }

    void build(const std::vector<llama_token> & tokens) {
        st.clear();
        st.reserve(tokens.size() * 2 + 1);
        st.push_back(state{}); // root
        int32_t last = 0;
        for (size_t pos = 0; pos < tokens.size(); ++pos) {
            const llama_token c = tokens[pos];
            const int32_t cur = (int32_t) st.size();
            st.push_back(state{});
            st[cur].len       = st[last].len + 1;
            st[cur].link      = 0;
            st[cur].first_end = (int32_t) pos;
            int32_t p = last;
            while (p != -1 && find_next(p, c) < 0) {
                set_next(p, c, cur);
                p = st[p].link;
            }
            if (p == -1) {
                st[cur].link = 0;
            } else {
                const int32_t q = find_next(p, c);
                if (st[p].len + 1 == st[q].len) {
                    st[cur].link = q;
                } else {
                    const int32_t clone = (int32_t) st.size();
                    st.push_back(state{});
                    st[clone].len       = st[p].len + 1;
                    st[clone].link      = st[q].link;
                    st[clone].first_end = st[q].first_end;
                    st[clone].next      = st[q].next;
                    while (p != -1 && find_next(p, c) == q) {
                        set_next(p, c, clone);
                        p = st[p].link;
                    }
                    st[q].link  = clone;
                    st[cur].link = clone;
                }
            }
            last = cur;
        }
    }

    // Longest suffix of `probe` occurring in the built sequence.
    // On a match >= min_match sets *mlen to the match length and *cont to
    // the index of the first token after that occurrence, and returns true.
    // *mlen is always set (0 when nothing matches); *cont is -1 on no match.
    // Pointer/length form: callers pass only a bounded probe window
    // (last PROBE_MAX tokens), never the whole history.
    bool query_longest(const llama_token * probe, size_t probe_len, int32_t min_match,
                       int32_t * mlen, int32_t * cont) const {
        int32_t v = 0;
        int32_t l = 0;
        for (size_t pi = 0; pi < probe_len; ++pi) {
            const llama_token c = probe[pi];
            const int32_t nxt = find_next(v, c);
            if (nxt >= 0) {
                v = nxt;
                ++l;
            } else {
                while (v != -1) {
                    const int32_t nxt2 = find_next(v, c);
                    if (nxt2 >= 0) {
                        l = st[v].len + 1;
                        v = nxt2;
                        break;
                    }
                    v = st[v].link;
                }
                if (v == -1) {
                    v = 0;
                    l = 0;
                }
            }
        }
        if (mlen != nullptr) {
            *mlen = l;
        }
        if (l <= 0 || v == -1) {
            if (cont != nullptr) {
                *cont = -1;
            }
            return false;
        }
        // invariant: st[v].len >= l > st[link(v)].len; guard against any
        // fallback overshoot before reading first_end
        while (v != -1 && st[v].len < l) {
            v = st[v].link;
        }
        if (v == -1 || st[v].first_end < 0) {
            if (cont != nullptr) {
                *cont = -1;
            }
            return false;
        }
        if (cont != nullptr) {
            *cont = st[v].first_end + 1;
        }
        return l >= min_match;
    }

    bool query_longest(const std::vector<llama_token> & probe, int32_t min_match,
                       int32_t * mlen, int32_t * cont) const {
        return query_longest(probe.data(), probe.size(), min_match, mlen, cont);
    }
};

struct common_suffix_drafter_v5 {
    using piece_fn_t    = std::function<std::string(llama_token)>;
    using tokenize_fn_t = std::function<std::vector<llama_token>(const std::string &)>;

    static constexpr llama_token SENTINEL  = (llama_token) 0xFFFFFFFFu;
    // SAMs are built from the prompt TAIL, never the head: at 512K a
    // head-anchored SAM only ever matches stale early-prompt text.
    // RAW_MAX bounds the raw SAM to the last 16K prompt tokens (the whole
    // prompt at <= 16K); SHADOW_MAX bounds the shadow source window.
    // PROBE_MAX bounds every per-step query: a suffix match of length
    // <= PROBE_MAX (min_match 4..10, max_draft 31) depends only on the
    // last PROBE_MAX tokens of the query, so per-step cost is O(1)
    // regardless of prompt length.
    static constexpr int32_t     RAW_MAX   = 16384;
    static constexpr int32_t     SHADOW_MAX = 16384;
    static constexpr size_t      PROBE_MAX = 64;

    common_suffix_drafter_v5() = default;

    common_suffix_drafter_v5(piece_fn_t piece_fn, tokenize_fn_t tokenize_fn)
        : piece_fn(std::move(piece_fn)), tokenize_fn(std::move(tokenize_fn)) {}

    // JSON-escape the content of a string (without surrounding quotes).
    static std::string json_escape_text(const std::string & text) {
        static const char hex[] = "0123456789abcdef";
        std::string out;
        out.reserve(text.size() + 8);
        for (const unsigned char c : text) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                default:
                    if (c < 0x20) {
                        out += "\\u00";
                        out += hex[(c >> 4) & 0xF];
                        out += hex[c & 0xF];
                    } else {
                        out += (char) c;
                    }
                    break;
            }
        }
        return out;
    }

    // Prefix every line of `text` with `prefix` (a trailing newline does
    // not create an extra prefixed empty line).
    static std::string prefix_lines_text(const std::string & text, char prefix) {
        if (text.empty()) {
            return std::string();
        }
        std::vector<std::string> lines;
        size_t start = 0;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '\n') {
                lines.push_back(text.substr(start, i - start));
                start = i + 1;
            }
        }
        if (start < text.size()) {
            lines.push_back(text.substr(start));
        }
        std::string out;
        for (size_t i = 0; i < lines.size(); ++i) {
            if (i > 0) {
                out += '\n';
            }
            out += prefix;
            out += lines[i];
        }
        return out;
    }

    // Reset SAMs and the cursor when the prompt changes (content compare,
    // not just length).  No-op for an identical prompt.
    // Prompts > 32768 tokens never use the suffix drafter (speculative.cpp:1886-1888),
    // so do not copy them; clear any previous short-prompt state instead.
    void on_prefill(const std::vector<llama_token> & p) {
        if (p.size() > 32768) {
            if (!prompt_.empty()) {
                prompt_.clear();
                sams_built      = false;
                sams_prompt_len = -1;
                raw_sam.clear();
                shadow_sam.clear();
                raw_seq_.clear();
                shadow_seq_.clear();
                drop_cursor();
                have_cand  = false;
                cand_src_  = nullptr;
                cand_seq_.clear();
            }
            return;
        }
        if (p == prompt_) {
            return;
        }
        prompt_        = p;
        sams_built     = false;
        sams_prompt_len = -1;
        raw_sam.clear();
        shadow_sam.clear();
        raw_seq_.clear();
        shadow_seq_.clear();
        drop_cursor();
        have_cand = false;
        cand_src_ = nullptr;
        cand_seq_.clear();
    }

    // Build the raw and shadow SAMs over the prefilled prompt, cached by
    // prompt length (on_prefill invalidates on content change).  The shadow
    // SAM is built only when GLIMMER_SPEC_SFX_SHADOW opts in; by default
    // shadow_seq_ stays empty and no detokenize/tokenize work happens here.
    void ensure_sams() {
        if (sams_built && sams_prompt_len == (int32_t) prompt_.size()) {
            return;
        }
        // Tail-anchored: build from the last RAW_MAX tokens, not the
        // first.  Cached by prompt length, so this runs at most once per
        // on_prefill(); per-step draft calls only hit the cache check.
        const size_t raw_beg = prompt_.size() > (size_t) RAW_MAX
            ? prompt_.size() - (size_t) RAW_MAX : 0;
        raw_seq_.clear();
        raw_seq_.insert(raw_seq_.end(), prompt_.begin() + (ptrdiff_t) raw_beg, prompt_.end());
        raw_sam.build(raw_seq_);

        shadow_seq_.clear();
        if (spec_suffix_shadow_enabled() && piece_fn && tokenize_fn) {
            // Tail window only: never detokenize/tokenize the whole
            // prompt (524K) to build a bounded shadow SAM.
            const size_t shadow_beg = prompt_.size() > (size_t) SHADOW_MAX
                ? prompt_.size() - (size_t) SHADOW_MAX : 0;
            const std::vector<llama_token> shadow_src(
                prompt_.begin() + (ptrdiff_t) shadow_beg, prompt_.end());
            const std::string text = detokenize(shadow_src);
            const std::vector<std::string> views = {
                json_escape_text(text),
                prefix_lines_text(text, '+'),
                prefix_lines_text(text, ' '),
            };
            for (size_t vi = 0; vi < views.size(); ++vi) {
                if (vi > 0) {
                    shadow_seq_.push_back(SENTINEL);
                }
                const std::vector<llama_token> toks = tokenize_fn(views[vi]);
                shadow_seq_.insert(shadow_seq_.end(), toks.begin(), toks.end());
                if ((int32_t) shadow_seq_.size() >= SHADOW_MAX) {
                    break;
                }
            }
            if ((int32_t) shadow_seq_.size() > SHADOW_MAX) {
                shadow_seq_.resize((size_t) SHADOW_MAX);
            }
        }
        shadow_sam.build(shadow_seq_);

        sams_built      = true;
        sams_prompt_len = (int32_t) prompt_.size();
    }

    // Previous occurrence of the last `need` tokens of history (anchor is
    // the last token; if history does not end with it, it is appended as
    // the context's final token).  Emits the tokens following that
    // occurrence, capped by max_len and by the start of the current
    // context, searching only the last 4096 history tokens, most recent
    // first.
    bool recent_lookup(const std::vector<llama_token> & history, llama_token anchor,
                       std::vector<llama_token> & out, int32_t need = 10, int32_t max_len = 15) {
        out.clear();
        if (need <= 0 || max_len <= 0) {
            return false;
        }
        // No full-history copy: index into `history` directly, treating
        // an appended anchor as a virtual token at history.size().  Only
        // the last 4096 eff tokens are ever searched, and on a hit only
        // that bounded window is materialized as the candidate sequence.
        const size_t hist_len = history.size();
        const bool append_anchor = hist_len == 0 || history.back() != anchor;
        const size_t eff_len = hist_len + (append_anchor ? 1 : 0);
        if (eff_len <= (size_t) need) {
            return false;
        }
        const auto tok_at = [&](size_t idx) -> llama_token {
            return idx < hist_len ? history[idx] : anchor;
        };
        const size_t window_start = eff_len > 4096 ? eff_len - 4096 : 0;
        const size_t ctx_beg = eff_len - (size_t) need;
        for (size_t i = ctx_beg; i-- > window_start;) {
            bool match = true;
            if (i + (size_t) need <= hist_len && ctx_beg + (size_t) need <= hist_len) {
                match = std::memcmp(history.data() + i, history.data() + ctx_beg,
                        (size_t) need * sizeof(llama_token)) == 0;
            } else {
                for (int32_t k = 0; k < need; ++k) {
                    if (tok_at(i + (size_t) k) != tok_at(ctx_beg + (size_t) k)) {
                        match = false;
                        break;
                    }
                }
            }
            if (!match) {
                continue;
            }
            // tokens after the previous occurrence, up to the current context
            const int32_t avail = (int32_t) (ctx_beg - (i + (size_t) need));
            if (avail <= 0) {
                continue;
            }
            const int32_t cnt = std::min(max_len, avail);
            out.clear();
            for (int32_t k = 0; k < cnt; ++k) {
                out.push_back(tok_at(i + (size_t) need + (size_t) k));
            }
            std::vector<llama_token> win;
            win.reserve(eff_len - window_start);
            for (size_t idx = window_start; idx < eff_len; ++idx) {
                win.push_back(tok_at(idx));
            }
            remember_cand_owned(std::move(win), (int32_t) (i + (size_t) need - window_start));
            return true;
        }
        return false;
    }

    // Newton forward-difference extrapolation of degree 0..3.  For each
    // degree, the first d+1 points fit exactly by construction; the fit
    // is accepted only when every remaining point matches exactly and
    // there are at least two such post-fit matches (m - (d+1) >= 2).
    // The smallest accepted degree wins.  All arithmetic is int64_t with
    // overflow guards; overflow rejects the degree.
    bool poly_backtest(const std::vector<int64_t> & v, int64_t & next_out) const {
        if (v.size() < 3) {
            return false;
        }
        for (int32_t d = 0; d <= 3; ++d) {
            if (v.size() < (size_t) (d + 1 + 2)) {
                continue;
            }
            int64_t a[4];
            for (int32_t j = 0; j <= d; ++j) {
                a[j] = v[(size_t) j];
            }
            bool ok = true;
            for (int32_t step = 1; step <= d && ok; ++step) {
                for (int32_t i = d; i >= step; --i) {
                    if (!checked_sub(a[i], a[i - 1], a[i])) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                continue;
            }
            // a[j] is now the j-th forward difference at 0
            for (size_t i = (size_t) d + 1; i < v.size() && ok; ++i) {
                int64_t pred = 0;
                if (!newton_predict(a, d, (int64_t) i, pred) || pred != v[i]) {
                    ok = false;
                }
            }
            if (!ok) {
                continue;
            }
            int64_t pred = 0;
            if (!newton_predict(a, d, (int64_t) v.size(), pred)) {
                continue;
            }
            next_out = pred;
            return true;
        }
        return false;
    }

    // 15-token draft: (1) locked cursor, (2) raw SAM >= 8, (3) shadow SAM
    // >= 8, (4) recent-gen need=10, (5) numeric progression (<= 7 tokens).
    // Zero-copy: `history` is never copied.  The SAM probe is a stack
    // tail[65] (<= PROBE_MAX history tokens + optional anchor); shadow
    // and numeric each slice their own last PROBE_MAX eff tokens, and
    // recent_lookup scans a bounded 4096-token window by index.
    bool draft16(const std::vector<llama_token> & history, llama_token anchor,
                 std::vector<llama_token> & out) {
        out.clear();
        have_cand = false;
        cand_src_ = nullptr;
        const bool append_anchor = history.empty() || history.back() != anchor;
        const size_t eff_len = history.size() + (append_anchor ? 1 : 0);
        if (eff_len < 16) {
            return false;
        }
        ensure_sams();
        if (try_cursor(15, out)) {
            return true;
        }
        llama_token tail_buf[PROBE_MAX + 1];
        size_t tail_len = std::min(history.size(), PROBE_MAX);
        if (tail_len > 0) {
            std::memcpy(tail_buf, history.data() + (history.size() - tail_len),
                        tail_len * sizeof(llama_token));
        }
        if (append_anchor) {
            tail_buf[tail_len++] = anchor;
        }
        const size_t probe_len = std::min(tail_len, PROBE_MAX);
        if (try_sam(raw_sam, raw_seq_, tail_buf + (tail_len - probe_len), probe_len, 8, 15, out)) {
            return true;
        }
        if (try_shadow(history, anchor, 8, 15, out)) {
            return true;
        }
        if (recent_lookup(history, anchor, out, 10, 15)) {
            return true;
        }
        if (try_numeric(history, anchor, out)) {
            return true;
        }
        return false;
    }

    // Wide 31-token draft (M=32 linear verify): ONLY the locked cursor,
    // raw SAM >= 10 and shadow SAM >= 10.  Never recent-gen or numeric.
    // Zero-copy and O(1) in prompt length: see draft16() (stack tail[65]
    // probe, shadow sliced to the last PROBE_MAX eff tokens).
    bool draft_wide(const std::vector<llama_token> & history, llama_token anchor,
                    std::vector<llama_token> & out) {
        out.clear();
        have_cand = false;
        cand_src_ = nullptr;
        const bool append_anchor = history.empty() || history.back() != anchor;
        const size_t eff_len = history.size() + (append_anchor ? 1 : 0);
        if (eff_len < 24) {
            return false;
        }
        ensure_sams();
        if (try_cursor(31, out)) {
            return true;
        }
        llama_token tail_buf[PROBE_MAX + 1];
        size_t tail_len = std::min(history.size(), PROBE_MAX);
        if (tail_len > 0) {
            std::memcpy(tail_buf, history.data() + (history.size() - tail_len),
                        tail_len * sizeof(llama_token));
        }
        if (append_anchor) {
            tail_buf[tail_len++] = anchor;
        }
        const size_t probe_len = std::min(tail_len, PROBE_MAX);
        if (try_sam(raw_sam, raw_seq_, tail_buf + (tail_len - probe_len), probe_len, 10, 31, out)) {
            return true;
        }
        if (try_shadow(history, anchor, 10, 31, out)) {
            return true;
        }
        return false;
    }

    // Validate the last draft against the target's bonus token: lock (or
    // advance) the cursor only when at least 4 draft tokens were accepted
    // and the token following the accepted prefix in the draft's source
    // sequence is exactly the bonus token.  Otherwise drop the cursor.
    void on_accept(uint16_t n_accepted, llama_token bonus_token) {
        if (n_accepted >= 4 && have_cand && cand_src_ != nullptr && bonus_token != SENTINEL &&
            cand_cont >= 0 && cand_cont + (int32_t) n_accepted < (int32_t) cand_src_->size() &&
            (*cand_src_)[(size_t) cand_cont + n_accepted] == bonus_token) {
            // Lock only now, copying the source sequence once.  When the
            // source already is cursor_seq_ (try_cursor hit), skip the
            // self-copy entirely.
            if (cand_src_ != &cursor_seq_) {
                cursor_seq_ = *cand_src_;
            }
            cursor_pos   = cand_cont + (int32_t) n_accepted + 1;
            cursor_locked = true;
        } else {
            drop_cursor();
        }
        have_cand = false;
        cand_src_ = nullptr;
    }

    bool cursor_is_locked() const { return cursor_locked; }
    int32_t cursor_position() const { return cursor_pos; }

    const common_suffix_sam & raw_sam_ref() const { return raw_sam; }
    const common_suffix_sam & shadow_sam_ref() const { return shadow_sam; }
    const std::vector<llama_token> & raw_seq_ref() const { return raw_seq_; }
    const std::vector<llama_token> & shadow_seq_ref() const { return shadow_seq_; }

private:
    piece_fn_t    piece_fn;
    tokenize_fn_t tokenize_fn;

    std::vector<llama_token> prompt_;
    bool                     sams_built = false;
    int32_t                  sams_prompt_len = -1;
    common_suffix_sam        raw_sam;
    common_suffix_sam        shadow_sam;
    std::vector<llama_token> raw_seq_;
    std::vector<llama_token> shadow_seq_;

    // locked cursor: next draft starts at cursor_pos in cursor_seq_
    bool                     cursor_locked = false;
    std::vector<llama_token> cursor_seq_;
    int32_t                  cursor_pos = 0;

    // source of the most recent draft, for on_accept validation.
    // cand_src_ points at the owning sequence (raw_seq_, shadow_seq_ or
    // cursor_seq_) instead of copying it on every hit; cand_seq_ only
    // owns the locally-built window from recent_lookup().  The copy into
    // cursor_seq_ happens once, in on_accept(), when the cursor locks.
    bool                     have_cand = false;
    std::vector<llama_token> cand_seq_;
    const std::vector<llama_token> * cand_src_ = nullptr;
    int32_t                  cand_cont = 0;

    void drop_cursor() {
        cursor_locked = false;
        cursor_seq_.clear();
        cursor_pos    = 0;
        cand_src_     = nullptr;
    }

    void remember_cand(const std::vector<llama_token> & seq, int32_t cont) {
        cand_src_  = &seq;
        cand_cont  = cont;
        have_cand  = true;
        cand_seq_.clear(); // owned window no longer needed; source is referenced
    }

    // recent_lookup() builds its window locally, so it must own a copy.
    void remember_cand_owned(std::vector<llama_token> seq, int32_t cont) {
        cand_seq_  = std::move(seq);
        cand_src_  = &cand_seq_;
        cand_cont  = cont;
        have_cand  = true;
    }

    // Last at most `max_tokens` eff tokens (history + optional appended
    // anchor), materialized as a small bounded vector.  Used only for
    // detokenize/tokenize probes (shadow, numeric); never the whole history.
    std::vector<llama_token> eff_tail(const std::vector<llama_token> & history,
                                      llama_token anchor, size_t max_tokens) const {
        std::vector<llama_token> tail;
        tail.reserve(max_tokens);
        const size_t take = std::min(history.size(), max_tokens);
        tail.insert(tail.end(), history.begin() + (ptrdiff_t) (history.size() - take), history.end());
        if (history.empty() || history.back() != anchor) {
            tail.push_back(anchor);
        }
        if (tail.size() > max_tokens) {
            tail.erase(tail.begin());
        }
        return tail;
    }

    std::string detokenize(const std::vector<llama_token> & toks) const {
        std::string text;
        if (!piece_fn) {
            return text;
        }
        for (const llama_token t : toks) {
            text += piece_fn(t);
        }
        return text;
    }

    // Append up to max_len tokens from seq starting at `from`, stopping
    // before SENTINEL or the end of seq.  Returns the count appended.
    static int32_t extract_continuation(const std::vector<llama_token> & seq, int32_t from,
                                        int32_t max_len, std::vector<llama_token> & out) {
        int32_t n = 0;
        for (int32_t i = from; i < (int32_t) seq.size() && n < max_len; ++i) {
            if (seq[(size_t) i] == SENTINEL) {
                break;
            }
            out.push_back(seq[(size_t) i]);
            ++n;
        }
        return n;
    }

    bool try_cursor(int32_t max_len, std::vector<llama_token> & out) {
        if (!cursor_locked || cursor_pos < 0 || cursor_pos >= (int32_t) cursor_seq_.size()) {
            if (cursor_locked) {
                drop_cursor();
            }
            return false;
        }
        const int32_t from = cursor_pos;
        const int32_t n = extract_continuation(cursor_seq_, from, max_len, out);
        if (n <= 0) {
            out.clear();
            drop_cursor();
            return false;
        }
        remember_cand(cursor_seq_, from);
        return true;
    }

    bool try_sam(const common_suffix_sam & sam, const std::vector<llama_token> & seq,
                 const llama_token * probe, size_t probe_len, int32_t min_match, int32_t max_len,
                 std::vector<llama_token> & out) {
        if (sam.empty() || seq.empty() || probe == nullptr || probe_len == 0) {
            return false;
        }
        int32_t mlen = 0, cont = -1;
        if (!sam.query_longest(probe, probe_len, min_match, &mlen, &cont) || cont < 0) {
            return false;
        }
        if (extract_continuation(seq, cont, max_len, out) <= 0) {
            out.clear();
            return false;
        }
        remember_cand(seq, cont);
        return true;
    }

    bool try_shadow(const std::vector<llama_token> & history, llama_token anchor,
                    int32_t min_match, int32_t max_len, std::vector<llama_token> & out) {
        if (!spec_suffix_shadow_enabled()) {
            return false; // shadow off by default: zero detokenize/tokenize
        }
        if (!piece_fn || !tokenize_fn || shadow_sam.empty() || shadow_seq_.empty()) {
            return false;
        }
        // Only the last PROBE_MAX eff tokens are detokenized/tokenized.
        const std::string text = detokenize(eff_tail(history, anchor, PROBE_MAX));
        const std::vector<std::string> views = {
            json_escape_text(text),
            prefix_lines_text(text, '+'),
            prefix_lines_text(text, ' '),
        };
        for (const std::string & view : views) {
            const std::vector<llama_token> probe = tokenize_fn(view);
            if (probe.empty()) {
                continue;
            }
            int32_t mlen = 0, cont = -1;
            if (!shadow_sam.query_longest(probe, min_match, &mlen, &cont) || cont < 0) {
                continue;
            }
            if (extract_continuation(shadow_seq_, cont, max_len, out) > 0) {
                remember_cand(shadow_seq_, cont);
                return true;
            }
            out.clear();
        }
        return false;
    }

    bool try_numeric(const std::vector<llama_token> & history, llama_token anchor,
                     std::vector<llama_token> & out) {
        if (!tokenize_fn || !piece_fn) {
            return false;
        }
        // O(1) pre-check: a numeric run must end (after trailing
        // space/tab) in a digit, so if the last few eff tokens' pieces
        // contain no ASCII digit there is nothing to detokenize.  Check
        // up to 4 eff tokens (anchor counts as the last), covering
        // trailing whitespace/punctuation such as ", " or " | " after a
        // digit, instead of detokenizing all PROBE_MAX tokens on prose.
        {
            const bool append_anchor = history.empty() || history.back() != anchor;
            const size_t eff_len = history.size() + (append_anchor ? 1 : 0);
            const size_t check_n = std::min<size_t>(eff_len, 4);
            bool has_digit = false;
            for (size_t k = 0; k < check_n && !has_digit; ++k) {
                const size_t idx = eff_len - 1 - k;
                const llama_token tok = idx < history.size() ? history[idx] : anchor;
                const std::string piece = piece_fn(tok);
                for (const char ch : piece) {
                    if (ch >= '0' && ch <= '9') {
                        has_digit = true;
                        break;
                    }
                }
            }
            if (!has_digit) {
                return false;
            }
        }
        // Only the last PROBE_MAX eff tokens are detokenized.
        std::string text = detokenize(eff_tail(history, anchor, PROBE_MAX));
        // single line: only the trailing line can be a table row
        const size_t nl = std::max(text.rfind('\n'), text.rfind('\r'));
        if (nl != std::string::npos) {
            text = text.substr(nl + 1);
        }
        // trailing numeric run only: preceding prose/letters are ignored
        size_t run_start = text.size();
        while (run_start > 0) {
            const char c = text[run_start - 1];
            if (std::isdigit((unsigned char) c) || c == ' ' || c == '\t' || c == ',' ||
                c == ':' || c == ';' || c == '|' || c == '-') {
                --run_start;
            } else {
                break;
            }
        }
        text = text.substr(run_start);
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
            text.pop_back();
        }
        if (text.empty() || !std::isdigit((unsigned char) text.back())) {
            return false;
        }
        std::vector<int64_t> nums;
        size_t i = 0;
        while (i < text.size()) {
            const char c = text[i];
            if (c == ' ' || c == '\t' || c == ',' || c == ':' || c == ';' || c == '|') {
                ++i;
                continue;
            }
            if (!std::isdigit((unsigned char) c) && !(c == '-' && i + 1 < text.size() &&
                    std::isdigit((unsigned char) text[i + 1]))) {
                return false; // letters, '.', etc.: not a pure numeric run
            }
            int64_t val = 0;
            bool neg = false;
            if (text[i] == '-') {
                neg = true;
                ++i;
            }
            while (i < text.size() && std::isdigit((unsigned char) text[i])) {
                const int digit = text[i] - '0';
                if (val > (std::numeric_limits<int64_t>::max() - digit) / 10) {
                    return false;
                }
                val = val * 10 + digit;
                ++i;
            }
            nums.push_back(neg ? -val : val);
        }
        if (nums.size() < 3) {
            return false;
        }
        int64_t next = 0;
        if (!poly_backtest(nums, next)) {
            return false;
        }
        std::vector<llama_token> toks = tokenize_fn(std::to_string(next));
        if (toks.empty() || toks.size() > 7) {
            return false;
        }
        out = std::move(toks);
        have_cand = false; // generated, not a source-sequence continuation
        cand_src_ = nullptr;
        return true;
    }

    // Checked int64 arithmetic; no __int128.
    static bool checked_sub(int64_t a, int64_t b, int64_t & out) {
        if ((b > 0 && a < std::numeric_limits<int64_t>::min() + b) ||
            (b < 0 && a > std::numeric_limits<int64_t>::max() + b)) {
            return false;
        }
        out = a - b;
        return true;
    }

    static bool checked_mul(int64_t a, int64_t b, int64_t & out) {
        if (a == 0 || b == 0) {
            out = 0;
            return true;
        }
        if (a > 0) {
            if (b > 0) {
                if (a > std::numeric_limits<int64_t>::max() / b) {
                    return false;
                }
            } else if (b < std::numeric_limits<int64_t>::min() / a) {
                return false;
            }
        } else {
            if (b > 0) {
                if (a < std::numeric_limits<int64_t>::min() / b) {
                    return false;
                }
            } else if (a < std::numeric_limits<int64_t>::max() / b) {
                return false;
            }
        }
        out = a * b;
        return true;
    }

    // C(x, j) for small j, exact division at each step, overflow-guarded.
    static bool binomial_small(int64_t x, int32_t j, int64_t & out) {
        out = 1;
        for (int32_t i = 1; i <= j; ++i) {
            const int64_t factor = x - j + i;
            if (out % i == 0) {
                out /= i;
                int64_t prod = 0;
                if (!checked_mul(out, factor, prod)) {
                    return false;
                }
                out = prod;
            } else {
                int64_t prod = 0;
                if (!checked_mul(out, factor, prod) || prod % i != 0) {
                    return false;
                }
                out = prod / i;
            }
        }
        return true;
    }

    // Newton forward extrapolation at integer x from differences a[0..d].
    static bool newton_predict(const int64_t * a, int32_t d, int64_t x, int64_t & out) {
        int64_t sum = 0;
        for (int32_t j = 0; j <= d; ++j) {
            int64_t c = 0, term = 0;
            if (!binomial_small(x, j, c) || !checked_mul(c, a[j], term)) {
                return false;
            }
            if ((term > 0 && sum > std::numeric_limits<int64_t>::max() - term) ||
                (term < 0 && sum < std::numeric_limits<int64_t>::min() - term)) {
                return false;
            }
            sum += term;
        }
        out = sum;
        return true;
    }
};
