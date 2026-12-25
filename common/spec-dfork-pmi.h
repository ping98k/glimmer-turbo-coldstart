#pragma once

// DForkTree fork-aware trigram PMI rescoring.
//
// A compact binary "GPMI" v1 table maps token contexts to empirical counts:
//   - log_p1[V]      : log of the unigram probability of each token
//   - prev_cnt[V]    : count of each token as a previous (context) token
//   - keys2/vals2    : (b, c) bigram counts, for the second-order backoff
//   - keys_ab/vals_ab: (a, b) context-pair counts, for the trigram denominator
//   - keys3/vals3    : (a, b, c) trigram counts
// All three count tables are power-of-two open-addressing hash tables whose
// keys are SplitMix64 mixes of the packed token tuple and whose empty slots
// are marked UINT64_MAX.  Every array lives in the single owned
// std::vector<uint64_t> storage (log_p1 values are stored as double bits),
// so lookups perform no heap allocation.

#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

inline uint64_t common_pmi_splitmix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Hashed key for a (b, c) bigram, for use by a GPMI file writer.
inline uint64_t common_pmi_hash_pair(uint32_t a, uint32_t b) {
    return common_pmi_splitmix64(((uint64_t) a << 32) | (uint64_t) b);
}

// Hashed key for a (a, b, c) trigram: sequential SplitMix64 mixing, so the
// key fits in one uint64_t for any vocab size.
inline uint64_t common_pmi_hash_triple(uint32_t a, uint32_t b, uint32_t c) {
    uint64_t z = common_pmi_splitmix64((uint64_t) a + 0x9E3779B97F4A7C15ULL);
    z = common_pmi_splitmix64(z ^ ((uint64_t) b + 0x9E3779B97F4A7C15ULL));
    z = common_pmi_splitmix64(z + (uint64_t) c + 0x9E3779B97F4A7C15ULL);
    return z;
}

struct common_pmi_table {
    static constexpr uint32_t k_version = 1;
    static constexpr size_t   k_header_size = 64;
    static constexpr double   k_beta2 = 20.0; // MacKay-Peto smoothing, bigram backoff
    static constexpr double   k_beta3 = 60.0; // MacKay-Peto smoothing, trigram backoff
    static constexpr float    k_clip = 10.0f;

    uint32_t vocab = 0;
    uint32_t cap2 = 0;   // slots in keys2/vals2
    uint32_t cap_ab = 0; // slots in keys_ab/vals_ab
    uint32_t cap3 = 0;   // slots in keys3/vals3

    // Single owned backing store, laid out in order:
    //   log_p1[vocab] (double bits), prev_cnt[vocab],
    //   keys2[cap2], vals2[cap2], keys_ab[cap_ab], vals_ab[cap_ab],
    //   keys3[cap3], vals3[cap3]
    std::vector<uint64_t> storage;

    bool empty() const { return vocab == 0 || storage.empty(); }

    // Storage offsets, in uint64_t units.
    size_t off_log_p1() const { return 0; }
    size_t off_prev_cnt() const { return (size_t) vocab; }
    size_t off_keys2() const { return 2u * (size_t) vocab; }
    size_t off_vals2() const { return off_keys2() + cap2; }
    size_t off_keys_ab() const { return off_vals2() + cap2; }
    size_t off_vals_ab() const { return off_keys_ab() + cap_ab; }
    size_t off_keys3() const { return off_vals_ab() + cap_ab; }
    size_t off_vals3() const { return off_keys3() + cap3; }
    size_t expected_storage() const { return off_vals3() + cap3; }

    double log_p1_at(uint32_t c) const {
        if (c >= vocab || storage.empty()) {
            return 0.0;
        }
        const uint64_t bits = storage[off_log_p1() + c];
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    uint64_t prev_cnt_at(uint32_t b) const {
        if (b >= vocab || storage.empty()) {
            return 0;
        }
        return storage[off_prev_cnt() + b];
    }

    // Power-of-two open addressing with linear probing; zero allocation.
    static uint64_t lookup(const uint64_t * keys, const uint64_t * vals, uint32_t cap, uint64_t key) {
        if (keys == nullptr || vals == nullptr || cap == 0) {
            return 0;
        }
        const uint64_t mask = (uint64_t) cap - 1;
        uint64_t idx = key & mask;
        for (;;) {
            const uint64_t k = keys[idx];
            if (k == UINT64_MAX) {
                return 0;
            }
            if (k == key) {
                return vals[idx];
            }
            idx = (idx + 1) & mask;
        }
    }

    uint64_t count_bc(uint32_t b, uint32_t c) const {
        if (empty()) {
            return 0;
        }
        return lookup(storage.data() + off_keys2(), storage.data() + off_vals2(), cap2, common_pmi_hash_pair(b, c));
    }

    uint64_t count_ab(uint32_t a, uint32_t b) const {
        if (empty()) {
            return 0;
        }
        return lookup(storage.data() + off_keys_ab(), storage.data() + off_vals_ab(), cap_ab, common_pmi_hash_pair(a, b));
    }

    uint64_t count_abc(uint32_t a, uint32_t b, uint32_t c) const {
        if (empty()) {
            return 0;
        }
        return lookup(storage.data() + off_keys3(), storage.data() + off_vals3(), cap3, common_pmi_hash_triple(a, b, c));
    }

    // MacKay-Peto Dirichlet-smoothed trigram PMI:
    //   p3   = (cnt3(a,b,c) + beta3 * p(c|b)) / (cnt2(a,b) + beta3)
    //   p(c|b) = (cnt2(b,c) + beta2 * p1(c)) / (cnt1(b) + beta2)
    //   pmi3 = clamp(log(p3) - log_p1[c], -clip, +clip)
    float pmi3(llama_token a, llama_token b, llama_token c) const {
        if (a < 0 || b < 0 || c < 0 || (uint32_t) a >= vocab || (uint32_t) b >= vocab || (uint32_t) c >= vocab) {
            return 0.0f;
        }
        const double log_p1_c = log_p1_at((uint32_t) c);
        if (!std::isfinite(log_p1_c)) {
            return 0.0f;
        }
        const double p1_c = std::exp(log_p1_c);
        const double p_cb = ((double) count_bc((uint32_t) b, (uint32_t) c) + k_beta2 * p1_c) /
                            ((double) prev_cnt_at((uint32_t) b) + k_beta2);
        const double p3 = ((double) count_abc((uint32_t) a, (uint32_t) b, (uint32_t) c) + k_beta3 * p_cb) /
                          ((double) count_ab((uint32_t) a, (uint32_t) b) + k_beta3);
        if (!(p3 > 0.0) || !std::isfinite(p3)) {
            return 0.0f;
        }
        const float v = (float) (std::log(p3) - log_p1_c);
        return std::max(-k_clip, std::min(k_clip, v));
    }

    static bool is_power_of_two(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

    // Load a GPMI v1 file.  Returns false (leaving the table empty) on any
    // malformed header, bad magic/version, non-power-of-two capacity, or
    // file size that does not exactly match the header.
    bool load_file(const char * path) {
        if (path == nullptr || path[0] == '\0') {
            return false;
        }
        FILE * f = fopen(path, "rb");
        if (f == nullptr) {
            return false;
        }
        uint8_t header[k_header_size];
        if (std::fread(header, 1, k_header_size, f) != k_header_size) {
            std::fclose(f);
            return false;
        }
        auto rd32 = [&](size_t off) -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, header + off, sizeof(v));
            return v;
        };
        auto rd64 = [&](size_t off) -> uint64_t {
            uint64_t v = 0;
            std::memcpy(&v, header + off, sizeof(v));
            return v;
        };
        bool ok = std::memcmp(header, "GPMI", 4) == 0 && rd32(4) == k_version && rd32(8) > 0 &&
                  is_power_of_two(rd32(12)) && is_power_of_two(rd32(16)) && is_power_of_two(rd32(20));
        vocab  = ok ? rd32(8) : 0;
        cap2   = ok ? rd32(12) : 0;
        cap_ab = ok ? rd32(16) : 0;
        cap3   = ok ? rd32(20) : 0;
        // header layout: 0 magic, 4 version, 8 vocab, 12 cap2, 16 cap_ab,
        // 20 cap3, 24 expected storage (uint64), 32..63 reserved (zero)
        const uint64_t expected = ok ? rd64(24) : 0;
        if (ok && (uint64_t) expected_storage() != expected) {
            ok = false;
        }
        if (ok) {
            // checked: storage must be exactly `expected` uint64_t, no overflow
            if (expected > (UINT64_MAX - 8) / 8) {
                ok = false;
            }
            const uint64_t want_bytes = expected * 8;
            const long pos = std::ftell(f);
            std::fseek(f, 0, SEEK_END);
            const long end = std::ftell(f);
            if (pos < 0 || end < 0 || (uint64_t) (end - pos) != want_bytes) {
                ok = false;
            } else {
                std::fseek(f, (long) k_header_size, SEEK_SET);
                storage.assign((size_t) expected, 0);
                ok = std::fread(storage.data(), 8, (size_t) expected, f) == (size_t) expected;
            }
        }
        std::fclose(f);
        if (!ok) {
            vocab = 0;
            cap2 = 0;
            cap_ab = 0;
            cap3 = 0;
            storage.clear();
            return false;
        }
        return true;
    }
};

// Loads once from GLIMMER_SPEC_PMI_PATH.  Unset or empty -> nullptr, so
// callers pay only the one-time static initialization when no table is set.
inline const common_pmi_table * common_pmi_active() {
    static const std::unique_ptr<common_pmi_table> table = [] {
        const char * path = getenv("GLIMMER_SPEC_PMI_PATH");
        if (path == nullptr || path[0] == '\0') {
            return std::unique_ptr<common_pmi_table>();
        }
        auto t = std::make_unique<common_pmi_table>();
        if (!t->load_file(path)) {
            return std::unique_ptr<common_pmi_table>();
        }
        return t;
    }();
    return table.get();
}

// DForkTree Eq. 4 rescoring in place: q[k] is reweighted by
// exp(lambda * pmi3(prev2, prev1, ids[k])) and renormalized so the total
// candidate mass is 1 - rho, preserving the tail mass
// rho = max(1e-6f, 1.0f - sum_q) of the input row.  lambda is smaller on
// the spine (the top-candidate path), where the draft is already trusted.
inline void common_pmi_rescore_row(const llama_token * ids, float * q, int32_t n,
        llama_token prev2, llama_token prev1, bool on_spine, const common_pmi_table & table) {
    if (ids == nullptr || q == nullptr || n <= 0 || table.empty()) {
        return;
    }
    double sum_q = 0.0;
    for (int32_t k = 0; k < n; ++k) {
        if (q[k] > 0.0f) {
            sum_q += (double) q[k];
        }
    }
    const float rho = std::max(1e-6f, 1.0f - (float) sum_q);
    const float lambda = on_spine ? 0.3f : 0.6f;

    double sum_w = 0.0;
    for (int32_t k = 0; k < n; ++k) {
        if (q[k] <= 0.0f) {
            continue;
        }
        const double w = (double) q[k] * std::exp((double) lambda * (double) table.pmi3(prev2, prev1, ids[k]));
        if (std::isfinite(w)) {
            sum_w += w;
        }
    }
    if (!(sum_w > 0.0)) {
        return;
    }
    const double target = 1.0 - (double) rho;
    const double scale = target / sum_w;
    for (int32_t k = 0; k < n; ++k) {
        if (q[k] <= 0.0f) {
            continue;
        }
        const double w = (double) q[k] * std::exp((double) lambda * (double) table.pmi3(prev2, prev1, ids[k]));
        if (std::isfinite(w)) {
            q[k] = (float) (w * scale);
        }
    }
}
