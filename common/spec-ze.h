#pragma once

// Exact lossless zero-entropy (ZE) speculation.
//
// A token is drawn deterministically from a distribution p by the
// exponential race: each candidate i draws u_i in (0, 1] from a bijective
// hash of (seed, absolute position, token id) and wins with the largest
// log(u_i) / p_i.  The same (seed, abs_pos, id) always yields the same u,
// so a draft tree and a target verification that both use the race agree
// exactly, with no shared RNG state and no rejection sampling.

#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

inline bool spec_ze_enabled() {
    const char * e = getenv("GLIMMER_SPEC_ZE");
    if (e == nullptr) {
        return true;
    }
    if (e[0] == '\0') {
        return true; // empty counts as unset
    }
    // only an explicit disable switches ZE off; "1"/"true"/... enable it
    if (strcmp(e, "0") == 0 || strcmp(e, "false") == 0 || strcmp(e, "no") == 0 || strcmp(e, "off") == 0) {
        return false;
    }
    return true;
}

// SplitMix64 finalizer: a bijective avalanche mix on uint64_t.
inline uint64_t common_ze_splitmix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Deterministic uniform in (2^-53, 1.0) for (seed, abs_pos, token_id):
// mix all three inputs through the SplitMix64 finalizer, then take the
// top 53 bits and force the least significant of them to 1, so the result
// is never 0 (log(u) is finite) and never exceeds 1.
inline double common_ze_exp_race_u(uint64_t seed, int64_t abs_pos, uint64_t token_id) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = common_ze_splitmix64(z ^ (uint64_t) abs_pos);
    z = common_ze_splitmix64(z + 0x9E3779B97F4A7C15ULL + token_id);
    return (double) ((z >> 11) | 1ULL) * (1.0 / (double) (1ULL << 53));
}

// Exponential-race score: -INFINITY for non-positive probability, so a
// candidate with p <= 0 can never win the race.
inline double common_ze_score(uint64_t seed, int64_t abs_pos, uint64_t token_id, double p) {
    if (p <= 0.0) {
        return -INFINITY;
    }
    return std::log(common_ze_exp_race_u(seed, abs_pos, token_id)) / p;
}

// Winner of the exponential race over `data`, i.e. the argmax of
// common_ze_score(seed, abs_pos, id, p).  Ties keep the first candidate.
// If p_out is non-null it receives the winning candidate's probability.
// Returns LLAMA_TOKEN_NULL when there is no candidate with p > 0.
inline llama_token common_ze_exp_race_draw(const llama_token_data * data, size_t n, uint64_t seed, int64_t abs_pos, float * p_out = nullptr) {
    if (p_out != nullptr) {
        *p_out = 0.0f;
    }
    if (data == nullptr || n == 0) {
        return LLAMA_TOKEN_NULL;
    }
    double best_score = -INFINITY;
    llama_token best_id = LLAMA_TOKEN_NULL;
    float best_p = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (data[i].p <= 0.0f) {
            continue;
        }
        const double score = common_ze_score(seed, abs_pos, (uint64_t) data[i].id, (double) data[i].p);
        if (score > best_score) {
            best_score = score;
            best_id = data[i].id;
            best_p = data[i].p;
        }
    }
    if (best_id == LLAMA_TOKEN_NULL) {
        return LLAMA_TOKEN_NULL;
    }
    if (p_out != nullptr) {
        *p_out = best_p;
    }
    return best_id;
}
