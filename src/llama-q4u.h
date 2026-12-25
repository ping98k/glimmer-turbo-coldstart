#pragma once

// Conversion of uniform Q4_K tensors to GGML_TYPE_Q4_U (layout: see ggml.h) while a model is loaded.

#include "ggml.h"

#include <cstdint>
#include <cstring>

static constexpr size_t  Q4K_BLOCK_SIZE = 144; // u16 d, u16 dmin, u8 scales[12], u8 q[128]
static constexpr size_t  Q4U_BLOCK_SIZE = 133; // 128 bytes in xq, 4 in xd, 1 in xm
static constexpr int64_t Q4U_GROUP_ROWS = 16;

// true if all 8 scales are 1 and all 8 mins are equal
static inline bool q4u_is_uniform(const uint8_t * block) {
    constexpr uint32_t all = 0x01010101u;
    const uint8_t * s = block + 4;
    const uint32_t  m = s[4] & 63;
    uint32_t v[3];
    memcpy(v, s, sizeof(v));
    return v[0] == all && v[1] == all*((m >> 4) << 6 | m) && v[2] == all*((m & 15) << 4 | 1);
}

// converts one group of 16 rows with nu blocks each, data points to the first row, xq, xd and xm to the parts of the group
// returns false if a block is not uniform
static inline bool q4u_from_q4k(const uint8_t * data, int64_t nu, uint32_t * xq, uint32_t * xd, uint8_t * xm) {
    bool ok = true;
    for (int64_t u = 0; u < nu; ++u) {
        for (int64_t r = 0; r < 8; ++r) {
            const uint8_t * a = data + (r*nu       + u)*Q4K_BLOCK_SIZE;
            const uint8_t * b = data + ((r + 8)*nu + u)*Q4K_BLOCK_SIZE;
            ok = ok && q4u_is_uniform(a) && q4u_is_uniform(b);
            memcpy(&xd[u*16 + r],     a, 4);
            memcpy(&xd[u*16 + r + 8], b, 4);
            xm[u*16 + r]     = a[8] & 63;
            xm[u*16 + r + 8] = b[8] & 63;
            for (int64_t j = 0; j < 4; ++j) {
                uint32_t qa[8];
                uint32_t qb[8];
                memcpy(qa, a + 16 + 32*j, 32);
                memcpy(qb, b + 16 + 32*j, 32);
                uint32_t * x = xq + (u*128 + j*32 + r*4)*4;
                for (int t = 0; t < 4; ++t) {
                    x[t*4 + 0] = qa[t]     ^ 0x88888888u;
                    x[t*4 + 1] = qb[t]     ^ 0x88888888u;
                    x[t*4 + 2] = qa[t + 4] ^ 0x88888888u;
                    x[t*4 + 3] = qb[t + 4] ^ 0x88888888u;
                }
            }
        }
    }
    return ok;
}
