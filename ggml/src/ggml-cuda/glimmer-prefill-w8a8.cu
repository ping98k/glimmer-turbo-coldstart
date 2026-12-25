// Q4_U -> WHT-256 INT8 cuBLAS prefill for RTX 3090 (sm_86).
//
// One-pass, register-resident slice (V6-2).  Tried first from u4_run()
// (see u4.cu:572) and declines (returns false) for anything the legacy
// u4_mul_mat / u4_mul_mat_s8 path handles better or differently:
// source-supplied activations, LoRA, partial-unit plans, ncol below
// GLIMMER_PREFILL_W8A8_MIN_M (default 768, 0 disables), non-contiguous /
// non-F32 activations, K > 24576, or scratch that does not fit
// GLIMMER_PREFILL_W8A8_BUDGET_MB (default 512) with >= 1,024 MiB free
// VRAM to spare.  Declining is always safe: u4_run() then falls through
// unchanged, so a 1M-context decode can never OOM on this scratch.
//
// Layout facts, verified against the code (not against a design doc):
//   * u4.cu:12-15, u4-kernels.cuh:317-321 -- a Q4_U weight is three planes:
//       xq: tiles*nu*2048 bytes, xd: tiles*nu*64 bytes (one half2 {d, dmin}
//           per row), xm: tiles*nu*16 bytes (one uint8 m per row),
//           tiles = N/16, nu = K/256.  One (tile, unit) xq plane is
//           therefore exactly 2048 B = 512 uint32_t words.
//   * u4.cu:22-24 -- the stored nibble s decodes as q = s ^ 8 and the
//     dequantised value is d*q - dmin*m.  llama-q4u.h:64-66 XORs each
//     nibble with 8 on packing, which is the same statement.
//     Word index within a (tile, unit) plane for value k of row r:
//       (k>>6)*128 + ((r&7)<<4) + (((k>>2)&3)<<2) + (r>>3) + (((k>>4)&1)<<2),
//     byte k&3, nibble bit (k>>5)&1.  The weight kernel below inverts this
//     directly: lane l holds values 8*l..8*l+7, so j = lane>>3,
//     part = (lane>>1)&1, hi = (lane>>2)&1, tbase = (lane<<1)&3, and the
//     two words at g0 / g0+4 (t = tbase, tbase+1) cover e=0..3 / 4..7.
//     This mapping was checked exhaustively on CPU over all
//     r=0..15, lane=0..31, e=0..7 against glimmer_dequant_q4u_value.
//   * u4.cu:698-721 (ggml_cuda_u4_make_plan) -- for plan.swiglu, mats[0]
//     is the gate and mats[1] is the up projection, both added with the
//     GLU tensor as dst, so mats.dst[0] == mats.dst[1] and
//     mats.tiles[0] == mats.tiles[1].  The combined GEMM materialises
//     gate rows [0, N0) and up rows [N0, N0+N1) in one W_i8 buffer and
//     the fused epilogue pairs row n with row n+N0, reproducing
//     silu(gate)*up with one cuBLAS call and one dst write per tile.
//   * mm.cu:234-248 -- cuBLAS mul_mat convention reused here: OP_T on a
//     row-major [K, N] weight, OP_N on a row-major [K, M] activation,
//     m = N, n = M, k = K, lda = ldb = K, ldc = N.
//
// Both quantised operands are rotated by the same orthogonal WHT-256
// (sign diagonal followed by the unnormalised Hadamard butterfly,
// scaled by 1/16), so (R w) . (R x) = w . x and the INT8 GEMM result
// only needs the per-row / per-token scales in the epilogue.  Each
// kernel reads its global input exactly once into registers
// (kRotatedWords = 3 units per warp, 32 warps = 1024 threads, capacity
// 24,576 values/row), runs one block absmax reduction, and writes INT8
// with uint2 stores.  There is no shared s_q and no second global read.

#include "u4.cuh"
#include "u4-kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <cublasLt.h>

// ---------------------------------------------------------------------------
// WHT-256 rotation
// ---------------------------------------------------------------------------

// 8 words x 32 bits = one sign per element of a 256-value unit.
// __constant__: a host-only `static constexpr` array is not visible from
// device code (nvcc: "identifier ... is undefined in device code").
__constant__ const uint32_t kRotationSigns[8] = {
    0x59bf832bu, 0xd2bdb308u, 0x6525a969u, 0xa2fdd3fcu,
    0xdedfdf38u, 0xffb8d123u, 0x3dee1c54u, 0x6b38fbd8u,
};

// 8-bit sign pattern for lane l: values 8*l .. 8*l+7 are bits of one byte
// of kRotationSigns.
static __device__ __forceinline__ uint32_t glimmer_wht_lane_signs(const int lane) {
    return (kRotationSigns[lane >> 2] >> ((lane & 3) * 8)) & 0xFFu;
}

// Inline PTX shuffle: __shfl_xor_sync compiles to an outlined warp-sync
// helper call on sm_86 with CUDA 13, which serializes the butterfly chain.
static __device__ __forceinline__ float glimmer_shfl_xor(const float v, const int m) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(m));
    return r;
}

// One warp transforms one 256-value unit.  Lane l holds the 8 contiguous
// values 8*l .. 8*l+7.  The sign flip is part of the rotation, so callers
// load raw dequantised / F32 values.  Local butterflies h = 1, 2, 4 combine
// inside the lane's chunk; shfl_xor butterflies m = 1, 2, 4, 8, 16
// combine whole chunks across lanes; the final *0.0625f (= 1/sqrt(256))
// makes the transform orthogonal.
static __device__ __forceinline__ void fwht256_warp(float (&v)[8], const uint32_t sign_mask) {
    const int lane = threadIdx.x & 31;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t flip = ((sign_mask >> i) & 1u) << 31;
        v[i] = __uint_as_float(__float_as_uint(v[i]) ^ flip);
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & h) == 0) {
                const float a = v[i];
                const float b = v[i + h];
                v[i]     = a + b;
                v[i + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const uint32_t sbit = (lane & m) ? 0x80000000u : 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = glimmer_shfl_xor(v[i], m);
            v[i] += __uint_as_float(__float_as_uint(other) ^ sbit);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= 0.0625f;
    }
}

static __device__ __forceinline__ float glimmer_warp_amax(const float x) {
    float a = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, glimmer_shfl_xor(a, o));
    }
    return a;
}

static __device__ __forceinline__ uint32_t glimmer_pack_i8x4(const int * q) {
    return ((uint32_t) (q[0] & 0xFF)) | ((uint32_t) (q[1] & 0xFF) << 8) |
           ((uint32_t) (q[2] & 0xFF) << 16) | ((uint32_t) (q[3] & 0xFF) << 24);
}

// ---------------------------------------------------------------------------
// Kernel 1: one-pass Q4_U -> WHT-256 -> INT8, one CTA per output row.
// Grid: dim3(N) -- blockIdx.x is the output row.  NWARPS warps, WORDS
// units per warp (chosen by nu to keep occupancy high on short rows).
// Inactive unit slots load the last valid unit so the transform has no
// divergent branch; their peak matches a valid unit and their store is
// skipped.  One global read of w, one block absmax reduction, one
// uint2-store write of row-major W_i8[N, K] at row_offset + row.
// ---------------------------------------------------------------------------

template <int NWARPS, int WORDS>
__global__ void __launch_bounds__(NWARPS * 32)
dequantise_q4u_row_to_i8_wht256_kernel(
        const char * __restrict__ w, const int tiles, const int nu, const int K,
        int8_t * __restrict__ W_i8, float * __restrict__ w_row_scale, const int row_offset) {
    const int row   = blockIdx.x;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int tile  = row >> 4;
    const int rr    = row & 15;
    const int rlo   = rr & 7;
    const int rhalf = rr >> 3;

    const int64_t size = (int64_t) tiles * nu * 16;
    const half2   * xd = (const half2   *) (w + size * 128) + (int64_t) tile * nu * 16;
    const uint8_t * xm = (const uint8_t *) (w + size * 132) + (int64_t) tile * nu * 16;
    const uint32_t * xq = (const uint32_t *) w;

    const int j = lane >> 3, part = (lane >> 1) & 1, hi = (lane >> 2) & 1;
    const int tbase = (lane << 1) & 3;
    const uint32_t sign_mask = glimmer_wht_lane_signs(lane);

    float v[WORDS][8];
    int   u_of[WORDS];
    float peak = 0.0f;

#pragma unroll
    for (int it = 0; it < WORDS; ++it) {
        const int u_raw = warp + NWARPS * it;
        const int u = u_raw < nu ? u_raw : nu - 1;
        u_of[it] = u_raw;
        const half2 dm = xd[(int64_t) u * 16 + rr];
        const float d = __low2float(dm);
        const float dmin = __high2float(dm);
        const float bias = -dmin * (float) xm[(int64_t) u * 16 + rr];
        const int64_t g0 = ((int64_t) (tile * nu + u)) * 512 + (int64_t) j * 128 +
                           (rlo << 4) + (tbase << 2) + rhalf + (part << 1);
        const uint32_t w0 = __ldg(xq + g0);      // k = 8*lane + 0..3, t = tbase
        const uint32_t w1 = __ldg(xq + g0 + 4);  // k = 8*lane + 4..7, t = tbase + 1
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t word = (e < 4) ? w0 : w1;
            const int byte = e & 3;
            const uint32_t nib = ((word >> (8 * byte + 4 * hi)) & 0xFu) ^ 8u;
            v[it][e] = fmaf(d, (float) nib, bias);
        }
        fwht256_warp(v[it], sign_mask);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            peak = fmaxf(peak, fabsf(v[it][e]));
        }
    }

    // ONE block absmax reduction: NWARPS warp peaks -> shared -> every warp.
    __shared__ float s_warp_peak[NWARPS];
    __shared__ float s_peak;
    peak = glimmer_warp_amax(peak);
    if (lane == 0) {
        s_warp_peak[warp] = peak;
    }
    __syncthreads();
    float p = lane < NWARPS ? s_warp_peak[lane] : 0.0f;
    p = glimmer_warp_amax(p);
    if (warp == 0 && lane == 0) {
        s_peak = p;
        w_row_scale[row_offset + row] = p / 127.0f;
    }
    __syncthreads();
    const float iscale = s_peak > 0.0f ? 127.0f / s_peak : 0.0f;

#pragma unroll
    for (int it = 0; it < WORDS; ++it) {
        const int u = u_of[it];
        if (u < nu) {
            int q[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                q[e] = (int) fminf(127.0f, fmaxf(-127.0f, rintf(v[it][e] * iscale)));
            }
            // row-major W_i8[N, K]; K % 256 == 0 and 8*lane are 8-byte
            // aligned, so one uint2 store covers the lane's 8 values.
            ((uint2 *) (W_i8 + (int64_t) (row_offset + row) * K +
                        (int64_t) u * 256 + 8 * lane))[0] =
                make_uint2(glimmer_pack_i8x4(q), glimmer_pack_i8x4(q + 4));
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: one-pass activation -> WHT-256 -> INT8, one CTA per token.
// Grid: dim3(M); same NWARPS / WORDS templating as the weight kernel.
// The input is read exactly once (two float4 for F32, one uint4 for BF16),
// rotated, reduced once at block level, and written as uint2 stores to
// row-major X_i8[M, K] plus x_tok_scale[M].  Only <false> (F32) is
// instantiated: ggml_cuda_u4_supported requires x->type == GGML_TYPE_F32
// and the host below enforces the same before launching.
// ---------------------------------------------------------------------------

template <bool IS_BF16, int NWARPS, int WORDS>
__global__ void __launch_bounds__(NWARPS * 32)
quantise_act_row_to_i8_wht256_kernel(
        const void * __restrict__ x, const int64_t stride_elems, const int K, const int nu,
        int8_t * __restrict__ X_i8, float * __restrict__ x_tok_scale) {
    const int token = blockIdx.x;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const uint32_t sign_mask = glimmer_wht_lane_signs(lane);

    float v[WORDS][8];
    int   u_of[WORDS];
    float peak = 0.0f;

#pragma unroll
    for (int it = 0; it < WORDS; ++it) {
        const int u_raw = warp + NWARPS * it;
        const int u = u_raw < nu ? u_raw : nu - 1;
        u_of[it] = u_raw;
        const int64_t off = (int64_t) token * stride_elems + (int64_t) u * 256 + 8 * lane;
        if constexpr (!IS_BF16) {
            const float * src = (const float *) x + off;
            const float4 a = *(const float4 *) src;
            const float4 b = *(const float4 *) (src + 4);
            v[it][0] = a.x; v[it][1] = a.y; v[it][2] = a.z; v[it][3] = a.w;
            v[it][4] = b.x; v[it][5] = b.y; v[it][6] = b.z; v[it][7] = b.w;
        } else {
            const uint4 raw = *(const uint4 *) ((const __nv_bfloat16 *) x + off); // 8 bf16 = 16 B
            const uint32_t w[4] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t bits = ((e & 1) ? (w[e >> 1] >> 16) : w[e >> 1]) & 0xFFFFu;
                v[it][e] = __uint_as_float(bits << 16); // exact bf16 -> f32
            }
        }
        fwht256_warp(v[it], sign_mask);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            peak = fmaxf(peak, fabsf(v[it][e]));
        }
    }

    __shared__ float s_warp_peak[NWARPS];
    __shared__ float s_peak;
    peak = glimmer_warp_amax(peak);
    if (lane == 0) {
        s_warp_peak[warp] = peak;
    }
    __syncthreads();
    float p = lane < NWARPS ? s_warp_peak[lane] : 0.0f;
    p = glimmer_warp_amax(p);
    if (warp == 0 && lane == 0) {
        s_peak = p;
        x_tok_scale[token] = p / 127.0f;
    }
    __syncthreads();
    const float iscale = s_peak > 0.0f ? 127.0f / s_peak : 0.0f;

#pragma unroll
    for (int it = 0; it < WORDS; ++it) {
        const int u = u_of[it];
        if (u < nu) {
            int q[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                q[e] = (int) fminf(127.0f, fmaxf(-127.0f, rintf(v[it][e] * iscale)));
            }
            ((uint2 *) (X_i8 + (int64_t) token * K + (int64_t) u * 256 + 8 * lane))[0] =
                make_uint2(glimmer_pack_i8x4(q), glimmer_pack_i8x4(q + 4));
        }
    }
}

// Shared-memory transpose variant: one warp handles 4 units at a time, so
// the 32-point cross-lane transform runs in registers instead of 40 warp
// shuffles per unit (the shuffle pipe is the bottleneck on RTX 3090).
// Layout per warp: wsmem[unit_slot][c][lane] with 36-float stride (bank
// conflict free for 128-bit column loads).  After the transform the same
// region stages the row-major INT8 bytes for coalesced uint2 stores.
static constexpr int kTUnitsPerWarp = 4;
static constexpr int kTColStride    = 36;
static constexpr int kTSlotFloats   = 8 * kTColStride;      // 288 floats
static constexpr int kTWarpFloats   = 4 * kTSlotFloats;     // 1152 floats = 4608 B
static constexpr int kTOutUnitBytes = 264;                  // 256 data + 8 pad
// XOR-swizzled layout [lane][slot][c] in exactly 1024 floats (4096 B) per
// warp: 8 vectorized STS.128 on store and 32 bank-conflict-free scalar
// loads on read.  NWARPS=8 uses 32,768 B dynamic shared, so 3 CTAs fit
// per SM (24 warps vs 16 with the 36-float-stride layout).
static constexpr int kTXorWarpFloats = 1024;

template <int NWARPS, bool COMPACT>
__global__ void __launch_bounds__(NWARPS * 32)
dequantise_q4u_row_to_i8_wht256_t_kernel(
        const char * __restrict__ w, const int tiles, const int nu, const int K,
        int8_t * __restrict__ W_i8, float * __restrict__ w_row_scale, const int row_offset) {
    extern __shared__ __align__(16) float smem[];
    const int row   = blockIdx.x;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int tile  = row >> 4;
    const int rr    = row & 15;
    const int rlo   = rr & 7;
    const int rhalf = rr >> 3;

    const int64_t size = (int64_t) tiles * nu * 16;
    const half2   * xd = (const half2   *) (w + size * 128) + (int64_t) tile * nu * 16;
    const uint8_t * xm = (const uint8_t *) (w + size * 132) + (int64_t) tile * nu * 16;
    const uint32_t * xq = (const uint32_t *) w;

    const int j = lane >> 3, part = (lane >> 1) & 1, hi = (lane >> 2) & 1;
    const int tbase = (lane << 1) & 3;
    const uint32_t sign_mask = glimmer_wht_lane_signs(lane);

    float * wsmem = smem + warp * (COMPACT ? kTXorWarpFloats : kTWarpFloats);
    const int u_base = warp * kTUnitsPerWarp;

#pragma unroll
    for (int s = 0; s < kTUnitsPerWarp; ++s) {
        const int u_raw = u_base + s;
        const bool valid = u_raw < nu;
        const int u = valid ? u_raw : 0;
        float v[8];
        if (valid) {
            const half2 dm = xd[(int64_t) u * 16 + rr];
            const float d = __low2float(dm);
            const float dmin = __high2float(dm);
            const float bias = -dmin * (float) xm[(int64_t) u * 16 + rr];
            const int64_t g0 = ((int64_t) (tile * nu + u)) * 512 + (int64_t) j * 128 +
                               (rlo << 4) + (tbase << 2) + rhalf + (part << 1);
            const uint32_t w0 = __ldg(xq + g0);
            const uint32_t w1 = __ldg(xq + g0 + 4);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t word = (e < 4) ? w0 : w1;
                const int byte = e & 3;
                const uint32_t nib = ((word >> (8 * byte + 4 * hi)) & 0xFu) ^ 8u;
                v[e] = fmaf(d, (float) nib, bias);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = 0.0f;
            }
        }
        // 8-point local WHT over the low 3 bits of k.
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t flip = ((sign_mask >> i) & 1u) << 31;
            v[i] = __uint_as_float(__float_as_uint(v[i]) ^ flip);
        }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i & h) == 0) {
                    const float a = v[i];
                    const float b = v[i + h];
                    v[i]     = a + b;
                    v[i + h] = a - b;
                }
            }
        }
        if constexpr (COMPACT) {
            const int l7 = lane & 7;
            float * base = wsmem + lane * 32;
            float4 * c0 = (float4 *) (base + (((s * 2 + 0) ^ l7) * 4));
            float4 * c1 = (float4 *) (base + (((s * 2 + 1) ^ l7) * 4));
            *c0 = make_float4(v[0], v[1], v[2], v[3]);
            *c1 = make_float4(v[4], v[5], v[6], v[7]);
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                wsmem[s * kTSlotFloats + c * kTColStride + lane] = v[c];
            }
        }
    }
    __syncwarp();

    // Each group of 8 lanes owns one unit column c; load 32 values (all 32
    // original lanes) into registers and run the 32-point WHT locally.
    const int gslot = lane >> 3;       // 0..3
    const int gc    = lane & 7;        // 0..7
    float r[32];
    if constexpr (COMPACT) {
        const int ch = gslot * 2 + (gc >> 2);
        const int e  = gc & 3;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            r[k] = wsmem[k * 32 + ((ch ^ (k & 7)) * 4) + e];
        }
    } else {
        const float * col = wsmem + gslot * kTSlotFloats + gc * kTColStride;
#pragma unroll
        for (int k = 0; k < 32; k += 4) {
            const float4 t = *(const float4 *) (col + k);
            r[k + 0] = t.x; r[k + 1] = t.y; r[k + 2] = t.z; r[k + 3] = t.w;
        }
    }
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            if ((i & h) == 0) {
                const float a = r[i];
                const float b = r[i + h];
                r[i]     = a + b;
                r[i + h] = b - a;
            }
        }
    }
    float peak = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        peak = fmaxf(peak, fabsf(r[k]));
    }
    __syncwarp(); // all column loads done before reusing wsmem for output bytes

    __shared__ float s_warp_peak[NWARPS];
    __shared__ float s_peak;
    peak = glimmer_warp_amax(peak);
    if (lane == 0) {
        s_warp_peak[warp] = peak;
    }
    __syncthreads();
    float p = lane < NWARPS ? s_warp_peak[lane] : 0.0f;
    p = glimmer_warp_amax(p);
    if (warp == 0 && lane == 0) {
        s_peak = p;
        w_row_scale[row_offset + row] = p * (0.0625f / 127.0f);
    }
    __syncthreads();
    const float iscale = s_peak > 0.0f ? 127.0f / s_peak : 0.0f; // fuses the 1/16 WHT scale

    uint8_t * bsmem = (uint8_t *) wsmem;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        // |r[k] * iscale| <= 127 by construction, so rounding alone stays in int8.
        const int q = __float2int_rn(r[k] * iscale);
        bsmem[gslot * kTOutUnitBytes + k * 8 + gc] = (uint8_t) (int8_t) q;
    }
    __syncwarp();

    int8_t * dst_row = W_i8 + (int64_t) (row_offset + row) * K;
#pragma unroll
    for (int s = 0; s < kTUnitsPerWarp; ++s) {
        const int us = u_base + s;
        if (us < nu) {
            const uint2 val = *(const uint2 *) (bsmem + s * kTOutUnitBytes + lane * 8);
            ((uint2 *) (dst_row + (int64_t) us * 256 + 8 * lane))[0] = val;
        }
    }
}

template <int NWARPS, bool COMPACT>
static void glimmer_launch_dequant_t(const char * w, const int tiles, const int nu, const int K,
                                     int8_t * W_i8, float * w_row_scale, const int row_offset,
                                     const int N, const cudaStream_t stream) {
    constexpr int warp_f = COMPACT ? kTXorWarpFloats : kTWarpFloats;
    constexpr int shmem = NWARPS * warp_f * (int) sizeof(float);
    static const bool init = [] {
        CUDA_CHECK(cudaFuncSetAttribute(dequantise_q4u_row_to_i8_wht256_t_kernel<NWARPS, COMPACT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        NWARPS * (COMPACT ? kTXorWarpFloats : kTWarpFloats) * (int) sizeof(float)));
        return true;
    }();
    (void) init;
    dequantise_q4u_row_to_i8_wht256_t_kernel<NWARPS, COMPACT>
        <<<dim3((unsigned) N), NWARPS * 32, shmem, stream>>>(
            w, tiles, nu, K, W_i8, w_row_scale, row_offset);
    CUDA_CHECK(cudaGetLastError());
}

// Paired-row (rlo, rlo+8) coalesced LDG.E.64 Q4_U -> WHT-256 -> INT8 kernel.
// One CTA processes two output rows sharing the exact same 64-byte xq segments:
// lane l loads uint2(word_row0, word_row1) with 100% cache-sector utilization
// (zero stride-2 holes), applies the bit-exact sign-matched 8-pt x 32-pt WHT
// over bits {5,1,0} x {7,6,4,3,2}, and writes both INT8 rows with uint2 stores.
template <int NWARPS, bool COMPACT>
__global__ void __launch_bounds__(NWARPS * 32)
dequantise_q4u_pair_to_i8_wht256_kernel(
        const char * __restrict__ w, const int tiles, const int nu_total, const int K_slice,
        int8_t * __restrict__ W_i8, float * __restrict__ w_row_scale,
        const int row_offset, const int tile_offset, const int u_offset, const int nu_slice) {
    extern __shared__ __align__(16) float smem[];
    const int pair_idx = blockIdx.x;
    const int tile_loc = pair_idx >> 3;
    const int tile     = tile_offset + tile_loc;
    const int rlo      = pair_idx & 7;
    const int row0_loc = (tile_loc << 4) + rlo;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;

    const int64_t size = (int64_t) tiles * nu_total * 16;
    const half2   * xd = (const half2   *) (w + size * 128) + (int64_t) tile * nu_total * 16;
    const uint8_t * xm = (const uint8_t *) (w + size * 132) + (int64_t) tile * nu_total * 16;
    const uint32_t * xq = (const uint32_t *) w;

    const int j    = lane >> 3;         // bits 7,6 of k
    const int sub  = lane & 7;
    const int t    = sub >> 1;          // bits 3,2 of k
    const int part = sub & 1;           // bit 4 of k
    const int lane5 = (j << 3) | (part << 2) | t; // 0..31 in (7,6,4,3,2) order
    const int bit_off = (part << 4) | (t << 2);
    const uint32_t sign_mask = ((kRotationSigns[(j << 1) + 0] >> bit_off) & 0xFu) |
                               (((kRotationSigns[(j << 1) + 1] >> bit_off) & 0xFu) << 4);

    float * wsmem = smem + warp * (COMPACT ? kTXorWarpFloats : kTWarpFloats);
    const int u_base = warp * kTUnitsPerWarp;

    __shared__ float s_warp_peak[NWARPS];
    __shared__ float s_peak;

#pragma unroll 1
    for (int rhalf = 0; rhalf < 2; ++rhalf) {
        const int rr      = rlo + (rhalf << 3);
        const int row_dst = row_offset + row0_loc + (rhalf << 3);

#pragma unroll
        for (int s = 0; s < kTUnitsPerWarp; ++s) {
            const int u_raw = u_base + s;
            const bool valid = u_raw < nu_slice;
            float v[8];
            if (valid) {
                const int u_src = u_offset + u_raw;
                const int64_t uoff = (int64_t) u_src * 16 + rr;
                const half2 dm = __ldg(&xd[uoff]);
                const float d    = __low2float(dm);
                const float bias = -__high2float(dm) * (float) __ldg(&xm[uoff]);
                const int64_t g0 = ((int64_t) (tile * nu_total + u_src)) * 512 + (int64_t) j * 128 +
                                   (rlo << 4) + (sub << 1) + rhalf;
                const uint32_t word = __ldg(xq + g0);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int hi   = c >> 2;
                    const int byte = c & 3;
                    const uint32_t nib = ((word >> (8 * byte + 4 * hi)) & 0xFu) ^ 8u;
                    v[c] = fmaf(d, (float) nib, bias);
                }
            } else {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    v[c] = 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t flip = ((sign_mask >> i) & 1u) << 31;
                v[i] = __uint_as_float(__float_as_uint(v[i]) ^ flip);
            }
            // 8-pt local WHT over c (bits 5,1,0): h=1,2 use a-b, h=4 (bit 5) uses b-a
#pragma unroll
            for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if ((i & h) == 0) {
                        const float a = v[i];
                        const float b = v[i + h];
                        v[i]     = a + b;
                        v[i + h] = (h < 4) ? (a - b) : (b - a);
                    }
                }
            }
            if constexpr (COMPACT) {
                const int l7 = lane5 & 7;
                float * base = wsmem + lane5 * 32;
                float4 * c0 = (float4 *) (base + (((s * 2 + 0) ^ l7) * 4));
                float4 * c1 = (float4 *) (base + (((s * 2 + 1) ^ l7) * 4));
                *c0 = make_float4(v[0], v[1], v[2], v[3]);
                *c1 = make_float4(v[4], v[5], v[6], v[7]);
            } else {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    wsmem[s * kTSlotFloats + c * kTColStride + lane5] = v[c];
                }
            }
        }
        __syncwarp();

        const int gslot = lane >> 3;       // 0..3
        const int gc    = lane & 7;        // 0..7 -> (hi<<2)|byte
        float r[32];
        if constexpr (COMPACT) {
            const int ch = gslot * 2 + (gc >> 2);
            const int e  = gc & 3;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                r[k] = wsmem[k * 32 + ((ch ^ (k & 7)) * 4) + e];
            }
        } else {
            const float * col = wsmem + gslot * kTSlotFloats + gc * kTColStride;
#pragma unroll
            for (int k = 0; k < 32; k += 4) {
                const float4 tv = *(const float4 *) (col + k);
                r[k + 0] = tv.x; r[k + 1] = tv.y; r[k + 2] = tv.z; r[k + 3] = tv.w;
            }
        }
        // 32-pt WHT over lane5 (bits 7,6,4,3,2): h=1 (bit 2) uses a-b, h>=2 (bits 3,4,6,7) use b-a
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                if ((i & h) == 0) {
                    const float a = r[i];
                    const float b = r[i + h];
                    r[i]     = a + b;
                    r[i + h] = (h == 1) ? (a - b) : (b - a);
                }
            }
        }
        float peak = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            peak = fmaxf(peak, fabsf(r[k]));
        }
        __syncwarp();

        peak = glimmer_warp_amax(peak);
        if (lane == 0) {
            s_warp_peak[warp] = peak;
        }
        __syncthreads();
        float p = lane < NWARPS ? s_warp_peak[lane] : 0.0f;
        p = glimmer_warp_amax(p);
        if (warp == 0 && lane == 0) {
            s_peak = p;
            w_row_scale[row_dst] = p * (0.0625f / 127.0f);
        }
        __syncthreads();
        const float iscale = s_peak > 0.0f ? 127.0f / s_peak : 0.0f;

        // Pack 4 contiguous bytes (gc & 3 = 0..3) into one uint32_t via warp shuffles ->
        // ZERO STS.U8 bank conflicts and 4x fewer shared-memory stores!
        uint32_t * w32smem = (uint32_t *) ((uint8_t *) wsmem + gslot * kTOutUnitBytes);
        const int gc_hi_w = (gc & 4) << 1; // 0 or 8 (in uint32 words)
#pragma unroll
        for (int l5 = 0; l5 < 32; ++l5) {
            const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(r[l5] * iscale);
            const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
            const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
            const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
            if ((lane & 3) == 0) {
                const int w_out = ((l5 & 0x18) << 1) | gc_hi_w | (l5 & 7);
                w32smem[w_out] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
        __syncwarp();

        uint8_t * bsmem = (uint8_t *) wsmem;
        int8_t * dst_row = W_i8 + (int64_t) row_dst * K_slice;
#pragma unroll
        for (int s = 0; s < kTUnitsPerWarp; ++s) {
            const int us = u_base + s;
            if (us < nu_slice) {
                const uint2 val = *(const uint2 *) (bsmem + s * kTOutUnitBytes + lane * 8);
                ((uint2 *) (dst_row + (int64_t) us * 256 + 8 * lane))[0] = val;
            }
        }
        __syncthreads();
    }
}

template <int NWARPS, bool COMPACT>
static void glimmer_launch_dequant_pair(const char * w, const int tiles, const int nu_total, const int K_slice,
                                        int8_t * W_i8, float * w_row_scale, const int row_offset,
                                        const int tile_offset, const int N, const cudaStream_t stream,
                                        const int u_offset = 0, const int nu_slice = -1) {
    const int nu_use = nu_slice > 0 ? nu_slice : nu_total;
    constexpr int warp_f = COMPACT ? kTXorWarpFloats : kTWarpFloats;
    constexpr int shmem = NWARPS * warp_f * (int) sizeof(float);
    static const bool init = [] {
        CUDA_CHECK(cudaFuncSetAttribute(dequantise_q4u_pair_to_i8_wht256_kernel<NWARPS, COMPACT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        NWARPS * (COMPACT ? kTXorWarpFloats : kTWarpFloats) * (int) sizeof(float)));
        return true;
    }();
    (void) init;
    dequantise_q4u_pair_to_i8_wht256_kernel<NWARPS, COMPACT>
        <<<dim3((unsigned) (N / 2)), NWARPS * 32, shmem, stream>>>(
            w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, tile_offset, u_offset, nu_use);
    CUDA_CHECK(cudaGetLastError());
}

static void glimmer_launch_dequant(const char * w, const int tiles, const int nu_total, const int K_slice,
                                   int8_t * W_i8, float * w_row_scale, const int row_offset,
                                   const int N, const cudaStream_t stream, const int tile_offset = 0,
                                   const int u_offset = 0, const int nu_slice = -1) {
    const int nu_use = nu_slice > 0 ? nu_slice : nu_total;
    static const bool use_pair = [] {
        const char * e = getenv("GLIMMER_W8A8_PAIR_DEQUANT");
        return e == nullptr || !e[0] || atoi(e) != 0;
    }();
    if ((use_pair || tile_offset > 0 || u_offset > 0 || nu_use != nu_total) && nu_use <= 80 && (N & 15) == 0) {
        if (nu_use <= 8) {
            glimmer_launch_dequant_pair<2, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, tile_offset, N, stream, u_offset, nu_use);
        } else if (nu_use <= 16) {
            glimmer_launch_dequant_pair<4, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, tile_offset, N, stream, u_offset, nu_use);
        } else if (nu_use <= 32) {
            glimmer_launch_dequant_pair<8, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, tile_offset, N, stream, u_offset, nu_use);
        } else if (nu_use <= 40) {
            glimmer_launch_dequant_pair<10, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, tile_offset, N, stream, u_offset, nu_use);
        } else if (nu_use <= 48) {
            glimmer_launch_dequant_pair<12, false>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, tile_offset, N, stream, u_offset, nu_use);
        } else if (nu_use <= 64) {
            glimmer_launch_dequant_pair<16, false>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, tile_offset, N, stream, u_offset, nu_use);
        } else {
            glimmer_launch_dequant_pair<20, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, tile_offset, N, stream, u_offset, nu_use);
        }
        return;
    }
    if (nu_total <= 8) {
        glimmer_launch_dequant_t<2, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, N, stream);
    } else if (nu_total <= 16) {
        glimmer_launch_dequant_t<4, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, N, stream);
    } else if (nu_total <= 32) {
        glimmer_launch_dequant_t<8, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, N, stream);
    } else if (nu_total <= 48) {
        glimmer_launch_dequant_t<12, false>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, N, stream);
    } else if (nu_total <= 64) {
        glimmer_launch_dequant_t<16, false>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, N, stream);
    } else if (nu_total <= 80) {
        glimmer_launch_dequant_t<20, true>(w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset, N, stream);
    } else {
        dequantise_q4u_row_to_i8_wht256_kernel<32, 3>
            <<<dim3((unsigned) N), 1024, 0, stream>>>(
                w, tiles, nu_total, K_slice, W_i8, w_row_scale, row_offset);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32)
quantise_act_row_to_i8_wht256_t_kernel(
        const void * __restrict__ x, const int64_t stride_elems, const int K, const int nu,
        int8_t * __restrict__ X_i8, float * __restrict__ x_tok_scale) {
    extern __shared__ __align__(16) float smem[];
    const int token = blockIdx.x;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const uint32_t sign_mask = glimmer_wht_lane_signs(lane);

    float * wsmem = smem + warp * kTWarpFloats;
    const int u_base = warp * kTUnitsPerWarp;

#pragma unroll
    for (int s = 0; s < kTUnitsPerWarp; ++s) {
        const int u_raw = u_base + s;
        const bool valid = u_raw < nu;
        const int u = valid ? u_raw : 0;
        float v[8];
        if (valid) {
            const float * src = (const float *) x + (int64_t) token * stride_elems +
                                (int64_t) u * 256 + 8 * lane;
            const float4 a = *(const float4 *) src;
            const float4 b = *(const float4 *) (src + 4);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
            v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t flip = ((sign_mask >> i) & 1u) << 31;
            v[i] = __uint_as_float(__float_as_uint(v[i]) ^ flip);
        }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i & h) == 0) {
                    const float a = v[i];
                    const float b = v[i + h];
                    v[i]     = a + b;
                    v[i + h] = a - b;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            wsmem[s * kTSlotFloats + c * kTColStride + lane] = v[c];
        }
    }
    __syncwarp();

    const int gslot = lane >> 3;
    const int gc    = lane & 7;
    const float * col = wsmem + gslot * kTSlotFloats + gc * kTColStride;
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k += 4) {
        const float4 t = *(const float4 *) (col + k);
        r[k + 0] = t.x; r[k + 1] = t.y; r[k + 2] = t.z; r[k + 3] = t.w;
    }
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            if ((i & h) == 0) {
                const float a = r[i];
                const float b = r[i + h];
                r[i]     = a + b;
                r[i + h] = b - a;
            }
        }
    }
    float peak = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        peak = fmaxf(peak, fabsf(r[k]));
    }
    __syncwarp();

    __shared__ float s_warp_peak[NWARPS];
    __shared__ float s_peak;
    peak = glimmer_warp_amax(peak);
    if (lane == 0) {
        s_warp_peak[warp] = peak;
    }
    __syncthreads();
    float p = lane < NWARPS ? s_warp_peak[lane] : 0.0f;
    p = glimmer_warp_amax(p);
    if (warp == 0 && lane == 0) {
        s_peak = p;
        x_tok_scale[token] = p * (0.0625f / 127.0f);
    }
    __syncthreads();
    const float iscale = s_peak > 0.0f ? 127.0f / s_peak : 0.0f; // fuses the 1/16 WHT scale

    uint8_t * bsmem = (uint8_t *) wsmem;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        // |r[k] * iscale| <= 127 by construction, so rounding alone stays in int8.
        const int q = __float2int_rn(r[k] * iscale);
        bsmem[gslot * kTOutUnitBytes + k * 8 + gc] = (uint8_t) (int8_t) q;
    }
    __syncwarp();

    int8_t * dst_row = X_i8 + (int64_t) token * K;
#pragma unroll
    for (int s = 0; s < kTUnitsPerWarp; ++s) {
        const int us = u_base + s;
        if (us < nu) {
            const uint2 val = *(const uint2 *) (bsmem + s * kTOutUnitBytes + lane * 8);
            ((uint2 *) (dst_row + (int64_t) us * 256 + 8 * lane))[0] = val;
        }
    }
}

template <int NWARPS>
static void glimmer_launch_quantise_act_t(const void * x, const int64_t stride_elems, const int K,
                                          const int nu, const int M, int8_t * X_i8,
                                          float * x_tok_scale, const cudaStream_t stream) {
    constexpr int shmem = NWARPS * kTWarpFloats * (int) sizeof(float);
    static const bool init = [] {
        CUDA_CHECK(cudaFuncSetAttribute(quantise_act_row_to_i8_wht256_t_kernel<NWARPS>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        NWARPS * kTWarpFloats * (int) sizeof(float)));
        return true;
    }();
    (void) init;
    quantise_act_row_to_i8_wht256_t_kernel<NWARPS>
        <<<dim3((unsigned) M), NWARPS * 32, shmem, stream>>>(x, stride_elems, K, nu, X_i8, x_tok_scale);
    CUDA_CHECK(cudaGetLastError());
}

static void glimmer_launch_quantise_act(const void * x, const int64_t stride_elems, const int K,
                                        const int nu, const int M, int8_t * X_i8,
                                        float * x_tok_scale, const cudaStream_t stream) {
    if (nu <= 8) {
        glimmer_launch_quantise_act_t<2>(x, stride_elems, K, nu, M, X_i8, x_tok_scale, stream);
    } else if (nu <= 16) {
        glimmer_launch_quantise_act_t<4>(x, stride_elems, K, nu, M, X_i8, x_tok_scale, stream);
    } else if (nu <= 32) {
        glimmer_launch_quantise_act_t<8>(x, stride_elems, K, nu, M, X_i8, x_tok_scale, stream);
    } else if (nu <= 48) {
        glimmer_launch_quantise_act_t<12>(x, stride_elems, K, nu, M, X_i8, x_tok_scale, stream);
    } else if (nu <= 64) {
        glimmer_launch_quantise_act_t<16>(x, stride_elems, K, nu, M, X_i8, x_tok_scale, stream);
    } else if (nu <= 80) {
        glimmer_launch_quantise_act_t<20>(x, stride_elems, K, nu, M, X_i8, x_tok_scale, stream);
    } else {
        quantise_act_row_to_i8_wht256_kernel<false, 32, 3>
            <<<dim3((unsigned) M), 1024, 0, stream>>>(x, stride_elems, K, nu, X_i8, x_tok_scale);
        CUDA_CHECK(cudaGetLastError());
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: INT32 cuBLAS result -> F32 dst, single-matrix projections.
// C is column-major [N, tile_M] as cuBLAS leaves it (ldc = N), so a
// contiguous int4 run is four rows of one token; dst is row-major [N, M]
// with the same offset m*N + n, so the int4 load and float4 store line
// up.  Grid: dim3(ceil((N/4)/256), tile_M).  Block: 256 threads.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
epilogue_i32_to_f32_scaled_kernel(const int32_t * __restrict__ C,
                                  const float * __restrict__ w_scale,
                                  const float * __restrict__ x_scale,
                                  float * __restrict__ dst,
                                  const int N, const int m0, const bool accumulate = false) {
    const int n0 = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (n0 >= N) {
        return;
    }
    const int m_local = blockIdx.y;
    const int m = m0 + m_local;

    const int4 c = *(const int4 *) (C + (int64_t) m_local * N + n0);
    const float4 ws = *(const float4 *) (w_scale + n0);
    const float xs = x_scale[m];
    float4 val = make_float4((float) c.x * ws.x * xs, (float) c.y * ws.y * xs,
                             (float) c.z * ws.z * xs, (float) c.w * ws.w * xs);
    float4 * dst4 = (float4 *) (dst + (int64_t) m * N + n0);
    if (accumulate) {
        const float4 prev = *dst4;
        val.x += prev.x; val.y += prev.y; val.z += prev.z; val.w += prev.w;
    }
    *dst4 = val;
}

// Fused SwiGLU + WHT-256 + per-token INT8 activation quantize:
// Reads gate+up INT32 GEMM output C[Ntot, tile_M] directly, computes silu(g)*u
// in registers, applies WHT-256, and writes X_down_i8[tile_M, N0] + x_down_scale[tile_M]
// without ever writing or reading the 122-163 MiB F32 SwiGLU intermediate in HBM!
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32)
swiglu_i32_to_i8_wht256_t_kernel(
        const int32_t * __restrict__ C,
        const float * __restrict__ w_scale_gate,
        const float * __restrict__ w_scale_up,
        const float * __restrict__ x_scale,
        int8_t * __restrict__ X_out_i8,
        float * __restrict__ x_out_scale,
        const int N0, const int Ntot, const int nu_out, const int m0) {
    extern __shared__ __align__(16) float smem[];
    const int m_local = blockIdx.x;
    const int m       = m0 + m_local;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const uint32_t sign_mask = glimmer_wht_lane_signs(lane);
    const float xs = x_scale[m];

    float * wsmem = smem + warp * kTWarpFloats;
    const int u_base = warp * kTUnitsPerWarp;

#pragma unroll
    for (int s = 0; s < kTUnitsPerWarp; ++s) {
        const int u_raw = u_base + s;
        const bool valid = u_raw < nu_out;
        float v[8];
        if (valid) {
            const int col_off = u_raw * 256 + 8 * lane;
            const int64_t row_base = (int64_t) m_local * Ntot;
            const int4 cg0 = *(const int4 *) (C + row_base + col_off);
            const int4 cg1 = *(const int4 *) (C + row_base + col_off + 4);
            const int4 cu0 = *(const int4 *) (C + row_base + N0 + col_off);
            const int4 cu1 = *(const int4 *) (C + row_base + N0 + col_off + 4);
            const float4 sg0 = *(const float4 *) (w_scale_gate + col_off);
            const float4 sg1 = *(const float4 *) (w_scale_gate + col_off + 4);
            const float4 su0 = *(const float4 *) (w_scale_up + col_off);
            const float4 su1 = *(const float4 *) (w_scale_up + col_off + 4);
            auto swiglu = [&](const float g, const float u) -> float {
                return (g / (1.0f + __expf(-g))) * u;
            };
            v[0] = swiglu((float) cg0.x * sg0.x * xs, (float) cu0.x * su0.x * xs);
            v[1] = swiglu((float) cg0.y * sg0.y * xs, (float) cu0.y * su0.y * xs);
            v[2] = swiglu((float) cg0.z * sg0.z * xs, (float) cu0.z * su0.z * xs);
            v[3] = swiglu((float) cg0.w * sg0.w * xs, (float) cu0.w * su0.w * xs);
            v[4] = swiglu((float) cg1.x * sg1.x * xs, (float) cu1.x * su1.x * xs);
            v[5] = swiglu((float) cg1.y * sg1.y * xs, (float) cu1.y * su1.y * xs);
            v[6] = swiglu((float) cg1.z * sg1.z * xs, (float) cu1.z * su1.z * xs);
            v[7] = swiglu((float) cg1.w * sg1.w * xs, (float) cu1.w * su1.w * xs);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t flip = ((sign_mask >> i) & 1u) << 31;
            v[i] = __uint_as_float(__float_as_uint(v[i]) ^ flip);
        }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i & h) == 0) {
                    const float a = v[i];
                    const float b = v[i + h];
                    v[i]     = a + b;
                    v[i + h] = a - b;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            wsmem[s * kTSlotFloats + c * kTColStride + lane] = v[c];
        }
    }
    __syncwarp();

    const int gslot = lane >> 3;
    const int gc    = lane & 7;
    const float * col = wsmem + gslot * kTSlotFloats + gc * kTColStride;
    float r[32];
#pragma unroll
    for (int k = 0; k < 32; k += 4) {
        const float4 t = *(const float4 *) (col + k);
        r[k + 0] = t.x; r[k + 1] = t.y; r[k + 2] = t.z; r[k + 3] = t.w;
    }
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            if ((i & h) == 0) {
                const float a = r[i];
                const float b = r[i + h];
                r[i]     = a + b;
                r[i + h] = b - a;
            }
        }
    }
    float peak = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        peak = fmaxf(peak, fabsf(r[k]));
    }
    __syncwarp();

    __shared__ float s_warp_peak[NWARPS];
    __shared__ float s_peak;
    peak = glimmer_warp_amax(peak);
    if (lane == 0) {
        s_warp_peak[warp] = peak;
    }
    __syncthreads();
    float p = lane < NWARPS ? s_warp_peak[lane] : 0.0f;
    p = glimmer_warp_amax(p);
    if (warp == 0 && lane == 0) {
        s_peak = p;
        x_out_scale[m_local] = p * (0.0625f / 127.0f);
    }
    __syncthreads();
    const float iscale = s_peak > 0.0f ? 127.0f / s_peak : 0.0f;

    uint8_t * bsmem = (uint8_t *) wsmem;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const int q = __float2int_rn(r[k] * iscale);
        bsmem[gslot * kTOutUnitBytes + k * 8 + gc] = (uint8_t) (int8_t) q;
    }
    __syncwarp();

    int8_t * dst_row = X_out_i8 + (int64_t) m_local * N0;
#pragma unroll
    for (int s = 0; s < kTUnitsPerWarp; ++s) {
        const int us = u_base + s;
        if (us < nu_out) {
            const uint2 val = *(const uint2 *) (bsmem + s * kTOutUnitBytes + lane * 8);
            ((uint2 *) (dst_row + (int64_t) us * 256 + 8 * lane))[0] = val;
        }
    }
}

template <int NWARPS>
static void glimmer_launch_swiglu_i8_t(const int32_t * C, const float * w_scale_gate,
                                       const float * w_scale_up, const float * x_scale,
                                       int8_t * X_out_i8, float * x_out_scale,
                                       const int N0, const int Ntot, const int nu_out,
                                       const int tl, const int m0, const cudaStream_t stream) {
    constexpr int shmem = NWARPS * kTWarpFloats * (int) sizeof(float);
    static const bool init = [] {
        CUDA_CHECK(cudaFuncSetAttribute(swiglu_i32_to_i8_wht256_t_kernel<NWARPS>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        NWARPS * kTWarpFloats * (int) sizeof(float)));
        return true;
    }();
    (void) init;
    swiglu_i32_to_i8_wht256_t_kernel<NWARPS>
        <<<dim3((unsigned) tl), NWARPS * 32, shmem, stream>>>(
            C, w_scale_gate, w_scale_up, x_scale, X_out_i8, x_out_scale, N0, Ntot, nu_out, m0);
    CUDA_CHECK(cudaGetLastError());
}

static bool glimmer_launch_swiglu_i8(const int32_t * C, const float * w_scale_gate,
                                     const float * w_scale_up, const float * x_scale,
                                     int8_t * X_out_i8, float * x_out_scale,
                                     const int N0, const int Ntot, const int nu_out,
                                     const int tl, const int m0, const cudaStream_t stream) {
    if (nu_out <= 32) {
        glimmer_launch_swiglu_i8_t<8>(C, w_scale_gate, w_scale_up, x_scale, X_out_i8, x_out_scale, N0, Ntot, nu_out, tl, m0, stream);
        return true;
    } else if (nu_out <= 48) {
        glimmer_launch_swiglu_i8_t<12>(C, w_scale_gate, w_scale_up, x_scale, X_out_i8, x_out_scale, N0, Ntot, nu_out, tl, m0, stream);
        return true;
    } else if (nu_out <= 64) {
        glimmer_launch_swiglu_i8_t<16>(C, w_scale_gate, w_scale_up, x_scale, X_out_i8, x_out_scale, N0, Ntot, nu_out, tl, m0, stream);
        return true;
    } else if (nu_out <= 80) {
        glimmer_launch_swiglu_i8_t<20>(C, w_scale_gate, w_scale_up, x_scale, X_out_i8, x_out_scale, N0, Ntot, nu_out, tl, m0, stream);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Kernel 4: fused SwiGLU epilogue for the combined gate_up GEMM.
// C is column-major [Ntot, tile_M] (ldc = Ntot); gate rows are
// n in [0, N0), up rows are n in [N0, N0+N1), so one thread reads one
// int4 of gate and the matching int4 of up, applies silu(gate)*up with
// __expf, and writes the final dst once.  No int32->F32 intermediate,
// no separate SiLU temporary.  w_scale_gate / w_scale_up point at the
// gate / up slices of the combined w_row_scale buffer; dst is the GLU
// tensor, F32 row-major [N0, M] (dst_stride = N0).  Grid:
// dim3(ceil((N0/4)/256), tile_M).  Block: 256 threads.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
swiglu_i32_to_dst_kernel(const int32_t * __restrict__ C,
                         const float * __restrict__ w_scale_gate,
                         const float * __restrict__ w_scale_up,
                         const float * __restrict__ x_scale,
                         float * __restrict__ dst, const int N0, const int Ntot,
                         const int m0, const int dst_stride, const int dst_n_off = 0) {
    const int n0 = (blockIdx.x * 256 + threadIdx.x) * 4; // N0 % 4 == 0 (N % 16 == 0)
    if (n0 >= N0) {
        return;
    }
    const int m_local = blockIdx.y;
    const int m = m0 + m_local;

    const int4 cg = *(const int4 *) (C + (int64_t) m_local * Ntot + n0);
    const int4 cu = *(const int4 *) (C + (int64_t) m_local * Ntot + N0 + n0);
    const float4 sg = *(const float4 *) (w_scale_gate + n0);
    const float4 su = *(const float4 *) (w_scale_up + n0);
    const float xs = x_scale[m];

    auto swiglu = [&](const float g, const float u) -> float {
        return (g / (1.0f + __expf(-g))) * u;
    };
    *(float4 *) (dst + (int64_t) m * dst_stride + dst_n_off + n0) = make_float4(
        swiglu((float) cg.x * sg.x * xs, (float) cu.x * su.x * xs),
        swiglu((float) cg.y * sg.y * xs, (float) cu.y * su.y * xs),
        swiglu((float) cg.z * sg.z * xs, (float) cu.z * su.z * xs),
        swiglu((float) cg.w * sg.w * xs, (float) cu.w * su.w * xs));
}

// Fused multi-matrix epilogue: splits combined C_i32[Ntot, tile_M] into up to
// U4_MAX_MATS separate dst buffers in one launch (used for fused Q+K+V+Gate).
struct glimmer_multi_dst {
    float * dst[U4_MAX_MATS];
    int     off[U4_MAX_MATS + 1];
    int     n_mats;
};

__global__ void __launch_bounds__(256)
epilogue_i32_to_f32_multi_kernel(const int32_t * __restrict__ C,
                                 const float * __restrict__ w_scale,
                                 const float * __restrict__ x_scale,
                                 const glimmer_multi_dst md,
                                 const int Ntot, const int m0) {
    const int n0 = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (n0 >= Ntot) {
        return;
    }
    const int m_local = blockIdx.y;
    const int m = m0 + m_local;

    int mi = 0;
    while (mi + 1 < md.n_mats && n0 >= md.off[mi + 1]) {
        ++mi;
    }
    const int local_n = n0 - md.off[mi];
    const int local_N = md.off[mi + 1] - md.off[mi];

    const int4 c = *(const int4 *) (C + (int64_t) m_local * Ntot + n0);
    const float4 ws = *(const float4 *) (w_scale + n0);
    const float xs = x_scale[m];
    *(float4 *) (md.dst[mi] + (int64_t) m * local_N + local_n) =
        make_float4((float) c.x * ws.x * xs, (float) c.y * ws.y * xs,
                    (float) c.z * ws.z * xs, (float) c.w * ws.w * xs);
}

// Autotuned cuBLASLt INT8 matmul cache: probes top heuristic algorithms ONCE
// per (device, N, M, K) shape and caches the fastest verified sm_86 kernel.
struct glimmer_lt_cached_algo {
    cublasLtMatmulAlgo_t algo;
    bool valid = false;
};

static bool glimmer_lt_gemm_i8(ggml_backend_cuda_context & ctx,
                               const int N, const int M, const int K,
                               const int8_t * W_i8, const int8_t * X_i8, int32_t * C_i32,
                               void * ws, const size_t ws_bytes, const cudaStream_t stream) {
    static const bool use_lt = [] {
        const char * e = getenv("GLIMMER_W8A8_LT");
        return e != nullptr && e[0] && atoi(e) != 0;
    }();
    if (!use_lt) {
        return false;
    }
    cublasLtHandle_t lt = ctx.cublaslt_handle();
    if (!lt) {
        return false;
    }

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    auto cleanup = [&]() {
        if (c_desc)  cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc)  cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc)  cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    };

    const cublasOperation_t transA = CUBLAS_OP_T;
    const cublasOperation_t transB = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32I, N, M, N) != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
    }

    const uint64_t key = ((uint64_t) (uint32_t) ctx.device << 56) ^
                         ((uint64_t) (uint32_t) N << 36) ^
                         ((uint64_t) (uint32_t) M << 18) ^
                         (uint64_t) (uint32_t) K;
    static thread_local std::unordered_map<uint64_t, glimmer_lt_cached_algo> s_cache;
    auto it = s_cache.find(key);
    const int32_t alpha = 1, beta = 0;

    if (it == s_cache.end()) {
        glimmer_lt_cached_algo entry;
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            constexpr int kMaxAlgos = 12;
            cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
            int n_found = 0;
            if (cublasLtMatmulAlgoGetHeuristic(lt, op_desc, a_desc, b_desc, c_desc, c_desc,
                                               pref, kMaxAlgos, results, &n_found) == CUBLAS_STATUS_SUCCESS && n_found > 0) {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                const bool can_time = (n_found > 1) &&
                                      (cudaEventCreate(&ev0) == cudaSuccess) &&
                                      (cudaEventCreate(&ev1) == cudaSuccess);
                float best_ms = 1e30f;
                int best_idx = -1;
                for (int a = 0; a < n_found; ++a) {
                    if (results[a].state != CUBLAS_STATUS_SUCCESS || results[a].workspaceSize > ws_bytes) {
                        continue;
                    }
                    if (!can_time) {
                        best_idx = a;
                        break;
                    }
                    // 1 warmup + 2 timed runs on the live buffers
                    if (cublasLtMatmul(lt, op_desc, &alpha, W_i8, a_desc, X_i8, b_desc,
                                       &beta, C_i32, c_desc, C_i32, c_desc,
                                       &results[a].algo, ws, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    cudaEventRecord(ev0, stream);
                    bool ok_run = true;
                    for (int r = 0; r < 2; ++r) {
                        if (cublasLtMatmul(lt, op_desc, &alpha, W_i8, a_desc, X_i8, b_desc,
                                           &beta, C_i32, c_desc, C_i32, c_desc,
                                           &results[a].algo, ws, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
                            ok_run = false;
                            break;
                        }
                    }
                    cudaEventRecord(ev1, stream);
                    cudaEventSynchronize(ev1);
                    if (!ok_run) continue;
                    float ms = 1e30f;
                    cudaEventElapsedTime(&ms, ev0, ev1);
                    if (ms < best_ms) {
                        best_ms = ms;
                        best_idx = a;
                    }
                }
                if (ev0) cudaEventDestroy(ev0);
                if (ev1) cudaEventDestroy(ev1);
                if (best_idx >= 0) {
                    entry.algo = results[best_idx].algo;
                    entry.valid = true;
                }
            }
            cublasLtMatmulPreferenceDestroy(pref);
        }
        it = s_cache.emplace(key, entry).first;
    }

    if (!it->second.valid) {
        cleanup();
        return false;
    }
    const cublasStatus_t st = cublasLtMatmul(lt, op_desc, &alpha, W_i8, a_desc, X_i8, b_desc,
                                             &beta, C_i32, c_desc, C_i32, c_desc,
                                             &it->second.algo, ws, ws_bytes, stream);
    cleanup();
    return st == CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// Host entry point
// ---------------------------------------------------------------------------

static int glimmer_prefill_w8a8_env_i32(const char * name, const int deflt) {
    const char * env = getenv(name);
    return (env != nullptr && env[0] != '\0') ? atoi(env) : deflt;
}

static size_t glimmer_align256(const size_t v) {
    return (v + 255) & ~((size_t) 255);
}

bool glimmer_prefill_w8a8_try(ggml_backend_cuda_context & ctx,
                              ggml_cuda_u4_plan & plan,
                              const ggml_cuda_u4_source * source) {
    // Read the knobs on every call: callers (and the unit test) toggle
    // them between runs in one process.
    const int min_m = glimmer_prefill_w8a8_env_i32("GLIMMER_PREFILL_W8A8_MIN_M", 768);
    if (min_m <= 0) {
        return false; // 0 disables the path
    }
    const int budget_mb = glimmer_prefill_w8a8_env_i32("GLIMMER_PREFILL_W8A8_BUDGET_MB", 512);
    if (budget_mb <= 0) {
        return false;
    }

    // source != nullptr means the activations are produced by a fused-norm
    // callback into a u4_act buffer, not read from plan.x; plan.x is the
    // pre-norm tensor, so the one-pass X kernel must not use it here.
    if (source != nullptr || plan.x == nullptr || plan.lora_a != nullptr ||
            plan.lora_b != nullptr || plan.mats.n_units != 0 || plan.mats.n < 1 ||
            plan.mats.n > U4_MAX_MATS) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_TURING) {
        return false; // INT8 tensor cores
    }

    const ggml_tensor * x = plan.x;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
            x->ne[0] <= 0 || x->ne[0] % 256 != 0 || x->ne[1] <= 0 ||
            x->ne[2] * x->ne[3] != 1 || !ggml_is_contiguous(x)) {
        return false;
    }
    const int K = (int) x->ne[0];
    const int M = (int) x->ne[1];
    if (M < min_m) {
        return false;
    }
    const int nu = K / 256;
    if (nu < 1 || nu > 96) { // K > 24576 does not fit the registers
        return false;
    }

    int max_N = 0;
    int sum_N = 0;
    for (int i = 0; i < plan.mats.n; ++i) {
        if (plan.mats.w[i] == nullptr || plan.mats.dst[i] == nullptr || plan.mats.tiles[i] <= 0) {
            return false;
        }
        const int ni = plan.mats.tiles[i] * 16;
        max_N = std::max(max_N, ni);
        sum_N += ni;
    }
    // N_work sizes the combined weight buffer: gate+up for swiglu (one GEMM),
    // or all grouped mats (e.g. Q+K+V+Gate = 8704) fused into one GEMM when they fit.
    int N_work = max_N;
    int swiglu_n_splits = 1;
    bool fuse_multi = false;
    if (plan.swiglu) {
        if (plan.mats.n != 2 || plan.mats.dst[0] != plan.mats.dst[1] ||
                plan.mats.tiles[0] != plan.mats.tiles[1]) {
            return false;
        }
        const int t0 = plan.mats.tiles[0];
        // N-tile large SwiGLU (e.g. gate+up=39936) into 2 halves (19968 each) either
        // when explicitly requested or automatically when untiled exceeds budget_mb.
        const int ntile_mode = glimmer_prefill_w8a8_env_i32("GLIMMER_W8A8_SWIGLU_NTILE", -1);
        const size_t down_x_est = (plan.down_w != nullptr) ? (size_t) M * t0 * 16 : 0;
        const size_t untiled_est = (size_t) t0 * 32 * K + (size_t) M * K + down_x_est +
                                   (size_t) M * t0 * 32 * sizeof(int32_t) + (size_t) 16 * 1024 * 1024;
        const bool want_split = (ntile_mode > 0) || (ntile_mode < 0 && untiled_est > (size_t) budget_mb * 1024 * 1024);
        if (want_split && (t0 & 1) == 0 && t0 * 32 > 24576 && nu <= 80) {
            swiglu_n_splits = 2;
        }
        N_work = (t0 / swiglu_n_splits) * 32;
    } else {
        for (int i = 0; i < plan.mats.n; ++i) {
            for (int j = i + 1; j < plan.mats.n; ++j) {
                if (plan.mats.dst[i] == plan.mats.dst[j]) {
                    return false;
                }
            }
        }
        static const bool allow_multi = [] {
            const char * e = getenv("GLIMMER_W8A8_FUSE_MULTI");
            return e != nullptr && e[0] && atoi(e) != 0;
        }();
        if (allow_multi && plan.mats.n > 1 && sum_N <= 16384) {
            N_work = sum_N;
            fuse_multi = true;
        }
    }
    // Tiny projections (K/V N=256) cost more in dequant + launch than they save.
    if (N_work < 512) {
        return false;
    }

    // Check if we can fuse ffn_down directly after SwiGLU (skipping the 122-163 MiB F32 intermediate!).
    const bool allow_fuse_down = glimmer_prefill_w8a8_env_i32("GLIMMER_W8A8_FUSE_DOWN", 1) != 0;
    const int swiglu_N_part = plan.swiglu ? (plan.mats.tiles[0] / swiglu_n_splits) * 16 : 0;
    const int swiglu_nu_part = swiglu_N_part / 256;
    const int down_N = plan.down_tiles * 16;
    bool fuse_down = allow_fuse_down && plan.swiglu && plan.down_w != nullptr &&
                     plan.down_dst != nullptr && plan.down_tiles > 0 &&
                     (swiglu_N_part % 256) == 0 && swiglu_nu_part >= 1 && swiglu_nu_part <= 80 &&
                     down_N >= 512;

    const size_t budget = (size_t) budget_mb * 1024 * 1024;
    const size_t w_bytes = std::max<size_t>((size_t) N_work * K,
                                            fuse_down ? (size_t) down_N * swiglu_N_part : 0);
    const size_t x_bytes = (size_t) M * K;
    const size_t x_down_bytes = fuse_down ? (size_t) M * swiglu_N_part : 0;
    const size_t w_scale_bytes = (size_t) std::max(N_work, fuse_down ? down_N : 0) * sizeof(float);
    const size_t x_scale_bytes = (size_t) M * sizeof(float);
    const size_t x_down_scale_bytes = fuse_down ? (size_t) M * sizeof(float) : 0;
    const size_t lt_ws_bytes = (size_t) 8 * 1024 * 1024;
    size_t fixed = glimmer_align256(w_bytes) + glimmer_align256(x_bytes) +
                   glimmer_align256(x_down_bytes) +
                   glimmer_align256(w_scale_bytes) + glimmer_align256(x_scale_bytes) +
                   glimmer_align256(x_down_scale_bytes) + lt_ws_bytes;
    size_t c_cap = std::min<size_t>((size_t) 256 * 1024 * 1024,
                                    budget > fixed ? budget - fixed : 0);
    int tile_M = (int) std::min<size_t>(c_cap / ((size_t) N_work * sizeof(int32_t)), (size_t) M);
    tile_M = (tile_M / 128) * 128;
    // Fused SwiGLU+down requires tile_M == M so W_i8 can be reused for down_proj after gate+up.
    if (fuse_down && tile_M < M) {
        fuse_down = false;
        fixed = glimmer_align256((size_t) N_work * K) + glimmer_align256(x_bytes) +
                glimmer_align256((size_t) N_work * sizeof(float)) + glimmer_align256(x_scale_bytes) +
                lt_ws_bytes;
        c_cap = std::min<size_t>((size_t) 256 * 1024 * 1024,
                                 budget > fixed ? budget - fixed : 0);
        tile_M = (int) std::min<size_t>(c_cap / ((size_t) N_work * sizeof(int32_t)), (size_t) M);
        tile_M = (tile_M / 128) * 128;
    }
    if (tile_M < 128 || fixed + (size_t) tile_M * N_work * sizeof(int32_t) > budget) {
        return false; // clean fallback to the legacy lossless S8 path
    }
    const size_t c_bytes = std::max<size_t>((size_t) tile_M * N_work * sizeof(int32_t),
                                            fuse_down ? (size_t) tile_M * down_N * sizeof(int32_t) : 0);
    const size_t total = fixed + glimmer_align256(c_bytes) + 256;

    // Persistent scratch per process/device.  The scratch must not live in
    // ctx.pool(): a pooled block stays cached after the call, so repeated
    // cudaMemGetInfo checks see the free VRAM already reduced and reject
    // every call after the first.  Grown only when a plan needs more room.
    static thread_local void * s_scratch = nullptr;
    static thread_local size_t s_scratch_bytes = 0;
    static thread_local int    s_scratch_device = -1;
    if (s_scratch_device != ctx.device || s_scratch_bytes < total) {
        if (s_scratch != nullptr) {
            CUDA_CHECK(cudaFree(s_scratch));
            s_scratch = nullptr;
            s_scratch_bytes = 0;
        }
        size_t free_b = 0, total_dev_b = 0;
        if (cudaMemGetInfo(&free_b, &total_dev_b) == cudaSuccess) {
            const int reserve_mb = glimmer_prefill_w8a8_env_i32("GLIMMER_PREFILL_W8A8_RESERVE_MB", 640);
            const size_t kReserveMargin = (size_t) std::max(256, reserve_mb) << 20;
            if (free_b < total + kReserveMargin) {
                return false;
            }
        }
        if (cudaMalloc(&s_scratch, total) != cudaSuccess) {
            cudaGetLastError();
            s_scratch = nullptr;
            return false;
        }
        s_scratch_bytes = total;
        s_scratch_device = ctx.device;
    }
    char * raw = (char *) s_scratch;
    if (raw == nullptr) {
        return false;
    }
    char * base = (char *) (((uintptr_t) raw + 255) & ~(uintptr_t) 255);
    char * p = base;
    int8_t  * W_i8         = (int8_t *)  p; p += glimmer_align256(fuse_down ? w_bytes : (size_t) N_work * K);
    int8_t  * X_i8         = (int8_t *)  p; p += glimmer_align256(x_bytes);
    int8_t  * X_down_i8    = fuse_down ? (int8_t *) p : nullptr;
    if (fuse_down) p += glimmer_align256(x_down_bytes);
    int32_t * C_i32        = (int32_t *) p; p += glimmer_align256(c_bytes);
    void    * lt_ws        = (void *)    p; p += lt_ws_bytes;
    float   * w_row_scale  = (float *)   p; p += glimmer_align256(fuse_down ? w_scale_bytes : (size_t) N_work * sizeof(float));
    float   * x_tok_scale  = (float *)   p; p += glimmer_align256(x_scale_bytes);
    float   * x_down_scale = fuse_down ? (float *) p : nullptr;

    const cudaStream_t stream = ctx.stream();

    // Activation kernel, once per plan (F32 only; see kernel comment).
    glimmer_launch_quantise_act((const float *) x->data, x->nb[1] / sizeof(float), K, nu, M,
                                X_i8, x_tok_scale, stream);

    cublasHandle_t handle = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));

    // unpacked weights: in the weight cache if it has room, else in the scratch
    struct unpacked_mat {
        int8_t * w;
        float  * scale;
        bool     ready; // filled by a node before
    };
    auto get_unpacked = [&](const char * weights, const int part, const int n_rows, const int n_cols) {
        unpacked_mat res = { W_i8, w_row_scale, false };
        const size_t size = glimmer_align256((size_t) n_rows * n_cols);
        char * data = (char *) ctx.weight_cache.get(weights, part, size + n_rows * sizeof(float), res.ready);
        if (data != nullptr) {
            res.w     = (int8_t *) data;
            res.scale = (float *) (data + size);
        }
        return res;
    };

    auto run_gemm_custom = [&](const int N_cur, const int tl, const int K_cur, const int8_t * W_mat, const int8_t * X_mat) {
        if (!glimmer_lt_gemm_i8(ctx, N_cur, tl, K_cur, W_mat, X_mat, C_i32, lt_ws, lt_ws_bytes, stream)) {
            const int32_t alpha = 1;
            const int32_t beta = 0;
            CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N_cur, tl, K_cur,
                                      &alpha, (const void *) W_mat, CUDA_R_8I, K_cur,
                                      (const void *) X_mat, CUDA_R_8I, K_cur,
                                      &beta, (void *) C_i32, CUDA_R_32I, N_cur,
                                      CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
        }
    };
    auto run_gemm = [&](const int N_cur, const int tl, const int t0, const int8_t * W_mat) {
        run_gemm_custom(N_cur, tl, K, W_mat, X_i8 + (int64_t) t0 * K);
    };

    if (plan.swiglu) {
        const int tiles_full = plan.mats.tiles[0];
        const int N_full     = tiles_full * 16;
        const int tiles_part = tiles_full / swiglu_n_splits;
        const int N_part     = tiles_part * 16;
        const int Ntot_part  = N_part * 2;
        const int nu_down_total = N_full / 256;

        for (int sp = 0; sp < swiglu_n_splits; ++sp) {
            const int tile_off = sp * tiles_part;
            const int dst_n_off = sp * N_part;
            const unpacked_mat gate_up = get_unpacked(plan.mats.w[0], sp, Ntot_part, K);
            if (!gate_up.ready) {
                glimmer_launch_dequant(plan.mats.w[0], tiles_full, nu, K, gate_up.w, gate_up.scale, 0, N_part, stream, tile_off);
                glimmer_launch_dequant(plan.mats.w[1], tiles_full, nu, K, gate_up.w, gate_up.scale, N_part, N_part, stream, tile_off);
            }

            if (fuse_down) {
                run_gemm(Ntot_part, M, 0, gate_up.w);
                glimmer_launch_swiglu_i8(C_i32, gate_up.scale, gate_up.scale + N_part, x_tok_scale,
                                         X_down_i8, x_down_scale, N_part, Ntot_part, swiglu_nu_part, M, 0, stream);
                const unpacked_mat down = get_unpacked(plan.down_w, sp, down_N, N_part);
                if (!down.ready) {
                    glimmer_launch_dequant(plan.down_w, plan.down_tiles, nu_down_total, N_part,
                                           down.w, down.scale, 0, down_N, stream, 0,
                                           sp * swiglu_nu_part, swiglu_nu_part);
                }
                run_gemm_custom(down_N, M, N_part, down.w, X_down_i8);
                const dim3 egrid((unsigned) ((down_N / 4 + 255) / 256), (unsigned) M);
                epilogue_i32_to_f32_scaled_kernel<<<egrid, 256, 0, stream>>>(
                    C_i32, down.scale, x_down_scale, plan.down_dst, down_N, 0, sp > 0);
                CUDA_CHECK(cudaGetLastError());
            } else {
                for (int t0 = 0; t0 < M; t0 += tile_M) {
                    const int tl = std::min(tile_M, M - t0);
                    run_gemm(Ntot_part, tl, t0, gate_up.w);
                    const dim3 egrid((unsigned) ((N_part / 4 + 255) / 256), (unsigned) tl);
                    swiglu_i32_to_dst_kernel<<<egrid, 256, 0, stream>>>(
                        C_i32, gate_up.scale, gate_up.scale + N_part, x_tok_scale,
                        plan.mats.dst[0], N_part, Ntot_part, t0, N_full, dst_n_off);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
        }
        if (fuse_down) {
            plan.last = plan.down_node;
        }
        return true;
    }

    if (fuse_multi) {
        glimmer_multi_dst md = {};
        md.n_mats = plan.mats.n;
        int cur_off = 0;
        for (int i = 0; i < plan.mats.n; ++i) {
            const int Ni = plan.mats.tiles[i] * 16;
            md.dst[i] = plan.mats.dst[i];
            md.off[i] = cur_off;
            glimmer_launch_dequant(plan.mats.w[i], plan.mats.tiles[i], nu, K, W_i8, w_row_scale, cur_off, Ni, stream);
            cur_off += Ni;
        }
        md.off[plan.mats.n] = cur_off;
        for (int t0 = 0; t0 < M; t0 += tile_M) {
            const int tl = std::min(tile_M, M - t0);
            run_gemm(cur_off, tl, t0, W_i8);
            const dim3 egrid((unsigned) ((cur_off / 4 + 255) / 256), (unsigned) tl);
            epilogue_i32_to_f32_multi_kernel<<<egrid, 256, 0, stream>>>(
                C_i32, w_row_scale, x_tok_scale, md, cur_off, t0);
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }

    for (int i = 0; i < plan.mats.n; ++i) {
        const int N = plan.mats.tiles[i] * 16;
        const unpacked_mat mat = get_unpacked(plan.mats.w[i], -1, N, K); // -1: the whole matrix
        if (!mat.ready) {
            glimmer_launch_dequant(plan.mats.w[i], plan.mats.tiles[i], nu, K, mat.w, mat.scale, 0, N, stream);
        }

        for (int t0 = 0; t0 < M; t0 += tile_M) {
            const int tl = std::min(tile_M, M - t0);
            run_gemm(N, tl, t0, mat.w);
            const dim3 egrid((unsigned) ((N / 4 + 255) / 256), (unsigned) tl);
            epilogue_i32_to_f32_scaled_kernel<<<egrid, 256, 0, stream>>>(
                C_i32, mat.scale, x_tok_scale, plan.mats.dst[i], N, t0);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return true;
}
