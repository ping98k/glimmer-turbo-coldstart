// Q4_U -> WHT-256 INT8 cuBLAS prefill (glimmer-prefill-w8a8.cu) vs the
// legacy u4_mul_mat_s8 path, on Muse Glimmer shapes.
//
// The two paths are selected through the hook in u4_run(): with
// GLIMMER_PREFILL_W8A8_MIN_M=0 glimmer_prefill_w8a8_try() declines and the
// graph runs u4_mul_mat_s8; with MIN_M=512 it takes the WHT-256 + cuBLAS
// INT8 path.  Both are exercised through the public backend/graph API, so
// this also covers ggml_cuda_u4_try_fuse() (fused SwiGLU and grouped
// q/k/v) exactly as a model run sees it.  Accuracy is checked against an
// independent FP64 reference on a slice (first 32 output rows x first 16
// tokens) of the dequantised host Q4_U weights -- a full FP64 reference
// for e.g. 19968x6656x2048 would be ~272 GFLOP in double and is not a
// unit test.  Timing is bracketed with ggml_backend_event (a cudaEvent
// on the backend stream) plus a wall clock for the elapsed interval;
// ggml_backend_graph_compute() is asynchronous, so the end event is
// synchronised before the interval is read.
//
// Usage: test-q4u-w8a8 [quick | M]   (default: M = 512, 768, 1536, 2048)
//        test-q4u-w8a8 --p2 [M]      (default: M = 64, 128, 256, 512, 1536, 2048)
// The --p2 mode disables the WHT-256 prefill and, for every config, runs
// GLIMMER_U4_P2=0 (legacy u4_mul_mat_s8), =1 (P=2, G=4) and =2 (P=2, G=1),
// checking P=2,G=4 against the FP64 reference at relL2 <= 1.5% and
// cos < 0.0005 -- including the SwiGLU and grouped q/k/v plans -- and
// printing the S8 vs P2G4 vs P2G1 ms/TOPS/speedup table.  The legacy and
// W8A8 runs of the default mode also set GLIMMER_U4_P2=0 explicitly, so
// the "legacy" label stays u4_mul_mat_s8 now that P=2,G=4 is the default.
// Every config's contexts and buffers are freed before the next config
// runs, so peak VRAM is one config at a time.  Note: with the default
// 240 MiB scratch budget the largest config (SwiGLU, M=2048) peaks well
// above 300 MiB of tensor VRAM alone (weights 138 MiB + x 55 MiB + dst
// 156 MiB); run it only with headroom.  Q4U_W8A8_TEST_BUDGET_MB overrides
// GLIMMER_PREFILL_W8A8_BUDGET_MB for the test.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../src/llama-q4u.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

double half_to_double(uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1f;
    const int frac = h & 0x3ff;
    double v;
    if (exp == 0) {
        v = frac/1024.0*std::pow(2.0, -14);
    } else if (exp == 31) {
        v = frac ? std::nan("") : std::numeric_limits<double>::infinity();
    } else {
        v = (1.0 + frac/1024.0)*std::pow(2.0, exp - 15);
    }
    return sign ? -v : v;
}

// Packs a synthetic uniform Q4_K tensor (d = 0.125, dmin = 0.0625, random
// nibbles) into the Q4_U plane layout with q4u_from_q4k(), exactly as
// model loading does.  N output rows, K = 256*nu input columns.
std::vector<uint8_t> make_q4u_host(const int K, const int N, uint32_t seed) {
    const int nu = K/256;
    const int n_groups = N/16;
    std::mt19937 rng(seed);
    std::vector<uint8_t> q4k((size_t) N*nu*144, 0);
    for (int64_t b = 0; b < (int64_t) N*nu; ++b) {
        uint8_t * blk = q4k.data() + b*144;
        const uint16_t d = 0x3800;    // 0.125f
        const uint16_t dmin = 0x3400; // 0.0625f
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        for (int s = 4; s < 16; ++s) {
            blk[s] = 1;
        }
        blk[8] = (uint8_t) (4 + (b % 9)); // m, read by q4u_from_q4k
        for (int i = 16; i < 144; ++i) {
            blk[i] = (uint8_t) ((rng() & 15) | ((rng() & 15) << 4));
        }
    }
    std::vector<uint8_t> q4u((size_t) nu*N*133);
    const int64_t nb = (int64_t) n_groups*nu*16;
    for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t ib = g*nu*16;
        q4u_from_q4k(q4k.data() + ib*144, nu, (uint32_t *) (q4u.data() + ib*128),
                     (uint32_t *) (q4u.data() + nb*128 + ib*4), q4u.data() + nb*132 + ib);
    }
    return q4u;
}

// Independent dequantisation of one Q4_U value, from the plane layout in
// u4.cu:12-24: stored nibble ^ 8, value = d*q - dmin*m.
double dequant_value(const std::vector<uint8_t> & q4u, const int K, const int N,
                     const int row, const int k) {
    const int nu = K/256;
    const int tiles = N/16;
    const int tile = row/16, r = row%16, u = k/256;
    const int64_t size = (int64_t) tiles*nu*16;
    // xd holds one half2 (4 bytes) per row, so as uint16_t* it is
    // indexed by 2*row -- indexing by row reads dmin for odd rows.
    const uint16_t * xd = (const uint16_t *) (q4u.data() + size*128) +
                          2*((int64_t) (tile*nu + u)*16 + r);
    const uint8_t * xm = (const uint8_t *) (q4u.data() + size*132) + (int64_t) (tile*nu + u)*16 + r;
    const uint16_t d_bits = xd[0];
    const uint16_t dmin_bits = xd[1];
    // Nibble fields are unit-local: k within its 256-value unit, not the
    // full K index (k >> 6 would run past the (tile, unit) plane for u > 0).
    const int ku = k & 255;
    const int j = ku >> 6, t = (ku >> 2) & 3, b4 = (ku >> 4) & 1, hi = (ku >> 5) & 1;
    const uint32_t word = ((const uint32_t *) q4u.data())[(int64_t) (tile*nu + u)*512 +
        j*128 + (r & 7)*16 + t*4 + (r >> 3) + b4*2];
    const uint8_t byte = (uint8_t) (word >> ((ku & 3)*8));
    const int q = ((byte >> (hi*4)) & 15) ^ 8;
    return half_to_double(d_bits)*q - half_to_double(dmin_bits)*(double) (*xm);
}

double ref_dot(const std::vector<uint8_t> & w, const std::vector<float> & x,
               const int K, const int N, const int row, const int token) {
    double sum = 0.0;
    for (int k = 0; k < K; ++k) {
        sum += dequant_value(w, K, N, row, k)*(double) x[(size_t) token*K + k];
    }
    return sum;
}

struct Metrics {
    double rel_l2 = 0.0;
    double cos_dist = 0.0;
};

// Compare got[m*N + n] for n < n_rows, m < n_tokens against ref_fn(n, m).
template <typename F>
Metrics check_slice(const std::vector<float> & got, const int N, const int n_rows,
                    const int n_tokens, F && ref_fn) {
    double num = 0.0, ref_ss = 0.0, got_ss = 0.0, dot = 0.0;
    for (int m = 0; m < n_tokens; ++m) {
        for (int n = 0; n < n_rows; ++n) {
            const double g = got[(size_t) m*N + n];
            const double r = ref_fn(n, m);
            num += (g - r)*(g - r);
            ref_ss += r*r;
            got_ss += g*g;
            dot += g*r;
        }
    }
    Metrics metrics;
    metrics.rel_l2 = std::sqrt(num/ref_ss);
    metrics.cos_dist = 1.0 - dot/std::sqrt(got_ss*ref_ss);
    if (::getenv("Q4U_W8A8_DEBUG_SLICE")) {
        for (int n = 0; n < n_rows; ++n) {
            std::printf("  debug m=0 got[n=%d]=%.6f ref=%.6f\n", n,
                        got[(size_t) n], ref_fn(n, 0));
        }
    }
    return metrics;
}

enum Kind { KIND_SINGLE, KIND_SWIGLU, KIND_QKV };

struct Config {
    const char * name;
    int N; // output rows
    int K; // input columns
    Kind kind;
};

bool run_config(ggml_backend_t gpu, ggml_backend_t cpu, const Config & cfg, const int M,
                const bool use_w8a8, const int p2_mode, double & median_ms, Metrics & metrics, bool & ok) {
    set_env("GLIMMER_PREFILL_W8A8_MIN_M", use_w8a8 ? "512" : "0");
    // Read on every u4_run(), so this pins the path for this config only.
    set_env("GLIMMER_U4_P2", p2_mode == 1 ? "1" : p2_mode == 2 ? "2" : "0");
    const char * budget = ::getenv("Q4U_W8A8_TEST_BUDGET_MB");
    set_env("GLIMMER_PREFILL_W8A8_BUDGET_MB", budget ? budget : "240");

    const int nu = cfg.K/256;
    GGML_UNUSED(nu);
    std::mt19937 rng(12345u + (uint32_t) cfg.N*131u + (uint32_t) cfg.K*17u + (uint32_t) M);

    std::vector<std::vector<uint8_t>> weights;
    weights.push_back(make_q4u_host(cfg.K, cfg.N, rng()));
    if (cfg.kind == KIND_SWIGLU || cfg.kind == KIND_QKV) {
        weights.push_back(make_q4u_host(cfg.K, cfg.N, rng()));
    }
    if (cfg.kind == KIND_QKV) {
        weights.push_back(make_q4u_host(cfg.K, cfg.N, rng()));
    }
    std::vector<float> x((size_t) M*cfg.K);
    std::normal_distribution<float> gauss(0.0f, 0.5f);
    for (auto & v : x) {
        v = gauss(rng);
    }

    ggml_context_ptr ctx_in{ggml_init({ggml_tensor_overhead()*64, nullptr, true})};
    ggml_context_ptr ctx{ggml_init({ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true})};
    ggml_context * ci = ctx_in.get();
    ggml_context * c = ctx.get();

    std::vector<ggml_tensor *> ws;
    for (auto & w : weights) {
        ws.push_back(ggml_new_tensor_2d(ci, GGML_TYPE_Q4_U, cfg.K, cfg.N));
    }
    ggml_tensor * xt = ggml_new_tensor_2d(ci, GGML_TYPE_F32, cfg.K, M);
    ggml_backend_buffer_ptr buf{ggml_backend_alloc_ctx_tensors(ci, gpu)};
    for (size_t i = 0; i < ws.size(); ++i) {
        ggml_backend_tensor_set(ws[i], weights[i].data(), 0, ggml_nbytes(ws[i]));
    }
    ggml_backend_tensor_set(xt, x.data(), 0, ggml_nbytes(xt));

    ggml_tensor * out = nullptr;
    ggml_tensor * verify = nullptr;
    ggml_cgraph * gf = ggml_new_graph(c);
    if (cfg.kind == KIND_SINGLE) {
        out = ggml_mul_mat(c, ws[0], xt);
        ggml_build_forward_expand(gf, out);
        verify = out;
    } else if (cfg.kind == KIND_SWIGLU) {
        out = ggml_glu_split(c, ggml_mul_mat(c, ws[0], xt), ggml_mul_mat(c, ws[1], xt),
                             GGML_GLU_OP_SWIGLU);
        ggml_build_forward_expand(gf, out);
        verify = out;
    } else {
        // Grouped q/k/v: three mul_mats sharing xt.  graph_optimize /
        // ggml_cuda_u4_gather should fuse them into one plan, so the
        // WHT-256 activation quantisation runs once for all three.
        ggml_tensor * q = ggml_mul_mat(c, ws[0], xt);
        ggml_tensor * k = ggml_mul_mat(c, ws[1], xt);
        ggml_tensor * v = ggml_mul_mat(c, ws[2], xt);
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, v);
        out = v;
        verify = q; // accuracy slice is checked against weights[0]
    }
    (void) out;

    ggml_backend_t backends[] = {gpu, cpu};
    ggml_backend_sched_ptr sched{ggml_backend_sched_new(backends, nullptr, 2, 256, false, true)};
    GGML_ASSERT(sched != nullptr);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));

    ggml_backend_event_ptr start{ggml_backend_event_new(ggml_backend_get_device(gpu))};
    ggml_backend_event_ptr end{ggml_backend_event_new(ggml_backend_get_device(gpu))};
    GGML_ASSERT(start != nullptr && end != nullptr);

    for (int i = 0; i < 2; ++i) {
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
    }

    std::vector<double> times;
    const int n_timed = M <= 768 ? 5 : 3;
    for (int i = 0; i < n_timed; ++i) {
        ggml_backend_event_record(start.get(), gpu);
        const auto t0 = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
        ggml_backend_event_record(end.get(), gpu);
        ggml_backend_event_synchronize(end.get());
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    median_ms = times[times.size()/2];

    std::vector<float> got((size_t) cfg.N*M);
    ggml_backend_tensor_get(verify, got.data(), 0, ggml_nbytes(verify));

    const int n_rows = std::min(32, cfg.N);
    const int n_tokens = std::min(16, M);
    if (cfg.kind == KIND_SWIGLU) {
        metrics = check_slice(got, cfg.N, n_rows, n_tokens, [&](int n, int m) {
            const double g = ref_dot(weights[0], x, cfg.K, cfg.N, n, m);
            const double u = ref_dot(weights[1], x, cfg.K, cfg.N, n, m);
            return g/(1.0 + std::exp(-g))*u;
        });
    } else {
        metrics = check_slice(got, cfg.N, n_rows, n_tokens, [&](int n, int m) {
            return ref_dot(weights[0], x, cfg.K, cfg.N, n, m);
        });
    }
    ok = metrics.rel_l2 <= 0.025 && metrics.cos_dist < 0.001;
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    const bool p2_mode = argc > 1 && (std::string(argv[1]) == "--p2" || std::string(argv[1]) == "-p2" ||
                                       std::string(argv[1]) == "p2");
    std::vector<int> Ms;
    if (p2_mode) {
        if (argc > 2 && std::string(argv[2]) == "quick") {
            Ms = {256};
        } else if (argc > 2) {
            Ms = {std::atoi(argv[2])};
        } else {
            Ms = {64, 128, 256, 512, 1536, 2048};
        }
    } else if (argc > 1 && std::string(argv[1]) == "quick") {
        Ms = {768};
    } else if (argc > 1) {
        Ms = {std::atoi(argv[1])};
    } else {
        Ms = {512, 768, 1536, 2048};
    }

    // The legacy and W8A8 runs share one GPU backend and differ only in
    // GLIMMER_PREFILL_W8A8_MIN_M, which the CUDA-graph key does not
    // include: a graph captured for the legacy run would be replayed for
    // the W8A8 run (identical metrics/times) instead of re-entering
    // u4_run().  Disable graphs so every run_config re-dispatches.
    set_env("GGML_CUDA_DISABLE_GRAPHS", "1");
    ggml_backend_load_all();
    ggml_backend_ptr gpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr)};
    if (!gpu) {
        std::printf("no GPU backend\n");
        return 1;
    }
    ggml_backend_ptr cpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};

    if (argc > 1 && std::string(argv[1]) == "debug") {
        set_env("Q4U_W8A8_DEBUG_SLICE", "1");
        double ms = 0.0; Metrics met; bool ok = false;
        run_config(gpu.get(), cpu.get(), Config{"debug_16x256", 16, 256, KIND_SINGLE}, 2,
                   false, 0, ms, met, ok);
        std::printf("debug legacy ms=%.3f relL2=%.4f cos=%.6f ok=%d\n", ms, met.rel_l2,
                    met.cos_dist, (int) ok);
        run_config(gpu.get(), cpu.get(), Config{"debug_32x512", 32, 512, KIND_SINGLE}, 2,
                   false, 0, ms, met, ok);
        std::printf("debug32 legacy ms=%.3f relL2=%.4f cos=%.6f ok=%d\n", ms, met.rel_l2,
                    met.cos_dist, (int) ok);
        return ok ? 0 : 1;
    }

    const Config configs[] = {
        {"single_19968x6656", 19968, 6656, KIND_SINGLE},
        {"swiglu_19968x6656", 19968, 6656, KIND_SWIGLU},
        {"down_6656x19968",    6656, 19968, KIND_SINGLE},
        {"qkv_4096x6656",      4096,  6656, KIND_QKV},
    };

    if (p2_mode) {
        int failures = 0;
        for (const auto & cfg : configs) {
            for (const int M : Ms) {
                const int64_t mats = cfg.kind == KIND_SWIGLU ? 2 : (cfg.kind == KIND_QKV ? 3 : 1);
                const double flops = 2.0*(double) mats*cfg.N*cfg.K*M;
                double ms[3] = {};
                Metrics met[3];
                bool ok[3] = {};
                const char * label[3] = {"S8(P2=0)", "P2G4(P2=1)", "P2G1(P2=2)"};
                for (int mode = 0; mode < 3; ++mode) {
                    // NOTE: the backend scheduler occasionally runs a whole
                    // run_config several times slower (accuracy unchanged,
                    // also seen in pre-P2 logs, and sticky within a
                    // process), so a single --p2 pass is not a reliable
                    // benchmark.  Re-run each M in a fresh process and
                    // take the fastest per cell for the reported table.
                    run_config(gpu.get(), cpu.get(), cfg, M, false, mode, ms[mode], met[mode], ok[mode]);
                    // P=2,G=4 is held to the strict budget; S8 and P=2,G=1
                    // keep the test's historical 2.5% / 0.001 budget.
                    const bool strict = mode == 1;
                    const bool pass = strict ? (met[mode].rel_l2 <= 0.015 && met[mode].cos_dist < 0.0005) : ok[mode];
                    std::printf("%-20s M=%4d  %-10s %8.3f ms %7.2f TOPS  "
                                "relL2 %.4f cos %.6f %s\n",
                                cfg.name, M, label[mode], ms[mode], flops/ms[mode]/1e9,
                                met[mode].rel_l2, met[mode].cos_dist, pass ? "PASS" : "FAIL");
                    if (!pass) {
                        ++failures;
                    }
                }
                std::printf("%-20s M=%4d  speedup vs S8: P2G4 %.2fx  P2G1 %.2fx\n",
                            cfg.name, M, ms[0]/ms[1], ms[0]/ms[2]);
                if (M == 2048 && ms[1] >= ms[0]) {
                    std::printf("%-20s M=%4d  note: P2G4 does not beat S8 at the largest M\n", cfg.name, M);
                }
            }
        }
        std::printf(failures ? "test-q4u-w8a8 --p2: FAIL (%d configs)\n" : "test-q4u-w8a8 --p2: PASS\n", failures);
        return failures ? 1 : 0;
    }

    int failures = 0;
    for (const auto & cfg : configs) {
        for (const int M : Ms) {
            double legacy_ms = 0.0, w8a8_ms = 0.0;
            Metrics legacy_m, w8a8_m;
            bool legacy_ok = false, w8a8_ok = false;
            run_config(gpu.get(), cpu.get(), cfg, M, false, 0, legacy_ms, legacy_m, legacy_ok);
            run_config(gpu.get(), cpu.get(), cfg, M, true, 0, w8a8_ms, w8a8_m, w8a8_ok);

            const int64_t mats = cfg.kind == KIND_SWIGLU ? 2 : (cfg.kind == KIND_QKV ? 3 : 1);
            const double flops = 2.0*(double) mats*cfg.N*cfg.K*M;
            std::printf("%-20s M=%4d  legacy(u4_mul_mat_s8) %8.3f ms %7.2f TOPS  "
                        "relL2 %.4f cos %.6f %s\n",
                        cfg.name, M, legacy_ms, flops/legacy_ms/1e9, legacy_m.rel_l2,
                        legacy_m.cos_dist, legacy_ok ? "PASS" : "FAIL");
            const double weight_bytes = (double) mats*(cfg.N/16)*(cfg.K/256)*2128.0;
            std::printf("%-20s M=%4d  w8a8(WHT-256+cuBLAS) %8.3f ms %7.2f TOPS  "
                        "dequant %.2f GB/s (2 passes)  relL2 %.4f cos %.6f %s  speedup %.2fx\n",
                        cfg.name, M, w8a8_ms, flops/w8a8_ms/1e9, 2.0*weight_bytes/(w8a8_ms/1000.0)/1e9,
                        w8a8_m.rel_l2, w8a8_m.cos_dist, w8a8_ok ? "PASS" : "FAIL", legacy_ms/w8a8_ms);
            if (!legacy_ok || !w8a8_ok) {
                ++failures;
            }
        }
    }
    std::printf(failures ? "test-q4u-w8a8: FAIL (%d configs)\n" : "test-q4u-w8a8: PASS\n", failures);
    return failures ? 1 : 0;
}
