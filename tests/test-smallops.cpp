// Runs the non-matmul part of a muse-glimmer layer (q/k/v -> cache -> attention -> gate, norm -> add -> norm) on CUDA and
// prints the error against a double precision reference. SMALLOPS=0 takes the old kernels, so run it once with and once without.
// usage: test-smallops [n_kv] [rope 0|1] [tree mask 0|1] [first position] [N...]
// usage: test-smallops --s1-q4-1 N n_kv [n_swa]
// usage: test-smallops --cascade-s1   (B=8, 4096 shared + 512 unique suffix cells, q4_1)
// usage: test-smallops --bf16-parity   BF16 mul_mat for ncol = 1, 16, 17, 32, 64 (16-column tiles) vs FP64 reference
//   Q4_1 KV, mask-free (kv_pos/q_pos, op_params[6]=n_seqs_unq=N), rope on, no explicit mask.
//   S1 is toggled by the process environment (GLIMMER_S1_ATTN=1|0, static-cached in
//   smallops.cu), so run the same command twice, once per setting, and compare the
//   printed hash (must differ when S1 engages) and the FP64 parity line. n_kv need
//   not be a multiple of 32 (or 64): S1 compacts individual cells.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-lprof.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int popcnt(int x) {
    int n = 0;
    while (x) {
        n += x & 1;
        x >>= 1;
    }
    return n;
}

static void hadamard(double * x, int n) {
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < n; ++i) {
            if (!(i & s)) {
                const double a = x[i], b = x[i | s];
                x[i]     = a + b;
                x[i | s] = a - b;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        x[i] /= sqrt((double) n);
    }
}

static void report(const char * what, const std::vector<float> & x, const std::vector<double> & ref) {
    double err = 0, sum = 0, worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double d = x[i] - ref[i];
        err += d*d;
        sum += ref[i]*ref[i];
        worst = std::max(worst, fabs(d));
    }
    printf("  %-10s rms error %.3e, max %.3e (relative to the rms value)\n", what, sqrt(err/sum), worst/sqrt(sum/x.size()));
}

static void run(ggml_backend_t backend, int n_kv, bool rope, bool tree, int pos0, int N) {
    ggml_context_ptr ctx_in{ggml_init({ggml_tensor_overhead()*64, nullptr, true})};
    ggml_context_ptr ctx   {ggml_init({ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true})};
    ggml_context * ci = ctx_in.get();
    ggml_context * c  = ctx.get();
    const int E = 6656;

    auto * q  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 32, N);
    auto * k  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 2, N);
    auto * v  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 2, N);
    auto * g  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 4096, N);
    auto * wq = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 128);
    auto * wk = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 128);
    auto * x  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, E, N);
    auto * r  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, E, N);
    auto * w1 = ggml_new_tensor_1d(ci, GGML_TYPE_F32, E);
    auto * w2 = ggml_new_tensor_1d(ci, GGML_TYPE_F32, E);
    auto * h64  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 64, 64);
    auto * h128 = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 128, 128);
    auto * pos  = ggml_new_tensor_1d(ci, GGML_TYPE_I32, N);
    auto * idx  = ggml_new_tensor_1d(ci, GGML_TYPE_I64, N);
    auto * mask = ggml_new_tensor_2d(ci, GGML_TYPE_F16, n_kv, N);
    auto * ck   = ggml_new_tensor_2d(ci, GGML_TYPE_Q8_0, 256, n_kv);
    auto * cv   = ggml_new_tensor_2d(ci, GGML_TYPE_Q8_0, 256, n_kv);
    ggml_backend_buffer_ptr buf{ggml_backend_alloc_ctx_tensors(ci, backend)};

    std::mt19937 rng(42);
    std::normal_distribution<float> gauss;
    const auto fill = [&](ggml_tensor * t, float scale, float shift = 0.0f) {
        std::vector<float> d(ggml_nelements(t));
        for (float & y : d) {
            y = gauss(rng)*scale + shift;
        }
        ggml_backend_tensor_set(t, d.data(), 0, ggml_nbytes(t));
        return d;
    };
    const auto dq = fill(q, 2), dk = fill(k, 2), dv = fill(v, 1), dg = fill(g, 2), dx = fill(x, 3), dr = fill(r, 5);
    const auto dwq = fill(wq, 0.2f, 2.5f), dwk = fill(wk, 0, 1), dw1 = fill(w1, 0.3f, 1), dw2 = fill(w2, 0.3f, 1);
    for (ggml_tensor * h : { h64, h128 }) {
        const int n = h->ne[0];
        std::vector<float> d(n*n);
        for (int i = 0; i < n*n; ++i) {
            d[i] = (popcnt((i/n) & (i%n)) % 2 ? -1 : 1)/sqrtf(n);
        }
        ggml_backend_tensor_set(h, d.data(), 0, ggml_nbytes(h));
    }
    // the new rows go to scattered cells, as after pruning a tree; a tree row sees a random part of the other new rows
    const int n_new = std::max(100, N + 1);
    const int n_mix = N < 64 ? 64 : N % 7 ? N : N + 1; // not a multiple of 7
    std::vector<int32_t> dpos(N);
    std::vector<int64_t> didx(N);
    for (int i = 0; i < N; ++i) {
        dpos[i] = pos0 + (tree ? i/2 : i);
        didx[i] = n_kv - n_new + (tree ? (i*7) % n_mix : i);
    }
    ggml_backend_tensor_set(pos, dpos.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(idx, didx.data(), 0, ggml_nbytes(idx));
    std::vector<ggml_fp16_t> dm((size_t) n_kv*N);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < n_kv; ++j) {
            dm[(size_t) i*n_kv + j] = j < n_kv - n_new && j >= n_kv/10 ? 0 : ninf;
        }
        for (int j = 0; j <= i; ++j) {
            dm[(size_t) i*n_kv + didx[j]] = !tree || j == i || rng()%2 ? 0 : ninf;
        }
    }
    ggml_backend_tensor_set(mask, dm.data(), 0, ggml_nbytes(mask));
    std::vector<uint8_t> dck(ggml_nbytes(ck)), dcv(ggml_nbytes(cv));
    for (auto * d : { &dck, &dcv }) {
        std::vector<float> f((size_t) 256*n_kv);
        for (float & y : f) {
            y = gauss(rng);
        }
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), d->data(), 0, n_kv, 256, nullptr);
    }
    ggml_backend_tensor_set(ck, dck.data(), 0, dck.size());
    ggml_backend_tensor_set(cv, dcv.data(), 0, dcv.size());

    ggml_cgraph * gf = ggml_new_graph(c);
    const auto had = [&](ggml_tensor * t, ggml_tensor * h) {
        ggml_tensor * y = ggml_mul_mat(c, h, ggml_reshape_2d(c, t, h->ne[0], ggml_nelements(t)/h->ne[0]));
        ggml_mul_mat_set_hint(y, GGML_HINT_SRC0_IS_HADAMARD);
        return ggml_reshape_4d(c, y, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
    };
    const auto side = [&](ggml_tensor * t, ggml_tensor * w) {
        t = ggml_mul(c, ggml_rms_norm(c, t, 1e-5f), w);
        if (rope) {
            t = ggml_rope_ext(c, t, pos, nullptr, 128, 0, 131072, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        }
        return had(t, h128);
    };
    ggml_tensor * q1 = side(q, wq);
    ggml_tensor * k1 = side(k, wk);
    ggml_tensor * v1 = had(v, h64);
    ggml_set_output(q1);
    ggml_build_forward_expand(gf, q1);
    ggml_build_forward_expand(gf, k1);
    ggml_build_forward_expand(gf, v1);
    ggml_build_forward_expand(gf, ggml_set_rows(c, ck, ggml_view_2d(c, k1, 256, N, k1->nb[2], 0), idx));
    ggml_build_forward_expand(gf, ggml_set_rows(c, cv, ggml_view_2d(c, v1, 256, N, v1->nb[2], 0), idx));
    const auto view = [&](ggml_tensor * t) {
        return ggml_permute(c, ggml_view_4d(c, t, 128, 2, n_kv, 1, 136, 272, 272*n_kv, 0), 0, 2, 1, 3);
    };
    ggml_tensor * fa = ggml_flash_attn_ext(c, ggml_permute(c, q1, 0, 2, 1, 3), view(ck), view(cv), mask, 1/sqrtf(128), 0, 0);
    ggml_tensor * out = ggml_reshape_2d(c, fa, 4096, N);
    out = ggml_mul(c, had(out, h64), ggml_sigmoid(c, g));
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    ggml_tensor * sum  = ggml_add(c, ggml_mul(c, ggml_rms_norm(c, x, 1e-8f), w1), r);
    ggml_tensor * norm = ggml_mul(c, ggml_rms_norm(c, sum, 1e-5f), w2);
    ggml_set_output(norm);
    ggml_set_output(sum);
    ggml_build_forward_expand(gf, norm);

    ggml_backend_ptr cpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
    ggml_backend_t backends[] = { backend, cpu.get() }; // the scheduler runs graph_optimize
    ggml_backend_sched_ptr sched{ggml_backend_sched_new(backends, nullptr, 2, 256, false, true)};
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
    const auto get = [](ggml_tensor * t) {
        std::vector<float> d(ggml_nelements(t));
        ggml_backend_tensor_get(t, d.data(), 0, ggml_nbytes(t));
        return d;
    };
    const auto o_q = get(q1), o_attn = get(out), o_sum = get(sum), o_norm = get(norm);
    ggml_backend_tensor_get(ck, dck.data(), 0, dck.size());
    ggml_backend_tensor_get(cv, dcv.data(), 0, dcv.size());

    // reference
    const auto ref_side = [&](const float * t, const std::vector<float> & w, int row, double * y) {
        double s = 0;
        for (int i = 0; i < 128; ++i) {
            s += (double) t[i]*t[i];
        }
        s = 1/sqrt(s/128 + (double) 1e-5f);
        for (int i = 0; i < 128; ++i) {
            y[i] = s*t[i]*w[i];
        }
        for (int i = 0; rope && i < 128; i += 2) {
            const double a = dpos[row]*pow(10000.0, -i/128.0), x0 = y[i], x1 = y[i + 1];
            y[i]     = x0*cos(a) - x1*sin(a);
            y[i + 1] = x0*sin(a) + x1*cos(a);
        }
        hadamard(y, 128);
    };
    const auto row_of = [](const std::vector<uint8_t> & d, size_t cell, int head, double * y) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * p = d.data() + cell*272 + head*136 + b*34;
            ggml_fp16_t s;
            memcpy(&s, p, 2);
            for (int i = 0; i < 32; ++i) {
                y[32*b + i] = (double) ggml_fp16_to_fp32(s)*(int8_t) p[2 + i];
            }
        }
    };
    std::vector<float>  ck_new, cv_new;
    std::vector<double> ck_ref, cv_ref;
    for (int i = 0; i < N; ++i) {
        for (int h = 0; h < 2; ++h) {
            double a[128], b[128];
            row_of(dck, didx[i], h, b);
            ref_side(&dk[(i*2 + h)*128], dwk, i, a);
            ck_new.insert(ck_new.end(), b, b + 128);
            ck_ref.insert(ck_ref.end(), a, a + 128);
            row_of(dcv, didx[i], h, b);
            std::copy_n(&dv[(i*2 + h)*128], 128, a);
            hadamard(a, 64);
            hadamard(a + 64, 64);
            cv_new.insert(cv_new.end(), b, b + 128);
            cv_ref.insert(cv_ref.end(), a, a + 128);
        }
    }
    std::vector<double> r_q(o_q.size()), r_attn(o_attn.size()), r_sum(o_sum.size()), r_norm(o_norm.size());
#pragma omp parallel for collapse(2)
    for (int i = 0; i < N; ++i) {
        for (int h = 0; h < 32; ++h) {
            double y[128], t[128], o[128] = {}, top = -INFINITY, s = 0;
            ref_side(&dq[(i*32 + h)*128], dwq, i, y);
            std::copy_n(y, 128, &r_q[((size_t) i*32 + h)*128]);
            std::vector<double> l(n_kv, -INFINITY);
            for (int j = 0; j < n_kv; ++j) {
                if (dm[(size_t) i*n_kv + j] == 0) {
                    row_of(dck, j, h/16, t);
                    l[j] = 0;
                    for (int e = 0; e < 128; ++e) {
                        l[j] += y[e]*t[e]/sqrt(128.0);
                    }
                    top = std::max(top, l[j]);
                }
            }
            for (int j = 0; j < n_kv; ++j) {
                if (l[j] > -INFINITY) {
                    const double p = exp(l[j] - top);
                    row_of(dcv, j, h/16, t);
                    s += p;
                    for (int e = 0; e < 128; ++e) {
                        o[e] += p*t[e];
                    }
                }
            }
            hadamard(o, 64);
            hadamard(o + 64, 64);
            for (int e = 0; e < 128; ++e) {
                const size_t at = ((size_t) i*32 + h)*128 + e;
                r_attn[at] = o[e]/s/(1 + exp(-(double) dg[at]));
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        double s = 0, t = 0;
        for (int e = 0; e < E; ++e) {
            s += (double) dx[i*E + e]*dx[i*E + e];
        }
        for (int e = 0; e < E; ++e) {
            r_sum[i*E + e] = dx[i*E + e]/sqrt(s/E + (double) 1e-8f)*dw1[e] + dr[i*E + e];
            t += r_sum[i*E + e]*r_sum[i*E + e];
        }
        for (int e = 0; e < E; ++e) {
            r_norm[i*E + e] = r_sum[i*E + e]/sqrt(t/E + (double) 1e-5f)*dw2[e];
        }
    }
    const auto hash = [](std::initializer_list<std::pair<const void *, size_t>> parts) {
        uint64_t h = 14695981039346656037ull;
        for (const auto & [data, size] : parts) {
            for (size_t i = 0; i < size; ++i) {
                h = (h ^ ((const uint8_t *) data)[i])*1099511628211ull;
            }
        }
        return (unsigned long long) h;
    };
    printf("n_kv %d, N %d, rope %d, tree %d, first position %d, hash of the cache %016llx, of the norms %016llx\n", n_kv, N, rope, tree, pos0,
        hash({ { dck.data(), dck.size() }, { dcv.data(), dcv.size() } }),
        hash({ { o_sum.data(), o_sum.size()*sizeof(float) }, { o_norm.data(), o_norm.size()*sizeof(float) } }));
    report("k cells", ck_new, ck_ref);
    report("v cells", cv_new, cv_ref);
    const char * mode = getenv("SMALLOPS");
    if (mode && (atoi(mode) & 3) != 3) { // the fused kernels keep Q in their own format
        report("q", o_q, r_q);
    }
    report("attention", o_attn, r_attn);
    report("sum", o_sum, r_sum);
    report("norm", o_norm, r_norm);
}

// S1 (sparse maskfree) parity: Q4_1 K/V cache, no mask tensor, positions packed
// as (seq << 23) | position, one unique sequence per query row (n_seqs_unq = N,
// so n_rows == n_seqs_unq as S1 requires). The FP64 reference dequantizes the
// Q4_1 cache read back after compute and applies the same keep rule as
// so_s1_keep() in smallops-fattn.cuh, independently of any kernel.
//
// Parity is S1 vs the non-S1 maskfree kernel on identical inputs (same Q8BLK
// Q quantization, same cache), compared via the S1Q41_DUMP binary outputs:
// S1 is required to use the q8blk Q format, whose int8-per-32 rounding alone
// gives ~1e-2 FP64 error (cf. GLIMMER_Q8_ATTN=1 on the Q8_0 test), so a
// <0.005 FP64 gate would fail every q8blk kernel, S1 or not. The FP64 line is
// therefore reported for both runs and they must agree with each other.
// With GLIMMER_S1_ATTN=0 the cache is padded to a multiple of 64 (pad cells
// have kv_pos=-1 and are never kept): non-S1 kernels tile in SO_NB=64 batches
// and would drop a remainder, as production caches never have one. S1 runs on
// the exact (possibly non-multiple-of-32) n_kv. S1Q41_DUMP=<path> writes the
// raw float output for an on/off max-diff comparison.
static void run_s1_q4_1(ggml_backend_t backend, int N, int n_kv, int n_swa) {
    if (N < 1) {
        printf("S1Q41 N=%d too small (S1 requires n_rows == n_seqs_unq >= 1)\n", N);
        return;
    }
    const char * s1_env = getenv("GLIMMER_S1_ATTN");
    const bool s1_on = !s1_env || atoi(s1_env) != 0;
    // S1 engages iff N > 1 (maskfree_skip) or N == 1 with n_kv >= 4096
    // (single_long); only then may the cache stay unpadded. Otherwise the
    // non-S1 path needs a multiple of SO_NB (64), and upstream FA aborts on
    // compact masks for non-multiples.
    const bool s1_engages = s1_on && (N > 1 || (N == 1 && n_kv >= 4096));
    const int n_kv_phys = s1_engages ? n_kv : ((n_kv + 63)/64)*64;
    ggml_context_ptr ctx_in{ggml_init({ggml_tensor_overhead()*64, nullptr, true})};
    ggml_context_ptr ctx   {ggml_init({ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true})};
    ggml_context * ci = ctx_in.get();
    ggml_context * c  = ctx.get();
    const int E = 6656;

    auto * q  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 32, N);
    auto * k  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 2, N);
    auto * v  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 2, N);
    auto * g  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 4096, N);
    auto * wq = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 128);
    auto * wk = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 128);
    auto * x  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, E, N);
    auto * r  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, E, N);
    auto * w1 = ggml_new_tensor_1d(ci, GGML_TYPE_F32, E);
    auto * w2 = ggml_new_tensor_1d(ci, GGML_TYPE_F32, E);
    auto * h64  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 64, 64);
    auto * h128 = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 128, 128);
    auto * pos  = ggml_new_tensor_1d(ci, GGML_TYPE_I32, N);
    auto * idx  = ggml_new_tensor_1d(ci, GGML_TYPE_I64, N);
    auto * kv_pos = ggml_new_tensor_1d(ci, GGML_TYPE_I32, n_kv_phys);
    auto * q_pos  = ggml_new_tensor_1d(ci, GGML_TYPE_I32, N);
    auto * ck = ggml_new_tensor_2d(ci, GGML_TYPE_Q4_1, 256, n_kv_phys);
    auto * cv = ggml_new_tensor_2d(ci, GGML_TYPE_Q4_1, 256, n_kv_phys);
    ggml_backend_buffer_ptr buf{ggml_backend_alloc_ctx_tensors(ci, backend)};

    std::mt19937 rng(42);
    std::normal_distribution<float> gauss;
    const auto fill = [&](ggml_tensor * t, float scale, float shift = 0.0f) {
        std::vector<float> d(ggml_nelements(t));
        for (float & y : d) {
            y = gauss(rng)*scale + shift;
        }
        ggml_backend_tensor_set(t, d.data(), 0, ggml_nbytes(t));
        return d;
    };
    const auto dq = fill(q, 2), dk = fill(k, 2), dv = fill(v, 1), dg = fill(g, 2), dx = fill(x, 3), dr = fill(r, 5);
    const auto dwq = fill(wq, 0.2f, 2.5f), dwk = fill(wk, 0, 1), dw1 = fill(w1, 0.3f, 1), dw2 = fill(w2, 0.3f, 1);
    for (ggml_tensor * h : { h64, h128 }) {
        const int n = h->ne[0];
        std::vector<float> d(n*n);
        for (int i = 0; i < n*n; ++i) {
            d[i] = (popcnt((i/n) & (i%n)) % 2 ? -1 : 1)/sqrtf(n);
        }
        ggml_backend_tensor_set(h, d.data(), 0, ggml_nbytes(h));
    }
    // Rope positions are plain 0..N-1; the new row of each sequence lands in a
    // scattered, unique cell (37 is coprime with every tested n_kv).
    std::vector<int32_t> dpos(N);
    std::vector<int64_t> didx(N);
    for (int i = 0; i < N; ++i) {
        dpos[i] = i;
        didx[i] = (int64_t) ((i*37) % n_kv);
    }
    ggml_backend_tensor_set(pos, dpos.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(idx, didx.data(), 0, ggml_nbytes(idx));
    // kv_pos[j] = (seq=j%N << 23) | kvp=j/N, so every sequence's cells are
    // visible to its query row; q_p is the largest kvp of that sequence. The
    // new cell of row i is re-assigned to sequence i at that largest kvp, so
    // each row keeps at least its own cell (including n_swa > 0).
    std::vector<int32_t> dkv(n_kv_phys, -1), dqpos(N);
    std::vector<int> q_p_max(N, -1);
    for (int j = 0; j < n_kv; ++j) {
        dkv[j] = ((j % N) << 23) | (j / N);
        q_p_max[j % N] = std::max(q_p_max[j % N], j / N);
    }
    for (int i = 0; i < N; ++i) {
        dqpos[i] = (i << 23) | q_p_max[i];
        dkv[didx[i]] = (i << 23) | q_p_max[i];
    }
    ggml_backend_tensor_set(kv_pos, dkv.data(), 0, ggml_nbytes(kv_pos));
    ggml_backend_tensor_set(q_pos, dqpos.data(), 0, ggml_nbytes(q_pos));
    // Independent seeds per cache: the first n_kv rows must be identical
    // whether or not the S1-off run pads the cache to a multiple of 64
    // (a shared rng stream would shift the second cache's draws).
    std::vector<uint8_t> dck(ggml_nbytes(ck)), dcv(ggml_nbytes(cv));
    int cache_seed = 1000;
    for (auto * d : { &dck, &dcv }) {
        std::mt19937 rng_cache(cache_seed += 101);
        std::normal_distribution<float> gauss_cache;
        std::vector<float> f((size_t) 256*n_kv_phys);
        for (float & y : f) {
            y = gauss_cache(rng_cache);
        }
        ggml_quantize_chunk(GGML_TYPE_Q4_1, f.data(), d->data(), 0, n_kv_phys, 256, nullptr);
    }
    ggml_backend_tensor_set(ck, dck.data(), 0, dck.size());
    ggml_backend_tensor_set(cv, dcv.data(), 0, dcv.size());

    ggml_cgraph * gf = ggml_new_graph(c);
    const auto had = [&](ggml_tensor * t, ggml_tensor * h) {
        ggml_tensor * y = ggml_mul_mat(c, h, ggml_reshape_2d(c, t, h->ne[0], ggml_nelements(t)/h->ne[0]));
        ggml_mul_mat_set_hint(y, GGML_HINT_SRC0_IS_HADAMARD);
        return ggml_reshape_4d(c, y, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
    };
    const auto side = [&](ggml_tensor * t, ggml_tensor * w) {
        t = ggml_mul(c, ggml_rms_norm(c, t, 1e-5f), w);
        t = ggml_rope_ext(c, t, pos, nullptr, 128, 0, 131072, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        return had(t, h128);
    };
    ggml_tensor * q1 = side(q, wq);
    ggml_tensor * k1 = side(k, wk);
    ggml_tensor * v1 = had(v, h64);
    ggml_set_output(q1);
    ggml_build_forward_expand(gf, q1);
    ggml_build_forward_expand(gf, k1);
    ggml_build_forward_expand(gf, v1);
    ggml_build_forward_expand(gf, ggml_set_rows(c, ck, ggml_view_2d(c, k1, 256, N, k1->nb[2], 0), idx));
    ggml_build_forward_expand(gf, ggml_set_rows(c, cv, ggml_view_2d(c, v1, 256, N, v1->nb[2], 0), idx));
    const auto view = [&](ggml_tensor * t) {
        // Q4_1: 80 bytes per K/V head, 160 per cache row (cf. SO_RAW_Q4_1/SO_ROW_Q4_1)
        return ggml_permute(c, ggml_view_4d(c, t, 128, 2, n_kv_phys, 1, 80, 160, 160*n_kv_phys, 0), 0, 2, 1, 3);
    };
    ggml_tensor * fa = ggml_flash_attn_ext(c, ggml_permute(c, q1, 0, 2, 1, 3), view(ck), view(cv), nullptr, 1/sqrtf(128), 0, 0);
    ggml_flash_attn_ext_set_attn_pos(fa, kv_pos, q_pos, n_swa);
    const int32_t n_seqs_unq = N; // packed by llama-graph.cpp; S1 requires n_rows == n_seqs_unq
    memcpy(&fa->op_params[6], &n_seqs_unq, sizeof(int32_t));
    ggml_tensor * out = ggml_reshape_2d(c, fa, 4096, N);
    out = ggml_mul(c, had(out, h64), ggml_sigmoid(c, g));
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_backend_ptr cpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
    ggml_backend_t backends[] = { backend, cpu.get() };
    ggml_backend_sched_ptr sched{ggml_backend_sched_new(backends, nullptr, 2, 256, false, true)};
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
    const auto get = [](ggml_tensor * t) {
        std::vector<float> d(ggml_nelements(t));
        ggml_backend_tensor_get(t, d.data(), 0, ggml_nbytes(t));
        return d;
    };
    const auto o_attn = get(out);
    ggml_backend_tensor_get(ck, dck.data(), 0, dck.size());
    ggml_backend_tensor_get(cv, dcv.data(), 0, dcv.size());

    // FP64 reference, dequantizing Q4_1 directly: block = half2(d, m) + 16 qs bytes,
    // qs[i] low nibble = value i, high nibble = value i + 16, value = d*q + m.
    const auto row_of_q4_1 = [](const std::vector<uint8_t> & d, size_t cell, int head, double * y) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t * p = d.data() + cell*160 + head*80 + b*20;
            ggml_fp16_t hs[2];
            memcpy(hs, p, 4);
            const double dd = ggml_fp16_to_fp32(hs[0]), mm = ggml_fp16_to_fp32(hs[1]);
            for (int i = 0; i < 16; ++i) {
                y[32*b + i]     = dd*(p[4 + i] & 0x0F) + mm;
                y[32*b + 16 + i] = dd*((p[4 + i] >> 4) & 0x0F) + mm;
            }
        }
    };
    const auto ref_side = [&](const float * t, const std::vector<float> & w, int row, double * y) {
        double s = 0;
        for (int i = 0; i < 128; ++i) {
            s += (double) t[i]*t[i];
        }
        s = 1/sqrt(s/128 + (double) 1e-5f);
        for (int i = 0; i < 128; ++i) {
            y[i] = s*t[i]*w[i];
        }
        for (int i = 0; i < 128; i += 2) {
            const double a = dpos[row]*pow(10000.0, -i/128.0), x0 = y[i], x1 = y[i + 1];
            y[i]     = x0*cos(a) - x1*sin(a);
            y[i + 1] = x0*sin(a) + x1*cos(a);
        }
        hadamard(y, 128);
    };
    std::vector<double> r_attn(o_attn.size());
    long kept_total = 0;
    for (int i = 0; i < N; ++i) {
        const int32_t qp = dqpos[i], q_s = qp >> 23, q_p = qp & 0x7FFFFF;
        for (int h = 0; h < 32; ++h) {
            double y[128], t[128], o[128] = {}, top = -INFINITY, s = 0;
            ref_side(&dq[(i*32 + h)*128], dwq, i, y);
            std::vector<double> l(n_kv_phys, -INFINITY);
            for (int j = 0; j < n_kv_phys; ++j) {
                const int32_t p = dkv[j];
                if (p >= 0 && (p >> 23) == q_s && (p & 0x7FFFFF) <= q_p && (n_swa <= 0 || q_p - (p & 0x7FFFFF) < n_swa)) {
                    if (h == 0) {
                        ++kept_total;
                    }
                    row_of_q4_1(dck, j, h/16, t);
                    l[j] = 0;
                    for (int e = 0; e < 128; ++e) {
                        l[j] += y[e]*t[e]/sqrt(128.0);
                    }
                    top = std::max(top, l[j]);
                }
            }
            for (int j = 0; j < n_kv_phys; ++j) {
                if (l[j] > -INFINITY) {
                    const double p = exp(l[j] - top);
                    row_of_q4_1(dcv, j, h/16, t);
                    s += p;
                    for (int e = 0; e < 128; ++e) {
                        o[e] += p*t[e];
                    }
                }
            }
            hadamard(o, 64);
            hadamard(o + 64, 64);
            for (int e = 0; e < 128; ++e) {
                const size_t at = ((size_t) i*32 + h)*128 + e;
                r_attn[at] = o[e]/s/(1 + exp(-(double) dg[at]));
            }
        }
    }
    double max_abs = 0, err = 0, sum = 0;
    int argmax_match = 0;
    for (size_t i = 0; i < o_attn.size(); ++i) {
        const double d = o_attn[i] - r_attn[i];
        max_abs = std::max(max_abs, fabs(d));
        err += d*d;
        sum += r_attn[i]*r_attn[i];
    }
    for (int i = 0; i < N; ++i) {
        for (int h = 0; h < 32; ++h) {
            const size_t base = ((size_t) i*32 + h)*128;
            int ao = 0, ar = 0;
            for (int e = 1; e < 128; ++e) {
                if (o_attn[base + e] > o_attn[base + ao]) {
                    ao = e;
                }
                if (r_attn[base + e] > r_attn[base + ar]) {
                    ar = e;
                }
            }
            argmax_match += ao == ar;
        }
    }
    uint64_t hash = 14695981039346656037ull;
    for (float v : o_attn) {
        uint8_t b[sizeof(float)];
        memcpy(b, &v, sizeof(b));
        for (uint8_t byte : b) {
            hash = (hash ^ byte)*1099511628211ull;
        }
    }
    if (const char * dump = getenv("S1Q41_DUMP"); dump && dump[0]) {
        FILE * f = fopen(dump, "wb");
        if (f) {
            fwrite(o_attn.data(), sizeof(float), o_attn.size(), f);
            fclose(f);
        }
    }
    printf("S1Q41 N=%d n_kv=%d phys=%d n_swa=%d kept=%ld argmax_match=%.2f%% max_abs_diff=%.3e rms_rel=%.3e hash=%016llx\n",
        N, n_kv, n_kv_phys, n_swa, kept_total, 100.0*argmax_match/(N*32), max_abs, sqrt(err/sum), (unsigned long long) hash);
}

// Cascade S1: B=8 sequences sharing a 4096-cell q4_1 prefix plus 512 unique
// suffix cells each (kv_pos [n_kv, 2]), vs independent per-sequence attention
// over the same quantized cache (prefix + own suffix, legacy packed kv_pos).
// Both sides use the same q8blk Q quantization, so they must agree tightly.
static std::vector<float> cascade_graph_run(ggml_backend_t backend, int n_rows, int n_kv,
        const std::vector<int32_t> & dkv, const std::vector<int32_t> & dqpos,
        const std::vector<float> & dq, const std::vector<float> & dk, const std::vector<float> & dv,
        const std::vector<float> & dg, const std::vector<float> & dx, const std::vector<float> & dr,
        const std::vector<float> & dwq, const std::vector<float> & dwk,
        const std::vector<float> & dw1, const std::vector<float> & dw2,
        const std::vector<uint8_t> & dck, const std::vector<uint8_t> & dcv,
        const std::vector<int32_t> & dpos, const std::vector<int64_t> & didx) {
    ggml_context_ptr ctx_in{ggml_init({ggml_tensor_overhead()*64, nullptr, true})};
    ggml_context_ptr ctx   {ggml_init({ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true})};
    ggml_context * ci = ctx_in.get();
    ggml_context * c  = ctx.get();
    const int E = 6656;
    const int cascade = (int) dkv.size() == 2*n_kv;

    auto * q  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 32, n_rows);
    auto * k  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 2, n_rows);
    auto * v  = ggml_new_tensor_3d(ci, GGML_TYPE_F32, 128, 2, n_rows);
    auto * g  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 4096, n_rows);
    auto * wq = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 128);
    auto * wk = ggml_new_tensor_1d(ci, GGML_TYPE_F32, 128);
    auto * x  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, E, n_rows);
    auto * r  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, E, n_rows);
    auto * w1 = ggml_new_tensor_1d(ci, GGML_TYPE_F32, E);
    auto * w2 = ggml_new_tensor_1d(ci, GGML_TYPE_F32, E);
    auto * h64  = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 64, 64);
    auto * h128 = ggml_new_tensor_2d(ci, GGML_TYPE_F32, 128, 128);
    auto * pos  = ggml_new_tensor_1d(ci, GGML_TYPE_I32, n_rows);
    auto * idx  = ggml_new_tensor_1d(ci, GGML_TYPE_I64, n_rows);
    auto * kv_pos = cascade ? ggml_new_tensor_2d(ci, GGML_TYPE_I32, n_kv, 2)
                            : ggml_new_tensor_1d(ci, GGML_TYPE_I32, n_kv);
    auto * q_pos  = ggml_new_tensor_1d(ci, GGML_TYPE_I32, n_rows);
    auto * ck = ggml_new_tensor_2d(ci, GGML_TYPE_Q4_1, 256, n_kv);
    auto * cv = ggml_new_tensor_2d(ci, GGML_TYPE_Q4_1, 256, n_kv);
    ggml_backend_buffer_ptr buf{ggml_backend_alloc_ctx_tensors(ci, backend)};

    // the row selected by the caller (n_rows == 1: first row of the source set)
    const auto slice = [](const std::vector<float> & src, size_t row_bytes, int row, size_t n) {
        return std::vector<float>(src.begin() + row*row_bytes, src.begin() + row*row_bytes + n);
    };
    ggml_backend_tensor_set(q, n_rows == 1 ? slice(dq, 32*128, 0, 32*128).data() : dq.data(), 0,
        (size_t) n_rows*32*128*sizeof(float));
    ggml_backend_tensor_set(k, n_rows == 1 ? slice(dk, 2*128, 0, 2*128).data() : dk.data(), 0,
        (size_t) n_rows*2*128*sizeof(float));
    ggml_backend_tensor_set(v, n_rows == 1 ? slice(dv, 2*128, 0, 2*128).data() : dv.data(), 0,
        (size_t) n_rows*2*128*sizeof(float));
    ggml_backend_tensor_set(g, n_rows == 1 ? slice(dg, 4096, 0, 4096).data() : dg.data(), 0,
        (size_t) n_rows*4096*sizeof(float));
    ggml_backend_tensor_set(x, n_rows == 1 ? slice(dx, (size_t) E, 0, E).data() : dx.data(), 0,
        (size_t) n_rows*E*sizeof(float));
    ggml_backend_tensor_set(r, n_rows == 1 ? slice(dr, (size_t) E, 0, E).data() : dr.data(), 0,
        (size_t) n_rows*E*sizeof(float));
    ggml_backend_tensor_set(wq, dwq.data(), 0, dwq.size()*sizeof(float));
    ggml_backend_tensor_set(wk, dwk.data(), 0, dwk.size()*sizeof(float));
    ggml_backend_tensor_set(w1, dw1.data(), 0, dw1.size()*sizeof(float));
    ggml_backend_tensor_set(w2, dw2.data(), 0, dw2.size()*sizeof(float));
    for (ggml_tensor * h : { h64, h128 }) {
        const int n = h->ne[0];
        std::vector<float> d((size_t) n*n);
        for (int i = 0; i < n*n; ++i) {
            d[i] = (popcnt((i/n) & (i%n)) % 2 ? -1 : 1)/sqrtf(n);
        }
        ggml_backend_tensor_set(h, d.data(), 0, ggml_nbytes(h));
    }
    ggml_backend_tensor_set(pos, dpos.data(), 0, ggml_nbytes(pos));
    ggml_backend_tensor_set(idx, didx.data(), 0, ggml_nbytes(idx));
    ggml_backend_tensor_set(kv_pos, dkv.data(), 0, ggml_nbytes(kv_pos));
    ggml_backend_tensor_set(q_pos, dqpos.data(), 0, ggml_nbytes(q_pos));
    ggml_backend_tensor_set(ck, dck.data(), 0, dck.size());
    ggml_backend_tensor_set(cv, dcv.data(), 0, dcv.size());

    ggml_cgraph * gf = ggml_new_graph(c);
    const auto had = [&](ggml_tensor * tt, ggml_tensor * h) {
        ggml_tensor * y = ggml_mul_mat(c, h, ggml_reshape_2d(c, tt, h->ne[0], ggml_nelements(tt)/h->ne[0]));
        ggml_mul_mat_set_hint(y, GGML_HINT_SRC0_IS_HADAMARD);
        return ggml_reshape_4d(c, y, tt->ne[0], tt->ne[1], tt->ne[2], tt->ne[3]);
    };
    const auto side = [&](ggml_tensor * tt, ggml_tensor * w) {
        tt = ggml_mul(c, ggml_rms_norm(c, tt, 1e-5f), w);
        tt = ggml_rope_ext(c, tt, pos, nullptr, 128, 0, 131072, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        return had(tt, h128);
    };
    ggml_tensor * q1 = side(q, wq);
    ggml_tensor * k1 = side(k, wk);
    ggml_tensor * v1 = had(v, h64);
    ggml_set_output(q1);
    ggml_build_forward_expand(gf, q1);
    ggml_build_forward_expand(gf, k1);
    ggml_build_forward_expand(gf, v1);
    ggml_build_forward_expand(gf, ggml_set_rows(c, ck, ggml_view_2d(c, k1, 256, n_rows, k1->nb[2], 0), idx));
    ggml_build_forward_expand(gf, ggml_set_rows(c, cv, ggml_view_2d(c, v1, 256, n_rows, v1->nb[2], 0), idx));
    const auto view = [&](ggml_tensor * tt) {
        return ggml_permute(c, ggml_view_4d(c, tt, 128, 2, n_kv, 1, 80, 160, 160*n_kv, 0), 0, 2, 1, 3);
    };
    ggml_tensor * fa = ggml_flash_attn_ext(c, ggml_permute(c, q1, 0, 2, 1, 3), view(ck), view(cv), nullptr, 1/sqrtf(128), 0, 0);
    ggml_flash_attn_ext_set_attn_pos(fa, kv_pos, q_pos, 0);
    const int32_t n_seqs_unq = n_rows;
    memcpy(&fa->op_params[6], &n_seqs_unq, sizeof(int32_t));
    ggml_tensor * out = ggml_reshape_2d(c, fa, 4096, n_rows);
    out = ggml_mul(c, had(out, h64), ggml_sigmoid(c, g));
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_backend_ptr cpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
    ggml_backend_t backends[] = { backend, cpu.get() };
    ggml_backend_sched_ptr sched{ggml_backend_sched_new(backends, nullptr, 2, 256, false, true)};
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
    std::vector<float> o(4096*n_rows);
    ggml_backend_tensor_get(out, o.data(), 0, ggml_nbytes(out));
    return o;
}

static void run_cascade_s1(ggml_backend_t backend) {
    const int B = 8, n_prefix = 4096, n_suffix = 512;
    const int n_kv = n_prefix + B*n_suffix; // 8192
    const int q_p = n_prefix + n_suffix - 1; // 4607
    const int E = 6656;

    std::mt19937 rng(42);
    std::normal_distribution<float> gauss;
    const auto draw = [&](size_t n, float scale, float shift = 0.0f) {
        std::vector<float> d(n);
        for (float & y : d) {
            y = gauss(rng)*scale + shift;
        }
        return d;
    };
    const auto dq = draw((size_t) B*32*128, 2), dk = draw((size_t) B*2*128, 2), dv = draw((size_t) B*2*128, 1);
    const auto dg = draw((size_t) B*4096, 2), dx = draw((size_t) B*E, 3), dr = draw((size_t) B*E, 5);
    const auto dwq = draw(128, 0.2f, 2.5f), dwk = draw(128, 0, 1), dw1 = draw(E, 0.3f, 1), dw2 = draw(E, 0.3f, 1);

    std::vector<uint8_t> dck((size_t) 160*n_kv, 0), dcv(dck.size()); // Q4_1: 160 bytes per cache row
    int cache_seed = 1000;
    for (auto * d : { &dck, &dcv }) {
        std::mt19937 rng_cache(cache_seed += 101);
        std::normal_distribution<float> gauss_cache;
        std::vector<float> f((size_t) 256*n_kv);
        for (float & y : f) {
            y = gauss_cache(rng_cache);
        }
        ggml_quantize_chunk(GGML_TYPE_Q4_1, f.data(), d->data(), 0, n_kv, 256, nullptr);
    }

    // cascade kv_pos [n_kv, 2]: row 0 unpacked pos, row 1 slot bitmask
    std::vector<int32_t> dkv_cascade(2*n_kv, 0);
    for (int c = 0; c < n_prefix; ++c) {
        dkv_cascade[c] = c;
        dkv_cascade[n_kv + c] = (1 << B) - 1;
    }
    for (int s = 0; s < B; ++s) {
        for (int j = 0; j < n_suffix; ++j) {
            const int c = n_prefix + s*n_suffix + j;
            dkv_cascade[c] = n_prefix + j;
            dkv_cascade[n_kv + c] = 1 << s;
        }
    }
    std::vector<int32_t> dqpos_cascade(B);
    std::vector<int32_t> dpos_cascade(B, q_p);
    std::vector<int64_t> didx_cascade(B);
    for (int s = 0; s < B; ++s) {
        dqpos_cascade[s] = (s << 23) | q_p;
        didx_cascade[s] = n_prefix + s*n_suffix; // first suffix cell of seq s
    }
    const auto o_cascade = cascade_graph_run(backend, B, n_kv, dkv_cascade, dqpos_cascade,
        dq, dk, dv, dg, dx, dr, dwq, dwk, dw1, dw2, dck, dcv, dpos_cascade, didx_cascade);

    // independent: per sequence, prefix + own suffix, legacy packed kv_pos
    const auto extract_rows = [&](const std::vector<uint8_t> & src, int s) {
        std::vector<uint8_t> out((size_t) 160*(n_prefix + n_suffix));
        memcpy(out.data(), src.data(), (size_t) 160*n_prefix);
        memcpy(out.data() + (size_t) 160*n_prefix, src.data() + (size_t) 160*(n_prefix + s*n_suffix), (size_t) 160*n_suffix);
        return out;
    };
    std::vector<float> o_indep((size_t) B*4096);
    for (int s = 0; s < B; ++s) {
        // re-slice the full draws to this sequence's rows
        const auto sub = [&](const std::vector<float> & src, size_t row_bytes) {
            return std::vector<float>(src.begin() + s*row_bytes, src.begin() + (s + 1)*row_bytes);
        };
        const auto dq_s = sub(dq, 32*128), dk_s = sub(dk, 2*128), dv_s = sub(dv, 2*128);
        const auto dg_s = sub(dg, 4096), dx_s = sub(dx, (size_t) E), dr_s = sub(dr, (size_t) E);
        std::vector<int32_t> dkv(n_prefix + n_suffix);
        for (int c = 0; c < n_prefix; ++c) {
            dkv[c] = (s << 23) | c;
        }
        for (int j = 0; j < n_suffix; ++j) {
            dkv[n_prefix + j] = (s << 23) | (n_prefix + j);
        }
        const std::vector<int32_t> dqpos{ (s << 23) | q_p };
        const std::vector<int32_t> dpos{ q_p };
        const std::vector<int64_t> didx{ n_prefix }; // first suffix cell in the sub-cache
        const auto o_s = cascade_graph_run(backend, 1, n_prefix + n_suffix, dkv, dqpos,
            dq_s, dk_s, dv_s, dg_s, dx_s, dr_s, dwq, dwk, dw1, dw2,
            extract_rows(dck, s), extract_rows(dcv, s), dpos, didx);
        memcpy(o_indep.data() + (size_t) s*4096, o_s.data(), o_s.size()*sizeof(float));
    }

    double max_abs = 0;
    int argmax_match = 0;
    for (int s = 0; s < B; ++s) {
        for (int h = 0; h < 32; ++h) {
            const size_t base = ((size_t) s*32 + h)*128;
            int ao = 0, ai = 0;
            for (int e = 0; e < 128; ++e) {
                if (o_cascade[base + e] > o_cascade[base + ao]) { ao = e; }
                if (o_indep[base + e] > o_indep[base + ai]) { ai = e; }
            }
            argmax_match += ao == ai;
        }
        for (int e = 0; e < 4096; ++e) {
            max_abs = std::max(max_abs, fabs((double) o_cascade[(size_t) s*4096 + e] - (double) o_indep[(size_t) s*4096 + e]));
        }
    }
    const double argmax_pct = 100.0*argmax_match/(B*32);
    printf("CASCADE-S1 B=%d prefix=%d suffix=%d n_kv=%d argmax_match=%.2f%% max_abs_diff=%.3e %s\n",
        B, n_prefix, n_suffix, n_kv, argmax_pct, max_abs, (argmax_pct >= 99.5 && max_abs < 0.005) ? "PASS" : "FAIL");
}

// BF16 mul_mat for ncol = 1, 16, 17, 32, 64: exercises the 16-column tiles
// (nct = 1..4, grid.z = nct, tile-major act) against an FP64 reference with
// both operands rounded to BF16 exactly as the kernel rounds them.
static void run_bf16_parity(ggml_backend_t backend) {
    ggml_draftopt_set(512); // enable the own BF16 mul_mat kernel
    const int K = 256, N = 64; // nu = 4, N % 16 == 0
    for (const int ncol : { 1, 16, 17, 32, 64 }) {
        ggml_context_ptr ctx_in{ggml_init({ggml_tensor_overhead()*64, nullptr, true})};
        ggml_context_ptr ctx{ggml_init({ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true})};
        ggml_context * ci = ctx_in.get();
        ggml_context * c  = ctx.get();
        auto * w = ggml_new_tensor_2d(ci, GGML_TYPE_BF16, K, N);
        auto * x = ggml_new_tensor_2d(ci, GGML_TYPE_F32, K, ncol);
        ggml_backend_buffer_ptr buf{ggml_backend_alloc_ctx_tensors(ci, backend)};
        std::mt19937 rng(42 + ncol);
        std::uniform_real_distribution<float> uni(-0.25f, 0.25f);
        std::normal_distribution<float> gauss(0.0f, 0.5f);
        std::vector<ggml_bf16_t> dw((size_t) K*N);
        std::vector<float> dx((size_t) K*ncol);
        for (auto & b : dw) { b = ggml_fp32_to_bf16(uni(rng)); }
        for (auto & v : dx) { v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(gauss(rng))); }
        ggml_backend_tensor_set(w, dw.data(), 0, ggml_nbytes(w));
        ggml_backend_tensor_set(x, dx.data(), 0, ggml_nbytes(x));
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_tensor * out = ggml_mul_mat(c, w, x);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        ggml_backend_ptr cpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
        ggml_backend_t backends[] = { backend, cpu.get() };
        ggml_backend_sched_ptr sched{ggml_backend_sched_new(backends, nullptr, 2, 256, false, true)};
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
        std::vector<float> got((size_t) N*ncol);
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        double err = 0, sum = 0, worst = 0;
        for (int m = 0; m < ncol; ++m) {
            for (int n = 0; n < N; ++n) {
                double ref = 0;
                for (int k = 0; k < K; ++k) {
                    ref += (double) ggml_bf16_to_fp32(dw[(size_t) n*K + k]) * (double) dx[(size_t) m*K + k];
                }
                const double d = got[(size_t) m*N + n] - ref;
                err += d*d; sum += ref*ref; worst = std::max(worst, fabs(d));
            }
        }
        const double rms_rel = sqrt(err/sum);
        printf("BF16 ncol=%2d nct=%d rms_rel=%.3e max_abs=%.3e %s\n", ncol, (ncol + 15)/16, rms_rel, worst, rms_rel < 0.001 && worst < 1e-3 ? "PASS" : "FAIL");
    }
}

int main(int argc, char ** argv) {
    const auto arg = [&](int i, int def) { return argc > i ? atoi(argv[i]) : def; };
    if (argc >= 2 && std::strcmp(argv[1], "--bf16-parity") == 0) {
        ggml_backend_load_all();
        ggml_backend_ptr backend{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr)};
        if (!backend) { printf("no GPU, skipped\n"); return 0; }
        run_bf16_parity(backend.get());
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "--cascade-s1") == 0) {
        ggml_backend_load_all();
        ggml_backend_ptr backend{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr)};
        if (!backend) {
            printf("no GPU, skipped\n");
            return 0;
        }
        run_cascade_s1(backend.get());
        return 0;
    }
    if (argc >= 4 && std::strcmp(argv[1], "--s1-q4-1") == 0) {
        ggml_backend_load_all();
        ggml_backend_ptr backend{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr)};
        if (!backend) {
            printf("no GPU, skipped\n");
            return 0;
        }
        run_s1_q4_1(backend.get(), atoi(argv[2]), atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 0);
        return 0;
    }
    ggml_backend_load_all();
    ggml_backend_ptr backend{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr)};
    if (!backend) {
        printf("no GPU, skipped\n");
        return 0;
    }
    if (argc > 5) {
        for (int i = 5; i < argc; ++i) {
            run(backend.get(), arg(1, 0), arg(2, 0), arg(3, 0), arg(4, 0), atoi(argv[i]));
        }
    } else {
        for (int N : { 1, 7, 8, 16, 24 }) {
            run(backend.get(), arg(1, 2560), arg(2, 1), arg(3, 1), arg(4, 1000), N);
        }
    }
}
