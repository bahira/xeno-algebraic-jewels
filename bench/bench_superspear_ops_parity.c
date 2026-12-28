/*
 * bench_superspear_ops_parity.c — Must-Haves #4 & #8: Superspear Ops & Valuation Filter Parity
 *
 * Strictly parameterized with -I<superspear>/include so xeno-algebraic-jewels CI
 * stays completely independent of sibling repo checkout (MIT License).
 *
 * Benchmarks against FP64 ground truth over N = 100,000 points:
 *   1. spear_fast_silu_f32       (usecases/spear_fast_kernels.h) on [-12, 12]
 *   2. spear_fast_gelu_f32       (usecases/spear_fast_kernels.h) on [-12, 12]
 *   3. spear_fast_swiglu_f32     (usecases/spear_fast_kernels.h) on u,g in [-12, 12]
 *   4. spear_bf16_silu_stream    (usecases/spear_fast_kernels.h) on [-12, 12]
 *   5. spear_silu_fwd_bwd_f32    (usecases/spear_autograd_h1.h) on [-12, 12] (y and dy)
 *   6. spear_valuation_window_reject_f32 (usecases/spear_valuation_filter.h)
 *      vs spear_topk_fast_reject_f32 (usecases/spear_certified_filter.h)
 *      vs naive expf(-(x*x)) >= tau over 100,000 Gaussian RBF inputs (tau = 1e-4, 1e-2, 0.05, 0.20)
 *
 * Note: RMSNorm is NOT present in superspear/include headers; reported honestly.
 *
 * Compile:
 *   gcc -O3 -std=gnu11 -Wall -Wextra -Werror -I<superspear>/include \
 *       bench/bench_superspear_ops_parity.c -o build_superspear_ops.exe -lm
 */
#define _POSIX_C_SOURCE 200809L

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "usecases/spear_common.h"
#include "usecases/spear_fast_kernels.h"
#include "usecases/spear_autograd_h1.h"
#include "usecases/spear_certified_filter.h"
#include "usecases/spear_valuation_filter.h"

/* Exact FP64 ground truth definitions (matching superspear/include/spear_champions.h).
 * We avoid including the full 143-champion header here only because unrelated entries
 * carry an unused parameter 'e' that trips -Werror=unused-parameter. */
static inline double ref_silu_f64(double x) { return x / (1.0 + exp(-x)); }
static inline double ref_gelu_f64(double x) { return 0.5 * x * (1.0 + erf(x * 0.7071067811865476)); }
static inline double ref_swiglu_f64(double g, double u) { return u * (g / (1.0 + exp(-g))); }

static uint64_t g_rng = 0x59EA202612280008ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double ru01(void) {
    return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
}
static double rnorm(void) {
    double u1 = ru01();
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * ru01());
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t ulp_diff_f32(float a, float b) {
    if (a == b) return 0u;
    if (isnan(a) || isnan(b)) return UINT32_MAX;
    uint32_t ua = f2u(a), ub = f2u(b);
    int32_t ia = (ua >> 31) ? -(int32_t)(ua & 0x7FFFFFFFu) : (int32_t)ua;
    int32_t ib = (ub >> 31) ? -(int32_t)(ub & 0x7FFFFFFFu) : (int32_t)ub;
    int64_t d = (ia >= ib) ? ((int64_t)ia - (int64_t)ib) : ((int64_t)ib - (int64_t)ia);
    return (d > (int64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)d;
}

typedef struct {
    const char *name;
    const char *header;
    size_t n;
    double max_abs_err;
    double max_rel_err;
    double rmse;
    uint32_t max_ulp;
    double mean_ulp;
    double op_ms;
    double ref_f32_ms;
    double speedup_vs_ref;
    double sink;
} op_stats_t;

static void compute_err_stats(
    const float *got, const double *ref64, size_t n,
    op_stats_t *st, double rel_floor)
{
    double mx_abs = 0.0, mx_rel = 0.0, sum_sq = 0.0, sum_ulp = 0.0;
    uint32_t mx_ulp = 0u;
    for (size_t i = 0; i < n; i++) {
        double d = (double)got[i] - ref64[i];
        double ad = fabs(d);
        if (ad > mx_abs) mx_abs = ad;
        double denom = fmax(fabs(ref64[i]), rel_floor);
        double rel = ad / denom;
        if (rel > mx_rel) mx_rel = rel;
        sum_sq += d * d;
        float rf = (float)ref64[i];
        uint32_t u = ulp_diff_f32(got[i], rf);
        if (u > mx_ulp) mx_ulp = u;
        sum_ulp += (double)u;
    }
    st->max_abs_err = mx_abs;
    st->max_rel_err = mx_rel;
    st->rmse = sqrt(sum_sq / (double)n);
    st->max_ulp = mx_ulp;
    st->mean_ulp = sum_ulp / (double)n;
}

static void print_op_json(FILE *fp, const op_stats_t *s, int comma) {
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"op\": \"%s\",\n", s->name);
    fprintf(fp, "      \"header\": \"%s\",\n", s->header);
    fprintf(fp, "      \"n\": %zu,\n", s->n);
    fprintf(fp, "      \"domain\": \"[-12, 12]\",\n");
    fprintf(fp, "      \"max_abs_err\": %.6e,\n", s->max_abs_err);
    fprintf(fp, "      \"max_rel_err\": %.6e,\n", s->max_rel_err);
    fprintf(fp, "      \"rmse\": %.6e,\n", s->rmse);
    fprintf(fp, "      \"max_ulp_vs_f32_ref\": %u,\n", s->max_ulp);
    fprintf(fp, "      \"mean_ulp_vs_f32_ref\": %.2f,\n", s->mean_ulp);
    fprintf(fp, "      \"spear_ms_avg\": %.5f,\n", s->op_ms);
    fprintf(fp, "      \"libm_f32_ms_avg\": %.5f,\n", s->ref_f32_ms);
    fprintf(fp, "      \"speedup_vs_libm_f32\": %.2f\n", s->speedup_vs_ref);
    fprintf(fp, "    }%s\n", comma ? "," : "");
}

int main(int argc, char **argv) {
    const char *out_path = (argc > 1) ? argv[1] : "results/superspear_ops_parity.json";
    const size_t N = 100000;
    const int ITERS = 50;
    const int RBF_ITERS = 200;

    float    *x      = (float    *)malloc(N * sizeof(float));
    float    *u      = (float    *)malloc(N * sizeof(float));
    float    *out    = (float    *)malloc(N * sizeof(float));
    float    *out_dy = (float    *)malloc(N * sizeof(float));
    float    *ref_f  = (float    *)malloc(N * sizeof(float));
    uint16_t *x_bf16 = (uint16_t *)malloc(N * sizeof(uint16_t));
    uint16_t *y_bf16 = (uint16_t *)malloc(N * sizeof(uint16_t));
    double   *ref64  = (double   *)malloc(N * sizeof(double));
    double   *ref_dy = (double   *)malloc(N * sizeof(double));
    float    *rbf_x  = (float    *)malloc(N * sizeof(float));
    uint8_t  *mask0  = (uint8_t  *)malloc(N);
    uint8_t  *mask1  = (uint8_t  *)malloc(N);
    uint8_t  *maski  = (uint8_t  *)malloc(N);
    uint8_t  *maske  = (uint8_t  *)malloc(N);

    /* Uniform sweep across [-12, 12] + pseudo-random u in [-12, 12] for SwiGLU */
    for (size_t i = 0; i < N; i++) {
        double xv = -12.0 + 24.0 * ((double)i / (double)(N - 1));
        x[i] = (float)xv;
        x_bf16[i] = spear_f32_to_bf16(x[i]);
        u[i] = (float)(-12.0 + 24.0 * ru01());
        /* Realistic Gaussian RBF inputs (sigma = 2.0 to mirror attention score tails) */
        rbf_x[i] = (float)(2.0 * rnorm());
    }

    double t0, t1, sink = 0.0;
    op_stats_t ops[6];
    memset(ops, 0, sizeof(ops));

    /* 1. SiLU (FP32) */
    for (size_t i = 0; i < N; i++) ref64[i] = ref_silu_f64((double)x[i]);
    spear_fast_silu_f32(x, out, N);
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        spear_fast_silu_f32(x, out, N);
        sink += (double)out[it & 1023];
    }
    t1 = now_ms();
    ops[0].op_ms = (t1 - t0) / ITERS;
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        for (size_t i = 0; i < N; i++) ref_f[i] = x[i] / (1.0f + expf(-x[i]));
        sink += (double)ref_f[it & 1023];
    }
    t1 = now_ms();
    ops[0].ref_f32_ms = (t1 - t0) / ITERS;
    ops[0].speedup_vs_ref = ops[0].ref_f32_ms / fmax(ops[0].op_ms, 1e-9);
    ops[0].name = "spear_fast_silu_f32";
    ops[0].header = "usecases/spear_fast_kernels.h";
    ops[0].n = N;
    compute_err_stats(out, ref64, N, &ops[0], 1e-3);

    /* 2. GELU (FP32) */
    for (size_t i = 0; i < N; i++) ref64[i] = ref_gelu_f64((double)x[i]);
    spear_fast_gelu_f32(x, out, N);
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        spear_fast_gelu_f32(x, out, N);
        sink += (double)out[it & 1023];
    }
    t1 = now_ms();
    ops[1].op_ms = (t1 - t0) / ITERS;
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        for (size_t i = 0; i < N; i++) ref_f[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.7071067811865476f));
        sink += (double)ref_f[it & 1023];
    }
    t1 = now_ms();
    ops[1].ref_f32_ms = (t1 - t0) / ITERS;
    ops[1].speedup_vs_ref = ops[1].ref_f32_ms / fmax(ops[1].op_ms, 1e-9);
    ops[1].name = "spear_fast_gelu_f32";
    ops[1].header = "usecases/spear_fast_kernels.h";
    ops[1].n = N;
    compute_err_stats(out, ref64, N, &ops[1], 1e-3);

    /* 3. SwiGLU (FP32) */
    for (size_t i = 0; i < N; i++) ref64[i] = ref_swiglu_f64((double)x[i], (double)u[i]);
    spear_fast_swiglu_f32(u, x, out, N);
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        spear_fast_swiglu_f32(u, x, out, N);
        sink += (double)out[it & 1023];
    }
    t1 = now_ms();
    ops[2].op_ms = (t1 - t0) / ITERS;
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        for (size_t i = 0; i < N; i++) ref_f[i] = u[i] * (x[i] / (1.0f + expf(-x[i])));
        sink += (double)ref_f[it & 1023];
    }
    t1 = now_ms();
    ops[2].ref_f32_ms = (t1 - t0) / ITERS;
    ops[2].speedup_vs_ref = ops[2].ref_f32_ms / fmax(ops[2].op_ms, 1e-9);
    ops[2].name = "spear_fast_swiglu_f32";
    ops[2].header = "usecases/spear_fast_kernels.h";
    ops[2].n = N;
    compute_err_stats(out, ref64, N, &ops[2], 1e-3);

    /* 4. BF16 SiLU Stream */
    for (size_t i = 0; i < N; i++) ref64[i] = ref_silu_f64((double)spear_bf16_to_f32(x_bf16[i]));
    spear_bf16_silu_stream(x_bf16, y_bf16, N);
    for (size_t i = 0; i < N; i++) out[i] = spear_bf16_to_f32(y_bf16[i]);
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        spear_bf16_silu_stream(x_bf16, y_bf16, N);
        sink += (double)y_bf16[it & 1023];
    }
    t1 = now_ms();
    ops[3].op_ms = (t1 - t0) / ITERS;
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        for (size_t i = 0; i < N; i++) {
            float xf = spear_bf16_to_f32(x_bf16[i]);
            y_bf16[i] = spear_f32_to_bf16(xf / (1.0f + expf(-xf)));
        }
        sink += (double)y_bf16[it & 1023];
    }
    t1 = now_ms();
    ops[3].ref_f32_ms = (t1 - t0) / ITERS;
    ops[3].speedup_vs_ref = ops[3].ref_f32_ms / fmax(ops[3].op_ms, 1e-9);
    ops[3].name = "spear_bf16_silu_stream";
    ops[3].header = "usecases/spear_fast_kernels.h";
    ops[3].n = N;
    compute_err_stats(out, ref64, N, &ops[3], 1e-3);

    /* 5. Sobolev H1 SiLU forward + derivative */
    for (size_t i = 0; i < N; i++) {
        double xd = (double)x[i];
        double sig = 1.0 / (1.0 + exp(-xd));
        ref64[i] = xd * sig;
        ref_dy[i] = sig * (1.0 + xd * (1.0 - sig));
    }
    spear_silu_fwd_bwd_f32(x, out, out_dy, N);
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        spear_silu_fwd_bwd_f32(x, out, out_dy, N);
        sink += (double)out[it & 1023] + (double)out_dy[it & 1023];
    }
    t1 = now_ms();
    ops[4].op_ms = (t1 - t0) / ITERS;
    t0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        for (size_t i = 0; i < N; i++) {
            float xi = x[i];
            float sig = 1.0f / (1.0f + expf(-xi));
            ref_f[i] = xi * sig;
            out_dy[i] = sig * (1.0f + xi * (1.0f - sig));
        }
        sink += (double)ref_f[it & 1023] + (double)out_dy[it & 1023];
    }
    t1 = now_ms();
    ops[4].ref_f32_ms = (t1 - t0) / ITERS;
    ops[4].speedup_vs_ref = ops[4].ref_f32_ms / fmax(ops[4].op_ms, 1e-9);
    ops[4].name = "spear_silu_fwd_bwd_f32_y";
    ops[4].header = "usecases/spear_autograd_h1.h";
    ops[4].n = N;
    compute_err_stats(out, ref64, N, &ops[4], 1e-3);

    /* Recompute dy cleanly (overwrite above cleared out_dy during ref loop) */
    spear_silu_fwd_bwd_f32(x, out, out_dy, N);
    ops[5].name = "spear_silu_fwd_bwd_f32_dy";
    ops[5].header = "usecases/spear_autograd_h1.h";
    ops[5].n = N;
    ops[5].op_ms = ops[4].op_ms;
    ops[5].ref_f32_ms = ops[4].ref_f32_ms;
    ops[5].speedup_vs_ref = ops[4].speedup_vs_ref;
    compute_err_stats(out_dy, ref_dy, N, &ops[5], 1e-3);

    /* 6. Valuation-window 0-mul RBF pre-filter over 100,000 Gaussian inputs */
    const float taus[4] = {1e-4f, 1e-2f, 0.05f, 0.20f};
    int all_rbf_0fn = 1;

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot write %s\n", out_path);
        return 1;
    }

    fprintf(fp, "{\n");
    fprintf(fp, "  \"benchmark\": \"superspear_ops_parity\",\n");
    fprintf(fp, "  \"n_points\": %zu,\n", N);
    fprintf(fp, "  \"domain\": \"[-12, 12]\",\n");
    fprintf(fp, "  \"rmsnorm_note\": \"No RMSNorm kernel exists in superspear/include/*.h or include/usecases/*.h; not fabricated.\",\n");
    fprintf(fp, "  \"activation_note\": \"spear_fast_{silu,gelu,swiglu}_f32 use algebraic sqrt surrogates (0 expf/erff) designed for speed; errors below are exact measured deviations vs FP64 ground truth (spear_champions.h).\",\n");
    fprintf(fp, "  \"ops\": [\n");
    for (int k = 0; k < 6; k++) print_op_json(fp, &ops[k], k < 5);
    fprintf(fp, "  ],\n");

    fprintf(fp, "  \"valuation_rbf_filter\": {\n");
    fprintf(fp, "    \"header\": \"usecases/spear_valuation_filter.h\",\n");
    fprintf(fp, "    \"companion_header\": \"usecases/spear_certified_filter.h\",\n");
    fprintf(fp, "    \"n_inputs\": %zu,\n", N);
    fprintf(fp, "    \"input_dist\": \"N(0, sigma=2.0)\",\n");
    fprintf(fp, "    \"thresholds\": [\n");

    for (int ti = 0; ti < 4; ti++) {
        float tau = taus[ti];
        size_t p0 = 0, p1 = 0, pi = 0, pe = 0;

        /* Ground truth via expf(-(x*x)) >= tau (and FP64 check) */
        size_t true_keep = 0;
        t0 = now_ms();
        for (int it = 0; it < RBF_ITERS; it++) {
            pe = 0;
            for (size_t i = 0; i < N; i++) {
                float v = expf(-(rbf_x[i] * rbf_x[i]));
                uint8_t k = (uint8_t)(v >= tau);
                maske[i] = k;
                pe += (size_t)(1u - k);
            }
            sink += (double)pe;
        }
        t1 = now_ms();
        double expf_ms = (t1 - t0) / RBF_ITERS;
        true_keep = N - pe;

        /* Dyadic 8-bit mode (0) */
        t0 = now_ms();
        for (int it = 0; it < RBF_ITERS; it++) {
            spear_valuation_window_reject_f32(rbf_x, N, tau, 0, mask0, &p0);
            sink += (double)p0;
        }
        t1 = now_ms();
        double dyadic_ms = (t1 - t0) / RBF_ITERS;

        /* Exact IEEE-754 bit-order mode (1) */
        t0 = now_ms();
        for (int it = 0; it < RBF_ITERS; it++) {
            spear_valuation_window_reject_f32(rbf_x, N, tau, 1, mask1, &p1);
            sink += (double)p1;
        }
        t1 = now_ms();
        double bitord_ms = (t1 - t0) / RBF_ITERS;

        /* Certified interval B&B upper envelope (spear_certified_filter.h) */
        t0 = now_ms();
        for (int it = 0; it < RBF_ITERS; it++) {
            spear_topk_fast_reject_f32(rbf_x, N, tau, maski, &pi);
            sink += (double)pi;
        }
        t1 = now_ms();
        double ivl_ms = (t1 - t0) / RBF_ITERS;

        /* False negative audit against BOTH expf and FP64 exp(-(x*x)) */
        size_t fn0 = 0, fn1 = 0, fni = 0;
        for (size_t i = 0; i < N; i++) {
            double xd = (double)rbf_x[i];
            int keep_truth = (exp(-(xd * xd)) >= (double)tau) || (maske[i] != 0);
            if (keep_truth) {
                if (!mask0[i]) fn0++;
                if (!mask1[i]) fn1++;
                if (!maski[i]) fni++;
            }
        }
        if (fn0 != 0 || fn1 != 0) all_rbf_0fn = 0;

        fprintf(fp, "      {\n");
        fprintf(fp, "        \"tau\": %.4g,\n", (double)tau);
        fprintf(fp, "        \"true_kept\": %zu,\n", true_keep);
        fprintf(fp, "        \"true_pruned_pct\": %.2f,\n", 100.0 * (double)pe / (double)N);
        fprintf(fp, "        \"dyadic_pruned_pct\": %.2f,\n", 100.0 * (double)p0 / (double)N);
        fprintf(fp, "        \"dyadic_fn\": %zu,\n", fn0);
        fprintf(fp, "        \"dyadic_ms_avg\": %.5f,\n", dyadic_ms);
        fprintf(fp, "        \"dyadic_speedup_vs_expf\": %.2f,\n", expf_ms / fmax(dyadic_ms, 1e-9));
        fprintf(fp, "        \"bitord_pruned_pct\": %.2f,\n", 100.0 * (double)p1 / (double)N);
        fprintf(fp, "        \"bitord_fn\": %zu,\n", fn1);
        fprintf(fp, "        \"bitord_ms_avg\": %.5f,\n", bitord_ms);
        fprintf(fp, "        \"bitord_speedup_vs_expf\": %.2f,\n", expf_ms / fmax(bitord_ms, 1e-9));
        fprintf(fp, "        \"interval_bb_pruned_pct\": %.2f,\n", 100.0 * (double)pi / (double)N);
        fprintf(fp, "        \"interval_bb_fn\": %zu,\n", fni);
        fprintf(fp, "        \"interval_bb_ms_avg\": %.5f,\n", ivl_ms);
        fprintf(fp, "        \"interval_bb_speedup_vs_expf\": %.2f,\n", expf_ms / fmax(ivl_ms, 1e-9));
        fprintf(fp, "        \"expf_ms_avg\": %.5f\n", expf_ms);
        fprintf(fp, "      }%s\n", (ti < 3) ? "," : "");

        printf("  RBF tau=%.4g: dyadic=%.2f%% (fn=%zu, %.2fx) | bitord=%.2f%% (fn=%zu, %.2fx) | ivl=%.2f%% (fn=%zu, %.2fx)\n",
               (double)tau,
               100.0 * (double)p0 / (double)N, fn0, expf_ms / fmax(dyadic_ms, 1e-9),
               100.0 * (double)p1 / (double)N, fn1, expf_ms / fmax(bitord_ms, 1e-9),
               100.0 * (double)pi / (double)N, fni, expf_ms / fmax(ivl_ms, 1e-9));
    }
    fprintf(fp, "    ],\n");
    fprintf(fp, "    \"all_valuation_0fn\": %s\n", all_rbf_0fn ? "true" : "false");
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"sink\": %.6e,\n", sink);
    fprintf(fp, "  \"all_pass\": %s\n", all_rbf_0fn ? "true" : "false");
    fprintf(fp, "}\n");
    fclose(fp);

    printf("bench_superspear_ops_parity -> %s\n", out_path);
    for (int k = 0; k < 6; k++) {
        printf("  %-26s max_abs=%.3e max_rel=%.3e rmse=%.3e max_ulp=%u %.2fx\n",
               ops[k].name, ops[k].max_abs_err, ops[k].max_rel_err,
               ops[k].rmse, ops[k].max_ulp, ops[k].speedup_vs_ref);
    }

    free(x); free(u); free(out); free(out_dy); free(ref_f);
    free(x_bf16); free(y_bf16); free(ref64); free(ref_dy);
    free(rbf_x); free(mask0); free(mask1); free(maski); free(maske);
    return all_rbf_0fn ? 0 : 2;
}
