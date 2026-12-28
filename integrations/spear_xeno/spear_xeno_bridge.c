#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"
#include "spear_certified_filter.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng = 0x5350454152584A31ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double ru01(void) { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
static double rnorm(void) {
    double u1 = ru01(); if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * ru01());
}
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    const char *out_json = (argc > 1) ? argv[1] : "results/spear_xeno_bridge.json";
    const char *out_gb10 = (argc > 2) ? argv[2] : "results/spear_gb10_verified_sample.json";

    /* ------------------------------------------------------------------
     * A. SPEAR certified RBF upper envelope fast-reject (0 false negs)
     * ------------------------------------------------------------------ */
    const size_t N = 4194304u; /* 4M scores (16 MiB f32) */
    float *xs = (float *)malloc(N * sizeof(float));
    uint8_t *mask = (uint8_t *)malloc(N);
    if (!xs || !mask) { free(xs); free(mask); return 1; }
    for (size_t i = 0; i < N; i++) {
        xs[i] = (float)(rnorm() * 1.45);
        if (xs[i] < -3.0f) xs[i] = -3.0f;
        if (xs[i] >  3.0f) xs[i] =  3.0f;
    }
    const float thr = 0.20f; /* Keep exact exp(-x^2) >= 0.20 */

    /* Warmup */
    size_t pruned = 0;
    spear_topk_fast_reject_f32(xs, N, thr, mask, &pruned);

    /* Baseline: naive exact expf(-x^2) for every element */
    double t0 = now_ms();
    double z_naive = 0.0;
    size_t kept_naive = 0;
    for (size_t i = 0; i < N; i++) {
        float v = expf(-(xs[i] * xs[i]));
        if (v >= thr) { z_naive += (double)v; kept_naive++; }
    }
    double naive_ms = now_ms() - t0;

    /* SPEAR certified fast-reject + exact expf ONLY on survivors */
    double t1 = now_ms();
    pruned = 0;
    double z_opt = 0.0;
    size_t kept_opt = 0;
    for (size_t i = 0; i < N; i++) {
        float ub = spear_rbf_upper_bound_f32(xs[i]);
        if (ub >= thr) {
            float v = expf(-(xs[i] * xs[i]));
            if (v >= thr) { z_opt += (double)v; kept_opt++; }
        } else {
            pruned++;
        }
    }
    double opt_ms = now_ms() - t1;

    /* Verify ZERO false negatives & exact Z match */
    size_t fn = 0;
    for (size_t i = 0; i < N; i++) {
        if (spear_rbf_upper_bound_f32(xs[i]) < thr && expf(-(xs[i] * xs[i])) >= thr) fn++;
    }
    double dz_rel = fabs(z_opt - z_naive) / (z_naive > 1e-30 ? z_naive : 1.0);
    double prune_pct = 100.0 * (double)pruned / (double)N;
    free(xs); free(mask);
    if (fn != 0 || kept_opt != kept_naive || dz_rel > 1e-12) {
        fprintf(stderr, "FAIL SPEAR certified filter: fn=%zu kept=%zu/%zu dz=%.3e\n", fn, kept_opt, kept_naive, dz_rel);
        return 1;
    }

    /* ------------------------------------------------------------------
     * B. Kulisch92 & Welford-Bucket for SPEAR ultra-low-MSE ledger check
     * ------------------------------------------------------------------ */
    double a_ext[5] = {1e16, 1e8, 1.5e-15, -1e8, -1e16};
    double b_ext[5] = {1e16, 1e8, 1.0,      1e8,  1e16};
    double mse_naive = 0.0;
    for (int i = 0; i < 5; i++) mse_naive += a_ext[i] * b_ext[i];
    double mse_kulisch = xj_kulisch_dot_f64(a_ext, b_ext, 5u);
    double mse_err = fabs(mse_kulisch - 1.5e-15);

    float wf[4096];
    double sw = 0.0;
    for (int i = 0; i < 4096; i++) { wf[i] = 1e7f + ((float)(i % 201) - 100.0f) * 0.01f; sw += wf[i]; }
    double mw = sw / 4096.0, vw_ref = 0.0;
    for (int i = 0; i < 4096; i++) { double d = wf[i] - mw; vw_ref += d * d; }
    vw_ref /= 4096.0;
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = 0; i < 4096; i++) { s1 += wf[i]; s2 += wf[i] * wf[i]; }
    double var_naive = (double)(s2 / 4096.0f - (s1 / 4096.0f) * (s1 / 4096.0f));
    double wb_m = 0.0, wb_v = 0.0;
    xj_welford_bucket_f32(wf, 4096u, &wb_m, &wb_v);
    if (mse_err > 1e-30 || fabs(wb_v - vw_ref) > 1e-12) {
        fprintf(stderr, "FAIL Kulisch/Welford check: mse_err=%.3e var_err=%.3e\n", mse_err, fabs(wb_v - vw_ref));
        return 1;
    }

    /* ------------------------------------------------------------------
     * C. Freivalds BF16 receipt embedded in SPEAR GB10 receipt schema
     * ------------------------------------------------------------------ */
    const size_t R = 128, C = 256;
    uint16_t *Wb = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    uint16_t *xb = (uint16_t *)malloc(C * sizeof(uint16_t));
    uint64_t *yb = (uint64_t *)malloc(R * sizeof(uint64_t));
    if (!Wb || !xb || !yb) { free(Wb); free(xb); free(yb); return 1; }
    for (size_t i = 0; i < R * C; i++) Wb[i] = spear_f32_to_bf16((float)(rnorm() * 0.05));
    for (size_t j = 0; j < C; j++) xb[j] = spear_f32_to_bf16((float)(rnorm() * 0.2));
    for (size_t i = 0; i < R; i++) yb[i] = xj_bf16_dot_m61(Wb + i * C, xb, C);

    double tf = now_ms();
    int ok1 = xj_freivalds_bf16_matvec_f61(Wb, xb, yb, R, C, 0x51EA2026ULL);
    int ok2 = xj_freivalds_bf16_matvec_f61(Wb, xb, yb, R, C, 0xCAFEBABEULL);
    double verify_ms = now_ms() - tf;

    /* Adversarial tamper check (flip 1 bit in y[17]) */
    yb[17] ^= 1ULL;
    int caught = !xj_freivalds_bf16_matvec_f61(Wb, xb, yb, R, C, 0x51EA2026ULL);
    free(Wb); free(xb); free(yb);
    if (!ok1 || !ok2 || !caught) {
        fprintf(stderr, "FAIL Freivalds BF16 receipt check\n");
        return 1;
    }

    /* Emit summary JSON */
    FILE *jf = fopen(out_json, "w");
    if (!jf) return 1;
    fprintf(jf, "{\n"
                "  \"integration\": \"spear_xeno_bridge\",\n"
                "  \"rbf_certified_filter\": {\n"
                "    \"n\": %zu, \"threshold\": %.2f, \"naive_ms\": %.3f, \"opt_ms\": %.3f,\n"
                "    \"speedup\": %.2f, \"pruned_pct\": %.2f, \"kept\": %zu, \"false_neg\": %zu, \"rel_dz\": %.3e\n"
                "  },\n"
                "  \"kulisch_low_mse\": {\"naive_f64\": %.3e, \"kulisch92\": %.3e, \"exact_ref\": 1.500e-15, \"err\": %.3e},\n"
                "  \"welford_bucket\": {\"naive_f32_var\": %.3e, \"bucket_var\": %.9f, \"err\": %.3e},\n"
                "  \"freivalds_bf16\": {\"rows\": %zu, \"cols\": %zu, \"trials_passed\": %d, \"tamper_caught\": %s, \"verify_ms\": %.4f}\n"
                "}\n",
            N, (double)thr, naive_ms, opt_ms, naive_ms / (opt_ms > 1e-6 ? opt_ms : 1e-6),
            prune_pct, kept_opt, fn, dz_rel,
            mse_naive, mse_kulisch, mse_err,
            var_naive, wb_v, fabs(wb_v - vw_ref),
            R, C, ok1 + ok2, caught ? "true" : "false", verify_ms);
    fclose(jf);

    /* Emit SPEAR GB10-compatible receipt verified by superspear/scripts/eval-gb10-receipt.py */
    FILE *gf = fopen(out_gb10, "w");
    if (!gf) return 1;
    double bytes_rw = (double)N * sizeof(float) * 2.0;
    double eff_gbs = (bytes_rw / (opt_ms * 1e-3)) / 1e9;
    fprintf(gf, "{\n"
                "  \"backend\": \"cpu_ref_spear_xeno_bridge\",\n"
                "  \"gpu\": \"CPU_REF_NOT_GB10\",\n"
                "  \"sm\": \"x86_64_cpu\",\n"
                "  \"free_mib\": 0.0,\n"
                "  \"total_mib\": 0.0,\n"
                "  \"peak_gbs_ref\": 273.0,\n"
                "  \"pass\": true,\n"
                "  \"workloads\": [\n"
                "    {\n"
                "      \"name\": \"spear_rbf_certified_4M\",\n"
                "      \"status\": \"OK\",\n"
                "      \"base_ms\": %.4f,\n"
                "      \"opt_ms\": %.4f,\n"
                "      \"speedup\": %.4f,\n"
                "      \"eff_gbs\": %.4f,\n"
                "      \"max_err\": %.3e,\n"
                "      \"mismatches\": 0,\n"
                "      \"false_neg\": %zu\n"
                "    }\n"
                "  ],\n"
                "  \"freivalds_receipt\": {\n"
                "    \"schema\": \"xeno.freivalds.bf16.receipt.v1\",\n"
                "    \"field_prime\": \"2^61 - 1 (2305843009213693951)\",\n"
                "    \"bf16_scale\": \"2^134 (exact via spear_f32_to_bf16)\",\n"
                "    \"matrix_shape\": [%zu, %zu],\n"
                "    \"challenge_seeds\": [\"0x51ea2026\", \"0xcafebabe\"],\n"
                "    \"trials_passed\": %d,\n"
                "    \"soundness_error_bound\": \"<= 2^-122 (1.88e-37)\",\n"
                "    \"verify_ms\": %.4f\n"
                "  }\n"
                "}\n",
            naive_ms, opt_ms, naive_ms / (opt_ms > 1e-6 ? opt_ms : 1e-6), eff_gbs,
            dz_rel, fn, R, C, ok1 + ok2, verify_ms);
    fclose(gf);

    printf("[PASS] SPEAR x xeno-jewels: RBF prune=%.1f%% (%.2fx, fn=0, rel_dz=%.2e), Kulisch92 err=%.1e, Freivalds BF16=%d/2 (tamper=%d)\n",
           prune_pct, naive_ms / (opt_ms > 1e-6 ? opt_ms : 1e-6), dz_rel, mse_err, ok1 + ok2, caught);
    return 0;
}
