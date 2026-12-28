/*
 * bench_phase3_spectral_entropy.c — Phase 3 Empirical Benchmark Suite
 *
 * Strictly measured benchmarks (pure C99 linking src/xeno_jewels.c, MIT License):
 *   A. Ghost operator (2 - U) Mahler/Fuglede-Kadison convergence + exact local p-adic leakage
 *   B. O(N log N) Mahler vs dense O(N^3) LU log-determinant
 *   C. Small-moduli CRT blind spot (delta = 2*3*5*7*11*13) vs xj_freivalds_conv1d_f61
 *   D. BITBUCKET Boolean-partition entropy auto-tuner (clustered vs uniform 64-bit)
 *   E. GIGA-1B presence-mask support entropy diagnostic (BSZ = 64, 256, 1024)
 *   F. 0-mul valuation-window RBF pre-filter vs expf & SPEAR interval upper envelope
 */
#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng = 0xFA5E320261228ULL;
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
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = (uint64_t)(((__uint128_t)res * base) % mod);
        base = (uint64_t)(((__uint128_t)base * base) % mod);
        exp >>= 1;
    }
    return res;
}

/* Exact p-adic valuation v_p(2^N - 1) using modular arithmetic up to p^k <= 10^17 */
static int vp_2powN_minus1(uint64_t N, uint64_t p) {
    if (p == 2) return 0; /* 2^N - 1 is strictly odd for N >= 1 */
    uint64_t mod = p;
    int v = 0;
    while (pow_mod_u64(2, N, mod) == 1ULL) {
        v++;
        if (mod > 100000000000000000ULL / p) break;
        mod *= p;
    }
    return v;
}

/* Dense partial-pivoted LU log|det(A)| / n baseline */
static double dense_lu_logdet_per_dim(double *A, int n) {
    double lsum = 0.0;
    for (int i = 0; i < n; i++) {
        int piv = i;
        double best = fabs(A[(size_t)i * n + i]);
        for (int r = i + 1; r < n; r++) {
            double v = fabs(A[(size_t)r * n + i]);
            if (v > best) { best = v; piv = r; }
        }
        if (best <= 1e-15) return -HUGE_VAL;
        if (piv != i) {
            for (int c = i; c < n; c++) {
                double t = A[(size_t)i * n + c];
                A[(size_t)i * n + c] = A[(size_t)piv * n + c];
                A[(size_t)piv * n + c] = t;
            }
        }
        double diag = A[(size_t)i * n + i];
        lsum += log(fabs(diag));
        double inv = 1.0 / diag;
        for (int r = i + 1; r < n; r++) {
            double f = A[(size_t)r * n + i] * inv;
            for (int c = i + 1; c < n; c++)
                A[(size_t)r * n + c] -= f * A[(size_t)i * n + c];
        }
    }
    return lsum / (double)n;
}

/* Exact formula from superspear/include/usecases/spear_certified_filter.h */
static inline float spear_rbf_ub_ref(float x) {
    if (x < -3.0f || x > 3.0f) return expf(-(x * x));
    float ax = sqrtf(fminf(x * x, 2.51041600f));
    return (-0.673499660f * ax) + 1.18451900f;
}

int main(int argc, char **argv) {
    const char *json_path = "results/phase3_spectral_entropy_bench.json";
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) json_path = argv[i + 1];
    }

    FILE *jf = fopen(json_path, "w");
    if (!jf) { perror("fopen json"); return 1; }
    fprintf(jf, "{\n");

    /* A. Ghost operator 2 - U convergence & local p-adic leakage */
    const double LOG2 = log(2.0);
    fprintf(jf, "  \"ghost_2_sub_u\": [\n");
    printf("=== A. Ghost Operator (2 - U): Real Mahler vs Local p-adic Leakage ===\n");
    for (int j = 2; j <= 14; j++) {
        size_t N = 1u << j;
        double *c = (double *)calloc(N, sizeof(double));
        c[0] = 2.0; c[1] = -1.0;
        double ld = 0.0, smin = 0.0, smax = 0.0;
        int rc = xj_mahler_circulant_logdet(c, N, &ld, &smin, &smax);
        free(c);
        if (rc != 0) return 1;
        int v2 = vp_2powN_minus1(N, 2);
        int v3 = vp_2powN_minus1(N, 3);
        int v5 = vp_2powN_minus1(N, 5);
        int v17 = vp_2powN_minus1(N, 17);
        int v257 = vp_2powN_minus1(N, 257);
        double loc3 = (double)v3 * log(3.0) / (double)N;
        double loc5 = (double)v5 * log(5.0) / (double)N;
        double loc17 = (double)v17 * log(17.0) / (double)N;
        double loc257 = (double)v257 * log(257.0) / (double)N;
        double err_log2 = fabs(ld - LOG2);
        if (j == 2 || j == 4 || j == 8 || j == 12 || j == 14)
            printf("  j=%2d N=%5zu | logdet=%.12f (|d-log2|=%.2e) | v2=%d loc3=%.3e loc5=%.3e loc17=%.3e loc257=%.3e\n",
                   j, N, ld, err_log2, v2, loc3, loc5, loc17, loc257);
        fprintf(jf, "    {\"j\": %d, \"N\": %zu, \"logdet\": %.15f, \"abs_err_log2\": %.3e, \"v2\": %d, "
                    "\"v3\": %d, \"v5\": %d, \"v17\": %d, \"v257\": %d, "
                    "\"loc3\": %.6e, \"loc5\": %.6e, \"loc17\": %.6e, \"loc257\": %.6e}%s\n",
                j, N, ld, err_log2, v2, v3, v5, v17, v257, loc3, loc5, loc17, loc257, j < 14 ? "," : "");
    }
    fprintf(jf, "  ],\n");

    /* B. O(N log N) Mahler vs dense O(N^3) LU */
    fprintf(jf, "  \"mahler_vs_lu\": [\n");
    printf("=== B. O(N log N) Mahler vs Dense O(N^3) LU ===\n");
    int sizes_b[4] = {64, 128, 256, 512};
    for (int si = 0; si < 4; si++) {
        int N = sizes_b[si];
        double *c = (double *)calloc((size_t)N, sizeof(double));
        c[0] = 2.0; c[1] = -1.0; c[2] = 0.25;
        double *A = (double *)malloc((size_t)N * (size_t)N * sizeof(double));
        for (int r = 0; r < N; r++)
            for (int col = 0; col < N; col++)
                A[(size_t)r * N + col] = c[(r - col + N) % N];

        double tm0 = now_ms(), ld_m = 0.0;
        int reps = (N <= 128) ? 200 : 50;
        for (int k = 0; k < reps; k++) xj_mahler_circulant_logdet(c, (size_t)N, &ld_m, NULL, NULL);
        double m_ms = (now_ms() - tm0) / (double)reps;

        double tl0 = now_ms();
        double ld_lu = dense_lu_logdet_per_dim(A, N);
        double lu_ms = now_ms() - tl0;

        double err = fabs(ld_m - ld_lu);
        double spd = lu_ms / (m_ms > 1e-6 ? m_ms : 1e-6);
        printf("  N=%3d | Mahler=%.4f ms vs LU=%.3f ms (%.1fx) | |diff|=%.2e\n", N, m_ms, lu_ms, spd, err);
        if (err > 1e-11) { fprintf(stderr, "Mahler vs LU mismatch!\n"); return 1; }
        fprintf(jf, "    {\"N\": %d, \"mahler_ms\": %.5f, \"lu_ms\": %.4f, \"speedup\": %.1f, \"abs_diff\": %.3e}%s\n",
                N, m_ms, lu_ms, spd, err, si < 3 ? "," : "");
        free(c); free(A);
    }
    fprintf(jf, "  ],\n");

    /* C. Small-moduli CRT blind-spot vs Freivalds Conv1D over F_{2^61-1} */
    printf("=== C. Small-Moduli CRT Blind-Spot vs Freivalds Conv1D F_{2^61-1} ===\n");
    const size_t nx = 256, nw = 64, ny = nx + nw - 1;
    int64_t *cx = (int64_t *)malloc(nx * sizeof(int64_t));
    int64_t *cw = (int64_t *)malloc(nw * sizeof(int64_t));
    int64_t *cy = (int64_t *)calloc(ny, sizeof(int64_t));
    for (size_t i = 0; i < nx; i++) cx[i] = (int64_t)(next_u64() % 2001ULL) - 1000;
    for (size_t j = 0; j < nw; j++) cw[j] = (int64_t)(next_u64() % 2001ULL) - 1000;
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nw; j++)
            cy[i + j] += cx[i] * cw[j];
    const int64_t delta_crt = 2 * 3 * 5 * 7 * 11 * 13; /* 30,030 == 0 mod {2,3,5,7,11,13} */
    const int small_p[6] = {2, 3, 5, 7, 11, 13};
    int crt_caught = 0, f61_caught = 0;
    for (int t = 0; t < 1000; t++) {
        size_t pos = (size_t)(next_u64() % ny);
        cy[pos] += delta_crt;
        int crt_fail = 0;
        for (int pi = 0; pi < 6; pi++) {
            int64_t p = small_p[pi], sx = 0, sw = 0, sy = 0;
            for (size_t i = 0; i < nx; i++) sx = (sx + cx[i]) % p;
            for (size_t j = 0; j < nw; j++) sw = (sw + cw[j]) % p;
            for (size_t k = 0; k < ny; k++) sy = (sy + cy[k]) % p;
            int64_t lhs = ((sx * sw) % p + p) % p;
            int64_t rhs = (sy % p + p) % p;
            if (lhs != rhs) crt_fail = 1;
        }
        if (crt_fail) crt_caught++;
        if (!xj_freivalds_conv1d_f61(cx, nx, cw, nw, cy, next_u64())) f61_caught++;
        cy[pos] -= delta_crt;
    }
    free(cx); free(cw); free(cy);
    printf("  1,000 forgeries (delta=30030): CRT{2..13}=%d/1000 caught | Freivalds F_M61=%d/1000 caught\n",
           crt_caught, f61_caught);
    fprintf(jf, "  \"crt_blindspot\": {\"delta\": 30030, \"trials\": 1000, \"crt_caught\": %d, \"freivalds_f61_caught\": %d},\n",
            crt_caught, f61_caught);
    if (crt_caught != 0 || f61_caught != 1000) return 1;

    /* D. BITBUCKET Boolean-partition entropy auto-tuner (N = 262,144) */
    printf("=== D. BITBUCKET Boolean-Partition Auto-Tuner (N=262,144) ===\n");
    const uint64_t BN = 262144;
    uint64_t *bcl = (uint64_t *)malloc(BN * sizeof(uint64_t));
    uint64_t *bun = (uint64_t *)malloc(BN * sizeof(uint64_t));
    uint64_t centers[64];
    for (int i = 0; i < 64; i++) centers[i] = next_u64();
    for (uint64_t i = 0; i < BN; i++) {
        uint64_t c = centers[i / (BN / 64)];
        for (int f = 0; f < 5; f++) c ^= (1ULL << (next_u64() & 63ULL));
        bcl[i] = c;
        bun[i] = next_u64();
    }
    float Q[64];
    for (int d = 0; d < 64; d++) Q[d] = (float)(rnorm() * 0.4);
    xj_bitbucket_t *bbc = xj_bb_create(bcl, BN, 1);
    xj_bitbucket_t *bbu = xj_bb_create(bun, BN, 1);
    xj_bb_entropy_cert_t ec_c, ec_u;
    xj_bb_entropy_certificate(bbc, &ec_c);
    xj_bb_entropy_certificate(bbu, &ec_u);

    xj_bb_result_t rc_bb, rc_au, ru_bb, ru_au;
    int used_c = 0, used_u = 0;
    double t0 = now_ms();
    for (int r = 0; r < 5; r++) xj_bb_query_thermo(bbc, Q, 0.5, 36.0, &rc_bb);
    double c_bb_ms = (now_ms() - t0) / 5.0;
    t0 = now_ms();
    for (int r = 0; r < 5; r++) xj_bb_query_thermo_auto(bbc, Q, 0.5, 36.0, &rc_au, &used_c);
    double c_au_ms = (now_ms() - t0) / 5.0;

    t0 = now_ms();
    for (int r = 0; r < 5; r++) xj_bb_query_thermo(bbu, Q, 0.5, 36.0, &ru_bb);
    double u_bb_ms = (now_ms() - t0) / 5.0;
    t0 = now_ms();
    for (int r = 0; r < 5; r++) xj_bb_query_thermo_auto(bbu, Q, 0.5, 36.0, &ru_au, &used_u);
    double u_au_ms = (now_ms() - t0) / 5.0;

    printf("  Clustered: free_sp=%.1f free_ck=%.1f dH=%.1f rec=%d used=%d | BB=%.3f ms Auto=%.3f ms | open=%.1f%%\n",
           ec_c.avg_free_bits_sp, ec_c.avg_free_bits_chunk, ec_c.delta_h_bits, ec_c.recommend_bb, used_c,
           c_bb_ms, c_au_ms, 100.0 * rc_bb.chunks_opened / rc_bb.chunks_total);
    printf("  Uniform:   free_sp=%.1f free_ck=%.1f dH=%.1f rec=%d used=%d | BB=%.3f ms Auto=%.3f ms | speedup=%.2fx | |dlnZ|=%.2e\n",
           ec_u.avg_free_bits_sp, ec_u.avg_free_bits_chunk, ec_u.delta_h_bits, ec_u.recommend_bb, used_u,
           u_bb_ms, u_au_ms, u_bb_ms / (u_au_ms > 1e-6 ? u_au_ms : 1e-6), fabs(ru_bb.log_z - ru_au.log_z));
    fprintf(jf, "  \"bitbucket_auto\": {\n"
                "    \"n\": %llu,\n"
                "    \"clustered\": {\"free_sp\": %.2f, \"free_ck\": %.2f, \"delta_h\": %.2f, \"recommend_bb\": %d, \"used_bb\": %d, \"bb_ms\": %.3f, \"auto_ms\": %.3f, \"open_pct\": %.2f},\n"
                "    \"uniform\":   {\"free_sp\": %.2f, \"free_ck\": %.2f, \"delta_h\": %.2f, \"recommend_bb\": %d, \"used_bb\": %d, \"bb_ms\": %.3f, \"auto_ms\": %.3f, \"auto_speedup\": %.2f, \"dlnz\": %.3e}\n"
                "  },\n",
            (unsigned long long)BN,
            ec_c.avg_free_bits_sp, ec_c.avg_free_bits_chunk, ec_c.delta_h_bits, ec_c.recommend_bb, used_c, c_bb_ms, c_au_ms, 100.0 * rc_bb.chunks_opened / rc_bb.chunks_total,
            ec_u.avg_free_bits_sp, ec_u.avg_free_bits_chunk, ec_u.delta_h_bits, ec_u.recommend_bb, used_u, u_bb_ms, u_au_ms,
            u_bb_ms / (u_au_ms > 1e-6 ? u_au_ms : 1e-6), fabs(ru_bb.log_z - ru_au.log_z));
    xj_bb_destroy(bbc); xj_bb_destroy(bbu); free(bcl); free(bun);

    /* E. GIGA-1B support entropy diagnostic */
    printf("=== E. GIGA-1B Support Entropy Diagnostic ===\n");
    int bszs[3] = {64, 256, 1024};
    fprintf(jf, "  \"giga_entropy\": [\n");
    for (int bi = 0; bi < 3; bi++) {
        uint32_t GB = 32, BSZ = (uint32_t)bszs[bi];
        int D = 8;
        float *cent = (float *)calloc((size_t)GB * D, sizeof(float));
        float *cb = (float *)calloc(256u * D, sizeof(float));
        uint32_t *bsz_a = (uint32_t *)malloc(GB * sizeof(uint32_t));
        uint8_t *pk = (uint8_t *)malloc((size_t)GB * BSZ);
        for (uint32_t b = 0; b < GB; b++) bsz_a[b] = BSZ;
        for (size_t i = 0; i < (size_t)GB * BSZ; i++) pk[i] = (uint8_t)(next_u64() & 255ULL);
        xj_giga_t *g = xj_giga_create(cent, GB, bsz_a, pk, cb, D);
        xj_giga_entropy_cert_t gc;
        xj_giga_entropy_certificate(g, &gc);
        printf("  BSZ=%4u | log2(supp)=%.2f | density=%.2f | recommend_histogram=%d\n",
               BSZ, gc.avg_support_log2, gc.avg_density, gc.recommend_histogram);
        fprintf(jf, "    {\"bsz\": %u, \"avg_support_log2\": %.3f, \"avg_density\": %.3f, \"recommend_histogram\": %d}%s\n",
                BSZ, gc.avg_support_log2, gc.avg_density, gc.recommend_histogram, bi < 2 ? "," : "");
        xj_giga_destroy(g); free(cent); free(cb); free(bsz_a); free(pk);
    }
    fprintf(jf, "  ],\n");

    /* F. 0-mul valuation-window RBF pre-filter (N = 1,000,000) */
    printf("=== F. 0-Mul Valuation-Window RBF Pre-Filter (N=1,000,000, tau=0.05) ===\n");
    const size_t VN = 1000000;
    const float tau = 0.05f;
    float *vx = (float *)malloc(VN * sizeof(float));
    uint8_t *mk_e = (uint8_t *)malloc(VN);
    uint8_t *mk_s = (uint8_t *)malloc(VN);
    uint8_t *mk_0 = (uint8_t *)malloc(VN);
    uint8_t *mk_1 = (uint8_t *)malloc(VN);
    for (size_t i = 0; i < VN; i++) vx[i] = (float)(ru01() * 12.0 - 6.0);

    size_t pr_e = 0, pr_s = 0, pr_0 = 0, pr_1 = 0;
    const int REPS = 10;
    double te0 = now_ms();
    for (int r = 0; r < REPS; r++) {
        size_t p = 0;
        for (size_t i = 0; i < VN; i++) {
            uint8_t k = (uint8_t)(expf(-(vx[i] * vx[i])) >= tau);
            mk_e[i] = k; p += (size_t)(1u - k);
        }
        pr_e = p;
    }
    double exp_ms = (now_ms() - te0) / (double)REPS;

    double ts0 = now_ms();
    for (int r = 0; r < REPS; r++) {
        size_t p = 0;
        for (size_t i = 0; i < VN; i++) {
            uint8_t k = (uint8_t)(spear_rbf_ub_ref(vx[i]) >= tau);
            mk_s[i] = k; p += (size_t)(1u - k);
        }
        pr_s = p;
    }
    double spear_ms = (now_ms() - ts0) / (double)REPS;

    double t00 = now_ms();
    for (int r = 0; r < REPS; r++) pr_0 = xj_valuation_rbf_prefilter_f32(vx, VN, tau, 0, mk_0);
    double v0_ms = (now_ms() - t00) / (double)REPS;

    double t10 = now_ms();
    for (int r = 0; r < REPS; r++) pr_1 = xj_valuation_rbf_prefilter_f32(vx, VN, tau, 1, mk_1);
    double v1_ms = (now_ms() - t10) / (double)REPS;

    size_t fn_s = 0, fn_0 = 0, fn_1 = 0;
    for (size_t i = 0; i < VN; i++) {
        if (mk_e[i]) {
            if (!mk_s[i]) fn_s++;
            if (!mk_0[i]) fn_0++;
            if (!mk_1[i]) fn_1++;
        }
    }
    printf("  Naive expf   : %.3f ms | %.2f%% pruned\n", exp_ms, 100.0 * pr_e / VN);
    printf("  SPEAR env    : %.3f ms (%.2fx) | %.2f%% pruned | FN=%zu\n", spear_ms, exp_ms / spear_ms, 100.0 * pr_s / VN, fn_s);
    printf("  Dyadic 0-mul : %.3f ms (%.2fx) | %.2f%% pruned | FN=%zu\n", v0_ms, exp_ms / v0_ms, 100.0 * pr_0 / VN, fn_0);
    printf("  BitOrd 0-mul : %.3f ms (%.2fx) | %.2f%% pruned | FN=%zu\n", v1_ms, exp_ms / v1_ms, 100.0 * pr_1 / VN, fn_1);
    fprintf(jf, "  \"valuation_rbf\": {\n"
                "    \"n\": %zu, \"tau\": %.3f,\n"
                "    \"naive_expf\":  {\"ms\": %.4f, \"prune_pct\": %.2f, \"fn\": 0},\n"
                "    \"spear_env\":   {\"ms\": %.4f, \"speedup\": %.2f, \"prune_pct\": %.2f, \"fn\": %zu},\n"
                "    \"dyadic_0mul\": {\"ms\": %.4f, \"speedup\": %.2f, \"prune_pct\": %.2f, \"fn\": %zu},\n"
                "    \"bitord_0mul\": {\"ms\": %.4f, \"speedup\": %.2f, \"prune_pct\": %.2f, \"fn\": %zu}\n"
                "  }\n}\n",
            VN, tau,
            exp_ms, 100.0 * pr_e / VN,
            spear_ms, exp_ms / spear_ms, 100.0 * pr_s / VN, fn_s,
            v0_ms, exp_ms / v0_ms, 100.0 * pr_0 / VN, fn_0,
            v1_ms, exp_ms / v1_ms, 100.0 * pr_1 / VN, fn_1);
    fclose(jf);
    free(vx); free(mk_e); free(mk_s); free(mk_0); free(mk_1);
    if (fn_0 != 0 || fn_1 != 0) return 1;
    printf("[JSON] wrote %s\n", json_path);
    return 0;
}
