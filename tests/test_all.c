#include "xeno_jewels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_rng = 0xCAFEBABE20261228ULL;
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
static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static int test_exact_arithmetic(void) {
    float big = ldexpf(1.0f, 100), mid = ldexpf(1.0f, 76);
    float a32[4] = { big, 1.0f, -(big - mid), -mid }, b32[4] = { 1, 1, 1, 1 };
    if (xj_kulisch_dot_f32(a32, b32, 4u) != 1.0) return fprintf(stderr, "FAIL kulisch f32\n"), 1;

    double pi = 3.14159265358979323846;
    double a64[5] = { 1e300, 1e18, pi, -1e18, -1e300 };
    double b64[5] = { 1e300, 1e18, 1.0, 1e18, 1e300 };
    if (fabs(xj_kulisch_dot_f64(a64, b64, 5u) - pi) > 1e-15) return fprintf(stderr, "FAIL kulisch f64\n"), 1;
    double am[3] = { DBL_MAX, pi, -DBL_MAX }, bm[3] = { DBL_MAX, 1.0, DBL_MAX };
    if (fabs(xj_kulisch_dot_f64(am, bm, 3u) - pi) > 1e-15) return fprintf(stderr, "FAIL kulisch DBL_MAX\n"), 1;
    double amin[2] = { DBL_TRUE_MIN, -DBL_TRUE_MIN }, bmin[2] = { DBL_TRUE_MIN, DBL_TRUE_MIN };
    if (xj_kulisch_dot_f64(amin, bmin, 2u) != 0.0) return fprintf(stderr, "FAIL kulisch DBL_TRUE_MIN\n"), 1;

    /* Welford-Bucket extreme offset */
    float wx[4096]; double sum = 0.0;
    for (int i = 0; i < 4096; i++) { wx[i] = 1e7f + ((float)(i % 201) - 100.0f) * 0.01f; sum += wx[i]; }
    double mr = sum / 4096.0, vr = 0.0;
    for (int i = 0; i < 4096; i++) { double d = wx[i] - mr; vr += d * d; }
    vr /= 4096.0;
    double wm = 0.0, wv = 0.0;
    xj_welford_bucket_f32(wx, 4096u, &wm, &wv);
    if (wv <= 0.0 || fabs(wv - vr) > 1e-10) return fprintf(stderr, "FAIL welford %.12g vs %.12g\n", wv, vr), 1;

    /* BF16 + INT64 + Conv1D + Dist2 Freivalds */
    const size_t R = 32, C = 64;
    uint16_t *Wb = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    uint16_t *xb = (uint16_t *)malloc(C * sizeof(uint16_t));
    uint64_t *yb = (uint64_t *)malloc(R * sizeof(uint64_t));
    for (size_t i = 0; i < R * C; i++) Wb[i] = f32_to_bf16((float)(rnorm() * 0.1));
    for (size_t j = 0; j < C; j++) xb[j] = f32_to_bf16((float)(rnorm() * 0.2));
    Wb[0] = 0x0000u; Wb[1] = 0x8000u; Wb[2] = 0x0013u; xb[2] = 0x8047u;
    for (size_t i = 0; i < R; i++) yb[i] = xj_bf16_dot_m61(Wb + i * C, xb, C);
    if (!xj_freivalds_bf16_matvec_f61(Wb, xb, yb, R, C, 42ULL)) return fprintf(stderr, "FAIL bf16 honest\n"), 1;
    yb[7] ^= 1ULL;
    if (xj_freivalds_bf16_matvec_f61(Wb, xb, yb, R, C, 43ULL)) return fprintf(stderr, "FAIL bf16 cheat\n"), 1;
    free(Wb); free(xb); free(yb);

    int64_t cx[64], cw[17], cy[80];
    memset(cy, 0, sizeof(cy));
    for (int i = 0; i < 64; i++) cx[i] = (int64_t)(next_u64() % 201ULL) - 100LL;
    for (int i = 0; i < 17; i++) cw[i] = (int64_t)(next_u64() % 201ULL) - 100LL;
    for (int i = 0; i < 64; i++) for (int j = 0; j < 17; j++) cy[i + j] += cx[i] * cw[j];
    if (!xj_freivalds_conv1d_f61(cx, 64, cw, 17, cy, 7ULL)) return fprintf(stderr, "FAIL conv1d\n"), 1;
    cy[12] += 1;
    if (xj_freivalds_conv1d_f61(cx, 64, cw, 17, cy, 8ULL)) return fprintf(stderr, "FAIL conv1d cheat\n"), 1;

    int64_t Q[12 * 8], K[20 * 8], Dm[12 * 20];
    for (int i = 0; i < 12 * 8; i++) Q[i] = (int64_t)(next_u64() % 51ULL) - 25LL;
    for (int i = 0; i < 20 * 8; i++) K[i] = (int64_t)(next_u64() % 51ULL) - 25LL;
    for (int i = 0; i < 12; i++) for (int j = 0; j < 20; j++) {
        int64_t s = 0; for (int d = 0; d < 8; d++) { int64_t df = Q[i * 8 + d] - K[j * 8 + d]; s += df * df; }
        Dm[i * 20 + j] = s;
    }
    if (!xj_freivalds_dist2_f61(Q, K, Dm, 12, 20, 8, 9ULL)) return fprintf(stderr, "FAIL dist2\n"), 1;
    Dm[3 * 20 + 5] -= 1;
    if (xj_freivalds_dist2_f61(Q, K, Dm, 12, 20, 8, 10ULL)) return fprintf(stderr, "FAIL dist2 cheat\n"), 1;

    printf("[PASS] exact arithmetic (Kulisch32, Kulisch92, Welford-Bucket, Freivalds BF16/Conv1D/Dist2)\n");
    return 0;
}

static int test_quad_dinkelbach(void) {
    /* 3,000 random adversarial balls for general rank-4 penalty matrix (e.g. Markowitz factor!) */
    const int D = 32, R = 4;
    float pts[16 * 32], M[4 * 32];
    for (int t = 0; t < 3000; t++) {
        float ctr[32]; for (int d = 0; d < D; d++) ctr[d] = (float)rnorm();
        float rad = (float)(ru01() * 0.4);
        for (int i = 0; i < 16; i++) {
            float v[32], n2 = 0.0f;
            for (int d = 0; d < D; d++) { v[d] = (float)rnorm(); n2 += v[d] * v[d]; }
            float s = rad * (float)ru01() / sqrtf(n2 + 1e-12f);
            for (int d = 0; d < D; d++) pts[i * D + d] = ctr[d] + v[d] * s;
        }
        for (int i = 0; i < R * D; i++) M[i] = (float)rnorm();
        xj_quad_index_t idx;
        if (xj_quad_index_build(&idx, pts, 16, D, 16) != 0) return 1;
        xj_quad_term_t term = { R, M };
        double rn[4];
        for (int j = 0; j < R; j++) {
            double s = 0; for (int d = 0; d < D; d++) s += (double)M[j * D + d] * (double)M[j * D + d];
            rn[j] = sqrt(s);
        }
        double smax = xj_matr_sigma_max(M, R, D);
        double true_min = DBL_MAX;
        for (int i = 0; i < 16; i++) {
            double v = 0.0;
            for (int j = 0; j < R; j++) {
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += (double)M[j * D + d] * (double)pts[i * D + d];
                v += dot * dot;
            }
            if (v < true_min) true_min = v;
        }
        for (int mode = 0; mode < 3; mode++) {
            double lb = xj_quad_block_penalty_lb(&idx, 0, 1, &term, rn, &smax, (xj_quad_lb_mode_t)mode);
            if (lb > true_min + 1e-9) {
                fprintf(stderr, "FAIL quad rank-4 LB mode=%d lb=%.12g > true=%.12g\n", mode, lb, true_min);
                xj_quad_index_free(&idx); return 1;
            }
        }
        xj_quad_index_free(&idx);
    }
    /* End-to-end exact match vs brute-force on N=4096, rank-6 Markowitz */
    const int N = 4096, RM = 6;
    float *W = (float *)malloc((size_t)N * D * sizeof(float));
    float *Mm = (float *)malloc((size_t)RM * D * sizeof(float));
    float mu[32];
    for (int i = 0; i < N * D; i++) W[i] = (float)(rnorm() * 0.2);
    for (int i = 0; i < RM * D; i++) Mm[i] = (float)(rnorm() * 0.5);
    for (int d = 0; d < D; d++) mu[d] = (float)rnorm();
    const double c_den = 1e-2, c_num = -0.05;
    int bf_i = 0; double bf_r = -DBL_MAX;
    for (int t = 0; t < N; t++) {
        double nm = c_num, dn = c_den;
        for (int d = 0; d < D; d++) nm += (double)mu[d] * (double)W[t * D + d];
        for (int j = 0; j < RM; j++) {
            double dt = 0.0;
            for (int d = 0; d < D; d++) dt += (double)Mm[j * D + d] * (double)W[t * D + d];
            dn += dt * dt;
        }
        if (nm / dn > bf_r) { bf_r = nm / dn; bf_i = t; }
    }
    xj_quad_index_t idx; xj_quad_index_build(&idx, W, N, D, 32);
    xj_quad_term_t term = { RM, Mm };
    for (int mode = 0; mode < 3; mode++) {
        xj_quad_result_t res;
        xj_quad_dinkelbach_bb(&idx, mu, c_num, 1, &term, c_den, (xj_quad_lb_mode_t)mode, 25, &res);
        if (res.best_idx != bf_i || fabs(res.best_ratio - bf_r) > 1e-9 * (1.0 + fabs(bf_r))) {
            fprintf(stderr, "FAIL Markowitz mode=%d got=%d (%.10g) vs bf=%d (%.10g)\n",
                    mode, res.best_idx, res.best_ratio, bf_i, bf_r);
            xj_quad_index_free(&idx); free(W); free(Mm); return 1;
        }
    }
    xj_quad_index_free(&idx); free(W); free(Mm);
    printf("[PASS] general-rank quadratic Dinkelbach (0/3000 rank-4 viol, Markowitz rank-6 exact==BF)\n");
    return 0;
}

static xj_su4_t su4_expm_ih(const xj_c64_t H[16]) {
    xj_su4_t term, sum, iH;
    memset(&term, 0, sizeof(term)); memset(&sum, 0, sizeof(sum));
    for (int r = 0; r < 4; r++) { term.m[r * 4 + r].re = 1.0; sum.m[r * 4 + r].re = 1.0; }
    for (int i = 0; i < 16; i++) { iH.m[i].re = -H[i].im; iH.m[i].im = H[i].re; }
    for (int k = 1; k <= 26; k++) {
        term = xj_su4_mul(&term, &iH);
        double inv = 1.0 / (double)k;
        for (int i = 0; i < 16; i++) {
            term.m[i].re *= inv; term.m[i].im *= inv;
            sum.m[i].re += term.m[i].re; sum.m[i].im += term.m[i].im;
        }
    }
    return sum;
}
static void rand_th4(xj_c64_t H[16], double scale) {
    xj_c64_t A[16]; for (int i = 0; i < 16; i++) { A[i].re = rnorm(); A[i].im = rnorm(); }
    double tr = 0.0;
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            H[r * 4 + c].re = 0.5 * (A[r * 4 + c].re + A[c * 4 + r].re);
            H[r * 4 + c].im = 0.5 * (A[r * 4 + c].im - A[c * 4 + r].im);
        }
        tr += H[r * 4 + r].re;
    }
    tr *= 0.25; double fn2 = 0.0;
    for (int r = 0; r < 4; r++) H[r * 4 + r].re -= tr;
    for (int i = 0; i < 16; i++) fn2 += H[i].re * H[i].re + H[i].im * H[i].im;
    double s = scale / sqrt(fn2 + 1e-30);
    for (int i = 0; i < 16; i++) { H[i].re *= s; H[i].im *= s; }
}

static int test_su2_su4_and_scale(void) {
    /* SU(2) Chebyshev */
    double max_ch = 0.0;
    for (int t = 0; t < 64; t++) {
        double a = rnorm(), b = rnorm(), c = rnorm(), d = rnorm();
        double n = sqrt(a * a + b * b + c * c + d * d);
        a /= n; b /= n; c /= n; d /= n;
        xj_su2_t U = {{{a, b}, {c, d}, {-c, d}, {a, -b}}}, P = U;
        double tr1 = xj_su2_trace1(&U);
        for (int m = 1; m <= 10; m++) {
            double e = fabs(xj_su2_trace1(&P) - xj_su2_chebyshev_trace(tr1, m));
            if (e > max_ch) max_ch = e;
            P = xj_su2_mul(&P, &U);
        }
    }
    if (max_ch > 1e-12) return fprintf(stderr, "FAIL SU2 cheb %.3e\n", max_ch), 1;

    /* SU(4) MITM + T-count Pareto */
    const int nA = 128, nB = 128;
    xj_su4_t *A = (xj_su4_t *)malloc((size_t)nA * sizeof(xj_su4_t));
    xj_su4_t *B = (xj_su4_t *)malloc((size_t)nB * sizeof(xj_su4_t));
    int *tA = (int *)malloc((size_t)nA * sizeof(int));
    int *tB = (int *)malloc((size_t)nB * sizeof(int));
    for (int i = 0; i < nA; i++) { xj_c64_t H[16]; rand_th4(H, 1.0); A[i] = su4_expm_ih(H); tA[i] = 1 + (i % 5); }
    for (int j = 0; j < nB; j++) { xj_c64_t H[16]; rand_th4(H, 1.0); B[j] = su4_expm_ih(H); tB[j] = 1 + (j % 5); }
    xj_su4_cluster_leaders(A, tA, nA, 16);
    xj_su4_cluster_leaders(B, tB, nB, 16);
    xj_su4_t Ut = xj_su4_mul(&A[45], &B[99]);
    xj_su4_mitm_t m; xj_su4_mitm_build(&m, A, nA, tA, B, nB, tB, 16);
    xj_su4_mitm_res_t rs, rp;
    xj_su4_mitm_synthesize(&m, &Ut, &rs);
    xj_su4_mitm_dinkelbach_tcount(&m, &Ut, tA, tB, 2.0, 15, &rp);
    double bf_f = -1, bf_p = -1;
    for (int i = 0; i < nA; i++) for (int j = 0; j < nB; j++) {
        xj_su4_t u = xj_su4_mul(&A[i], &B[j]);
        double f = 0.25 * xj_su4_center_overlap(&Ut, &u);
        if (f > bf_f) bf_f = f;
        double pr = f / ((double)(tA[i] + tB[j]) + 2.0);
        if (pr > bf_p) bf_p = pr;
    }
    xj_su4_mitm_free(&m); free(A); free(B); free(tA); free(tB);
    if (fabs(rs.best_fid - bf_f) > 1e-12 || fabs(rp.best_ratio - bf_p) > 1e-12)
        return fprintf(stderr, "FAIL SU4 MITM/Pareto\n"), 1;

    /* BITBUCKET exactness & bound ordering: dual <= disagree <= top_rh <= linf */
    const uint64_t NB = 4096;
    uint64_t *codes = (uint64_t *)malloc((size_t)NB * sizeof(uint64_t));
    for (uint64_t i = 0; i < NB; i++) {
        uint64_t base = (i & 31ULL) * 0x0101010101010101ULL;
        for (int f = 0; f < 3; f++) base ^= (1ULL << (next_u64() & 63ULL));
        codes[i] = base;
    }
    xj_bitbucket_t *bb = xj_bb_create(codes, NB, 1);
    float Q[64]; for (int d = 0; d < 64; d++) Q[d] = (float)rnorm();
    double bf_m = -DBL_MAX, bf_W = 0.0;
    for (uint64_t i = 0; i < NB; i++) {
        double s = 0.0; for (int d = 0; d < 64; d++) s += ((bb->codes[i] >> d) & 1ULL) ? Q[d] : -Q[d];
        if (s > bf_m) bf_m = s;
    }
    for (uint64_t i = 0; i < NB; i++) {
        double s = 0.0; for (int d = 0; d < 64; d++) s += ((bb->codes[i] >> d) & 1ULL) ? Q[d] : -Q[d];
        bf_W += exp(0.5 * (s - bf_m));
    }
    double bf_lz = 0.5 * bf_m + log(bf_W);
    xj_bb_result_t bbr; xj_bb_query_thermo(bb, Q, 0.5, 36.0, &bbr);
    if (fabs(bbr.max_score - bf_m) > 1e-4 || fabs(bbr.log_z - bf_lz) > 1e-4) {
        fprintf(stderr, "FAIL BITBUCKET m=%.6f/%.6f lz=%.6f/%.6f\n", bbr.max_score, bf_m, bbr.log_z, bf_lz);
        xj_bb_destroy(bb); free(codes); return 1;
    }
    for (uint64_t c = 0; c < bb->n_chunks; c++) {
        xj_bb_bounds_t bd; xj_bb_chunk_all_bounds(bb, c, Q, &bd);
        if (bd.ub_hm_disagree > bd.ub_hm_top_rh + 1e-9 || bd.ub_hm_top_rh > bd.ub_hm_linf + 1e-9)
            return fprintf(stderr, "FAIL BITBUCKET bound ordering\n"), 1;
    }
    xj_bb_destroy(bb); free(codes);

    /* GIGA-1B histogram vs naive */
    const uint32_t GB = 64, BSZ = 256; const int D = 16;
    float *cent = (float *)malloc((size_t)GB * D * sizeof(float));
    float *cb = (float *)malloc(256u * D * sizeof(float));
    uint32_t *bsz = (uint32_t *)malloc(GB * sizeof(uint32_t));
    uint8_t *cpk = (uint8_t *)malloc((size_t)GB * BSZ);
    float Qg[16];
    for (int i = 0; i < (int)(GB * D); i++) cent[i] = (float)rnorm();
    for (int i = 0; i < 256 * D; i++) cb[i] = (float)(rnorm() * 0.2);
    for (int d = 0; d < D; d++) Qg[d] = (float)rnorm();
    for (uint32_t b = 0; b < GB; b++) { bsz[b] = BSZ; for (uint32_t i = 0; i < BSZ; i++) cpk[b * BSZ + i] = (uint8_t)(next_u64() & 255ULL); }
    xj_giga_t *g = xj_giga_create(cent, GB, bsz, cpk, cb, D);
    xj_giga_result_t gr_h, gr_n;
    xj_giga_query_thermo(g, Qg, 1.0, 28.0, 1, &gr_h);
    xj_giga_query_thermo(g, Qg, 1.0, 28.0, 0, &gr_n);
    xj_giga_destroy(g); free(cent); free(cb); free(bsz); free(cpk);
    if (fabs(gr_h.log_z - gr_n.log_z) > 1e-12 || gr_h.best_bucket != gr_n.best_bucket)
        return fprintf(stderr, "FAIL GIGA-1B hist vs naive %.15g vs %.15g\n", gr_h.log_z, gr_n.log_z), 1;

    printf("[PASS] SU(2) Chebyshev (%.2e), SU(4) MITM/Pareto, BITBUCKET dual, GIGA-1B histogram (|dlnZ|=%.2e)\n",
           max_ch, fabs(gr_h.log_z - gr_n.log_z));
    return 0;
}

static int test_phase3_spectral_entropy_valuation(void) {
    /* 1. Mahler / Fuglede-Kadison circulant log-det on 2 - U and singular 1 - U */
    const double LOG2 = log(2.0);
    double c16[16] = {0}; c16[0] = 2.0; c16[1] = -1.0;
    double ld16 = 0, min16 = 0, max16 = 0;
    if (xj_mahler_circulant_logdet(c16, 16, &ld16, &min16, &max16) != 0)
        return fprintf(stderr, "FAIL mahler N=16 rc\n"), 1;
    double exact16 = log(65535.0) / 16.0;
    if (fabs(ld16 - exact16) > 1e-13 || fabs(min16 - 1.0) > 1e-13 || fabs(max16 - 3.0) > 1e-13)
        return fprintf(stderr, "FAIL mahler N=16 val=%.16g exact=%.16g\n", ld16, exact16), 1;

    double c256[256] = {0}; c256[0] = 2.0; c256[1] = -1.0;
    double ld256 = 0;
    if (xj_mahler_circulant_logdet(c256, 256, &ld256, NULL, NULL) != 0 || fabs(ld256 - LOG2) > 1e-12)
        return fprintf(stderr, "FAIL mahler N=256 val=%.16g\n", ld256), 1;

    double *c1024 = (double *)calloc(1024, sizeof(double));
    c1024[0] = 2.0; c1024[1] = -1.0;
    double ld1024 = 0;
    int r1024 = xj_mahler_circulant_logdet(c1024, 1024, &ld1024, NULL, NULL);
    free(c1024);
    if (r1024 != 0 || fabs(ld1024 - LOG2) > 1e-12)
        return fprintf(stderr, "FAIL mahler N=1024 val=%.16g\n", ld1024), 1;

    double csing[16] = {0}; csing[0] = 1.0; csing[1] = -1.0;
    double lds = 0;
    if (xj_mahler_circulant_logdet(csing, 16, &lds, NULL, NULL) != 1 || !isinf(lds))
        return fprintf(stderr, "FAIL mahler singular 1-U\n"), 1;

    /* 2. BITBUCKET Boolean-partition entropy certificate & auto-fallback */
    const uint64_t BN = 8192;
    uint64_t *c_clust = (uint64_t *)malloc(BN * sizeof(uint64_t));
    uint64_t *c_unif  = (uint64_t *)malloc(BN * sizeof(uint64_t));
    uint64_t seeds[16];
    for (int i = 0; i < 16; i++) seeds[i] = next_u64();
    for (uint64_t i = 0; i < BN; i++) {
        uint64_t s = seeds[i / (BN / 16)];
        for (int f = 0; f < 4; f++) s ^= (1ULL << (next_u64() & 63ULL));
        c_clust[i] = s;
        c_unif[i] = next_u64();
    }
    float Q[64];
    for (int d = 0; d < 64; d++) Q[d] = (float)(rnorm() * 0.4);
    xj_bitbucket_t *bbc = xj_bb_create(c_clust, BN, 1);
    xj_bitbucket_t *bbu = xj_bb_create(c_unif, BN, 1);
    xj_bb_entropy_cert_t ec_c, ec_u;
    xj_bb_entropy_certificate(bbc, &ec_c);
    xj_bb_entropy_certificate(bbu, &ec_u);
    int used_c = -1, used_u = -1;
    xj_bb_result_t rc1, rc2, ru1, ru2;
    xj_bb_query_thermo(bbc, Q, 0.5, 36.0, &rc1);
    xj_bb_query_thermo_auto(bbc, Q, 0.5, 36.0, &rc2, &used_c);
    xj_bb_query_thermo(bbu, Q, 0.5, 36.0, &ru1);
    xj_bb_query_thermo_auto(bbu, Q, 0.5, 36.0, &ru2, &used_u);
    xj_bb_destroy(bbc); xj_bb_destroy(bbu); free(c_clust); free(c_unif);
    if (!ec_c.recommend_bb || used_c != 1 || ec_u.recommend_bb || used_u != 0)
        return fprintf(stderr, "FAIL bb entropy cert c=%d/%.1f u=%d/%.1f\n",
                       ec_c.recommend_bb, ec_c.avg_free_bits_chunk, ec_u.recommend_bb, ec_u.avg_free_bits_chunk), 1;
    if (fabs(rc1.log_z - rc2.log_z) > 1e-12 || fabs(ru1.log_z - ru2.log_z) > 1e-12 ||
        fabs(rc1.max_score - rc2.max_score) > 1e-12 || fabs(ru1.max_score - ru2.max_score) > 1e-12)
        return fprintf(stderr, "FAIL bb auto exactness\n"), 1;

    /* 3. GIGA-1B support entropy certificate (BSZ=64 sparse vs BSZ=1024 dense) */
    const uint32_t GB = 8; const int D = 8;
    float *cent = (float *)calloc((size_t)GB * D, sizeof(float));
    float *cb = (float *)calloc(256u * D, sizeof(float));
    uint32_t bsz_s[8], bsz_d[8];
    uint8_t *pk_s = (uint8_t *)malloc((size_t)GB * 64);
    uint8_t *pk_d = (uint8_t *)malloc((size_t)GB * 1024);
    for (int i = 0; i < (int)(GB * 64); i++) pk_s[i] = (uint8_t)(next_u64() & 255ULL);
    for (int i = 0; i < (int)(GB * 1024); i++) pk_d[i] = (uint8_t)(next_u64() & 255ULL);
    for (int b = 0; b < 8; b++) { bsz_s[b] = 64; bsz_d[b] = 1024; }
    xj_giga_t *gs = xj_giga_create(cent, GB, bsz_s, pk_s, cb, D);
    xj_giga_t *gd = xj_giga_create(cent, GB, bsz_d, pk_d, cb, D);
    xj_giga_entropy_cert_t gcs, gcd;
    xj_giga_entropy_certificate(gs, &gcs);
    xj_giga_entropy_certificate(gd, &gcd);
    xj_giga_destroy(gs); xj_giga_destroy(gd);
    free(cent); free(cb); free(pk_s); free(pk_d);
    if (gcs.recommend_histogram != 0 || gcd.recommend_histogram != 1)
        return fprintf(stderr, "FAIL giga entropy cert s=%.2f/%d d=%.2f/%d\n",
                       gcs.avg_density, gcs.recommend_histogram, gcd.avg_density, gcd.recommend_histogram), 1;

    /* 4. 0-mul valuation-window RBF pre-filter (mode 0 dyadic & mode 1 exact bit-order) */
    const size_t VN = 10004;
    const float tau = 0.05f;
    float *vx = (float *)malloc(VN * sizeof(float));
    uint8_t *m0 = (uint8_t *)malloc(VN);
    uint8_t *m1 = (uint8_t *)malloc(VN);
    for (size_t i = 0; i < 10000; i++) vx[i] = (float)((ru01() * 12.0) - 6.0);
    float xt = (float)sqrt(-log((double)tau));
    vx[10000] = nextafterf(xt, 0.0f);
    vx[10001] = -nextafterf(xt, 0.0f);
    vx[10002] = nextafterf(xt, HUGE_VALF);
    vx[10003] = 0.0f;
    size_t p0 = xj_valuation_rbf_prefilter_f32(vx, VN, tau, 0, m0);
    size_t p1 = xj_valuation_rbf_prefilter_f32(vx, VN, tau, 1, m1);
    size_t fn0 = 0, fn1 = 0;
    for (size_t i = 0; i < VN; i++) {
        if (expf(-(vx[i] * vx[i])) >= tau) {
            if (!m0[i]) fn0++;
            if (!m1[i]) fn1++;
        }
    }
    free(vx); free(m0); free(m1);
    if (fn0 != 0 || fn1 != 0 || p0 == 0 || p1 < p0)
        return fprintf(stderr, "FAIL valuation prefilter fn0=%zu fn1=%zu p0=%zu p1=%zu\n", fn0, fn1, p0, p1), 1;

    printf("[PASS] Part 5: Mahler(2-U)=%.15f, BB auto (c=%d/u=%d), GIGA cert (%.2f/%.2f), 0-mul RBF (0 FN, %zu/%zu pruned)\n",
           ld256, used_c, used_u, gcs.avg_density, gcd.avg_density, p0, p1);
    return 0;
}

int main(void) {
    int fails = 0;
    fails += test_exact_arithmetic();
    fails += test_quad_dinkelbach();
    fails += test_su2_su4_and_scale();
    fails += test_phase3_spectral_entropy_valuation();
    printf("XENO-ALGEBRAIC-JEWELS TESTS: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
