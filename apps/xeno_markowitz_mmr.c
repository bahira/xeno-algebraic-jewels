/*
 * xeno_markowitz_mmr.c — Exact Discrete Markowitz & Diversity-Constrained Retrieval
 *
 * Uses a SINGLE zero-rebuild DISK_SVD quadratic Dinkelbach index for both:
 *   1. Discrete Markowitz portfolio optimization: max (mu^T w - rf) / (w^T Sigma w + c)
 *   2. Exact subspace-repelled diversity / MMR retrieval: max <q, k> / (||M k||^2 + c)
 *
 * Build: gcc -O3 -march=native -std=gnu11 -Wall -Wextra -Werror -Iinclude src/xeno_jewels.c apps/xeno_markowitz_mmr.c -lm -o xeno_markowitz_mmr
 */
#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t g_rng = 0x4D41524B4D4D5231ULL;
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

int main(void) {
    /* 1. Discrete Markowitz Rank-8 over 65,536 clustered 32-asset portfolios */
    const int N = 65536, D = 32, BS = 64, R = 8;
    float *W = (float *)malloc((size_t)N * D * sizeof(float));
    float *M = (float *)malloc((size_t)R * D * sizeof(float));
    float mu[32];
    for (int b = 0; b < N / BS; b++) {
        float c[32]; for (int d = 0; d < D; d++) c[d] = (float)(ru01() * 0.15);
        for (int j = 0; j < BS; j++) {
            float *w = W + (size_t)(b * BS + j) * D, s = 0.0f;
            for (int d = 0; d < D; d++) { float v = c[d] + 0.01f * (float)fabs(rnorm()); w[d] = v; s += v; }
            for (int d = 0; d < D; d++) w[d] /= s;
        }
    }
    for (int i = 0; i < R * D; i++) M[i] = (float)(rnorm() * 0.25);
    for (int d = 0; d < D; d++) mu[d] = 0.02f + 0.18f * (float)ru01();

    xj_quad_index_t idx;
    xj_quad_index_build(&idx, W, N, D, BS);
    xj_quad_term_t mterm = {R, M};
    xj_quad_result_t rsep, rsvd;
    double ts = now_ms(); xj_quad_dinkelbach_bb(&idx, mu, -0.02, 1, &mterm, 1e-4, XJ_QUAD_LB_SEP_BALL, 20, &rsep); double sep_ms = now_ms() - ts;
    double tv = now_ms(); xj_quad_dinkelbach_bb(&idx, mu, -0.02, 1, &mterm, 1e-4, XJ_QUAD_LB_DISK_SVD, 20, &rsvd); double svd_ms = now_ms() - tv;

    /* 2. Exact Diversity/MMR retrieval on the SAME index (zero rebuild!):
     * Pick 4 sequential diverse vectors; each step repels previously selected directions M_sel. */
    float Q[32]; for (int d = 0; d < D; d++) Q[d] = (float)rnorm();
    float M_sel[4 * 32];
    int picked[4];
    int mmr_exact = 1;
    double greedy_red = 0.0, mmr_red = 0.0;
    for (int step = 0; step < 4; step++) {
        xj_quad_term_t rterm = {step, M_sel};
        xj_quad_result_t mr;
        xj_quad_dinkelbach_bb(&idx, Q, 0.0, step > 0 ? 1 : 0, step > 0 ? &rterm : NULL, 0.05, XJ_QUAD_LB_DISK_SVD, 20, &mr);
        /* Brute-force oracle verify */
        int bf_i = 0; double bf_r = -DBL_MAX;
        for (int t = 0; t < N; t++) {
            const float *w = W + (size_t)t * D;
            double nm = 0.0, dn = 0.05;
            for (int d = 0; d < D; d++) nm += (double)Q[d] * (double)w[d];
            for (int r = 0; r < step; r++) {
                double dt = 0.0; for (int d = 0; d < D; d++) dt += (double)M_sel[r * D + d] * (double)w[d];
                dn += dt * dt;
            }
            if (nm / dn > bf_r) { bf_r = nm / dn; bf_i = t; }
        }
        if (mr.best_idx != bf_i) mmr_exact = 0;
        picked[step] = mr.best_idx;
        if (step > 0) {
            /* Record squared projection onto previously picked normalized vectors */
            double sum_p2 = 0.0, g_p2 = 0.0;
            for (int r = 0; r < step; r++) {
                double d1 = 0.0, d2 = 0.0;
                for (int d = 0; d < D; d++) {
                    d1 += (double)M_sel[r * D + d] * (double)W[picked[step] * D + d];
                    d2 += (double)M_sel[r * D + d] * (double)W[picked[0] * D + d];
                }
                sum_p2 += d1 * d1; g_p2 += d2 * d2;
            }
            mmr_red += sum_p2; greedy_red += g_p2;
        }
        /* Add picked unit-normalized vector into M_sel */
        float n2 = 0.0f;
        for (int d = 0; d < D; d++) { float v = W[picked[step] * D + d]; M_sel[step * D + d] = v; n2 += v * v; }
        for (int d = 0; d < D; d++) M_sel[step * D + d] /= sqrtf(n2 + 1e-12f);
    }

    printf("[Markowitz Rank-8] DISK_SVD=%.2f ms (%llu blks) vs SEP_BALL=%.2f ms (%llu blks) | ratio=%.4f exact=%s\n",
           svd_ms, (unsigned long long)rsvd.blocks_opened, sep_ms, (unsigned long long)rsep.blocks_opened,
           rsvd.best_ratio, (rsvd.best_idx == rsep.best_idx) ? "YES" : "NO");
    printf("[Diversity MMR-4] same index, 0 rebuild: exact=%s | picked=[%d,%d,%d,%d] | redundancy=%.4f vs repeat-top1=%.4f\n",
           mmr_exact ? "YES" : "NO", picked[0], picked[1], picked[2], picked[3], mmr_red, greedy_red);

    xj_quad_index_free(&idx); free(W); free(M);
    return (rsvd.best_idx == rsep.best_idx && mmr_exact) ? 0 : 1;
}
