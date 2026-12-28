/*
 * bench_real_finance.c — Certified DISK_SVD vs SEP_BALL vs Brute Force on Real Yahoo Finance 32-Asset Series
 * Pure C99 linking src/xeno_jewels.c. MIT License.
 */
#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: bench_real_finance <finance_inputs.bin> <out.json>\n");
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen inputs"); return 1; }

    int32_t hdr[5] = {0};
    if (fread(hdr, sizeof(int32_t), 5, f) != 5) { fclose(f); return 1; }
    int N = hdr[0], D = hdr[1], BS = hdr[2], n_reg = hdr[3], rank = hdr[4];

    float *keys = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    float *mus  = (float *)malloc((size_t)n_reg * (size_t)D * sizeof(float));
    float *Ms   = (float *)malloc((size_t)n_reg * (size_t)rank * (size_t)D * sizeof(float));
    double *cdens = (double *)malloc((size_t)n_reg * sizeof(double));
    if (!keys || !mus || !Ms || !cdens) { fclose(f); return 1; }

    if (fread(keys, sizeof(float), (size_t)N * (size_t)D, f) != (size_t)N * (size_t)D ||
        fread(mus, sizeof(float), (size_t)n_reg * (size_t)D, f) != (size_t)n_reg * (size_t)D ||
        fread(Ms, sizeof(float), (size_t)n_reg * (size_t)rank * (size_t)D, f) != (size_t)n_reg * (size_t)rank * (size_t)D ||
        fread(cdens, sizeof(double), (size_t)n_reg, f) != (size_t)n_reg) {
        fprintf(stderr, "short read on finance_inputs.bin\n");
        fclose(f); return 1;
    }
    fclose(f);

    double tb0 = now_ms();
    xj_quad_index_t idx;
    if (xj_quad_index_build(&idx, keys, N, D, BS) != 0) {
        fprintf(stderr, "xj_quad_index_build failed\n");
        return 1;
    }
    double build_ms = now_ms() - tb0;
    printf("[Finance Index] N=%d D=%d BS=%d blocks=%d build=%.2f ms (0 rebuilds across %d regimes)\n",
           N, D, BS, idx.n_blocks, build_ms, n_reg);

    FILE *jf = fopen(argv[2], "w");
    if (!jf) { perror("fopen json"); xj_quad_index_free(&idx); return 1; }
    fprintf(jf, "{\n  \"n_portfolios\": %d, \"dim\": %d, \"block_sz\": %d, \"n_blocks\": %d, \"rank\": %d, \"build_ms\": %.3f, \"rebuilds\": 0, \"regimes\": [\n",
            N, D, BS, idx.n_blocks, rank, build_ms);

    int rc = 0;
    for (int r = 0; r < n_reg; r++) {
        const float *mu = mus + (size_t)r * (size_t)D;
        const float *M  = Ms  + (size_t)r * (size_t)rank * (size_t)D;
        double c_den = cdens[r];
        xj_quad_term_t term = { rank, M };

        /* Brute force reference over exact rank-8 covariance M^T M */
        double tbf = now_ms(), bf_best = -1e30;
        int bf_idx = -1;
        for (int i = 0; i < N; i++) {
            const float *w = keys + (size_t)i * (size_t)D;
            double num = 0.0;
            for (int d = 0; d < D; d++) num += (double)mu[d] * (double)w[d];
            double pen = 0.0;
            for (int k = 0; k < rank; k++) {
                double s = 0.0;
                const float *mr = M + (size_t)k * (size_t)D;
                for (int d = 0; d < D; d++) s += (double)mr[d] * (double)w[d];
                pen += s * s;
            }
            double val = num / (pen + c_den);
            if (val > bf_best) { bf_best = val; bf_idx = i; }
        }
        double bf_ms = now_ms() - tbf;

        /* Naive Norm-Sharpe baseline (ignores covariance: argmax mu.w / (||w||^2 + c_den)) */
        double naive_best = -1e30;
        int naive_idx = -1;
        for (int i = 0; i < N; i++) {
            const float *w = keys + (size_t)i * (size_t)D;
            double num = 0.0, wn2 = 0.0;
            for (int d = 0; d < D; d++) {
                num += (double)mu[d] * (double)w[d];
                wn2 += (double)w[d] * (double)w[d];
            }
            double val = num / (wn2 + c_den);
            if (val > naive_best) { naive_best = val; naive_idx = i; }
        }

        xj_quad_result_t rsep = {0}, rsvd = {0}, rcomb = {0};
        double ts = now_ms();
        if (xj_quad_dinkelbach_bb(&idx, mu, 0.0, 1, &term, c_den, XJ_QUAD_LB_SEP_BALL, 25, &rsep) != 0) rc = 1;
        double sep_ms = now_ms() - ts;

        double tv = now_ms();
        if (xj_quad_dinkelbach_bb(&idx, mu, 0.0, 1, &term, c_den, XJ_QUAD_LB_DISK_SVD, 25, &rsvd) != 0) rc = 1;
        double svd_ms = now_ms() - tv;

        double tc = now_ms();
        if (xj_quad_dinkelbach_bb(&idx, mu, 0.0, 1, &term, c_den, XJ_QUAD_LB_COMBINED, 25, &rcomb) != 0) rc = 1;
        double comb_ms = now_ms() - tc;

        int ex_sep  = (fabs(rsep.best_ratio  - bf_best) < 1e-10);
        int ex_svd  = (fabs(rsvd.best_ratio  - bf_best) < 1e-10);
        int ex_comb = (fabs(rcomb.best_ratio - bf_best) < 1e-10);
        if (!ex_sep || !ex_svd || !ex_comb) rc = 1;

        double spd_svd_bf  = bf_ms  / (svd_ms  > 1e-6 ? svd_ms  : 1e-6);
        double spd_svd_sep = sep_ms / (svd_ms  > 1e-6 ? svd_ms  : 1e-6);
        double spd_cmb_bf  = bf_ms  / (comb_ms > 1e-6 ? comb_ms : 1e-6);

        printf("[Regime %d] bf=%.3f ms | SEP=%.3f ms (%llu/%llu) | DISK_SVD=%.3f ms (%.2fx vs BF, %.2fx vs SEP, %llu/%llu) | COMB=%.3f ms (%.2fx vs BF) | exact=%s/%s/%s\n",
               r, bf_ms, sep_ms, (unsigned long long)rsep.blocks_opened, (unsigned long long)rsep.blocks_total,
               svd_ms, spd_svd_bf, spd_svd_sep, (unsigned long long)rsvd.blocks_opened, (unsigned long long)rsvd.blocks_total,
               comb_ms, spd_cmb_bf, ex_sep ? "Y" : "N", ex_svd ? "Y" : "N", ex_comb ? "Y" : "N");

        fprintf(jf, "    {\"regime\": %d, \"c_den\": %.6e, \"bf_ms\": %.4f, \"bf_idx\": %d, \"bf_ratio\": %.6f, "
                    "\"naive_idx\": %d, "
                    "\"sep_ms\": %.4f, \"sep_opened\": %llu, \"sep_total\": %llu, \"sep_exact\": %s, "
                    "\"svd_ms\": %.4f, \"svd_idx\": %d, \"svd_opened\": %llu, \"svd_total\": %llu, \"svd_iters\": %d, \"svd_exact\": %s, "
                    "\"svd_vs_bf\": %.2f, \"svd_vs_sep\": %.2f, "
                    "\"comb_ms\": %.4f, \"comb_opened\": %llu, \"comb_total\": %llu, \"comb_exact\": %s, \"comb_vs_bf\": %.2f}%s\n",
                r, c_den, bf_ms, bf_idx, bf_best, naive_idx,
                sep_ms, (unsigned long long)rsep.blocks_opened, (unsigned long long)rsep.blocks_total, ex_sep ? "true" : "false",
                svd_ms, rsvd.best_idx, (unsigned long long)rsvd.blocks_opened, (unsigned long long)rsvd.blocks_total, rsvd.iters, ex_svd ? "true" : "false",
                spd_svd_bf, spd_svd_sep,
                comb_ms, (unsigned long long)rcomb.blocks_opened, (unsigned long long)rcomb.blocks_total, ex_comb ? "true" : "false", spd_cmb_bf,
                r < n_reg - 1 ? "," : "");
    }
    fprintf(jf, "  ]\n}\n");
    fclose(jf);

    xj_quad_index_free(&idx);
    free(keys); free(mus); free(Ms); free(cdens);
    return rc;
}
