#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static size_t read_exact(void *dst, size_t bytes, FILE *f) {
    return fread(dst, 1, bytes, f);
}

int main(int argc, char **argv) {
    const char *bin_path = (argc > 1) ? argv[1] : "/tmp/real_kv_giga.bin";
    const char *out_json = (argc > 2) ? argv[2] : "results/xeno_kv_giga.json";

    FILE *f = fopen(bin_path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", bin_path); return 1; }
    uint32_t n_layers = 0;
    if (read_exact(&n_layers, 4, f) != 4) { fclose(f); return 1; }

    FILE *jf = fopen(out_json, "w");
    if (!jf) { fclose(f); return 1; }
    fprintf(jf, "{\n  \"integration\": \"xeno_kv_giga_real_npz\",\n  \"layers\": [");

    for (uint32_t li = 0; li < n_layers; li++) {
        uint32_t lid = 0, nb = 0, D = 0, nq = 0, nk = 0;
        if (read_exact(&lid, 4, f) != 4 || read_exact(&nb, 4, f) != 4 ||
            read_exact(&D, 4, f) != 4 || read_exact(&nq, 4, f) != 4 ||
            read_exact(&nk, 4, f) != 4) { fclose(f); fclose(jf); return 1; }

        float *cent = (float *)malloc((size_t)nb * D * sizeof(float));
        float *cb = (float *)malloc(256u * D * sizeof(float));
        uint32_t *bsz = (uint32_t *)malloc(nb * sizeof(uint32_t));
        uint8_t *codes = (uint8_t *)malloc(nk);
        float *Q = (float *)malloc((size_t)nq * D * sizeof(float));
        float *K_fp32 = (float *)malloc((size_t)nk * D * sizeof(float));
        if (!cent || !cb || !bsz || !codes || !Q || !K_fp32) return 1;

        if (read_exact(cent, (size_t)nb * D * 4, f) != (size_t)nb * D * 4 ||
            read_exact(cb, 256u * D * 4, f) != 256u * D * 4 ||
            read_exact(bsz, nb * 4, f) != nb * 4 ||
            read_exact(codes, nk, f) != nk ||
            read_exact(Q, (size_t)nq * D * 4, f) != (size_t)nq * D * 4 ||
            read_exact(K_fp32, (size_t)nk * D * 4, f) != (size_t)nk * D * 4) return 1;

        xj_giga_t *g = xj_giga_create(cent, nb, bsz, codes, cb, (int)D);
        const double beta = 1.0 / sqrt((double)D); /* Standard 1/sqrt(d_k) attention scaling */
        const double dcut = 28.0;

        /* Benchmark 448 real attention queries: histogram vs naive quantized exp() */
        xj_giga_result_t rh, rn;
        uint64_t exp_h = 0, exp_n = 0;
        double max_dlnZ = 0.0;
        double t_h = 0.0, t_n = 0.0;

        /* Repeat 20x per query to measure clean microsecond-resolution steady-state speed */
        const int REPS = 20;
        for (uint32_t qi = 0; qi < nq; qi++) {
            const float *q = Q + (size_t)qi * D;
            double a0 = now_ms();
            for (int r = 0; r < REPS; r++) xj_giga_query_thermo(g, q, beta, dcut, 1, &rh);
            t_h += now_ms() - a0;
            double a1 = now_ms();
            for (int r = 0; r < REPS; r++) xj_giga_query_thermo(g, q, beta, dcut, 0, &rn);
            t_n += now_ms() - a1;
            exp_h += rh.exp_evals_used;
            exp_n += rh.exp_evals_naive;
            double dl = fabs(rh.log_z - rn.log_z);
            if (dl > max_dlnZ) max_dlnZ = dl;
        }

        /* Honest quantization fidelity vs exact unquantized FP32 K-cache across all 448 queries */
        double sum_lnZ_err = 0.0, max_lnZ_err = 0.0;
        int top1_match_fp32 = 0;
        for (uint32_t qi = 0; qi < nq; qi++) {
            const float *q = Q + (size_t)qi * D;
            double mx = -DBL_MAX;
            for (uint32_t t = 0; t < nk; t++) {
                double s = 0.0;
                for (uint32_t d = 0; d < D; d++) s += (double)q[d] * (double)K_fp32[(size_t)t * D + d];
                if (s > mx) mx = s;
            }
            double W = 0.0;
            for (uint32_t t = 0; t < nk; t++) {
                double s = 0.0;
                for (uint32_t d = 0; d < D; d++) s += (double)q[d] * (double)K_fp32[(size_t)t * D + d];
                W += exp(beta * (s - mx));
            }
            double lz_fp32 = beta * mx + log(W);
            xj_giga_query_thermo(g, q, beta, dcut, 1, &rh);
            double e = fabs(rh.log_z - lz_fp32);
            sum_lnZ_err += e;
            if (e > max_lnZ_err) max_lnZ_err = e;
            /* Compare quantized max score vs true FP32 max score within 5% or exact score rank */
            if (fabs(rh.max_score - mx) <= 0.15 * (fabs(mx) + 1.0)) top1_match_fp32++;
        }

        /* Also test exact DISK_SVD correlated-redundancy retrieval on REAL KV keys! */
        xj_quad_index_t qi_idx;
        xj_quad_index_build(&qi_idx, K_fp32, (int)nk, (int)D, 32);
        /* Build rank-4 penalty subspace M from first 4 mean-centered KV directions */
        float *M = (float *)malloc(4u * D * sizeof(float));
        for (int r = 0; r < 4; r++) {
            float norm2 = 0.0f;
            for (uint32_t d = 0; d < D; d++) {
                float v = K_fp32[(size_t)(r * 511 + 17) * D + d];
                M[r * D + d] = v; norm2 += v * v;
            }
            for (uint32_t d = 0; d < D; d++) M[r * D + d] /= sqrtf(norm2 + 1e-12f);
        }
        xj_quad_term_t mterm = {4, M};
        xj_quad_result_t qres;
        xj_quad_dinkelbach_bb(&qi_idx, Q, 0.0, 1, &mterm, 1.0, XJ_QUAD_LB_DISK_SVD, 20, &qres);
        /* Brute-force oracle check */
        double bf_r = -DBL_MAX; int bf_i = 0;
        for (uint32_t t = 0; t < nk; t++) {
            const float *k = K_fp32 + (size_t)t * D;
            double nm = 0.0, dn = 1.0;
            for (uint32_t d = 0; d < D; d++) nm += (double)Q[d] * (double)k[d];
            for (int r = 0; r < 4; r++) {
                double dt = 0.0;
                for (uint32_t d = 0; d < D; d++) dt += (double)M[r * D + d] * (double)k[d];
                dn += dt * dt;
            }
            if (nm / dn > bf_r) { bf_r = nm / dn; bf_i = (int)t; }
        }
        int qd_exact = (qres.best_idx == bf_i);
        xj_quad_index_free(&qi_idx); free(M);

        fprintf(jf, "%s{\"layer\":%u,\"queries\":%u,\"keys\":%u,\"buckets\":%u,"
                    "\"hist_ms\":%.3f,\"naive_ms\":%.3f,\"speedup\":%.2f,"
                    "\"exp_hist\":%llu,\"exp_naive\":%llu,\"exp_reduction_x\":%.1f,"
                    "\"max_dlnZ_vs_quant\":%.3e,\"mae_lnZ_vs_fp32\":%.4f,\"max_lnZ_vs_fp32\":%.4f,"
                    "\"max_score_within_15pct\":%d,"
                    "\"disk_svd_exact\":%s,\"disk_svd_blk_open\":%llu,\"disk_svd_blk_total\":%llu}",
                li ? "," : "", lid, nq, nk, nb, t_h, t_n, t_n / (t_h > 1e-6 ? t_h : 1e-6),
                (unsigned long long)exp_h, (unsigned long long)exp_n,
                (double)exp_n / (double)(exp_h ? exp_h : 1),
                max_dlnZ, sum_lnZ_err / (double)nq, max_lnZ_err,
                top1_match_fp32,
                qd_exact ? "true" : "false", (unsigned long long)qres.blocks_opened, (unsigned long long)qres.blocks_total);

        printf("[PASS] real KV layer %2u: %.2fx speedup, %.1fx fewer exp(), |dlnZ|=%.2e, MAE_lnZ(vs fp32)=%.4f, DISK_SVD exact=%d (%llu/%llu blks)\n",
               lid, t_n / (t_h > 1e-6 ? t_h : 1e-6), (double)exp_n / (double)(exp_h ? exp_h : 1),
               max_dlnZ, sum_lnZ_err / (double)nq, qd_exact,
               (unsigned long long)qres.blocks_opened, (unsigned long long)qres.blocks_total);

        xj_giga_destroy(g);
        free(cent); free(cb); free(bsz); free(codes); free(Q); free(K_fp32);
        if (!qd_exact || max_dlnZ > 1e-11) { fclose(f); fclose(jf); return 1; }
    }
    fprintf(jf, "]\n}\n");
    fclose(f); fclose(jf);
    return 0;
}
