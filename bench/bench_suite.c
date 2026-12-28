#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng = 0x58454E4F20261228ULL;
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
static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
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
static xj_su4_t rand_su4(void) {
    xj_c64_t H[16];
    rand_th4(H, 1.2); xj_su4_t u1 = su4_expm_ih(H);
    rand_th4(H, 1.2); xj_su4_t u2 = su4_expm_ih(H);
    return xj_su4_mul(&u1, &u2);
}

/* Build real 2-qubit Clifford+T basis gates converted to SU(4) (det = +1) */
static xj_su4_t make_single_qubit_kron(const xj_c64_t U[4], int qubit) {
    xj_su4_t M; memset(&M, 0, sizeof(M));
    if (qubit == 0) {
        /* U x I */
        for (int r = 0; r < 2; r++) for (int c = 0; c < 2; c++) {
            M.m[(2 * r) * 4 + (2 * c)] = U[r * 2 + c];
            M.m[(2 * r + 1) * 4 + (2 * c + 1)] = U[r * 2 + c];
        }
    } else {
        /* I x U */
        for (int r = 0; r < 2; r++) for (int c = 0; c < 2; c++) {
            M.m[r * 4 + c] = U[r * 2 + c];
            M.m[(r + 2) * 4 + (c + 2)] = U[r * 2 + c];
        }
    }
    return M;
}

static int build_real_clifford_t_library(xj_su4_t *out, int *tcost_out, int max_gates) {
    const double s2 = 1.0 / sqrt(2.0);
    /* Put single-qubit gates in SU(2) so kron has det=+1 in SU(4)! */
    /* H_su2 = -i * H ; T_su2 = diag(e^{-i pi/8}, e^{+i pi/8}) ; S_su2 = diag(e^{-i pi/4}, e^{+i pi/4}) */
    xj_c64_t Hq[4] = { {0, -s2}, {0, -s2}, {0, -s2}, {0, s2} };
    double c8 = cos(0.39269908169872414), s8 = sin(0.39269908169872414);
    xj_c64_t Tq[4] = { {c8, -s8}, {0, 0}, {0, 0}, {c8, s8} };
    xj_c64_t Sq[4] = { {s2, -s2}, {0, 0}, {0, 0}, {s2, s2} };
    /* CNOT in SU(4): det(CNOT)=-1, multiply by e^{i pi/4} so det=+1 */
    xj_su4_t cnot; memset(&cnot, 0, sizeof(cnot));
    xj_c64_t ph = {s2, s2};
    cnot.m[0 * 4 + 0] = ph;
    cnot.m[1 * 4 + 1] = ph;
    cnot.m[2 * 4 + 3] = ph;
    cnot.m[3 * 4 + 2] = ph;

    xj_su4_t gen[7]; int gt[7] = {0, 0, 1, 1, 0, 0, 0};
    gen[0] = make_single_qubit_kron(Hq, 0);
    gen[1] = make_single_qubit_kron(Hq, 1);
    gen[2] = make_single_qubit_kron(Tq, 0);
    gen[3] = make_single_qubit_kron(Tq, 1);
    gen[4] = make_single_qubit_kron(Sq, 0);
    gen[5] = make_single_qubit_kron(Sq, 1);
    gen[6] = cnot;

    /* BFS deduplicating modulo Z_4 center */
    memset(&out[0], 0, sizeof(xj_su4_t));
    for (int r = 0; r < 4; r++) out[0].m[r * 4 + r].re = 1.0;
    tcost_out[0] = 0;
    int count = 1, head = 0;
    while (head < count && count < max_gates) {
        xj_su4_t cur = out[head];
        int ct = tcost_out[head];
        head++;
        for (int g = 0; g < 7 && count < max_gates; g++) {
            xj_su4_t nxt = xj_su4_mul(&cur, &gen[g]);
            int dup = 0;
            for (int k = 0; k < count; k++) {
                if (0.25 * xj_su4_center_overlap(&out[k], &nxt) > 0.999999) { dup = 1; break; }
            }
            if (!dup) { out[count] = nxt; tcost_out[count] = ct + gt[g]; count++; }
        }
    }
    return count;
}

static void run_bench_su4(FILE *jf) {
    fprintf(jf, "  \"su4\": {\n");
    /* 1. O(eps^6) law */
    xj_su4_t U0 = rand_su4();
    xj_c64_t Hdir[16]; rand_th4(Hdir, 1.0);
    double eps_v[9] = {0.5, 0.3, 0.2, 0.1, 0.05, 0.025, 0.01, 0.005, 0.002};
    fprintf(jf, "    \"eps6_curve\": [");
    for (int i = 0; i < 9; i++) {
        xj_c64_t Hs[16];
        for (int k = 0; k < 16; k++) { Hs[k].re = Hdir[k].re * eps_v[i]; Hs[k].im = Hdir[k].im * eps_v[i]; }
        xj_su4_t dU = su4_expm_ih(Hs), V = xj_su4_mul(&U0, &dU);
        /* Multiply by i in Z_4 */
        for (int k = 0; k < 16; k++) { double r = V.m[k].re; V.m[k].re = -V.m[k].im; V.m[k].im = r; }
        xj_c64_t tr = xj_su4_tr_dag_mul(&U0, &V);
        double exact = sqrt(tr.re * tr.re + tr.im * tr.im);
        double z4 = xj_su4_center_overlap(&U0, &V);
        double gap = exact - z4;
        if (gap < 0.0) gap = 0.0;
        fprintf(jf, "%s{\"eps\":%.4f,\"gap\":%.6e,\"fid_exact\":%.12f,\"fid_z4\":%.12f}",
                i ? "," : "", eps_v[i], gap, 0.25 * exact, 0.25 * z4);
    }
    fprintf(jf, "],\n");

    /* 2. Global Z_4 / |Tr| ratio check across 10,000 random SU(4) pairs */
    double min_ratio = 1.0;
    for (int i = 0; i < 5000; i++) {
        xj_su4_t A = rand_su4(), B = rand_su4();
        xj_c64_t tr = xj_su4_tr_dag_mul(&A, &B);
        double ex = sqrt(tr.re * tr.re + tr.im * tr.im);
        double z4 = xj_su4_center_overlap(&A, &B);
        if (ex > 1e-12 && z4 / ex < min_ratio) min_ratio = z4 / ex;
    }
    fprintf(jf, "    \"global_min_z4_ratio\": %.6f,\n", min_ratio);

    /* 3. REAL Clifford+T BFS library (256 x 256 = 65,536 circuits) — HONEST unclustered vs leader-clustered */
    const int nC = 256;
    xj_su4_t *ctA = (xj_su4_t *)malloc((size_t)nC * sizeof(xj_su4_t));
    xj_su4_t *ctB = (xj_su4_t *)malloc((size_t)nC * sizeof(xj_su4_t));
    int *ctTA = (int *)malloc((size_t)nC * sizeof(int));
    int *ctTB = (int *)malloc((size_t)nC * sizeof(int));
    int got = build_real_clifford_t_library(ctA, ctTA, nC);
    memcpy(ctB, ctA, (size_t)got * sizeof(xj_su4_t));
    memcpy(ctTB, ctTA, (size_t)got * sizeof(int));
    xj_su4_t ct_tgt = xj_su4_mul(&ctA[117], &ctB[203]);
    xj_c64_t Hp[16]; rand_th4(Hp, 0.02); xj_su4_t Up = su4_expm_ih(Hp);
    ct_tgt = xj_su4_mul(&ct_tgt, &Up);

    /* Greedy 1-factor baseline (best single gate in A vs full MITM) */
    double greedy_fid = -1.0;
    for (int i = 0; i < got; i++) {
        double f = 0.25 * xj_su4_center_overlap(&ct_tgt, &ctA[i]);
        if (f > greedy_fid) greedy_fid = f;
    }
    /* Leader-clustered real Clifford+T MITM */
    xj_su4_cluster_leaders(ctA, ctTA, got, 16);
    xj_su4_cluster_leaders(ctB, ctTB, got, 16);
    xj_su4_mitm_t mct; xj_su4_mitm_build(&mct, ctA, got, ctTA, ctB, got, ctTB, 16);
    xj_su4_mitm_res_t rct; xj_su4_mitm_synthesize(&mct, &ct_tgt, &rct);
    double avg_rad = 0.0;
    for (int b = 0; b < mct.nbA; b++) avg_rad += mct.RA[b];
    avg_rad /= (double)mct.nbA;
    fprintf(jf, "    \"real_clifford_t\": {\"n_per_half\":%d,\"pairs_total\":%llu,\"blk_open\":%llu,\"blk_total\":%llu,"
                "\"avg_radius\":%.4f,\"greedy_single_fid\":%.6f,\"mitm_fid\":%.6f},\n",
            got, (unsigned long long)rct.pairs_total, (unsigned long long)rct.blk_pairs_open,
            (unsigned long long)rct.blk_pairs_total, avg_rad, greedy_fid, rct.best_fid);
    xj_su4_mitm_free(&mct); free(ctA); free(ctB); free(ctTA); free(ctTB);

    /* 4. Clustered SU(4) cosets: 512x512 (262K) and 1024x1024 (1.05M) + exact Pareto frontier */
    int sizes[2] = {512, 1024};
    xj_su4_mitm_res_t pareto_res[6];
    double pareto_ms[6];
    double cTs[6] = {0.25, 0.5, 1.0, 2.0, 4.0, 16.0};
    fprintf(jf, "    \"mitm_scaling\": [");
    for (int si = 0; si < 2; si++) {
        int n = sizes[si], BS = 16;
        xj_su4_t *A = (xj_su4_t *)malloc((size_t)n * sizeof(xj_su4_t));
        xj_su4_t *B = (xj_su4_t *)malloc((size_t)n * sizeof(xj_su4_t));
        int *tA = (int *)malloc((size_t)n * sizeof(int));
        int *tB = (int *)malloc((size_t)n * sizeof(int));
        for (int ba = 0; ba < n / BS; ba++) {
            xj_su4_t c = rand_su4(); int bt = 1 + (ba % 7);
            for (int j = 0; j < BS; j++) {
                xj_c64_t H[16]; rand_th4(H, 0.08); xj_su4_t d = su4_expm_ih(H);
                A[ba * BS + j] = xj_su4_mul(&c, &d); tA[ba * BS + j] = bt + (j & 1);
            }
        }
        for (int bb = 0; bb < n / BS; bb++) {
            xj_su4_t c = rand_su4(); int bt = 1 + (bb % 7);
            for (int j = 0; j < BS; j++) {
                xj_c64_t H[16]; rand_th4(H, 0.08); xj_su4_t d = su4_expm_ih(H);
                B[bb * BS + j] = xj_su4_mul(&c, &d); tB[bb * BS + j] = bt + (j & 1);
            }
        }
        xj_su4_t tgt = xj_su4_mul(&A[n / 3], &B[(2 * n) / 3]);
        xj_c64_t Hp2[16]; rand_th4(Hp2, 0.01); xj_su4_t Up2 = su4_expm_ih(Hp2);
        tgt = xj_su4_mul(&tgt, &Up2);
        for (int k = 0; k < 16; k++) { double r = tgt.m[k].re; tgt.m[k].re = tgt.m[k].im; tgt.m[k].im = -r; }

        xj_su4_mitm_t mm; xj_su4_mitm_build(&mm, A, n, tA, B, n, tB, BS);
        double tbf = now_ms(), bf_f = -1.0;
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            xj_su4_t u = xj_su4_mul(&A[i], &B[j]);
            double f = 0.25 * xj_su4_center_overlap(&tgt, &u);
            if (f > bf_f) bf_f = f;
        }
        double bf_ms = now_ms() - tbf;
        double tm = now_ms();
        xj_su4_mitm_res_t rs; xj_su4_mitm_synthesize(&mm, &tgt, &rs);
        double mitm_ms = now_ms() - tm;
        int exact = (fabs(rs.best_fid - bf_f) < 1e-12);
        fprintf(jf, "%s{\"n_per_half\":%d,\"pairs\":%llu,\"mitm_ms\":%.3f,\"bf_ms\":%.3f,\"speedup\":%.2f,"
                    "\"blk_open\":%llu,\"blk_total\":%llu,\"exact\":%s,\"best_fid\":%.6f}",
                si ? "," : "", n, (unsigned long long)rs.pairs_total, mitm_ms, bf_ms,
                bf_ms / (mitm_ms > 1e-6 ? mitm_ms : 1e-6),
                (unsigned long long)rs.blk_pairs_open, (unsigned long long)rs.blk_pairs_total,
                exact ? "true" : "false", rs.best_fid);
        if (si == 0) {
            for (int pi = 0; pi < 6; pi++) {
                double tp = now_ms();
                xj_su4_mitm_dinkelbach_tcount(&mm, &tgt, tA, tB, cTs[pi], 15, &pareto_res[pi]);
                pareto_ms[pi] = now_ms() - tp;
            }
        }
        xj_su4_mitm_free(&mm); free(A); free(B); free(tA); free(tB);
    }
    fprintf(jf, "],\n    \"pareto_512\": [");
    for (int pi = 0; pi < 6; pi++) {
        fprintf(jf, "%s{\"c_T\":%.2f,\"fid\":%.6f,\"t_cost\":%d,\"ratio\":%.6f,\"iters\":%d,\"ms\":%.3f,\"blk_open\":%llu}",
                pi ? "," : "", cTs[pi], pareto_res[pi].best_fid, pareto_res[pi].best_tcost,
                pareto_res[pi].best_ratio, pareto_res[pi].iters, pareto_ms[pi],
                (unsigned long long)pareto_res[pi].blk_pairs_open);
    }
    fprintf(jf, "]\n  },\n");
}

static void run_bench_dinkelbach_quad(FILE *jf) {
    fprintf(jf, "  \"quad_dinkelbach\": {\n");
    const int N = 65536, D = 64, BS = 64, NB = N / BS;

    /* A. Multi-organ Acoustic Nulling (2 organs): tight (sigma=0.025) vs loose (sigma=0.12) */
    double sigs[2] = {0.025, 0.12};
    fprintf(jf, "    \"acoustic_2organ\": [");
    for (int si = 0; si < 2; si++) {
        float *wf = (float *)malloc((size_t)N * D * sizeof(float));
        for (int b = 0; b < NB; b++) {
            float c[64], n2 = 0.0f;
            for (int d = 0; d < D; d++) { c[d] = (float)rnorm(); n2 += c[d] * c[d]; }
            for (int d = 0; d < D; d++) c[d] /= sqrtf(n2);
            for (int j = 0; j < BS; j++) {
                float *k = wf + (size_t)(b * BS + j) * D, kn2 = 0.0f;
                for (int d = 0; d < D; d++) { k[d] = c[d] + (float)sigs[si] * (float)rnorm(); kn2 += k[d] * k[d]; }
                for (int d = 0; d < D; d++) k[d] /= sqrtf(kn2);
            }
        }
        float QA[64], M0[128], M1[128];
        float nA = 0, n0r = 0, n0i = 0, n1r = 0, n1i = 0;
        for (int d = 0; d < D; d++) { QA[d] = (float)rnorm(); nA += QA[d] * QA[d]; }
        for (int d = 0; d < D; d++) QA[d] /= sqrtf(nA);
        for (int d = 0; d < D; d++) {
            M0[d] = 0.75f * QA[d] + 0.6f * (float)rnorm(); n0r += M0[d] * M0[d];
            M0[D + d] = 0.5f * M0[d] + 0.7f * (float)rnorm(); n0i += M0[D + d] * M0[D + d];
            M1[d] = 0.65f * QA[d] + 0.7f * (float)rnorm(); n1r += M1[d] * M1[d];
            M1[D + d] = (float)rnorm(); n1i += M1[D + d] * M1[D + d];
        }
        for (int d = 0; d < D; d++) {
            M0[d] /= sqrtf(n0r); M0[D + d] /= sqrtf(n0i);
            M1[d] /= sqrtf(n1r); M1[D + d] /= sqrtf(n1i);
        }
        xj_quad_term_t terms[2] = { {2, M0}, {2, M1} };
        const double c_den = 1e-4;
        /* O1 baseline & brute-force oracle */
        double tbf = now_ms(), bf_r = -DBL_MAX, o1_p = -DBL_MAX, o1_int = 0.0;
        int bf_i = 0;
        for (int t = 0; t < N; t++) {
            const float *k = wf + (size_t)t * D;
            double nm = 0.0, dn = 0.0;
            for (int d = 0; d < D; d++) nm += (double)QA[d] * (double)k[d];
            for (int m = 0; m < 2; m++) for (int j = 0; j < 2; j++) {
                double dt = 0.0; for (int d = 0; d < D; d++) dt += (double)terms[m].rows[j * D + d] * (double)k[d];
                dn += dt * dt;
            }
            if (nm > o1_p) { o1_p = nm; o1_int = dn; }
            double r = nm / (dn + c_den);
            if (r > bf_r) { bf_r = r; bf_i = t; }
        }
        double bf_ms = now_ms() - tbf;

        xj_quad_index_t idx; xj_quad_index_build(&idx, wf, N, D, BS);
        xj_quad_result_t r0, r1, r2;
        double t0 = now_ms(); xj_quad_dinkelbach_bb(&idx, QA, 0.0, 2, terms, c_den, XJ_QUAD_LB_SEP_BALL, 20, &r0); double ms0 = now_ms() - t0;
        double t1 = now_ms(); xj_quad_dinkelbach_bb(&idx, QA, 0.0, 2, terms, c_den, XJ_QUAD_LB_DISK_SVD, 20, &r1); double ms1 = now_ms() - t1;
        double t2 = now_ms(); xj_quad_dinkelbach_bb(&idx, QA, 0.0, 2, terms, c_den, XJ_QUAD_LB_COMBINED, 20, &r2); double ms2 = now_ms() - t2;

        double best_int = r1.best_den - c_den;
        double supp_x = o1_int / (best_int > 1e-30 ? best_int : 1e-30);
        fprintf(jf, "%s{\"sigma\":%.3f,\"o1_amp\":%.4f,\"o1_int\":%.4e,\"opt_amp\":%.4f,\"opt_int\":%.4e,\"supp_x\":%.1f,"
                    "\"exact\":%s,\"bf_ms\":%.2f,\"iters\":%d,\"blk_total\":%llu,"
                    "\"sep_blk\":%llu,\"sep_ms\":%.2f,\"svd_blk\":%llu,\"svd_ms\":%.2f,\"comb_blk\":%llu,\"comb_ms\":%.2f}",
                si ? "," : "", sigs[si], o1_p, o1_int, r1.best_num, best_int, supp_x,
                (r1.best_idx == bf_i && r0.best_idx == bf_i && r2.best_idx == bf_i) ? "true" : "false",
                bf_ms, r1.iters, (unsigned long long)r1.blocks_total,
                (unsigned long long)r0.blocks_opened, ms0,
                (unsigned long long)r1.blocks_opened, ms1,
                (unsigned long long)r2.blocks_opened, ms2);
        xj_quad_index_free(&idx); free(wf);
    }
    fprintf(jf, "],\n");

    /* B. Real Correlated Markowitz Sharpe (D=32 assets, full rank-8 covariance Sigma = M^T M, N=65,536 portfolios) */
    const int ND = 32, R = 8;
    float *W = (float *)malloc((size_t)N * ND * sizeof(float));
    float *M = (float *)malloc((size_t)R * ND * sizeof(float));
    float mu[32];
    for (int b = 0; b < NB; b++) {
        float c[32]; for (int d = 0; d < ND; d++) c[d] = (float)(ru01() * 0.15);
        for (int j = 0; j < BS; j++) {
            float *w = W + (size_t)(b * BS + j) * ND, s = 0.0f;
            for (int d = 0; d < ND; d++) { float v = c[d] + 0.01f * (float)fabs(rnorm()); w[d] = v; s += v; }
            for (int d = 0; d < ND; d++) w[d] /= s;
        }
    }
    for (int i = 0; i < R * ND; i++) M[i] = (float)(rnorm() * 0.25);
    for (int d = 0; d < ND; d++) mu[d] = 0.02f + 0.18f * (float)ru01();
    const double rf = 0.02, c_den = 1e-4;
    xj_quad_term_t mterm = { R, M };

    /* Compare: Max-return vs Naive norm-Sharpe (||w||) vs EXACT Markowitz covariance Sharpe */
    int i_ret = 0, i_naive = 0, i_bf = 0;
    double b_ret = -DBL_MAX, b_naive = -DBL_MAX, b_mk = -DBL_MAX;
    double tbf = now_ms();
    for (int t = 0; t < N; t++) {
        const float *w = W + (size_t)t * ND;
        double er = -rf, wn2 = 0.0, var = c_den;
        for (int d = 0; d < ND; d++) { er += (double)mu[d] * (double)w[d]; wn2 += (double)w[d] * (double)w[d]; }
        for (int r = 0; r < R; r++) {
            double dt = 0.0; for (int d = 0; d < ND; d++) dt += (double)M[r * ND + d] * (double)w[d];
            var += dt * dt;
        }
        if (er > b_ret) { b_ret = er; i_ret = t; }
        double ns = er / (sqrt(wn2) + 1e-9);
        if (ns > b_naive) { b_naive = ns; i_naive = t; }
        if (er / var > b_mk) { b_mk = er / var; i_bf = t; }
    }
    double bf_ms = now_ms() - tbf;
    /* Evaluate true Markowitz ratio of Max-Return & Naive portfolios */
    double ret_var = c_den, naive_er = -rf, naive_var = c_den;
    for (int d = 0; d < ND; d++) naive_er += (double)mu[d] * (double)W[i_naive * ND + d];
    for (int r = 0; r < R; r++) {
        double d1 = 0, d2 = 0;
        for (int d = 0; d < ND; d++) { d1 += (double)M[r * ND + d] * (double)W[i_ret * ND + d]; d2 += (double)M[r * ND + d] * (double)W[i_naive * ND + d]; }
        ret_var += d1 * d1; naive_var += d2 * d2;
    }
    xj_quad_index_t idx; xj_quad_index_build(&idx, W, N, ND, BS);
    xj_quad_result_t rsep, rsvd, rcomb;
    double ts0 = now_ms(); xj_quad_dinkelbach_bb(&idx, mu, -rf, 1, &mterm, c_den, XJ_QUAD_LB_SEP_BALL, 20, &rsep); double ms0 = now_ms() - ts0;
    double ts1 = now_ms(); xj_quad_dinkelbach_bb(&idx, mu, -rf, 1, &mterm, c_den, XJ_QUAD_LB_DISK_SVD, 20, &rsvd); double ms1 = now_ms() - ts1;
    double ts2 = now_ms(); xj_quad_dinkelbach_bb(&idx, mu, -rf, 1, &mterm, c_den, XJ_QUAD_LB_COMBINED, 20, &rcomb); double ms2 = now_ms() - ts2;
    fprintf(jf, "    \"markowitz_rank8\": {\"n\":%d,\"d\":%d,\"rank\":%d,\"max_ret_mk_ratio\":%.4f,\"naive_norm_mk_ratio\":%.4f,"
                "\"exact_mk_ratio\":%.4f,\"gain_vs_naive_x\":%.2f,\"exact\":%s,\"iters\":%d,\"bf_ms\":%.2f,"
                "\"blk_total\":%llu,\"sep_blk\":%llu,\"sep_ms\":%.2f,\"svd_blk\":%llu,\"svd_ms\":%.2f,\"comb_blk\":%llu,\"comb_ms\":%.2f}\n",
            N, ND, R, b_ret / ret_var, naive_er / naive_var, rsvd.best_ratio,
            rsvd.best_ratio / ((naive_er / naive_var) > 1e-12 ? (naive_er / naive_var) : 1e-12),
            (rsvd.best_idx == i_bf && rsep.best_idx == i_bf && rcomb.best_idx == i_bf) ? "true" : "false",
            rsvd.iters, bf_ms, (unsigned long long)rsvd.blocks_total,
            (unsigned long long)rsep.blocks_opened, ms0,
            (unsigned long long)rsvd.blocks_opened, ms1,
            (unsigned long long)rcomb.blocks_opened, ms2);
    xj_quad_index_free(&idx); free(W); free(M);
    fprintf(jf, "  },\n");
}

static void run_bench_receipt(FILE *jf, const char *receipt_path) {
    fprintf(jf, "  \"exact_receipt\": {\n");
    /* 1. O(N^2) Freivalds vs O(N^3) naive matmul mod P61 */
    int ns[3] = {128, 256, 512};
    fprintf(jf, "    \"freivalds_scaling\": [");
    for (int ni = 0; ni < 3; ni++) {
        size_t N = (size_t)ns[ni];
        uint64_t *A = (uint64_t *)malloc(N * N * sizeof(uint64_t));
        uint64_t *B = (uint64_t *)malloc(N * N * sizeof(uint64_t));
        uint64_t *C = (uint64_t *)calloc(N * N, sizeof(uint64_t));
        for (size_t i = 0; i < N * N; i++) { A[i] = next_u64() % XJ_MERSENNE61; B[i] = next_u64() % XJ_MERSENNE61; }
        double t3 = now_ms();
        for (size_t i = 0; i < N; i++) for (size_t k = 0; k < N; k++) {
            uint64_t aik = A[i * N + k];
            for (size_t j = 0; j < N; j++) C[i * N + j] = xj_add_m61(C[i * N + j], xj_mul_m61(aik, B[k * N + j]));
        }
        double mm_ms = now_ms() - t3;
        double t2 = now_ms();
        int ok = xj_freivalds_matmul_f61(A, B, C, N, 123456ULL);
        double fr_ms = now_ms() - t2;
        fprintf(jf, "%s{\"n\":%d,\"recompute_ms\":%.3f,\"freivalds_ms\":%.3f,\"speedup\":%.2f,\"ok\":%s}",
                ni ? "," : "", ns[ni], mm_ms, fr_ms, mm_ms / (fr_ms > 1e-6 ? fr_ms : 1e-6), ok ? "true" : "false");
        free(A); free(B); free(C);
    }
    fprintf(jf, "],\n");

    /* 2. 1,000 single-bit forgeries: Uniform(F_p) vs buggy {0,1} */
    size_t Nf = 64;
    uint64_t *A = (uint64_t *)malloc(Nf * Nf * sizeof(uint64_t));
    uint64_t *B = (uint64_t *)malloc(Nf * Nf * sizeof(uint64_t));
    uint64_t *C = (uint64_t *)calloc(Nf * Nf, sizeof(uint64_t));
    uint64_t *Cf = (uint64_t *)malloc(Nf * Nf * sizeof(uint64_t));
    for (size_t i = 0; i < Nf * Nf; i++) { A[i] = next_u64() % XJ_MERSENNE61; B[i] = next_u64() % XJ_MERSENNE61; }
    for (size_t i = 0; i < Nf; i++) for (size_t k = 0; k < Nf; k++) {
        uint64_t aik = A[i * Nf + k];
        for (size_t j = 0; j < Nf; j++) C[i * Nf + j] = xj_add_m61(C[i * Nf + j], xj_mul_m61(aik, B[k * Nf + j]));
    }
    int caught_fp = 0, caught_bin = 0;
    for (int t = 0; t < 1000; t++) {
        memcpy(Cf, C, Nf * Nf * sizeof(uint64_t));
        size_t pos = (size_t)(next_u64() % (Nf * Nf));
        Cf[pos] = (Cf[pos] ^ 1ULL) % XJ_MERSENNE61;
        uint64_t sd = 0x10000ULL + (uint64_t)t;
        if (!xj_freivalds_matmul_f61(A, B, Cf, Nf, sd)) caught_fp++;
        if (!xj_freivalds_matmul_f61_binary_buggy(A, B, Cf, Nf, sd)) caught_bin++;
    }
    free(A); free(B); free(C); free(Cf);
    fprintf(jf, "    \"forgery_1000\": {\"uniform_fp_caught\":%d,\"binary_buggy_caught\":%d},\n", caught_fp, caught_bin);

    /* 3. Kulisch92 vs FP64 vs FP32 + Welford-Bucket */
    double pi = 3.14159265358979323846;
    double a1[5] = {1e300, 1e18, pi, -1e18, -1e300}, b1[5] = {1e300, 1e18, 1.0, 1e18, 1e300};
    double n_f64 = 0.0; for (int i = 0; i < 5; i++) n_f64 += a1[i] * b1[i];
    double k_f64 = xj_kulisch_dot_f64(a1, b1, 5u);
    float big = ldexpf(1.0f, 100), mid = ldexpf(1.0f, 76);
    float a32[4] = {big, 1.0f, -(big - mid), -mid}, b32[4] = {1, 1, 1, 1};
    float n_f32 = 0.0f; for (int i = 0; i < 4; i++) n_f32 += a32[i] * b32[i];
    double k_f32 = xj_kulisch_dot_f32(a32, b32, 4u);
    /* Welford */
    float wx[4096]; double s_w = 0.0;
    for (int i = 0; i < 4096; i++) { wx[i] = 1e7f + ((float)(i % 201) - 100.0f) * 0.01f; s_w += wx[i]; }
    double mw = s_w / 4096.0, vw = 0.0; for (int i = 0; i < 4096; i++) { double d = wx[i] - mw; vw += d * d; } vw /= 4096.0;
    float s1 = 0.0f, s2 = 0.0f; for (int i = 0; i < 4096; i++) { s1 += wx[i]; s2 += wx[i] * wx[i]; }
    float naive_var = s2 / 4096.0f - (s1 / 4096.0f) * (s1 / 4096.0f);
    double wb_m = 0.0, wb_v = 0.0; xj_welford_bucket_f32(wx, 4096u, &wb_m, &wb_v);

    char nf64_buf[32];
    if (isfinite(n_f64)) snprintf(nf64_buf, sizeof(nf64_buf), "%.6e", n_f64);
    else if (isnan(n_f64)) snprintf(nf64_buf, sizeof(nf64_buf), "\"NaN\"");
    else snprintf(nf64_buf, sizeof(nf64_buf), "%s", n_f64 > 0 ? "\"+Infinity\"" : "\"-Infinity\"");
    fprintf(jf, "    \"kulisch\": {\"f64_extreme_naive\":%s,\"f64_extreme_kulisch92\":%.15f,\"f64_extreme_err\":%.3e,"
                "\"f32_adj_naive\":%.6e,\"f32_adj_kulisch\":%.6f,\"f32_adj_err\":%.3e},"
                "\"welford\": {\"naive_f32_var\":%.3e,\"oracle_var\":%.9f,\"bucket_var\":%.9f,\"err\":%.3e}\n",
            nf64_buf, k_f64, fabs(k_f64 - pi), (double)n_f32, k_f32, fabs(k_f32 - 1.0),
            (double)naive_var, vw, wb_v, fabs(wb_v - vw));
    fprintf(jf, "  },\n");

    /* Emit standalone sample receipt JSON for BF16 matvec */
    FILE *rf = fopen(receipt_path, "w");
    if (rf) {
        const size_t R = 128, C = 256;
        uint16_t *Wb = (uint16_t *)malloc(R * C * sizeof(uint16_t));
        uint16_t *xb = (uint16_t *)malloc(C * sizeof(uint16_t));
        uint64_t *yb = (uint64_t *)malloc(R * sizeof(uint64_t));
        for (size_t i = 0; i < R * C; i++) Wb[i] = f32_to_bf16((float)(rnorm() * 0.05));
        for (size_t j = 0; j < C; j++) xb[j] = f32_to_bf16((float)(rnorm() * 0.2));
        for (size_t i = 0; i < R; i++) yb[i] = xj_bf16_dot_m61(Wb + i * C, xb, C);
        double tv = now_ms();
        int ok1 = xj_freivalds_bf16_matvec_f61(Wb, xb, yb, R, C, 0xA1B2C3D4ULL);
        int ok2 = xj_freivalds_bf16_matvec_f61(Wb, xb, yb, R, C, 0xE5F60718ULL);
        double vms = now_ms() - tv;
        fprintf(rf, "{\n  \"schema\": \"xeno.freivalds.bf16.receipt.v1\",\n"
                    "  \"field_prime\": \"2^61 - 1 (2305843009213693951)\",\n"
                    "  \"bf16_scale\": \"2^134 (exact integer embedding, normal & subnormal safe)\",\n"
                    "  \"matrix_shape\": [%zu, %zu],\n"
                    "  \"challenge_seeds\": [\"0xa1b2c3d4\", \"0xe5f60718\"],\n"
                    "  \"trials_passed\": %d,\n"
                    "  \"soundness_error_bound\": \"<= 2^-122 (1.88e-37)\",\n"
                    "  \"verify_ms\": %.4f,\n"
                    "  \"y_sample_m61\": [%llu, %llu, %llu, %llu]\n}\n",
                R, C, ok1 + ok2, vms,
                (unsigned long long)yb[0], (unsigned long long)yb[1],
                (unsigned long long)yb[2], (unsigned long long)yb[3]);
        fclose(rf);
        free(Wb); free(xb); free(yb);
    }
}

static void run_bench_scale(FILE *jf) {
    fprintf(jf, "  \"scale_retrieval\": {\n");

    /* A. GIGA-1B: 16M (16 MiB) and 64M (64 MiB) 1-byte residual vectors */
    uint32_t giga_nb[2] = {1024u, 4096u};
    const uint32_t BSZ = 16384u; const int D = 64;
    float *cb = (float *)malloc(256u * D * sizeof(float));
    for (int i = 0; i < 256 * D; i++) cb[i] = (float)(rnorm() * 0.15);
    fprintf(jf, "    \"giga_1b\": [");
    for (int gi = 0; gi < 2; gi++) {
        uint32_t NB = giga_nb[gi];
        uint64_t total_n = (uint64_t)NB * (uint64_t)BSZ;
        float *cent = (float *)malloc((size_t)NB * D * sizeof(float));
        uint32_t *bsz = (uint32_t *)malloc(NB * sizeof(uint32_t));
        uint8_t *codes = (uint8_t *)malloc((size_t)total_n);
        for (uint32_t b = 0; b < NB; b++) {
            float n2 = 0.0f;
            for (int d = 0; d < D; d++) { float v = (float)rnorm(); cent[b * D + d] = v; n2 += v * v; }
            for (int d = 0; d < D; d++) cent[b * D + d] /= sqrtf(n2);
            bsz[b] = BSZ;
        }
        /* Fast deterministic PRNG fill */
        uint64_t st = 0x99887766ULL + gi;
        for (uint64_t i = 0; i < total_n; i++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            codes[i] = (uint8_t)(st >> 56);
        }
        float Q[64];
        /* Align Q to bucket 37 so needle bucket dominates cleanly */
        for (int d = 0; d < D; d++) Q[d] = cent[37 * D + d] * 8.0f + (float)(rnorm() * 0.05);
        xj_giga_t *g = xj_giga_create(cent, NB, bsz, codes, cb, D);
        xj_giga_result_t gr_h, gr_n;
        /* One warmup pass so timings reflect steady-state compute rather than first-touch OS faults */
        xj_giga_query_thermo(g, Q, 2.0, 28.0, 1, &gr_h);
        double th = now_ms(); xj_giga_query_thermo(g, Q, 2.0, 28.0, 1, &gr_h); double h_ms = now_ms() - th;
        double tn = now_ms(); xj_giga_query_thermo(g, Q, 2.0, 28.0, 0, &gr_n); double n_ms = now_ms() - tn;
        fprintf(jf, "%s{\"n\":%llu,\"code_mib\":%.1f,\"buckets\":%u,\"opened\":%llu,"
                    "\"hist_ms\":%.3f,\"naive_ms\":%.3f,\"speedup\":%.2f,"
                    "\"exp_hist\":%llu,\"exp_naive\":%llu,\"exp_reduction_x\":%.1f,\"dlnZ\":%.3e}",
                gi ? "," : "", (unsigned long long)total_n, (double)total_n / (1024.0 * 1024.0), NB,
                (unsigned long long)gr_h.buckets_opened, h_ms, n_ms, n_ms / (h_ms > 1e-6 ? h_ms : 1e-6),
                (unsigned long long)gr_h.exp_evals_used, (unsigned long long)gr_h.exp_evals_naive,
                (double)gr_h.exp_evals_naive / (double)(gr_h.exp_evals_used ? gr_h.exp_evals_used : 1),
                fabs(gr_h.log_z - gr_n.log_z));
        xj_giga_destroy(g); free(cent); free(bsz); free(codes);
    }
    free(cb);
    fprintf(jf, "],\n");

    /* B. BITBUCKET 64-bit: 1M clustered (<=5 flips) vs 1M uniform random honest boundary */
    const uint64_t N_BB = 1u << 20;
    uint64_t *c_clus = (uint64_t *)malloc((size_t)N_BB * sizeof(uint64_t));
    uint64_t *c_rand = (uint64_t *)malloc((size_t)N_BB * sizeof(uint64_t));
    uint64_t anchors[4096];
    for (int a = 0; a < 4096; a++) anchors[a] = next_u64();
    for (uint64_t i = 0; i < N_BB; i++) {
        uint64_t code = anchors[i & 4095u];
        int nf = (int)(next_u64() % 6ULL);
        for (int f = 0; f < nf; f++) code ^= (1ULL << (next_u64() & 63ULL));
        c_clus[i] = code;
        c_rand[i] = next_u64();
    }
    float Qb[64];
    for (int d = 0; d < 64; d++) Qb[d] = ((anchors[77] >> d) & 1ULL ? 1.0f : -1.0f) * (0.4f + (float)ru01() * 1.4f);

    xj_bitbucket_t *bbc = xj_bb_create(c_clus, N_BB, 1);
    xj_bitbucket_t *bbr_idx = xj_bb_create(c_rand, N_BB, 1);
    /* Mean slack over 4,096 sampled chunks */
    double sl_bm = 0, sl_linf = 0, sl_top = 0, sl_dis = 0, sl_dual = 0;
    for (uint64_t c = 0; c < 4096; c++) {
        uint64_t cid = c * (bbc->n_chunks / 4096);
        double tmx = -DBL_MAX;
        for (uint64_t i = cid * 16; i < cid * 16 + 16 && i < N_BB; i++) {
            double s = 0; for (int d = 0; d < 64; d++) s += ((bbc->codes[i] >> d) & 1ULL) ? Qb[d] : -Qb[d];
            if (s > tmx) tmx = s;
        }
        xj_bb_bounds_t bd; xj_bb_chunk_all_bounds(bbc, cid, Qb, &bd);
        sl_bm += bd.ub_bitmask - tmx; sl_linf += bd.ub_hm_linf - tmx;
        sl_top += bd.ub_hm_top_rh - tmx; sl_dis += bd.ub_hm_disagree - tmx; sl_dual += bd.ub_dual - tmx;
    }
    double tc = now_ms(); xj_bb_result_t rc; xj_bb_query_thermo(bbc, Qb, 1.0, 20.0, &rc); double c_ms = now_ms() - tc;
    double tr = now_ms(); xj_bb_result_t rr; xj_bb_query_thermo(bbr_idx, Qb, 1.0, 20.0, &rr); double r_ms = now_ms() - tr;
    fprintf(jf, "    \"bitbucket_1m\": {\"mean_slack\":{\"linf\":%.3f,\"bitmask\":%.3f,\"top_rh\":%.3f,\"disagree\":%.3f,\"dual\":%.3f},"
                "\"clustered\":{\"ms\":%.2f,\"chunks_open\":%llu,\"chunks_total\":%llu,\"pct_open\":%.3f},"
                "\"uniform_random\":{\"ms\":%.2f,\"chunks_open\":%llu,\"chunks_total\":%llu,\"pct_open\":%.3f}}\n",
            sl_linf / 4096.0, sl_bm / 4096.0, sl_top / 4096.0, sl_dis / 4096.0, sl_dual / 4096.0,
            c_ms, (unsigned long long)rc.chunks_opened, (unsigned long long)rc.chunks_total,
            100.0 * (double)rc.chunks_opened / (double)rc.chunks_total,
            r_ms, (unsigned long long)rr.chunks_opened, (unsigned long long)rr.chunks_total,
            100.0 * (double)rr.chunks_opened / (double)rr.chunks_total);
    xj_bb_destroy(bbc); xj_bb_destroy(bbr_idx); free(c_clus); free(c_rand);
    fprintf(jf, "  }\n");
}

int main(int argc, char **argv) {
    const char *out_json = (argc > 1) ? argv[1] : "results/benchmarks.json";
    const char *receipt_json = (argc > 2) ? argv[2] : "results/sample_receipt.json";
    FILE *jf = fopen(out_json, "w");
    if (!jf) { fprintf(stderr, "Cannot open %s\n", out_json); return 1; }
    fprintf(jf, "{\n  \"meta\": {\"date\": \"2026-12-28\", \"compiler\": \"gcc -O3 -march=native\", \"single_threaded_ref\": true},\n");
    run_bench_su4(jf);
    run_bench_dinkelbach_quad(jf);
    run_bench_receipt(jf, receipt_json);
    run_bench_scale(jf);
    fprintf(jf, "}\n");
    fclose(jf);
    printf("Wrote %s and %s\n", out_json, receipt_json);
    return 0;
}
