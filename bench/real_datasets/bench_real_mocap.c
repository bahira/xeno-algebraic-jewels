/*
 * bench_real_mocap.c — Certified SE(3) MITM vs Brute Force on Real CMU MoCap .bvh Strides
 * Pure C99, zero external deps. Exact q ~ -q invariant metric. MIT License.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { double q[4]; double t[3]; } se3_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static inline void q_norm(double q[4]) {
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n > 0.0) { double inv = 1.0 / n; q[0]*=inv; q[1]*=inv; q[2]*=inv; q[3]*=inv; }
}
static inline void q_rot(const double q[4], const double v[3], double o[3]) {
    double uv[3]  = { q[2]*v[2]-q[3]*v[1], q[3]*v[0]-q[1]*v[2], q[1]*v[1]-q[2]*v[0] };
    double uuv[3] = { q[2]*uv[2]-q[3]*uv[1], q[3]*uv[0]-q[1]*uv[2], q[1]*uv[1]-q[2]*uv[0] };
    o[0] = v[0] + 2.0*(q[0]*uv[0] + uuv[0]);
    o[1] = v[1] + 2.0*(q[0]*uv[1] + uuv[1]);
    o[2] = v[2] + 2.0*(q[0]*uv[2] + uuv[2]);
}
static inline se3_t se3_compose(const se3_t *a, const se3_t *b) {
    se3_t c;
    c.q[0] = a->q[0]*b->q[0] - a->q[1]*b->q[1] - a->q[2]*b->q[2] - a->q[3]*b->q[3];
    c.q[1] = a->q[0]*b->q[1] + a->q[1]*b->q[0] + a->q[2]*b->q[3] - a->q[3]*b->q[2];
    c.q[2] = a->q[0]*b->q[2] - a->q[1]*b->q[3] + a->q[2]*b->q[0] + a->q[3]*b->q[1];
    c.q[3] = a->q[0]*b->q[3] + a->q[1]*b->q[2] - a->q[2]*b->q[1] + a->q[3]*b->q[0];
    q_norm(c.q);
    double rt[3]; q_rot(a->q, b->t, rt);
    c.t[0] = a->t[0] + rt[0]; c.t[1] = a->t[1] + rt[1]; c.t[2] = a->t[2] + rt[2];
    return c;
}
static inline double q_dot_abs(const double a[4], const double b[4]) {
    double d = fabs(a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]);
    return d > 1.0 ? 1.0 : d;
}
static inline double d_rot_z2(const double a[4], const double b[4]) {
    double d2 = 2.0 * (1.0 - q_dot_abs(a, b));
    return d2 > 0.0 ? sqrt(d2) : 0.0;
}
static inline double rot_op_diff(const double a[4], const double b[4]) {
    double c = q_dot_abs(a, b), s2 = 1.0 - c * c;
    return s2 > 0.0 ? 2.0 * sqrt(s2) : 0.0;
}
static inline double d_trans(const double a[3], const double b[3]) {
    double dx = a[0]-b[0], dy = a[1]-b[1], dz = a[2]-b[2];
    return sqrt(dx*dx + dy*dy + dz*dz);
}
static inline double se3_dist(const se3_t *a, const se3_t *b, double wr, double wt) {
    return wr * d_rot_z2(a->q, b->q) + wt * d_trans(a->t, b->t);
}

static void cluster_leaders(se3_t *arr, int n, int bs, double wr, double wt) {
    uint8_t *used = (uint8_t *)calloc((size_t)n, 1);
    se3_t *out = (se3_t *)malloc((size_t)n * sizeof(se3_t));
    int pos = 0, cur = 0;
    while (pos < n) {
        while (cur < n && used[cur]) cur++;
        if (cur >= n) break;
        used[cur] = 1;
        se3_t seed = arr[cur];
        out[pos++] = seed;
        int taken = 1;
        while (taken < bs && pos < n) {
            int bi = -1; double bd = 1e30;
            for (int i = 0; i < n; i++) if (!used[i]) {
                double d = se3_dist(&seed, &arr[i], wr, wt);
                if (d < bd) { bd = d; bi = i; }
            }
            if (bi < 0) break;
            used[bi] = 1; out[pos++] = arr[bi]; taken++;
        }
    }
    memcpy(arr, out, (size_t)n * sizeof(se3_t));
    free(used); free(out);
}

typedef struct { int ba, bb; double lb; } bp_t;
static int cmp_lb_asc(const void *pa, const void *pb) {
    double a = ((const bp_t *)pa)->lb, b = ((const bp_t *)pb)->lb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: bench_real_mocap <mocap_inputs.bin> <out.json>\n");
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen mocap"); return 1; }
    int32_t hdr[4] = {0};
    if (fread(hdr, sizeof(int32_t), 4, f) != 4) { fclose(f); return 1; }
    int nA = hdr[0], nB = hdr[1], nQ = hdr[2], BS = hdr[3];
    se3_t *A = (se3_t *)malloc((size_t)nA * sizeof(se3_t));
    se3_t *B = (se3_t *)malloc((size_t)nB * sizeof(se3_t));
    se3_t *Q = (se3_t *)malloc((size_t)nQ * sizeof(se3_t));
    if (!A || !B || !Q ||
        fread(A, sizeof(se3_t), (size_t)nA, f) != (size_t)nA ||
        fread(B, sizeof(se3_t), (size_t)nB, f) != (size_t)nB ||
        fread(Q, sizeof(se3_t), (size_t)nQ, f) != (size_t)nQ) {
        fprintf(stderr, "short read\n"); fclose(f); return 1;
    }
    fclose(f);

    const double wr = 1.0, wt = 1.0;
    double tb0 = now_ms();
    cluster_leaders(A, nA, BS, wr, wt);
    cluster_leaders(B, nB, BS, wr, wt);
    int nbA = (nA + BS - 1) / BS, nbB = (nB + BS - 1) / BS;
    double *RA_r = (double *)calloc((size_t)nbA, sizeof(double));
    double *RA_o = (double *)calloc((size_t)nbA, sizeof(double));
    double *RA_t = (double *)calloc((size_t)nbA, sizeof(double));
    double *RB_r = (double *)calloc((size_t)nbB, sizeof(double));
    double *RB_t = (double *)calloc((size_t)nbB, sizeof(double));
    double *tB_n = (double *)calloc((size_t)nbB, sizeof(double));
    double avg_ra_r = 0.0, avg_ra_t = 0.0;
    for (int ba = 0; ba < nbA; ba++) {
        int i0 = ba * BS, i1 = i0 + BS; if (i1 > nA) i1 = nA;
        for (int i = i0; i < i1; i++) {
            double dr = d_rot_z2(A[i].q, A[i0].q);
            double ro = rot_op_diff(A[i].q, A[i0].q);
            double dt = d_trans(A[i].t, A[i0].t);
            if (dr > RA_r[ba]) RA_r[ba] = dr;
            if (ro > RA_o[ba]) RA_o[ba] = ro;
            if (dt > RA_t[ba]) RA_t[ba] = dt;
        }
        avg_ra_r += RA_r[ba]; avg_ra_t += RA_t[ba];
        RA_r[ba] = RA_r[ba] * (1.0 + 1e-12) + 1e-12;
        RA_o[ba] = RA_o[ba] * (1.0 + 1e-12) + 1e-12;
        RA_t[ba] = RA_t[ba] * (1.0 + 1e-12) + 1e-12;
    }
    avg_ra_r /= (double)nbA; avg_ra_t /= (double)nbA;
    for (int bb = 0; bb < nbB; bb++) {
        int j0 = bb * BS, j1 = j0 + BS; if (j1 > nB) j1 = nB;
        tB_n[bb] = sqrt(B[j0].t[0]*B[j0].t[0] + B[j0].t[1]*B[j0].t[1] + B[j0].t[2]*B[j0].t[2]);
        for (int j = j0; j < j1; j++) {
            double dr = d_rot_z2(B[j].q, B[j0].q);
            double dt = d_trans(B[j].t, B[j0].t);
            if (dr > RB_r[bb]) RB_r[bb] = dr;
            if (dt > RB_t[bb]) RB_t[bb] = dt;
        }
        RB_r[bb] = RB_r[bb] * (1.0 + 1e-12) + 1e-12;
        RB_t[bb] = RB_t[bb] * (1.0 + 1e-12) + 1e-12;
    }
    double build_ms = now_ms() - tb0;

    int tot_blk = nbA * nbB;
    bp_t *bp = (bp_t *)malloc((size_t)tot_blk * sizeof(bp_t));
    double mitm_ms = 0.0, bf_ms = 0.0, sum_open = 0.0;
    int exact = 0;
    for (int qi = 0; qi < nQ; qi++) {
        se3_t tgt = Q[qi];
        double tm0 = now_ms();
        int np = 0;
        for (int ba = 0; ba < nbA; ba++) {
            for (int bb = 0; bb < nbB; bb++) {
                se3_t mc = se3_compose(&A[ba * BS], &B[bb * BS]);
                double dr = d_rot_z2(mc.q, tgt.q) - RA_r[ba] - RB_r[bb];
                if (dr < 0.0) dr = 0.0;
                double dt = d_trans(mc.t, tgt.t) - RA_t[ba] - RB_t[bb] - RA_o[ba] * tB_n[bb];
                if (dt < 0.0) dt = 0.0;
                bp[np++] = (bp_t){ba, bb, wr * dr + wt * dt};
            }
        }
        qsort(bp, (size_t)np, sizeof(bp_t), cmp_lb_asc);
        double best_d = 1e30; int opened = 0;
        for (int p = 0; p < np; p++) {
            if (bp[p].lb > best_d + 1e-12) break;
            opened++;
            int i0 = bp[p].ba * BS, i1 = i0 + BS; if (i1 > nA) i1 = nA;
            int j0 = bp[p].bb * BS, j1 = j0 + BS; if (j1 > nB) j1 = nB;
            for (int i = i0; i < i1; i++) {
                for (int j = j0; j < j1; j++) {
                    se3_t c = se3_compose(&A[i], &B[j]);
                    double d = se3_dist(&c, &tgt, wr, wt);
                    if (d < best_d) best_d = d;
                }
            }
        }
        mitm_ms += now_ms() - tm0;
        sum_open += (double)opened;

        double tb = now_ms(), bf_d = 1e30;
        for (int i = 0; i < nA; i++) {
            for (int j = 0; j < nB; j++) {
                se3_t c = se3_compose(&A[i], &B[j]);
                double d = se3_dist(&c, &tgt, wr, wt);
                if (d < bf_d) bf_d = d;
            }
        }
        bf_ms += now_ms() - tb;
        if (fabs(best_d - bf_d) < 1e-12) exact++;
    }
    double avg_mitm = mitm_ms / (double)nQ;
    double avg_bf = bf_ms / (double)nQ;
    double avg_open = sum_open / (double)nQ;
    double spd = avg_bf / (avg_mitm > 1e-9 ? avg_mitm : 1e-9);
    printf("[MoCap %dx%d=%d] %.2fx (%.3f ms vs %.3f ms BF) | %.1f/%d blks (%.2f%%) | r_rot=%.3f r_tr=%.3f | build=%.2f ms | exact=%d/%d\n",
           nA, nB, nA * nB, spd, avg_mitm, avg_bf, avg_open, tot_blk, 100.0 * avg_open / tot_blk, avg_ra_r, avg_ra_t, build_ms, exact, nQ);

    FILE *jf = fopen(argv[2], "w");
    if (jf) {
        fprintf(jf, "{\"n_a\": %d, \"n_b\": %d, \"composed_poses\": %d, \"queries\": %d, \"block_sz\": %d, "
                    "\"build_ms\": %.3f, \"mitm_avg_ms\": %.4f, \"bf_avg_ms\": %.4f, \"speedup\": %.2f, "
                    "\"avg_blocks_opened\": %.2f, \"blocks_total\": %d, \"open_pct\": %.3f, "
                    "\"avg_r_rot\": %.4f, \"avg_r_trans\": %.4f, \"exact\": %d, \"mitm_ram_kb\": %.1f}\n",
                nA, nB, nA * nB, nQ, BS, build_ms, avg_mitm, avg_bf, spd,
                avg_open, tot_blk, 100.0 * avg_open / tot_blk, avg_ra_r, avg_ra_t, exact,
                (double)(nA + nB) * (double)sizeof(se3_t) / 1024.0);
        fclose(jf);
    }
    free(bp); free(A); free(B); free(Q);
    free(RA_r); free(RA_o); free(RA_t); free(RB_r); free(RB_t); free(tB_n);
    return (exact == nQ) ? 0 : 1;
}
