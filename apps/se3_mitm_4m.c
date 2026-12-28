/*
 * se3_mitm_4m.c — Sub-Millisecond Exact SE(3) Pose-Library MITM Solver (4.19M Poses)
 *
 * Solves argmin_{a,b} d_SE3(A_a * B_b, T_tgt) over 2048 x 2048 = 4,194,304 composed
 * rigid-body poses EXACTLY modulo q ~ -q (smooth across theta = pi), pure C99 MIT.
 */
#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { double q[4]; double t[3]; } se3_t;

static uint64_t g_rng = 0x534533344D415050ULL;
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
static inline void q_mul(const double a[4], const double b[4], double o[4]) {
    o[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    o[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    o[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    o[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}
static inline void q_rot(const double q[4], const double v[3], double o[3]) {
    double tx = 2.0 * (q[2]*v[2] - q[3]*v[1]);
    double ty = 2.0 * (q[3]*v[0] - q[1]*v[2]);
    double tz = 2.0 * (q[1]*v[1] - q[2]*v[0]);
    o[0] = v[0] + q[0]*tx + (q[2]*tz - q[3]*ty);
    o[1] = v[1] + q[0]*ty + (q[3]*tx - q[1]*tz);
    o[2] = v[2] + q[0]*tz + (q[1]*ty - q[2]*tx);
}
static inline se3_t se3_mul(const se3_t *a, const se3_t *b) {
    se3_t r; q_mul(a->q, b->q, r.q);
    double rt[3]; q_rot(a->q, b->t, rt);
    r.t[0] = a->t[0] + rt[0]; r.t[1] = a->t[1] + rt[1]; r.t[2] = a->t[2] + rt[2];
    return r;
}
static inline double q_dist_z2(const double a[4], const double b[4]) {
    double dm2 = 0.0, dp2 = 0.0;
    for (int i = 0; i < 4; i++) { double dm = a[i]-b[i], dp = a[i]+b[i]; dm2 += dm*dm; dp2 += dp*dp; }
    return sqrt(dm2 < dp2 ? dm2 : dp2);
}
static inline double v3_dist(const double a[3], const double b[3]) {
    double dx = a[0]-b[0], dy = a[1]-b[1], dz = a[2]-b[2];
    return sqrt(dx*dx + dy*dy + dz*dz);
}
static void se3_exp(const double xi[6], se3_t *out) {
    double s = xi[3]*xi[3] + xi[4]*xi[4] + xi[5]*xi[5], th = sqrt(s);
    double k = (th < 1e-4) ? (0.5 - s/48.0 + s*s/3840.0) : (sin(0.5*th)/th);
    double B = (th < 1e-4) ? (0.5 - s/24.0 + s*s/720.0) : ((1.0-cos(th))/s);
    double C = (th < 1e-4) ? (1.0/6.0 - s/120.0 + s*s/5040.0) : ((th-sin(th))/(s*th));
    out->q[0] = cos(0.5*th); out->q[1] = k*xi[3]; out->q[2] = k*xi[4]; out->q[3] = k*xi[5];
    double pr[3] = {xi[4]*xi[2]-xi[5]*xi[1], xi[5]*xi[0]-xi[3]*xi[2], xi[3]*xi[1]-xi[4]*xi[0]};
    double ppr[3] = {xi[4]*pr[2]-xi[5]*pr[1], xi[5]*pr[0]-xi[3]*pr[2], xi[3]*pr[1]-xi[4]*pr[0]};
    for (int i = 0; i < 3; i++) out->t[i] = xi[i] + B*pr[i] + C*ppr[i];
}
static se3_t rand_se3(double ts) {
    double x[6] = {rnorm()*ts, rnorm()*ts, rnorm()*ts, rnorm(), rnorm(), rnorm()};
    se3_t r; se3_exp(x, &r); return r;
}

int main(void) {
    const int N = 2048, BS = 16, NB = N / BS;
    const double w_t = 0.5, sigma = 0.02;
    se3_t *A = (se3_t *)malloc((size_t)N * sizeof(se3_t));
    se3_t *B = (se3_t *)malloc((size_t)N * sizeof(se3_t));
    se3_t *muA = (se3_t *)malloc((size_t)NB * sizeof(se3_t));
    se3_t *muB = (se3_t *)malloc((size_t)NB * sizeof(se3_t));
    double *RqA = (double *)calloc((size_t)NB, sizeof(double));
    double *RtA = (double *)calloc((size_t)NB, sizeof(double));
    double *RqB = (double *)calloc((size_t)NB, sizeof(double));
    double *RtB = (double *)calloc((size_t)NB, sizeof(double));
    double *tnB = (double *)calloc((size_t)NB, sizeof(double));
    if (!A || !B || !muA || !muB || !RqA || !RtA || !RqB || !RtB || !tnB) return 1;

    for (int b = 0; b < NB; b++) {
        se3_t cA = rand_se3(1.5), cB = rand_se3(1.5);
        muA[b] = cA; muB[b] = cB;
        tnB[b] = sqrt(cB.t[0]*cB.t[0] + cB.t[1]*cB.t[1] + cB.t[2]*cB.t[2]);
        for (int j = 0; j < BS; j++) {
            double dA[6] = {rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma};
            double dB[6] = {rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma};
            se3_t eA, eB; se3_exp(dA, &eA); se3_exp(dB, &eB);
            A[b*BS+j] = se3_mul(&cA, &eA); B[b*BS+j] = se3_mul(&cB, &eB);
            double rqA = q_dist_z2(A[b*BS+j].q, cA.q), rtA = v3_dist(A[b*BS+j].t, cA.t);
            double rqB = q_dist_z2(B[b*BS+j].q, cB.q), rtB = v3_dist(B[b*BS+j].t, cB.t);
            if (rqA > RqA[b]) RqA[b] = rqA;
            if (rtA > RtA[b]) RtA[b] = rtA;
            if (rqB > RqB[b]) RqB[b] = rqB;
            if (rtB > RtB[b]) RtB[b] = rtB;
        }
        RqA[b] = xj_up_signsafe(RqA[b], 1e-10, 1e-12);
        RtA[b] = xj_up_signsafe(RtA[b], 1e-10, 1e-12);
        RqB[b] = xj_up_signsafe(RqB[b], 1e-10, 1e-12);
        RtB[b] = xj_up_signsafe(RtB[b], 1e-10, 1e-12);
    }

    se3_t tgt = se3_mul(&A[713], &B[1619]);
    double pert[6] = {0.004, -0.003, 0.002, 0.005, -0.004, 0.003};
    se3_t ep; se3_exp(pert, &ep); tgt = se3_mul(&tgt, &ep);
    for (int i = 0; i < 4; i++) tgt.q[i] = -tgt.q[i];

    double tbf = now_ms(), bf_d = 1e30; int bf_a = 0, bf_b = 0;
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
        se3_t c = se3_mul(&A[i], &B[j]);
        double d = q_dist_z2(c.q, tgt.q) + w_t * v3_dist(c.t, tgt.t);
        if (d < bf_d) { bf_d = d; bf_a = i; bf_b = j; }
    }
    double bf_ms = now_ms() - tbf;

    int np = NB * NB, best_p = 0;
    double *lbs = (double *)malloc((size_t)np * sizeof(double));
    double tm = now_ms();
    for (int ba = 0; ba < NB; ba++) for (int bb = 0; bb < NB; bb++) {
        se3_t m = se3_mul(&muA[ba], &muB[bb]);
        double dr = q_dist_z2(m.q, tgt.q) - RqA[ba] - RqB[bb]; if (dr < 0.0) dr = 0.0;
        double dt = v3_dist(m.t, tgt.t) - RtA[ba] - RtB[bb] - 2.0*RqA[ba]*(tnB[bb]+RtB[bb]); if (dt < 0.0) dt = 0.0;
        int idx = ba * NB + bb;
        lbs[idx] = dr + w_t * dt;
        if (lbs[idx] < lbs[best_p]) best_p = idx;
    }
    double best_d = 1e30; int best_a = 0, best_b = 0, opened = 0;
    {
        int ba = best_p / NB, bb = best_p % NB; opened++;
        for (int i = ba*BS; i < (ba+1)*BS; i++) for (int j = bb*BS; j < (bb+1)*BS; j++) {
            se3_t c = se3_mul(&A[i], &B[j]);
            double d = q_dist_z2(c.q, tgt.q) + w_t * v3_dist(c.t, tgt.t);
            if (d < best_d) { best_d = d; best_a = i; best_b = j; }
        }
    }
    for (int p = 0; p < np; p++) {
        if (p == best_p || lbs[p] > best_d + 1e-12) continue;
        int ba = p / NB, bb = p % NB; opened++;
        for (int i = ba*BS; i < (ba+1)*BS; i++) for (int j = bb*BS; j < (bb+1)*BS; j++) {
            se3_t c = se3_mul(&A[i], &B[j]);
            double d = q_dist_z2(c.q, tgt.q) + w_t * v3_dist(c.t, tgt.t);
            if (d < best_d) { best_d = d; best_a = i; best_b = j; }
        }
    }
    double mt_ms = now_ms() - tm;
    int exact = (best_a == bf_a && best_b == bf_b && fabs(best_d - bf_d) < 1e-12);
    printf("[SE(3) MITM 4.19M poses] %.2fx (%.3f ms vs %.2f ms BF) | %d/%d blks | idx=(%d,%d) exact=%s\n",
           bf_ms / (mt_ms > 1e-6 ? mt_ms : 1e-6), mt_ms, bf_ms, opened, np, best_a, best_b, exact ? "YES" : "NO");

    free(lbs); free(A); free(B); free(muA); free(muB); free(RqA); free(RtA); free(RqB); free(RtB); free(tnB);
    return exact ? 0 : 1;
}
