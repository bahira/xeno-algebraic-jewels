#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng = 0xB4E4C7120261228ULL;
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

/* ============================================================================
 * 1. Universal SU(d) Z_d O(eps^6) Theorem across d = 2, 3, 4, 8
 * ============================================================================ */
typedef struct { double re, im; } c_t;
static void mat_mul(const c_t *A, const c_t *B, c_t *C, int d) {
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double rr = 0.0, ri = 0.0;
            for (int k = 0; k < d; k++) {
                c_t a = A[i * d + k], b = B[k * d + j];
                rr += a.re * b.re - a.im * b.im;
                ri += a.re * b.im + a.im * b.re;
            }
            C[i * d + j].re = rr; C[i * d + j].im = ri;
        }
    }
}
static void mat_expm_ih(const c_t *H, c_t *out, int d) {
    c_t iH[64], term[64], tmp[64];
    int n2 = d * d;
    memset(term, 0, (size_t)n2 * sizeof(c_t));
    memset(out, 0, (size_t)n2 * sizeof(c_t));
    for (int r = 0; r < d; r++) { term[r * d + r].re = 1.0; out[r * d + r].re = 1.0; }
    for (int i = 0; i < n2; i++) { iH[i].re = -H[i].im; iH[i].im = H[i].re; }
    for (int k = 1; k <= 30; k++) {
        mat_mul(term, iH, tmp, d);
        double inv = 1.0 / (double)k;
        for (int i = 0; i < n2; i++) {
            term[i].re = tmp[i].re * inv; term[i].im = tmp[i].im * inv;
            out[i].re += term[i].re; out[i].im += term[i].im;
        }
    }
}
static void rand_traceless_herm(c_t *H, int d, double scale) {
    c_t A[64];
    for (int i = 0; i < d * d; i++) { A[i].re = rnorm(); A[i].im = rnorm(); }
    double tr = 0.0;
    for (int r = 0; r < d; r++) {
        for (int c = 0; c < d; c++) {
            H[r * d + c].re = 0.5 * (A[r * d + c].re + A[c * d + r].re);
            H[r * d + c].im = 0.5 * (A[r * d + c].im - A[c * d + r].im);
        }
        tr += H[r * d + r].re;
    }
    tr /= (double)d;
    double fn2 = 0.0;
    for (int r = 0; r < d; r++) H[r * d + r].re -= tr;
    for (int i = 0; i < d * d; i++) fn2 += H[i].re * H[i].re + H[i].im * H[i].im;
    double s = scale / sqrt(fn2 + 1e-30);
    for (int i = 0; i < d * d; i++) { H[i].re *= s; H[i].im *= s; }
}
static void rand_sud(c_t *U, int d) {
    c_t H1[64], H2[64], E1[64], E2[64];
    rand_traceless_herm(H1, d, 1.3); mat_expm_ih(H1, E1, d);
    rand_traceless_herm(H2, d, 1.3); mat_expm_ih(H2, E2, d);
    mat_mul(E1, E2, U, d);
}
static double max_zd_re_tr(c_t tr, int d) {
    const double two_pi = 6.28318530717958647692;
    double best = -1e300;
    for (int k = 0; k < d; k++) {
        double ang = two_pi * (double)k / (double)d;
        double v = cos(ang) * tr.re + sin(ang) * tr.im; /* Re(e^{-i ang} * tr) */
        if (v > best) best = v;
    }
    return best;
}
static c_t tr_dag_mul(const c_t *A, const c_t *B, int d) {
    c_t s = {0.0, 0.0};
    for (int i = 0; i < d * d; i++) {
        s.re += A[i].re * B[i].re + A[i].im * B[i].im;
        s.im += A[i].re * B[i].im - A[i].im * B[i].re;
    }
    return s;
}

static void run_sud_universal(FILE *jf) {
    const int ds[4] = {2, 3, 4, 8};
    const double eps_v[5] = {0.5, 0.25, 0.125, 0.0625, 0.03125};
    fprintf(jf, "  \"sud_universal_eps6\": [");
    for (int di = 0; di < 4; di++) {
        int d = ds[di];
        c_t H[64], Hs[64], dU[64];
        rand_traceless_herm(H, d, 1.0);
        double gaps[5];
        for (int ei = 0; ei < 5; ei++) {
            for (int k = 0; k < d * d; k++) { Hs[k].re = H[k].re * eps_v[ei]; Hs[k].im = H[k].im * eps_v[ei]; }
            mat_expm_ih(Hs, dU, d);
            /* Multiply by a Z_d phase e^{2pi i / d} so projection picks k=1 */
            double ang = 6.28318530717958647692 / (double)d;
            double ca = cos(ang), sa = sin(ang);
            for (int k = 0; k < d * d; k++) {
                double r = dU[k].re, im = dU[k].im;
                dU[k].re = ca * r - sa * im;
                dU[k].im = ca * im + sa * r;
            }
            c_t I[64]; memset(I, 0, sizeof(I)); for (int r = 0; r < d; r++) I[r * d + r].re = 1.0;
            c_t tr = tr_dag_mul(I, dU, d);
            double ex = sqrt(tr.re * tr.re + tr.im * tr.im);
            double zd = max_zd_re_tr(tr, d);
            gaps[ei] = ex - zd;
            if (gaps[ei] < 0.0) gaps[ei] = 0.0;
        }
        /* For d=2, SU(2) traces are strictly real => gap == 0 identically! Compute slope on d >= 3 */
        double slope_est = 0.0;
        if (d >= 3 && gaps[1] > 1e-13 && gaps[2] > 1e-13) {
            slope_est = log2(gaps[1] / gaps[2]);
        }
        /* Global worst-case ratio min(max_zd_re_tr / |Tr|) over 2,000 random pairs */
        double min_rat = 1.0;
        double theory_rat = (d == 2) ? 1.0 : cos(3.14159265358979323846 / (double)d);
        for (int t = 0; t < 2000; t++) {
            c_t A[64], B[64];
            rand_sud(A, d); rand_sud(B, d);
            c_t tr = tr_dag_mul(A, B, d);
            double ex = sqrt(tr.re * tr.re + tr.im * tr.im);
            if (ex > 1e-9) {
                double r = max_zd_re_tr(tr, d) / ex;
                if (r < min_rat) min_rat = r;
            }
        }
        fprintf(jf, "%s{\"d\":%d,\"slope_025_0125\":%.4f,\"global_min_ratio\":%.5f,\"theory_cos_pi_d\":%.5f,\"points\":[",
                di ? "," : "", d, slope_est, min_rat, theory_rat);
        for (int ei = 0; ei < 5; ei++) {
            fprintf(jf, "%s{\"eps\":%.5f,\"gap\":%.6e}", ei ? "," : "", eps_v[ei], gaps[ei]);
        }
        fprintf(jf, "]}");
        printf("[SU(%d)] slope=%.3f (theory 6.00 for d>=3, 0-gap for d=2), min_ratio=%.4f (theory %.4f)\n",
               d, slope_est, min_rat, theory_rat);
    }
    fprintf(jf, "],\n");
}

/* ============================================================================
 * 2. SE(3) Lie-Group MITM Scaling (256^2 .. 2048^2 = 4.19M) + Radius Transition
 * ============================================================================ */
typedef struct { double q[4]; double t[3]; } se3_t;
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
static inline double se3_dist(const se3_t *a, const se3_t *b, double w_t) {
    return q_dist_z2(a->q, b->q) + w_t * v3_dist(a->t, b->t);
}
static void se3_exp_mit(const double xi[6], se3_t *out) {
    double s = xi[3]*xi[3] + xi[4]*xi[4] + xi[5]*xi[5], th = sqrt(s);
    double k = (th < 1e-4) ? (0.5 - s/48.0 + s*s/3840.0) : (sin(0.5*th)/th);
    double B = (th < 1e-4) ? (0.5 - s/24.0 + s*s/720.0) : ((1.0-cos(th))/s);
    double C = (th < 1e-4) ? (1.0/6.0 - s/120.0 + s*s/5040.0) : ((th-sin(th))/(s*th));
    out->q[0] = cos(0.5*th); out->q[1] = k*xi[3]; out->q[2] = k*xi[4]; out->q[3] = k*xi[5];
    double pr[3] = {xi[4]*xi[2]-xi[5]*xi[1], xi[5]*xi[0]-xi[3]*xi[2], xi[3]*xi[1]-xi[4]*xi[0]};
    double ppr[3] = {xi[4]*pr[2]-xi[5]*pr[1], xi[5]*pr[0]-xi[3]*pr[2], xi[3]*pr[1]-xi[4]*pr[0]};
    for (int i = 0; i < 3; i++) out->t[i] = xi[i] + B*pr[i] + C*ppr[i];
}
static se3_t rand_se3(double ts) { double x[6]={rnorm()*ts,rnorm()*ts,rnorm()*ts,rnorm(),rnorm(),rnorm()}; se3_t r; se3_exp_mit(x,&r); return r; }

static int run_one_se3(int n, double sigma, double *bf_ms_o, double *mt_ms_o, int *open_o, int *tot_o) {
    const int BS = 16, NB = n / BS;
    const double w_t = 0.5;
    se3_t *A = (se3_t *)malloc((size_t)n * sizeof(se3_t));
    se3_t *B = (se3_t *)malloc((size_t)n * sizeof(se3_t));
    se3_t *muA = (se3_t *)malloc((size_t)NB * sizeof(se3_t));
    se3_t *muB = (se3_t *)malloc((size_t)NB * sizeof(se3_t));
    double *RqA = (double *)calloc((size_t)NB, sizeof(double));
    double *RtA = (double *)calloc((size_t)NB, sizeof(double));
    double *RqB = (double *)calloc((size_t)NB, sizeof(double));
    double *RtB = (double *)calloc((size_t)NB, sizeof(double));
    double *tnB = (double *)calloc((size_t)NB, sizeof(double));
    for (int b = 0; b < NB; b++) {
        se3_t cA = rand_se3(1.5), cB = rand_se3(1.5);
        muA[b] = cA; muB[b] = cB;
        tnB[b] = sqrt(cB.t[0]*cB.t[0] + cB.t[1]*cB.t[1] + cB.t[2]*cB.t[2]);
        for (int j = 0; j < BS; j++) {
            double dA[6]={rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma};
            double dB[6]={rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma,rnorm()*sigma};
            se3_t eA, eB; se3_exp_mit(dA,&eA); se3_exp_mit(dB,&eB);
            A[b*BS+j] = se3_mul(&cA,&eA); B[b*BS+j] = se3_mul(&cB,&eB);
            double rqA=q_dist_z2(A[b*BS+j].q,cA.q), rtA=v3_dist(A[b*BS+j].t,cA.t);
            double rqB=q_dist_z2(B[b*BS+j].q,cB.q), rtB=v3_dist(B[b*BS+j].t,cB.t);
            if (rqA>RqA[b]) RqA[b]=rqA;
            if (rtA>RtA[b]) RtA[b]=rtA;
            if (rqB>RqB[b]) RqB[b]=rqB;
            if (rtB>RtB[b]) RtB[b]=rtB;
        }
        RqA[b]=xj_up_signsafe(RqA[b],1e-10,1e-12); RtA[b]=xj_up_signsafe(RtA[b],1e-10,1e-12);
        RqB[b]=xj_up_signsafe(RqB[b],1e-10,1e-12); RtB[b]=xj_up_signsafe(RtB[b],1e-10,1e-12);
    }
    se3_t tgt = se3_mul(&A[n/3], &B[(2*n)/3]);
    double pert[6]={0.004,-0.003,0.002,0.005,-0.004,0.003};
    se3_t ep; se3_exp_mit(pert,&ep); tgt = se3_mul(&tgt,&ep);
    for (int i=0;i<4;i++) tgt.q[i]=-tgt.q[i];

    double tbf = now_ms(), bf_d = 1e30; int bf_a=0, bf_b=0;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        se3_t c = se3_mul(&A[i], &B[j]);
        double d = se3_dist(&c, &tgt, w_t);
        if (d < bf_d) { bf_d = d; bf_a = i; bf_b = j; }
    }
    *bf_ms_o = now_ms() - tbf;

    typedef struct { int ba, bb; double lb; } p_t;
    int np = NB * NB;
    p_t *ps = (p_t *)malloc((size_t)np * sizeof(p_t));
    double tm = now_ms();
    int k = 0, best_p = 0;
    for (int ba = 0; ba < NB; ba++) for (int bb = 0; bb < NB; bb++) {
        se3_t m = se3_mul(&muA[ba], &muB[bb]);
        double dr = q_dist_z2(m.q, tgt.q) - RqA[ba] - RqB[bb]; if (dr < 0.0) dr = 0.0;
        double dt = v3_dist(m.t, tgt.t) - RtA[ba] - RtB[bb] - 2.0*RqA[ba]*(tnB[bb]+RtB[bb]); if (dt < 0.0) dt = 0.0;
        ps[k].ba = ba; ps[k].bb = bb; ps[k].lb = dr + w_t * dt;
        if (ps[k].lb < ps[best_p].lb) best_p = k;
        k++;
    }
    double best_d = 1e30; int best_a=0, best_b=0, opened=0;
    {
        int ba=ps[best_p].ba, bb=ps[best_p].bb; opened++;
        for (int i=ba*BS;i<(ba+1)*BS;i++) for (int j=bb*BS;j<(bb+1)*BS;j++) {
            se3_t c=se3_mul(&A[i],&B[j]); double d=se3_dist(&c,&tgt,w_t);
            if (d<best_d){best_d=d;best_a=i;best_b=j;}
        }
    }
    for (int p=0;p<np;p++) {
        if (p==best_p || ps[p].lb > best_d + 1e-12) continue;
        int ba=ps[p].ba, bb=ps[p].bb; opened++;
        for (int i=ba*BS;i<(ba+1)*BS;i++) for (int j=bb*BS;j<(bb+1)*BS;j++) {
            se3_t c=se3_mul(&A[i],&B[j]); double d=se3_dist(&c,&tgt,w_t);
            if (d<best_d){best_d=d;best_a=i;best_b=j;}
        }
    }
    *mt_ms_o = now_ms() - tm;
    *open_o = opened; *tot_o = np;
    int ok = (fabs(best_d - bf_d) < 1e-12 && best_a == bf_a && best_b == bf_b);
    free(ps); free(A); free(B); free(muA); free(muB); free(RqA); free(RtA); free(RqB); free(RtB); free(tnB);
    return ok;
}

static void run_se3_laws(FILE *jf) {
    int ns[4] = {256, 512, 1024, 2048};
    fprintf(jf, "  \"se3_mitm_scaling\": [");
    for (int i = 0; i < 4; i++) {
        double bf, mt; int op, tot;
        int ok = run_one_se3(ns[i], 0.02, &bf, &mt, &op, &tot);
        if (!ok) { fprintf(stderr, "FAIL SE3 n=%d\n", ns[i]); exit(1); }
        fprintf(jf, "%s{\"n\":%d,\"pairs\":%llu,\"bf_ms\":%.3f,\"mitm_ms\":%.3f,\"speedup\":%.2f,\"blk_open\":%d,\"blk_total\":%d,\"exact\":true}",
                i ? "," : "", ns[i], (unsigned long long)ns[i]*(unsigned long long)ns[i],
                bf, mt, bf/(mt>1e-6?mt:1e-6), op, tot);
        printf("[SE(3) N=%4d] %.2fx (%.3f ms vs %.2f ms, %d/%d blks, exact)\n", ns[i], bf/(mt>1e-6?mt:1e-6), mt, bf, op, tot);
    }
    fprintf(jf, "],\n  \"se3_sigma_sweep\": [");
    double sigs[5] = {0.01, 0.02, 0.04, 0.08, 0.16};
    for (int i = 0; i < 5; i++) {
        double bf, mt; int op, tot;
        int ok = run_one_se3(512, sigs[i], &bf, &mt, &op, &tot);
        if (!ok) { fprintf(stderr, "FAIL SE3 sigma=%.2f\n", sigs[i]); exit(1); }
        fprintf(jf, "%s{\"sigma\":%.3f,\"bf_ms\":%.3f,\"mitm_ms\":%.3f,\"speedup\":%.2f,\"blk_open\":%d,\"blk_total\":%d,\"pct_open\":%.2f}",
                i ? "," : "", sigs[i], bf, mt, bf/(mt>1e-6?mt:1e-6), op, tot, 100.0*(double)op/(double)tot);
        printf("[SE(3) sig=%.2f] %.2fx (%d/%d blks = %.1f%%)\n", sigs[i], bf/(mt>1e-6?mt:1e-6), op, tot, 100.0*(double)op/(double)tot);
    }
    fprintf(jf, "],\n");
}

/* ============================================================================
 * 3. GIGA-1B Exact Bucket-Size Crossover Curve (constant N = 4M = 4 MiB)
 * ============================================================================ */
static void run_giga_bsz_crossover(FILE *jf) {
    const uint64_t TOTAL_N = 4194304ULL;
    const int D = 64;
    uint32_t bszs[8] = {32, 64, 128, 256, 512, 1024, 4096, 16384};
    float *cb = (float *)malloc(256u * D * sizeof(float));
    for (int i = 0; i < 256 * D; i++) cb[i] = (float)(rnorm() * 0.15);
    uint8_t *codes = (uint8_t *)malloc((size_t)TOTAL_N);
    uint64_t st = 0x123456789ABCDEF0ULL;
    for (uint64_t i = 0; i < TOTAL_N; i++) { st = st*6364136223846793005ULL + 1442695040888963407ULL; codes[i] = (uint8_t)(st >> 56); }

    fprintf(jf, "  \"giga_bsz_crossover\": [");
    for (int bi = 0; bi < 8; bi++) {
        uint32_t BSZ = bszs[bi];
        uint32_t NB = (uint32_t)(TOTAL_N / BSZ);
        float *cent = (float *)malloc((size_t)NB * D * sizeof(float));
        uint32_t *bsz_arr = (uint32_t *)malloc(NB * sizeof(uint32_t));
        for (uint32_t b = 0; b < NB; b++) {
            float n2 = 0.0f;
            for (int d = 0; d < D; d++) { float v = (float)rnorm(); cent[b*D+d]=v; n2+=v*v; }
            for (int d = 0; d < D; d++) cent[b*D+d] /= sqrtf(n2);
            bsz_arr[b] = BSZ;
        }
        float Q[64]; for (int d=0;d<D;d++) Q[d] = cent[d]*8.0f + (float)(rnorm()*0.05);
        xj_giga_t *g = xj_giga_create(cent, NB, bsz_arr, codes, cb, D);
        xj_giga_result_t rh, rn;
        /* Warmup + 3-rep average */
        xj_giga_query_thermo(g, Q, 2.0, 28.0, 1, &rh);
        xj_giga_query_thermo(g, Q, 2.0, 28.0, 0, &rn);
        double th = now_ms(); for (int r=0;r<3;r++) xj_giga_query_thermo(g, Q, 2.0, 28.0, 1, &rh); double h_ms = (now_ms()-th)/3.0;
        double tn = now_ms(); for (int r=0;r<3;r++) xj_giga_query_thermo(g, Q, 2.0, 28.0, 0, &rn); double n_ms = (now_ms()-tn)/3.0;
        double sp = n_ms / (h_ms > 1e-6 ? h_ms : 1e-6);
        double er = (double)rn.exp_evals_naive / (double)(rh.exp_evals_used ? rh.exp_evals_used : 1);
        fprintf(jf, "%s{\"bsz\":%u,\"buckets\":%u,\"hist_ms\":%.3f,\"naive_ms\":%.3f,\"speedup\":%.2f,\"exp_reduction_x\":%.1f}",
                bi ? "," : "", BSZ, NB, h_ms, n_ms, sp, er);
        printf("[GIGA BSZ=%5u] %.2fx (hist=%.2f ms, naive=%.2f ms, exp_red=%.1fx)\n", BSZ, sp, h_ms, n_ms, er);
        xj_giga_destroy(g); free(cent); free(bsz_arr);
    }
    fprintf(jf, "],\n");
    free(cb); free(codes);
}

/* ============================================================================
 * 4. DISK_SVD vs SEP_BALL Rank-Scaling Law (r = 1, 2, 4, 8, 16, N=65536, D=32)
 * ============================================================================ */
static void run_disk_svd_rank_law(FILE *jf) {
    const int N = 65536, D = 32, BS = 64, NB = N / BS;
    float *W = (float *)malloc((size_t)N * D * sizeof(float));
    float mu[32];
    for (int b = 0; b < NB; b++) {
        float c[32]; for (int d=0;d<D;d++) c[d] = (float)(ru01()*0.15);
        for (int j = 0; j < BS; j++) {
            float *w = W + (size_t)(b*BS+j)*D, s = 0.0f;
            for (int d=0;d<D;d++) { float v = c[d] + 0.01f*(float)fabs(rnorm()); w[d]=v; s+=v; }
            for (int d=0;d<D;d++) w[d] /= s;
        }
    }
    for (int d=0;d<D;d++) mu[d] = 0.02f + 0.18f*(float)ru01();
    xj_quad_index_t idx; xj_quad_index_build(&idx, W, N, D, BS);
    const double rf = 0.02, c_den = 1e-4;
    int ranks[5] = {1, 2, 4, 8, 16};
    fprintf(jf, "  \"disk_svd_rank_law\": [");
    for (int ri = 0; ri < 5; ri++) {
        int R = ranks[ri];
        float *M = (float *)malloc((size_t)R * D * sizeof(float));
        /* Scale by 1/sqrt(R) so total variance scale is comparable across ranks */
        double sc = 0.7 / sqrt((double)R);
        for (int i=0;i<R*D;i++) M[i] = (float)(rnorm() * sc);
        xj_quad_term_t term = {R, M};
        double tbf = now_ms(), bf_r = -DBL_MAX; int bf_i = 0;
        for (int t = 0; t < N; t++) {
            const float *w = W + (size_t)t * D;
            double er = -rf, var = c_den;
            for (int d=0;d<D;d++) er += (double)mu[d]*(double)w[d];
            for (int r=0;r<R;r++) {
                double dt=0.0; for (int d=0;d<D;d++) dt += (double)M[r*D+d]*(double)w[d];
                var += dt*dt;
            }
            if (er/var > bf_r) { bf_r = er/var; bf_i = t; }
        }
        double bf_ms = now_ms() - tbf;
        xj_quad_result_t rsep, rsvd;
        double ts = now_ms(); xj_quad_dinkelbach_bb(&idx, mu, -rf, 1, &term, c_den, XJ_QUAD_LB_SEP_BALL, 20, &rsep); double sep_ms = now_ms()-ts;
        double tv = now_ms(); xj_quad_dinkelbach_bb(&idx, mu, -rf, 1, &term, c_den, XJ_QUAD_LB_DISK_SVD, 20, &rsvd); double svd_ms = now_ms()-tv;
        if (rsep.best_idx != bf_i || rsvd.best_idx != bf_i) { fprintf(stderr, "FAIL SVD rank=%d\n", R); exit(1); }
        double blk_ratio = (double)rsep.blocks_opened / (double)(rsvd.blocks_opened ? rsvd.blocks_opened : 1);
        fprintf(jf, "%s{\"rank\":%d,\"bf_ms\":%.2f,\"sep_ms\":%.2f,\"svd_ms\":%.2f,\"sep_blk\":%llu,\"svd_blk\":%llu,\"blk_total\":%llu,\"blk_advantage_x\":%.2f,\"exact\":true}",
                ri ? "," : "", R, bf_ms, sep_ms, svd_ms,
                (unsigned long long)rsep.blocks_opened, (unsigned long long)rsvd.blocks_opened,
                (unsigned long long)rsvd.blocks_total, blk_ratio);
        printf("[DISK_SVD r=%2d] sep=%llu vs svd=%llu blks (%.2fx fewer), svd=%.2f ms vs bf=%.2f ms\n",
               R, (unsigned long long)rsep.blocks_opened, (unsigned long long)rsvd.blocks_opened, blk_ratio, svd_ms, bf_ms);
        free(M);
    }
    fprintf(jf, "]\n");
    xj_quad_index_free(&idx); free(W);
}

int main(int argc, char **argv) {
    const char *out = (argc > 1) ? argv[1] : "results/breakthroughs.json";
    FILE *jf = fopen(out, "w");
    if (!jf) return 1;
    fprintf(jf, "{\n  \"meta\": {\"date\": \"2026-12-28\", \"compiler\": \"gcc -O3 -march=native\"},\n");
    run_sud_universal(jf);
    run_se3_laws(jf);
    run_giga_bsz_crossover(jf);
    run_disk_svd_rank_law(jf);
    fprintf(jf, "}\n");
    fclose(jf);
    printf("Wrote %s\n", out);
    return 0;
}
