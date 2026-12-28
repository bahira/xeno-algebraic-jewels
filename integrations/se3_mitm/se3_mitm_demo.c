#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"
#include "spear_se3_fused.h"
#if defined(USE_VAEKTOR) && !defined(VAEKTOR_H)
#include "vaektor.h"
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * Clean MIT-licensed SE(3) Lie group helpers + SU(2)/Z_2 double-cover MITM.
 * Optional -DUSE_VAEKTOR links against VAEKTOR externally at test time without
 * copying any UNLICENSED source into this MIT repository.
 * ============================================================================ */

typedef struct { double q[4]; double t[3]; } se3_t;

static uint64_t g_rng = 0x5345334D49544D31ULL;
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
    se3_t r;
    q_mul(a->q, b->q, r.q);
    double rt[3]; q_rot(a->q, b->t, rt);
    r.t[0] = a->t[0] + rt[0];
    r.t[1] = a->t[1] + rt[1];
    r.t[2] = a->t[2] + rt[2];
    return r;
}
/* Z_2-invariant unit quaternion chord distance (q ~ -q, smooth across theta=pi!).
 * Computed as min(||a-b||_2, ||a+b||_2) to avoid sqrt(eps) cancellation near identical poses. */
static inline double q_dist_z2(const double a[4], const double b[4]) {
    double dm2 = 0.0, dp2 = 0.0;
    for (int i = 0; i < 4; i++) {
        double dm = a[i] - b[i];
        double dp = a[i] + b[i];
        dm2 += dm * dm;
        dp2 += dp * dp;
    }
    return sqrt(dm2 < dp2 ? dm2 : dp2);
}
static inline double v3_dist(const double a[3], const double b[3]) {
    double dx = a[0]-b[0], dy = a[1]-b[1], dz = a[2]-b[2];
    return sqrt(dx*dx + dy*dy + dz*dz);
}
static inline double se3_dist(const se3_t *a, const se3_t *b, double w_t) {
    return q_dist_z2(a->q, b->q) + w_t * v3_dist(a->t, b->t);
}
/* Convert unit quaternion -> SU(2) 2x2 matrix to reuse xj_su2_center_overlap directly */
static inline xj_su2_t quat_to_su2(const double q[4]) {
    xj_su2_t u;
    u.m[0].re = q[0];  u.m[0].im = q[3];
    u.m[1].re = q[2];  u.m[1].im = q[1];
    u.m[2].re = -q[2]; u.m[2].im = q[1];
    u.m[3].re = q[0];  u.m[3].im = -q[3];
    return u;
}
static void se3_exp_mit(const double xi[6], se3_t *out) {
    const double rho[3] = {xi[0], xi[1], xi[2]};
    const double phi[3] = {xi[3], xi[4], xi[5]};
    double s = phi[0]*phi[0] + phi[1]*phi[1] + phi[2]*phi[2];
    double th = sqrt(s);
    double k, B, C;
    if (th < 1e-4) {
        k = 0.5 - s/48.0 + s*s/3840.0;
        B = 0.5 - s/24.0 + s*s/720.0;
        C = 1.0/6.0 - s/120.0 + s*s/5040.0;
    } else {
        k = sin(0.5 * th) / th;
        B = (1.0 - cos(th)) / s;
        C = (th - sin(th)) / (s * th);
    }
    out->q[0] = cos(0.5 * th);
    out->q[1] = k * phi[0];
    out->q[2] = k * phi[1];
    out->q[3] = k * phi[2];
    double pr[3] = {
        phi[1]*rho[2] - phi[2]*rho[1],
        phi[2]*rho[0] - phi[0]*rho[2],
        phi[0]*rho[1] - phi[1]*rho[0]
    };
    double ppr[3] = {
        phi[1]*pr[2] - phi[2]*pr[1],
        phi[2]*pr[0] - phi[0]*pr[2],
        phi[0]*pr[1] - phi[1]*pr[0]
    };
    for (int i = 0; i < 3; i++) out->t[i] = rho[i] + B*pr[i] + C*ppr[i];
}
static se3_t rand_se3(double t_scale) {
    double xi[6] = {rnorm()*t_scale, rnorm()*t_scale, rnorm()*t_scale, rnorm(), rnorm(), rnorm()};
    se3_t r; se3_exp_mit(xi, &r); return r;
}

/* Certified SE(3) block-pair lower bound on d_SE3(A_i * B_j, tgt):
 *   d_rot(qA qB, qT) >= max(0, d_rot(muA muB, qT) - RqA - RqB)
 *   ||tA + R(qA) tB - tT|| >= max(0, ||mu_tA + R(mu_qA) mu_tB - tT|| - RtA - RtB - 2*RqA*(||mu_tB|| + RtB))
 * Because ||(R(q1) - R(q2)) v|| = 2 sin(dtheta/2) ||v|| <= 2 * d_rot(q1,q2) * ||v||. */
static inline double se3_blk_lb(
    const se3_t *muA, double RqA, double RtA,
    const se3_t *muB, double RqB, double RtB,
    double muB_tnorm, const se3_t *tgt, double w_t
) {
    se3_t m = se3_mul(muA, muB);
    double dr = q_dist_z2(m.q, tgt->q) - RqA - RqB;
    if (dr < 0.0) dr = 0.0;
    double dt = v3_dist(m.t, tgt->t) - RtA - RtB - 2.0 * RqA * (muB_tnorm + RtB);
    if (dt < 0.0) dt = 0.0;
    return dr + w_t * dt;
}

int main(int argc, char **argv) {
    const char *out_json = (argc > 1) ? argv[1] : "results/se3_mitm.json";

    /* 1. SPEAR mono-pass fused SE(3) Taylor coeffs (b,c,d) vs scalar libm */
    const size_t NC = 1048576u;
    float *th = (float *)malloc(NC * sizeof(float));
    float *sb = (float *)malloc(NC * sizeof(float));
    float *sc = (float *)malloc(NC * sizeof(float));
    float *sd = (float *)malloc(NC * sizeof(float));
    float *rb = (float *)malloc(NC * sizeof(float));
    float *rc = (float *)malloc(NC * sizeof(float));
    float *rd = (float *)malloc(NC * sizeof(float));
    for (size_t i = 0; i < NC; i++) th[i] = -1.0f + 2.0f * (float)i / (float)(NC - 1u);

    spear_se3_coeffs_fused_f32(th, sb, sc, sd, NC);
    double ts0 = now_ms();
    spear_se3_coeffs_fused_f32(th, sb, sc, sd, NC);
    double fused_ms = now_ms() - ts0;

    double ts1 = now_ms();
    for (size_t i = 0; i < NC; i++) {
        double t = (double)th[i], s = t * t;
        if (fabs(t) < 1e-3) {
            rb[i] = (float)(0.5 - s/24.0 + s*s/720.0);
            rc[i] = (float)(1.0/6.0 - s/120.0 + s*s/5040.0);
            rd[i] = (float)(1.0/12.0 + s/720.0 + s*s/30240.0);
        } else {
            double c = cos(t), sn = sin(t);
            rb[i] = (float)((1.0 - c) / s);
            rc[i] = (float)((t - sn) / (s * t));
            rd[i] = (float)((1.0 - t * sn / (2.0 * (1.0 - c))) / s);
        }
    }
    double libm_ms = now_ms() - ts1;
    double max_b = 0, max_c = 0, max_d = 0;
    for (size_t i = 0; i < NC; i++) {
        double eb = fabs((double)sb[i] - (double)rb[i]);
        double ec = fabs((double)sc[i] - (double)rc[i]);
        double ed = fabs((double)sd[i] - (double)rd[i]);
        if (eb > max_b) max_b = eb;
        if (ec > max_c) max_c = ec;
        if (ed > max_d) max_d = ed;
    }
    free(th); free(sb); free(sc); free(sd); free(rb); free(rc); free(rd);

    /* 2. Optional external VAEKTOR parity check (including theta = pi double-cover Z_2!) */
    int vaektor_linked = 0;
    double vaektor_max_err = 0.0;
    double pi_su2_ov = 0.0;
#ifdef USE_VAEKTOR
    vaektor_linked = 1;
    for (int i = 0; i < 1000; i++) {
        double xi[6] = {rnorm()*2.0, rnorm()*2.0, rnorm()*2.0, rnorm()*1.2, rnorm()*1.2, rnorm()*1.2};
        se3_t m; se3_exp_mit(xi, &m);
        double vp[7];
        if (vaektor_se3_exp(xi, vp) != 0) return 1;
        se3_t v = { {vp[0], vp[1], vp[2], vp[3]}, {vp[4], vp[5], vp[6]} };
        double e = se3_dist(&m, &v, 1.0);
        if (e > vaektor_max_err) vaektor_max_err = e;
    }
    /* Exactly theta = pi: q and -q represent identical pose -> SU(2) Z_2 overlap == 2.0 */
    double xi_pi[6] = {0.3, -0.5, 0.2, 3.14159265358979323846, 0.0, 0.0};
    double vp_pi[7]; vaektor_se3_exp(xi_pi, vp_pi);
    double xi_back[6]; vaektor_se3_log(vp_pi, xi_back);
    se3_t m_pi; se3_exp_mit(xi_back, &m_pi);
    xj_su2_t u1 = quat_to_su2(vp_pi);
    xj_su2_t u2 = quat_to_su2(m_pi.q);
    pi_su2_ov = xj_su2_center_overlap(&u1, &u2);
    if (vaektor_max_err > 1e-12 || fabs(pi_su2_ov - 2.0) > 1e-12) {
        fprintf(stderr, "FAIL VAEKTOR parity err=%.3e pi_ov=%.15f\n", vaektor_max_err, pi_su2_ov);
        return 1;
    }
#else
    se3_t p1, p2;
    double xi_pi[6] = {0.3, -0.5, 0.2, 3.14159265358979323846, 0.0, 0.0};
    se3_exp_mit(xi_pi, &p1);
    for (int i = 0; i < 4; i++) p2.q[i] = -p1.q[i];
    xj_su2_t u1 = quat_to_su2(p1.q), u2 = quat_to_su2(p2.q);
    pi_su2_ov = xj_su2_center_overlap(&u1, &u2);
#endif

    /* 3. Certified SE(3) Lie-group MITM IK / pose-library retrieval (512 x 512 = 262,144 poses) */
    const int n = 512, BS = 16, NB = n / BS;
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
            double dxiA[6] = {rnorm()*0.02, rnorm()*0.02, rnorm()*0.02, rnorm()*0.02, rnorm()*0.02, rnorm()*0.02};
            double dxiB[6] = {rnorm()*0.02, rnorm()*0.02, rnorm()*0.02, rnorm()*0.02, rnorm()*0.02, rnorm()*0.02};
            se3_t eA, eB; se3_exp_mit(dxiA, &eA); se3_exp_mit(dxiB, &eB);
            A[b*BS+j] = se3_mul(&cA, &eA);
            B[b*BS+j] = se3_mul(&cB, &eB);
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

    se3_t tgt = se3_mul(&A[173], &B[389]);
    double pert[6] = {0.008, -0.005, 0.004, 0.01, -0.007, 0.005};
    se3_t ep; se3_exp_mit(pert, &ep); tgt = se3_mul(&tgt, &ep);
    /* Flip target quaternion sign to prove Z_2 invariance! */
    for (int i = 0; i < 4; i++) tgt.q[i] = -tgt.q[i];

    /* Brute force oracle */
    double tbf = now_ms(), bf_d = 1e30; int bf_a = 0, bf_b = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        se3_t c = se3_mul(&A[i], &B[j]);
        double d = se3_dist(&c, &tgt, w_t);
        if (d < bf_d) { bf_d = d; bf_a = i; bf_b = j; }
    }
    double bf_ms = now_ms() - tbf;

    /* Certified SE(3) MITM ordered by lower bound */
    typedef struct { int ba, bb; double lb; } pair_t;
    pair_t *pairs = (pair_t *)malloc((size_t)NB * NB * sizeof(pair_t));
    double tm = now_ms();
    int np = 0;
    for (int ba = 0; ba < NB; ba++) for (int bb = 0; bb < NB; bb++) {
        pairs[np].ba = ba; pairs[np].bb = bb;
        pairs[np].lb = se3_blk_lb(&muA[ba], RqA[ba], RtA[ba], &muB[bb], RqB[bb], RtB[bb], tnB[bb], &tgt, w_t);
        np++;
    }
    /* Find best pair starting with min LB (simple insertion pass of best candidate, no full sort needed) */
    int best_p = 0;
    for (int p = 1; p < np; p++) if (pairs[p].lb < pairs[best_p].lb) best_p = p;
    double best_d = 1e30; int best_a = 0, best_b = 0, blk_open = 0;
    /* Evaluate minimum-LB block first for tight incumbent */
    {
        int ba = pairs[best_p].ba, bb = pairs[best_p].bb;
        blk_open++;
        for (int i = ba*BS; i < (ba+1)*BS; i++) for (int j = bb*BS; j < (bb+1)*BS; j++) {
            se3_t c = se3_mul(&A[i], &B[j]);
            double d = se3_dist(&c, &tgt, w_t);
            if (d < best_d) { best_d = d; best_a = i; best_b = j; }
        }
    }
    for (int p = 0; p < np; p++) {
        if (p == best_p || pairs[p].lb > best_d + 1e-12) continue;
        int ba = pairs[p].ba, bb = pairs[p].bb;
        blk_open++;
        for (int i = ba*BS; i < (ba+1)*BS; i++) for (int j = bb*BS; j < (bb+1)*BS; j++) {
            se3_t c = se3_mul(&A[i], &B[j]);
            double d = se3_dist(&c, &tgt, w_t);
            if (d < best_d) { best_d = d; best_a = i; best_b = j; }
        }
    }
    double mitm_ms = now_ms() - tm;
    int exact = (fabs(best_d - bf_d) < 1e-12 && best_a == bf_a && best_b == bf_b);
    free(pairs); free(A); free(B); free(muA); free(muB); free(RqA); free(RtA); free(RqB); free(RtB); free(tnB);
    if (!exact) {
        fprintf(stderr, "FAIL SE(3) MITM: best=%.12f bf=%.12f idx=(%d,%d) vs (%d,%d)\n", best_d, bf_d, best_a, best_b, bf_a, bf_b);
        return 1;
    }

    FILE *jf = fopen(out_json, "w");
    if (jf) {
        fprintf(jf, "{\n"
                    "  \"integration\": \"se3_mitm_vaektor_spear\",\n"
                    "  \"spear_se3_fused\": {\"n\": %zu, \"libm_ms\": %.3f, \"fused_ms\": %.3f, \"speedup\": %.2f, \"max_err_b\": %.3e, \"max_err_c\": %.3e, \"max_err_d\": %.3e},\n"
                    "  \"vaektor_parity\": {\"linked\": %s, \"max_err_1000\": %.3e, \"theta_pi_su2_overlap\": %.15f},\n"
                    "  \"se3_mitm_512\": {\"pairs\": %d, \"bf_ms\": %.3f, \"mitm_ms\": %.3f, \"speedup\": %.2f, \"blk_open\": %d, \"blk_total\": %d, \"exact\": true, \"best_dist\": %.6f}\n"
                    "}\n",
                NC, libm_ms, fused_ms, libm_ms / (fused_ms > 1e-6 ? fused_ms : 1e-6), max_b, max_c, max_d,
                vaektor_linked ? "true" : "false", vaektor_max_err, pi_su2_ov,
                n * n, bf_ms, mitm_ms, bf_ms / (mitm_ms > 1e-6 ? mitm_ms : 1e-6), blk_open, NB * NB, best_d);
        fclose(jf);
    }
    printf("[PASS] SE(3) MITM: SPEAR fused=%.2fx (err_d=%.2e), VAEKTOR=%s (err=%.2e, pi_ov=%.15f), MITM 512^2=%.2fx (%d/%d blks, exact=true)\n",
           libm_ms / (fused_ms > 1e-6 ? fused_ms : 1e-6), max_d,
           vaektor_linked ? "LINKED" : "MIT-only", vaektor_max_err, pi_su2_ov,
           bf_ms / (mitm_ms > 1e-6 ? mitm_ms : 1e-6), blk_open, NB * NB);
    return 0;
}
