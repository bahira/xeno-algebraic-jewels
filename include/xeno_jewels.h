#ifndef XENO_JEWELS_H
#define XENO_JEWELS_H

/* ============================================================================
 * xeno-algebraic-jewels — Standalone Certified Exact Numerics, Non-Commutative
 * SU(4) Gate Synthesis, Quadratic Dinkelbach, and Sub-Millisecond Scale Softmax
 *
 * Pure C99, zero external dependencies (libc + libm only). MIT License.
 * ============================================================================ */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XJ_MERSENNE61 ((1ULL << 61) - 1ULL)

/* ============================================================================
 * PART 1 — Exact Arithmetic & Zero-Trust Compute Receipts
 * ============================================================================ */

/* Carry-resolved exact FP32 dot product (512 exponent buckets -> 16 base-2^48 limbs). */
double xj_kulisch_dot_f32(const float *a, const float *b, size_t n);

/* Exact FP64 dot product (92 base-2^48 limbs = 4,416 bits, covers [-2148, +2048]).
 * Periodic carry flush every 16,384 products prevents overflow for arbitrary N. */
double xj_kulisch_dot_f64(const double *a, const double *b, size_t n);

/* 1-pass anti-cancellation mean & population variance for FP32 (guarantees Var >= 0). */
void xj_welford_bucket_f32(const float *x, size_t n, double *mean_out, double *var_out);

/* Exact BF16 -> F_{2^61-1} embedding (scale 2^134, normal/subnormal/+/-0 safe). */
uint64_t xj_bf16_to_m61(uint16_t b);
uint64_t xj_bf16_dot_m61(const uint16_t *w, const uint16_t *x, size_t n);
uint64_t xj_i64_to_m61(int64_t v);
uint64_t xj_mul_m61(uint64_t a, uint64_t b);
uint64_t xj_add_m61(uint64_t a, uint64_t b);

/* Zero-tolerance Freivalds verifiers over F_{2^61-1} (Uniform r -> P[miss] <= 2^-61/trial). */
int xj_freivalds_matvec_f61(
    const int64_t *W, const int64_t *x, const int64_t *y,
    size_t rows, size_t cols, uint64_t seed);
int xj_freivalds_bf16_matvec_f61(
    const uint16_t *W_bf16, const uint16_t *x_bf16, const uint64_t *y_m61,
    size_t rows, size_t cols, uint64_t seed);
int xj_freivalds_matmul_f61(
    const uint64_t *A, const uint64_t *B, const uint64_t *C,
    size_t N, uint64_t seed);
int xj_freivalds_conv1d_f61(
    const int64_t *x, size_t nx, const int64_t *w, size_t nw,
    const int64_t *y, uint64_t seed);
int xj_freivalds_dist2_f61(
    const int64_t *Q, const int64_t *K, const int64_t *D,
    size_t nq, size_t nk, size_t dim, uint64_t seed);

/* Deliberate NEGATIVE-CONTROL buggy verifier using r in {0,1}^N (misses ~50% of 1-entry forgeries). */
int xj_freivalds_matmul_f61_binary_buggy(
    const uint64_t *A, const uint64_t *B, const uint64_t *C,
    size_t N, uint64_t seed);

/* ============================================================================
 * PART 2 — Sign-Safe Bounds & Certified General-Rank Quadratic Dinkelbach
 *
 * Solves EXACTLY (0 false negatives, 0 index rebuild):
 *   argmax_{t in [0, n)}  (<Q_A, K_t> + c_num) / (sum_m ||M_m K_t||_2^2 + c_den)
 * Covers:
 *   - Multi-organ phased-array / HIFU intensity nulling (r_m = 2: Re, Im)
 *   - Exact discrete Markowitz Sharpe with FULL covariance Sigma = M^T M (any rank r)
 * ============================================================================ */

double xj_up_signsafe(double x, double eta_rel, double delta_abs);
double xj_down_signsafe(double x, double eta_rel, double delta_abs);
double xj_box_dot_ub(const float *q, const float *L, const float *U, int dim);
double xj_box_abs_lb(const float *q, const float *L, const float *U, int dim);

/* Exact closed-form sigma_max for 2 x D matrix [qr; qi] (5 FLOPs post-Gram). */
double xj_mat2_sigma_max(const float *qr, const float *qi, int dim);

/* Exact spectral norm sigma_max for arbitrary r x D matrix M (Jacobi on r x r Gram, r <= 32). */
double xj_matr_sigma_max(const float *M_rows, int r, int dim);

typedef enum {
    XJ_QUAD_LB_SEP_BALL = 0, /* sum_j max(0, |<m_j, mu>| - ||m_j|| R)^2 */
    XJ_QUAD_LB_DISK_SVD = 1, /* max(0, ||M mu||_2 - sigma_max(M) R)^2 */
    XJ_QUAD_LB_COMBINED = 2  /* max(DISK_SVD, sum_j box_abs_lb(m_j)^2) */
} xj_quad_lb_mode_t;

typedef struct {
    int n_rows;           /* r >= 1 rows in this quadratic penalty term */
    const float *rows;    /* [n_rows * dim], row-major */
} xj_quad_term_t;

typedef struct {
    int     n, dim, block_sz, n_blocks;
    float  *keys;
    float  *blk_L;
    float  *blk_U;
    float  *blk_mu;
    double *blk_R;
} xj_quad_index_t;

typedef struct {
    int      best_idx;
    double   best_ratio;
    double   best_num;
    double   best_den;
    int      iters;
    uint64_t blocks_opened;
    uint64_t blocks_total;
} xj_quad_result_t;

int  xj_quad_index_build(xj_quad_index_t *idx, const float *keys, int n, int dim, int block_sz);
void xj_quad_index_free(xj_quad_index_t *idx);

double xj_quad_block_penalty_lb(
    const xj_quad_index_t *idx, int blk,
    int n_terms, const xj_quad_term_t *terms,
    const double *row_norms, const double *smax,
    xj_quad_lb_mode_t mode);

int xj_quad_dinkelbach_bb(
    const xj_quad_index_t *idx,
    const float *Q_num, double c_num,
    int n_terms, const xj_quad_term_t *terms,
    double c_den,
    xj_quad_lb_mode_t mode,
    int max_iters,
    xj_quad_result_t *out_res);

/* ============================================================================
 * PART 3 — SU(2) (Z_2) & SU(4) (Z_4, O(eps^6)) Quantum Gate Synthesis + MITM
 * ============================================================================ */

typedef struct { double re, im; } xj_c64_t;
typedef struct { xj_c64_t m[4]; }  xj_su2_t;
typedef struct { xj_c64_t m[16]; } xj_su4_t;

xj_su2_t xj_su2_mul(const xj_su2_t *A, const xj_su2_t *B);
double   xj_su2_trace1(const xj_su2_t *U);
double   xj_su2_chebyshev_trace(double tr1, int m);
double   xj_su2_center_overlap(const xj_su2_t *U_tgt, const xj_su2_t *U);

xj_su4_t xj_su4_mul(const xj_su4_t *A, const xj_su4_t *B);
xj_c64_t xj_su4_tr_dag_mul(const xj_su4_t *A, const xj_su4_t *B);
double   xj_su4_center_overlap(const xj_su4_t *U_tgt, const xj_su4_t *U);
double   xj_su4_frob_dist(const xj_su4_t *A, const xj_su4_t *B);
double   xj_su4_frob_dist_z(const xj_su4_t *A, const xj_su4_t *B, int z_idx);

/* Greedy leader clustering of SU(4) gates (modulo Z_4 phase!) into compact balls.
 * Reorders gates_io[n] and costs_io[n] (if non-NULL) in place, returning block assignments. */
int xj_su4_cluster_leaders(
    xj_su4_t *gates_io, int *costs_io, int n, int block_sz);

typedef struct {
    int nA, nB, block_sz, nbA, nbB;
    const xj_su4_t *A;
    const xj_su4_t *B;
    xj_su4_t *muA;
    xj_su4_t *muB;
    double *RA;
    double *RB;
    int *min_tA;
    int *min_tB;
} xj_su4_mitm_t;

typedef struct {
    int      best_a, best_b;
    double   best_fid;
    double   best_ratio;
    int      best_tcost;
    int      iters;
    uint64_t pairs_eval;
    uint64_t pairs_total;
    uint64_t blk_pairs_open;
    uint64_t blk_pairs_total;
} xj_su4_mitm_res_t;

int  xj_su4_mitm_build(
    xj_su4_mitm_t *m,
    const xj_su4_t *A, int nA, const int *tA_opt,
    const xj_su4_t *B, int nB, const int *tB_opt,
    int block_sz);
void xj_su4_mitm_free(xj_su4_mitm_t *m);

/* Certified non-commutative MITM synthesis maximizing Z_4 fidelity over A x B. */
int xj_su4_mitm_synthesize(
    const xj_su4_mitm_t *m, const xj_su4_t *U_tgt, xj_su4_mitm_res_t *out);

/* Zero-rebuild Dinkelbach T-count Pareto query: max Fid / (tA[a] + tB[b] + c_T). */
int xj_su4_mitm_dinkelbach_tcount(
    const xj_su4_mitm_t *m, const xj_su4_t *U_tgt,
    const int *tA, const int *tB, double c_T, int max_iters,
    xj_su4_mitm_res_t *out);

/* ============================================================================
 * PART 4 — Billion-Scale Exact Retrieval: BITBUCKET (64b) & GIGA-1B (1 B/vec)
 * ============================================================================ */

typedef struct {
    uint64_t and_mask;
    uint64_t or_mask;
    uint64_t maj_cent;
    uint8_t  r_h;
    uint8_t  pad[7];
} xj_bb_block_t;

typedef struct {
    uint64_t       n, n_chunks, n_sp;
    uint64_t      *codes;
    xj_bb_block_t *chunks;
    xj_bb_block_t *sps;
} xj_bitbucket_t;

typedef struct {
    uint64_t best_idx;
    double   max_score;
    double   log_z;
    uint64_t chunks_opened;
    uint64_t chunks_total;
    uint64_t sp_opened;
    uint64_t sp_total;
} xj_bb_result_t;

typedef struct {
    double ub_bitmask;
    double ub_hm_linf;
    double ub_hm_top_rh;
    double ub_hm_disagree;
    double ub_dual;
} xj_bb_bounds_t;

xj_bitbucket_t *xj_bb_create(const uint64_t *codes, uint64_t n, int sort_msd);
void            xj_bb_destroy(xj_bitbucket_t *bb);
void            xj_bb_chunk_all_bounds(
    const xj_bitbucket_t *bb, uint64_t chunk_id, const float Q[64], xj_bb_bounds_t *out);
void            xj_bb_query_thermo(
    const xj_bitbucket_t *bb, const float Q[64], double beta, double delta_cut,
    xj_bb_result_t *out);

/* GIGA-1B: 1-byte residual IVF lattice + 256-bit presence mask + 256-bin histogram softmax */
typedef struct {
    uint32_t n_buckets;
    int      dim;
    float   *centroids;     /* [n_buckets * dim] */
    float   *codebook;      /* [256 * dim] */
    uint64_t *offsets;      /* [n_buckets + 1] */
    uint8_t *codes;         /* [offsets[n_buckets]] */
    uint64_t *masks;        /* [n_buckets * 4] (256-bit presence mask per bucket) */
} xj_giga_t;

typedef struct {
    uint64_t best_bucket;
    uint8_t  best_code;
    double   max_score;
    double   log_z;
    uint64_t buckets_opened;
    uint64_t buckets_total;
    uint64_t exp_evals_used;
    uint64_t exp_evals_naive;
} xj_giga_result_t;

xj_giga_t *xj_giga_create(
    const float *centroids, uint32_t n_buckets, const uint32_t *bucket_sizes,
    const uint8_t *codes_packed, const float *codebook256, int dim);
void       xj_giga_destroy(xj_giga_t *g);
void       xj_giga_query_thermo(
    const xj_giga_t *g, const float *Q, double beta, double delta_cut,
    int use_histogram, xj_giga_result_t *out);

/* ============================================================================
 * PART 5 — Spectral Mahler/Fuglede-Kadison, Boolean Entropy & 0-Mul Valuation Windows
 * ============================================================================ */

/* Certified O(N log N) circulant Mahler / Fuglede-Kadison log-determinant per dim.
 * Requires n to be a power of 2. Sums log|lambda_k| via xj_kulisch_dot_f64 (0 ULP).
 * Returns 0 on invertible circulant, 1 if singular (logdet = -HUGE_VAL), -1 on bad args. */
int xj_mahler_circulant_logdet(
    const double *coeffs, size_t n,
    double *logdet_per_dim_out, double *min_spec_out, double *max_spec_out);

/* Boolean-partition entropy certificate for BITBUCKET (free bits = popcount(or ^ and)). */
typedef struct {
    double avg_free_bits_sp;
    double avg_free_bits_chunk;
    double delta_h_bits;
    int    recommend_bb;
} xj_bb_entropy_cert_t;

void xj_bb_entropy_certificate(const xj_bitbucket_t *bb, xj_bb_entropy_cert_t *out);
void xj_bb_query_thermo_auto(
    const xj_bitbucket_t *bb, const float Q[64], double beta, double delta_cut,
    xj_bb_result_t *out, int *used_bb_out);

/* Boolean presence-mask support entropy certificate for GIGA-1B histogram softmax. */
typedef struct {
    double avg_support_log2;
    double avg_density;
    int    recommend_histogram;
} xj_giga_entropy_cert_t;

void xj_giga_entropy_certificate(const xj_giga_t *g, xj_giga_entropy_cert_t *out);

/* 0-mul certified RBF pre-filter for exp(-x^2) >= tau (0 false negatives).
 * mode=0: pure dyadic exponent window ((bits(x)>>23)&0xFF >= e_cut);
 * mode=1: exact IEEE-754 bit-order valuation ((bits(x)&0x7FFFFFFF) > u_cut).
 * Returns count of rejected elements (where keep_mask[i] == 0). */
size_t xj_valuation_rbf_prefilter_f32(
    const float *x, size_t n, float tau, int mode, uint8_t *keep_mask);

/* ============================================================================
 * PART 6 — Certified Plato's Key (Procrustes + Adjoint) & Guarded J-56
 *
 * Maps donor space A -> receiver space B via s * R (orthogonal R, scale s),
 * with exact adjoint s * R^T enabling zero-rebuild retrieval over unchanged
 * donor GIGA-1B and quadratic Dinkelbach indices (0 false negatives).
 * ============================================================================ */

typedef struct {
    int     dim;
    double  scale;
    double *R;        /* [dim * dim], row-major orthogonal matrix */
    double  orth_err; /* ||R R^T - I||_F */
} xj_plato_key_t;

int  xj_plato_key_init(xj_plato_key_t *k, int dim);
void xj_plato_key_free(xj_plato_key_t *k);

/* Fit orthogonal R and scalar scale s such that s * R * a_i ~ b_i.
 * A, B are [n_anchors * dim] row-major matrices.
 * Requires 1 <= dim <= 256 and n_anchors >= dim.
 * Default max_higham_iters = 40 when <= 0.
 * Initializes `out` (caller frees with xj_plato_key_free).
 * Returns 0 on success, -1 on invalid args, singular matrix, or alloc failure. */
int xj_plato_fit_procrustes(
    const double *A, const double *B,
    int n_anchors, int dim, int max_higham_iters,
    xj_plato_key_t *out);

/* Forward map v_out = s * R * v_in (aliasing-safe). */
void xj_plato_apply_forward(const xj_plato_key_t *k, const float *v_in, float *v_out);

/* Adjoint map q_out = s * R^T * q_in (aliasing-safe). */
void xj_plato_apply_adjoint(const xj_plato_key_t *k, const float *q_in, float *q_out);

/* Zero-rebuild GIGA-1B thermodynamic query from receiver coordinates via adjoint. */
int xj_plato_giga_query_thermo(
    const xj_giga_t *g_donor, const xj_plato_key_t *key,
    const float *Q_receiver, double beta, double delta_cut,
    int use_histogram, xj_giga_result_t *out);

/* Zero-rebuild quadratic Dinkelbach branch-and-bound from receiver coordinates via adjoint. */
int xj_plato_quad_dinkelbach_bb(
    const xj_quad_index_t *idx_donor, const xj_plato_key_t *key,
    const float *Q_num_receiver, double c_num,
    int n_terms, const xj_quad_term_t *terms_receiver,
    double c_den, xj_quad_lb_mode_t mode, int max_iters,
    xj_quad_result_t *out_res);

/* Guarded J-56 orthogonal projection: computes mean unit vector u_hat of top_keys
 * ([k_top * dim] row-major) and mean cosine conc. Applies q' = q - <q, u_hat> u_hat
 * iff conc >= conc_threshold; otherwise copies q verbatim into q_out. */
int xj_plato_j56_project_guarded(
    const float *q, const float *top_keys, int k_top, int dim,
    double conc_threshold, float *q_out,
    int *triggered_out, double *conc_out);

#ifdef __cplusplus
}
#endif

#endif /* XENO_JEWELS_H */
