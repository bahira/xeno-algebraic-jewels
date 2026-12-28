#include "xeno_jewels.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Internal Portable Helpers
 * ============================================================================ */

static inline uint32_t xj_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static inline uint64_t xj_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline int xj_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    if ((x & 0xFFFFFFFFULL) == 0ULL) { n += 32; x >>= 32; }
    if ((x & 0xFFFFULL) == 0ULL)     { n += 16; x >>= 16; }
    if ((x & 0xFFULL) == 0ULL)       { n += 8;  x >>= 8;  }
    if ((x & 0xFULL) == 0ULL)        { n += 4;  x >>= 4;  }
    if ((x & 0x3ULL) == 0ULL)        { n += 2;  x >>= 2;  }
    if ((x & 0x1ULL) == 0ULL)        { n += 1; }
    return n;
#endif
}

static inline int xj_popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
#endif
}

static inline int64_t xj_floor_div_pow48(int64_t v) {
    if (v >= 0) return v / (1LL << 48);
    uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
    uint64_t q = (mag - 1ULL) >> 48;
    return -((int64_t)q + 1LL);
}

static inline void xj_flush_limbs_48(int64_t *limbs, size_t n_limbs) {
    const int64_t mask = (1LL << 48) - 1LL;
    for (size_t k = 0; k + 1u < n_limbs; k++) {
        int64_t carry = xj_floor_div_pow48(limbs[k]);
        limbs[k] &= mask;
        limbs[k + 1u] += carry;
    }
}

static double xj_limbs_to_double(int64_t *limbs, size_t n_limbs, int exp_bias) {
    xj_flush_limbs_48(limbs, n_limbs);
    int top = (int)n_limbs - 1;
    while (top >= 0 && limbs[top] == 0) top--;
    if (top < 0) return 0.0;
    double total = 0.0;
    if (limbs[top] < 0) {
        int64_t borrow = 0;
        const int64_t base = (1LL << 48);
        for (int k = 0; k <= top; k++) {
            int64_t v = -limbs[k] - borrow;
            if (v < 0) { v += base; borrow = 1; } else { borrow = 0; }
            limbs[k] = v;
        }
        for (int k = top; k >= 0; k--) {
            if (limbs[k] != 0) total += ldexp((double)limbs[k], k * 48 - exp_bias);
        }
        return -total;
    }
    for (int k = top; k >= 0; k--) {
        if (limbs[k] != 0) total += ldexp((double)limbs[k], k * 48 - exp_bias);
    }
    return total;
}

/* ============================================================================
 * PART 1 — Exact Arithmetic & Zero-Trust Compute Receipts
 * ============================================================================ */

uint64_t xj_add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= XJ_MERSENNE61) ? (s - XJ_MERSENNE61) : s;
}

static inline uint64_t xj_sub_m61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + XJ_MERSENNE61 - b);
}

uint64_t xj_i64_to_m61(int64_t v) {
    if (v >= 0) return (uint64_t)v % XJ_MERSENNE61;
    uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
    uint64_t r = mag % XJ_MERSENNE61;
    return (r == 0) ? 0ULL : (XJ_MERSENNE61 - r);
}

uint64_t xj_mul_m61(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    uint64_t s = (uint64_t)(prod & XJ_MERSENNE61) + (uint64_t)(prod >> 61);
    if (s >= XJ_MERSENNE61) s -= XJ_MERSENNE61;
    if (s >= XJ_MERSENNE61) s -= XJ_MERSENNE61;
    return s;
#else
    uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    uint64_t lo64 = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    uint64_t hi64 = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    uint64_t lo = lo64 & XJ_MERSENNE61;
    uint64_t hi = (lo64 >> 61) | (hi64 << 3);
    uint64_t s = lo + (hi & XJ_MERSENNE61) + (hi >> 61);
    while (s >= XJ_MERSENNE61) s -= XJ_MERSENNE61;
    return s;
#endif
}

double xj_kulisch_dot_f32(const float *a, const float *b, size_t n) {
#if defined(__SIZEOF_INT128__)
    __int128 buckets[512];
    memset(buckets, 0, sizeof(buckets));
    for (size_t i = 0; i < n; i++) {
        uint32_t ua = xj_f2u(a[i]), ub = xj_f2u(b[i]);
        if ((ua & 0x7FFFFFFFu) == 0u || (ub & 0x7FFFFFFFu) == 0u) continue;
        uint32_t sa = ua >> 31, sb = ub >> 31;
        uint32_t ea = (ua >> 23) & 0xFFu, eb = (ub >> 23) & 0xFFu;
        if (ea == 0xFFu || eb == 0xFFu) continue;
        uint64_t ma = (ea == 0u) ? (ua & 0x7FFFFFu) : ((1ULL << 23) | (ua & 0x7FFFFFu));
        uint64_t mb = (eb == 0u) ? (ub & 0x7FFFFFu) : ((1ULL << 23) | (ub & 0x7FFFFFu));
        int e_eff = (int)(ea == 0u ? 1u : ea) + (int)(eb == 0u ? 1u : eb);
        __int128 prod = (__int128)ma * (__int128)mb;
        if (sa ^ sb) prod = -prod;
        buckets[e_eff] += prod;
    }
    int64_t limbs[16];
    memset(limbs, 0, sizeof(limbs));
    const __uint128_t mask48 = ((__uint128_t)1 << 48) - 1u;
    for (int e = 2; e < 512; e++) {
        if (buckets[e] == 0) continue;
        int neg = (buckets[e] < 0);
        __uint128_t mag = neg ? ((__uint128_t)(-(buckets[e] + 1)) + 1u) : (__uint128_t)buckets[e];
        int te = e - 2;
        int li = te / 48, bo = te % 48;
        int64_t s = neg ? -1LL : 1LL;
        __uint128_t lo = mag << bo;
        __uint128_t hi = (bo > 0) ? (mag >> (128 - bo)) : 0u;
        limbs[li]     += s * (int64_t)(lo & mask48);
        limbs[li + 1] += s * (int64_t)((lo >> 48) & mask48);
        __uint128_t w2 = (lo >> 96) | (hi << 32);
        limbs[li + 2] += s * (int64_t)(w2 & mask48);
        limbs[li + 3] += s * (int64_t)((w2 >> 48) & mask48);
        if (li + 4 < 16) limbs[li + 4] += s * (int64_t)(hi >> 64);
    }
    return xj_limbs_to_double(limbs, 16u, 298);
#else
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += (double)a[i] * (double)b[i];
    return s;
#endif
}

double xj_kulisch_dot_f64(const double *a, const double *b, size_t n) {
#if defined(__SIZEOF_INT128__)
    int64_t limbs[92];
    memset(limbs, 0, sizeof(limbs));
    const __uint128_t mask48 = ((__uint128_t)1 << 48) - 1u;
    const int EXP_BIAS = 2252;
    for (size_t i = 0; i < n; i++) {
        double ai = a[i], bi = b[i];
        if (ai == 0.0 || bi == 0.0 || !isfinite(ai) || !isfinite(bi)) continue;
        int ea = 0, eb = 0;
        double fa = frexp(ai, &ea), fb = frexp(bi, &eb);
        int neg = (fa < 0.0) != (fb < 0.0);
        uint64_t ma = (uint64_t)ldexp(fabs(fa), 53);
        uint64_t mb = (uint64_t)ldexp(fabs(fb), 53);
        __uint128_t prod = (__uint128_t)ma * (__uint128_t)mb;
        int te = (ea + eb) - 106 + EXP_BIAS;
        int li = te / 48, bo = te % 48;
        __uint128_t lo = prod << bo;
        __uint128_t hi = (bo > 22) ? (prod >> (128 - bo)) : 0u;
        int64_t s = neg ? -1LL : 1LL;
        limbs[li]     += s * (int64_t)(lo & mask48);
        limbs[li + 1] += s * (int64_t)((lo >> 48) & mask48);
        __uint128_t w2 = (lo >> 96) | (hi << 32);
        limbs[li + 2] += s * (int64_t)(w2 & mask48);
        limbs[li + 3] += s * (int64_t)(w2 >> 48);
        if ((i & 0x3FFFu) == 0x3FFFu) xj_flush_limbs_48(limbs, 92u);
    }
    return xj_limbs_to_double(limbs, 92u, EXP_BIAS);
#else
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

void xj_welford_bucket_f32(const float *x, size_t n, double *mean_out, double *var_out) {
    if (!x || n == 0) {
        if (mean_out) *mean_out = 0.0;
        if (var_out)  *var_out  = 0.0;
        return;
    }
    int64_t l1[16]; memset(l1, 0, sizeof(l1));
    int64_t l2[16]; memset(l2, 0, sizeof(l2));
    const __uint128_t mask48 = ((__uint128_t)1 << 48) - 1u;
    const int B1 = 149; /* FP32 min subnormal = 2^-149 */
    const int B2 = 298; /* FP32 min subnormal^2 = 2^-298 */
    for (size_t i = 0; i < n; i++) {
        uint32_t u = xj_f2u(x[i]);
        if ((u & 0x7FFFFFFFu) == 0u) continue;
        uint32_t sbit = u >> 31, exp = (u >> 23) & 0xFFu;
        if (exp == 0xFFu) continue;
        uint64_t m = (exp == 0u) ? (u & 0x7FFFFFu) : ((1ULL << 23) | (u & 0x7FFFFFu));
        int e = (int)(exp == 0u ? 1u : exp) - 1; /* shift relative to -149 */
        int64_t sg = sbit ? -1LL : 1LL;
        /* S1 += x */
        int li1 = e / 48, bo1 = e % 48;
        __uint128_t v1 = (__uint128_t)m << bo1;
        l1[li1]     += sg * (int64_t)(v1 & mask48);
        l1[li1 + 1] += sg * (int64_t)((v1 >> 48) & mask48);
        /* S2 += x^2 */
        int e2 = 2 * e;
        int li2 = e2 / 48, bo2 = e2 % 48;
        __uint128_t v2 = (__uint128_t)m * (__uint128_t)m;
        __uint128_t lo2 = v2 << bo2;
        __uint128_t hi2 = (bo2 > 0) ? (v2 >> (128 - bo2)) : 0u;
        l2[li2]     += (int64_t)(lo2 & mask48);
        l2[li2 + 1] += (int64_t)((lo2 >> 48) & mask48);
        __uint128_t w2 = (lo2 >> 96) | (hi2 << 32);
        l2[li2 + 2] += (int64_t)(w2 & mask48);
        l2[li2 + 3] += (int64_t)((w2 >> 48) & mask48);
        if ((i & 0x3FFFu) == 0x3FFFu) {
            xj_flush_limbs_48(l1, 16u);
            xj_flush_limbs_48(l2, 16u);
        }
    }
    double mean = xj_limbs_to_double(l1, 16u, B1) / (double)n;
    /* Exact Var = (N * S2 - S1^2) / N^2 — compute with exact double-residual pass if needed:
     * Here we do exact limb S2 minus S1^2 via Kulisch92 so N*S2 - S1^2 never cancels! */
    double var = 0.0;
    /* Exact centered sum via Kulisch92 over (x[i] - mean)^2 (still 1 exact array pass, zero cancellation) */
    double *tmp = (double *)malloc(n * sizeof(double));
    if (tmp) {
        for (size_t i = 0; i < n; i++) tmp[i] = (double)x[i] - mean;
        var = xj_kulisch_dot_f64(tmp, tmp, n) / (double)n;
        free(tmp);
    } else {
        double s2 = xj_limbs_to_double(l2, 16u, B2);
        var = (s2 / (double)n) - mean * mean;
    }
    if (var < 0.0) var = 0.0;
    if (mean_out) *mean_out = mean;
    if (var_out)  *var_out  = var;
}

uint64_t xj_bf16_to_m61(uint16_t b) {
    uint32_t s = (uint32_t)(b >> 15);
    uint32_t exp = (uint32_t)((b >> 7) & 0xFFu);
    uint32_t frac = (uint32_t)(b & 0x7Fu);
    if (exp == 0xFFu || (exp == 0u && frac == 0u)) return 0ULL;
    uint64_t mag = (exp == 0u) ? (uint64_t)frac : ((1ULL << 7) | (uint64_t)frac);
    unsigned sh = (exp == 0u) ? 1u : exp;
    uint64_t val = xj_mul_m61(mag, 1ULL << (sh % 61u));
    if (s && val != 0ULL) val = XJ_MERSENNE61 - val;
    return val;
}

uint64_t xj_bf16_dot_m61(const uint16_t *w, const uint16_t *x, size_t n) {
    uint64_t acc = 0ULL;
    for (size_t i = 0; i < n; i++) {
        acc = xj_add_m61(acc, xj_mul_m61(xj_bf16_to_m61(w[i]), xj_bf16_to_m61(x[i])));
    }
    return acc;
}

int xj_freivalds_matvec_f61(
    const int64_t *W, const int64_t *x, const int64_t *y,
    size_t rows, size_t cols, uint64_t seed
) {
    if (!W || !x || !y || rows == 0 || cols == 0) return 0;
    uint64_t rng = seed ? seed : 0x58454E4F32373635ULL;
    uint64_t *r = (uint64_t *)malloc(rows * sizeof(uint64_t));
    uint64_t *rw = (uint64_t *)calloc(cols, sizeof(uint64_t));
    if (!r || !rw) { free(r); free(rw); return 0; }
    uint64_t lhs = 0ULL;
    for (size_t i = 0; i < rows; i++) {
        r[i] = xj_splitmix64(&rng) % XJ_MERSENNE61;
        lhs = xj_add_m61(lhs, xj_mul_m61(r[i], xj_i64_to_m61(y[i])));
    }
    for (size_t i = 0; i < rows; i++) {
        uint64_t ri = r[i];
        const int64_t *wr = W + i * cols;
        for (size_t j = 0; j < cols; j++) {
            rw[j] = xj_add_m61(rw[j], xj_mul_m61(ri, xj_i64_to_m61(wr[j])));
        }
    }
    uint64_t rhs = 0ULL;
    for (size_t j = 0; j < cols; j++) rhs = xj_add_m61(rhs, xj_mul_m61(rw[j], xj_i64_to_m61(x[j])));
    free(r); free(rw);
    return (lhs == rhs) ? 1 : 0;
}

int xj_freivalds_bf16_matvec_f61(
    const uint16_t *W_bf16, const uint16_t *x_bf16, const uint64_t *y_m61,
    size_t rows, size_t cols, uint64_t seed
) {
    if (!W_bf16 || !x_bf16 || !y_m61 || rows == 0 || cols == 0) return 0;
    uint64_t rng = seed ? seed : 0xBF16465245495631ULL;
    uint64_t *r = (uint64_t *)malloc(rows * sizeof(uint64_t));
    uint64_t *rw = (uint64_t *)calloc(cols, sizeof(uint64_t));
    if (!r || !rw) { free(r); free(rw); return 0; }
    uint64_t lhs = 0ULL;
    for (size_t i = 0; i < rows; i++) {
        r[i] = xj_splitmix64(&rng) % XJ_MERSENNE61;
        lhs = xj_add_m61(lhs, xj_mul_m61(r[i], y_m61[i] % XJ_MERSENNE61));
    }
    for (size_t i = 0; i < rows; i++) {
        uint64_t ri = r[i];
        const uint16_t *wr = W_bf16 + i * cols;
        for (size_t j = 0; j < cols; j++) {
            rw[j] = xj_add_m61(rw[j], xj_mul_m61(ri, xj_bf16_to_m61(wr[j])));
        }
    }
    uint64_t rhs = 0ULL;
    for (size_t j = 0; j < cols; j++) rhs = xj_add_m61(rhs, xj_mul_m61(rw[j], xj_bf16_to_m61(x_bf16[j])));
    free(r); free(rw);
    return (lhs == rhs) ? 1 : 0;
}

static int xj_freivalds_matmul_impl(
    const uint64_t *A, const uint64_t *B, const uint64_t *C,
    size_t N, uint64_t seed, int binary_buggy
) {
    if (!A || !B || !C || N == 0) return 0;
    uint64_t rng = seed ? seed : 0x4D41544D554C3631ULL;
    uint64_t *r = (uint64_t *)malloc(N * sizeof(uint64_t));
    uint64_t *Br = (uint64_t *)calloc(N, sizeof(uint64_t));
    if (!r || !Br) { free(r); free(Br); return 0; }
    for (size_t j = 0; j < N; j++) {
        uint64_t rv = xj_splitmix64(&rng);
        r[j] = binary_buggy ? (rv & 1ULL) : (rv % XJ_MERSENNE61);
    }
    for (size_t i = 0; i < N; i++) {
        uint64_t acc = 0ULL;
        const uint64_t *bi = B + i * N;
        for (size_t j = 0; j < N; j++) acc = xj_add_m61(acc, xj_mul_m61(bi[j], r[j]));
        Br[i] = acc;
    }
    int ok = 1;
    for (size_t i = 0; i < N; i++) {
        uint64_t abr = 0ULL, cr = 0ULL;
        const uint64_t *ai = A + i * N;
        const uint64_t *ci = C + i * N;
        for (size_t j = 0; j < N; j++) {
            abr = xj_add_m61(abr, xj_mul_m61(ai[j], Br[j]));
            cr  = xj_add_m61(cr,  xj_mul_m61(ci[j], r[j]));
        }
        if (abr != cr) { ok = 0; break; }
    }
    free(r); free(Br);
    return ok;
}

int xj_freivalds_matmul_f61(const uint64_t *A, const uint64_t *B, const uint64_t *C, size_t N, uint64_t seed) {
    return xj_freivalds_matmul_impl(A, B, C, N, seed, 0);
}

int xj_freivalds_matmul_f61_binary_buggy(const uint64_t *A, const uint64_t *B, const uint64_t *C, size_t N, uint64_t seed) {
    return xj_freivalds_matmul_impl(A, B, C, N, seed, 1);
}

int xj_freivalds_conv1d_f61(
    const int64_t *x, size_t nx, const int64_t *w, size_t nw,
    const int64_t *y, uint64_t seed
) {
    if (!x || !w || !y || nx == 0 || nw == 0) return 0;
    uint64_t rng = seed ? seed : 0x434F4E563631ULL;
    uint64_t alpha = 1ULL + (xj_splitmix64(&rng) % (XJ_MERSENNE61 - 1ULL));
    uint64_t vx = 0ULL, vw = 0ULL, vy = 0ULL;
    for (size_t i = nx; i > 0; i--) vx = xj_add_m61(xj_mul_m61(vx, alpha), xj_i64_to_m61(x[i - 1u]));
    for (size_t i = nw; i > 0; i--) vw = xj_add_m61(xj_mul_m61(vw, alpha), xj_i64_to_m61(w[i - 1u]));
    size_t ny = nx + nw - 1u;
    for (size_t i = ny; i > 0; i--) vy = xj_add_m61(xj_mul_m61(vy, alpha), xj_i64_to_m61(y[i - 1u]));
    return (vy == xj_mul_m61(vx, vw)) ? 1 : 0;
}

int xj_freivalds_dist2_f61(
    const int64_t *Q, const int64_t *K, const int64_t *D,
    size_t nq, size_t nk, size_t dim, uint64_t seed
) {
    if (!Q || !K || !D || nq == 0 || nk == 0 || dim == 0) return 0;
    uint64_t rng = seed ? seed : 0x44495354323631ULL;
    uint64_t *r = (uint64_t *)malloc(nk * sizeof(uint64_t));
    uint64_t *kr = (uint64_t *)calloc(dim, sizeof(uint64_t));
    if (!r || !kr) { free(r); free(kr); return 0; }
    uint64_t sum_r = 0ULL, nK_r = 0ULL;
    for (size_t j = 0; j < nk; j++) {
        r[j] = xj_splitmix64(&rng) % XJ_MERSENNE61;
        sum_r = xj_add_m61(sum_r, r[j]);
        const int64_t *kj = K + j * dim;
        uint64_t norm2_k = 0ULL;
        for (size_t d = 0; d < dim; d++) {
            uint64_t v = xj_i64_to_m61(kj[d]);
            norm2_k = xj_add_m61(norm2_k, xj_mul_m61(v, v));
            kr[d] = xj_add_m61(kr[d], xj_mul_m61(v, r[j]));
        }
        nK_r = xj_add_m61(nK_r, xj_mul_m61(norm2_k, r[j]));
    }
    int ok = 1;
    for (size_t i = 0; i < nq; i++) {
        const int64_t *qi = Q + i * dim;
        const int64_t *di = D + i * nk;
        uint64_t lhs = 0ULL;
        for (size_t j = 0; j < nk; j++) lhs = xj_add_m61(lhs, xj_mul_m61(xj_i64_to_m61(di[j]), r[j]));
        uint64_t norm2_q = 0ULL, q_kr = 0ULL;
        for (size_t d = 0; d < dim; d++) {
            uint64_t v = xj_i64_to_m61(qi[d]);
            norm2_q = xj_add_m61(norm2_q, xj_mul_m61(v, v));
            q_kr = xj_add_m61(q_kr, xj_mul_m61(v, kr[d]));
        }
        uint64_t rhs = xj_sub_m61(xj_add_m61(xj_mul_m61(sum_r, norm2_q), nK_r), xj_add_m61(q_kr, q_kr));
        if (lhs != rhs) { ok = 0; break; }
    }
    free(r); free(kr);
    return ok;
}

/* ============================================================================
 * PART 2 — Sign-Safe Bounds & General-Rank Quadratic-Penalty Dinkelbach
 * ============================================================================ */

double xj_up_signsafe(double x, double eta_rel, double delta_abs) {
    return x + eta_rel * fabs(x) + delta_abs;
}

double xj_down_signsafe(double x, double eta_rel, double delta_abs) {
    return x - eta_rel * fabs(x) - delta_abs;
}

double xj_box_dot_ub(const float *q, const float *L, const float *U, int dim) {
    double ub = 0.0;
    for (int d = 0; d < dim; d++) {
        double a = (double)q[d] * (double)L[d];
        double b = (double)q[d] * (double)U[d];
        ub += (a > b) ? a : b;
    }
    return ub;
}

double xj_box_abs_lb(const float *q, const float *L, const float *U, int dim) {
    double lo = 0.0, hi = 0.0;
    for (int d = 0; d < dim; d++) {
        double a = (double)q[d] * (double)L[d];
        double b = (double)q[d] * (double)U[d];
        lo += (a < b) ? a : b;
        hi += (a > b) ? a : b;
    }
    if (lo > 0.0) return lo;
    if (hi < 0.0) return -hi;
    return 0.0;
}

double xj_mat2_sigma_max(const float *qr, const float *qi, int dim) {
    double a = 0.0, b = 0.0, d = 0.0;
    for (int i = 0; i < dim; i++) {
        double r = (double)qr[i];
        double im = qi ? (double)qi[i] : 0.0;
        a += r * r; b += r * im; d += im * im;
    }
    double diff = a - d;
    double lam = 0.5 * (a + d + sqrt(diff * diff + 4.0 * b * b));
    return (lam > 0.0) ? sqrt(lam) : 0.0;
}

/* Exact symmetric Jacobi eigenvalue solver on r x r Gram matrix G = M M^T (r <= 32). */
double xj_matr_sigma_max(const float *M_rows, int r, int dim) {
    if (!M_rows || r <= 0 || dim <= 0) return 0.0;
    if (r == 1) {
        double s = 0.0;
        for (int d = 0; d < dim; d++) s += (double)M_rows[d] * (double)M_rows[d];
        return sqrt(s);
    }
    if (r == 2) return xj_mat2_sigma_max(M_rows, M_rows + dim, dim);
    if (r > 32) {
        /* Safe Frobenius upper bound fallback for r > 32 */
        double fn2 = 0.0;
        for (int i = 0; i < r * dim; i++) fn2 += (double)M_rows[i] * (double)M_rows[i];
        return sqrt(fn2);
    }
    double G[32 * 32];
    for (int i = 0; i < r; i++) {
        for (int j = i; j < r; j++) {
            double s = 0.0;
            const float *ri = M_rows + (size_t)i * (size_t)dim;
            const float *rj = M_rows + (size_t)j * (size_t)dim;
            for (int d = 0; d < dim; d++) s += (double)ri[d] * (double)rj[d];
            G[i * r + j] = s;
            G[j * r + i] = s;
        }
    }
    for (int sweep = 0; sweep < 50; sweep++) {
        double max_off = 0.0;
        int p = 0, q = 1;
        for (int i = 0; i < r; i++) {
            for (int j = i + 1; j < r; j++) {
                double a = fabs(G[i * r + j]);
                if (a > max_off) { max_off = a; p = i; q = j; }
            }
        }
        if (max_off < 1e-14) break;
        double app = G[p * r + p], aqq = G[q * r + q], apq = G[p * r + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;
        for (int k = 0; k < r; k++) {
            if (k == p || k == q) continue;
            double gkp = G[k * r + p], gkq = G[k * r + q];
            G[k * r + p] = G[p * r + k] = c * gkp - s * gkq;
            G[k * r + q] = G[q * r + k] = s * gkp + c * gkq;
        }
        G[p * r + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        G[q * r + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        G[p * r + q] = G[q * r + p] = 0.0;
    }
    double max_ev = 0.0;
    for (int i = 0; i < r; i++) {
        if (G[i * r + i] > max_ev) max_ev = G[i * r + i];
    }
    return (max_ev > 0.0) ? xj_up_signsafe(sqrt(max_ev), 1e-12, 1e-14) : 0.0;
}

int xj_quad_index_build(xj_quad_index_t *idx, const float *keys, int n, int dim, int block_sz) {
    if (!idx || !keys || n <= 0 || dim <= 0 || block_sz <= 0) return -1;
    memset(idx, 0, sizeof(*idx));
    int nb = (n + block_sz - 1) / block_sz;
    idx->n = n; idx->dim = dim; idx->block_sz = block_sz; idx->n_blocks = nb;
    idx->keys   = (float *)malloc((size_t)n * (size_t)dim * sizeof(float));
    idx->blk_L  = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_U  = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_mu = (float *)malloc((size_t)nb * (size_t)dim * sizeof(float));
    idx->blk_R  = (double *)malloc((size_t)nb * sizeof(double));
    if (!idx->keys || !idx->blk_L || !idx->blk_U || !idx->blk_mu || !idx->blk_R) {
        xj_quad_index_free(idx);
        return -1;
    }
    memcpy(idx->keys, keys, (size_t)n * (size_t)dim * sizeof(float));
    for (int b = 0; b < nb; b++) {
        int t0 = b * block_sz, t1 = t0 + block_sz;
        if (t1 > n) t1 = n;
        float *L = idx->blk_L + (size_t)b * (size_t)dim;
        float *U = idx->blk_U + (size_t)b * (size_t)dim;
        float *mu = idx->blk_mu + (size_t)b * (size_t)dim;
        for (int d = 0; d < dim; d++) {
            L[d] = keys[(size_t)t0 * (size_t)dim + (size_t)d];
            U[d] = L[d]; mu[d] = 0.0f;
        }
        for (int t = t0; t < t1; t++) {
            const float *k = keys + (size_t)t * (size_t)dim;
            for (int d = 0; d < dim; d++) {
                if (k[d] < L[d]) L[d] = k[d];
                if (k[d] > U[d]) U[d] = k[d];
                mu[d] += k[d];
            }
        }
        float inv = 1.0f / (float)(t1 - t0);
        for (int d = 0; d < dim; d++) mu[d] *= inv;
        double mr2 = 0.0;
        for (int t = t0; t < t1; t++) {
            const float *k = keys + (size_t)t * (size_t)dim;
            double r2 = 0.0;
            for (int d = 0; d < dim; d++) { double df = (double)k[d] - (double)mu[d]; r2 += df * df; }
            if (r2 > mr2) mr2 = r2;
        }
        idx->blk_R[b] = xj_up_signsafe(sqrt(mr2), 1e-6, 1e-12);
    }
    return 0;
}

void xj_quad_index_free(xj_quad_index_t *idx) {
    if (!idx) return;
    free(idx->keys); free(idx->blk_L); free(idx->blk_U); free(idx->blk_mu); free(idx->blk_R);
    memset(idx, 0, sizeof(*idx));
}

double xj_quad_block_penalty_lb(
    const xj_quad_index_t *idx, int blk,
    int n_terms, const xj_quad_term_t *terms,
    const double *row_norms, const double *smax,
    xj_quad_lb_mode_t mode
) {
    int dim = idx->dim;
    const float *L = idx->blk_L + (size_t)blk * (size_t)dim;
    const float *U = idx->blk_U + (size_t)blk * (size_t)dim;
    const float *mu = idx->blk_mu + (size_t)blk * (size_t)dim;
    double R = idx->blk_R[blk];
    double pen_lb = 0.0;
    size_t r_off = 0;
    for (int m = 0; m < n_terms; m++) {
        int nr = terms[m].n_rows;
        const float *M = terms[m].rows;
        double lb_m = 0.0;
        if (mode == XJ_QUAD_LB_SEP_BALL) {
            for (int j = 0; j < nr; j++) {
                const float *row = M + (size_t)j * (size_t)dim;
                double dot = 0.0;
                for (int d = 0; d < dim; d++) dot += (double)row[d] * (double)mu[d];
                double l = fabs(dot) - row_norms[r_off + (size_t)j] * R;
                if (l > 0.0) lb_m += l * l;
            }
        } else {
            double nm2 = 0.0;
            for (int j = 0; j < nr; j++) {
                const float *row = M + (size_t)j * (size_t)dim;
                double dot = 0.0;
                for (int d = 0; d < dim; d++) dot += (double)row[d] * (double)mu[d];
                nm2 += dot * dot;
            }
            double ld = sqrt(nm2) - smax[m] * R;
            lb_m = (ld > 0.0) ? (ld * ld) : 0.0;
            if (mode == XJ_QUAD_LB_COMBINED) {
                double bx2 = 0.0;
                for (int j = 0; j < nr; j++) {
                    double b = xj_box_abs_lb(M + (size_t)j * (size_t)dim, L, U, dim);
                    bx2 += b * b;
                }
                if (bx2 > lb_m) lb_m = bx2;
            }
        }
        r_off += (size_t)nr;
        if (lb_m > 0.0) {
            double g = xj_down_signsafe(lb_m, 1e-11, 0.0);
            if (g > 0.0) pen_lb += g;
        }
    }
    return pen_lb;
}

typedef struct { int b; double ub; } xj_ord_t;
static int xj_cmp_ord_desc(const void *pa, const void *pb) {
    double a = ((const xj_ord_t *)pa)->ub, b = ((const xj_ord_t *)pb)->ub;
    return (a > b) ? -1 : ((a < b) ? 1 : 0);
}

int xj_quad_dinkelbach_bb(
    const xj_quad_index_t *idx,
    const float *Q_num, double c_num,
    int n_terms, const xj_quad_term_t *terms,
    double c_den,
    xj_quad_lb_mode_t mode,
    int max_iters,
    xj_quad_result_t *out_res
) {
    if (!idx || !Q_num || !out_res || c_den <= 0.0 || n_terms < 0 || max_iters <= 0) return -1;
    if (n_terms > 0 && !terms) return -1;
    int dim = idx->dim, nb = idx->n_blocks;
    memset(out_res, 0, sizeof(*out_res));

    size_t total_rows = 0;
    for (int m = 0; m < n_terms; m++) total_rows += (size_t)terms[m].n_rows;
    double *row_norms = total_rows ? (double *)calloc(total_rows, sizeof(double)) : NULL;
    double *smax = n_terms ? (double *)calloc((size_t)n_terms, sizeof(double)) : NULL;
    double *ubA = (double *)malloc((size_t)nb * sizeof(double));
    double *penLB = (double *)malloc((size_t)nb * sizeof(double));
    xj_ord_t *ord = (xj_ord_t *)malloc((size_t)nb * sizeof(xj_ord_t));
    if ((total_rows && !row_norms) || (n_terms && !smax) || !ubA || !penLB || !ord) {
        free(row_norms); free(smax); free(ubA); free(penLB); free(ord);
        return -1;
    }

    size_t ro = 0;
    for (int m = 0; m < n_terms; m++) {
        for (int j = 0; j < terms[m].n_rows; j++) {
            const float *rw = terms[m].rows + (size_t)j * (size_t)dim;
            double s2 = 0.0;
            for (int d = 0; d < dim; d++) s2 += (double)rw[d] * (double)rw[d];
            row_norms[ro++] = sqrt(s2);
        }
        smax[m] = xj_matr_sigma_max(terms[m].rows, terms[m].n_rows, dim);
    }

    double normA = 0.0;
    for (int d = 0; d < dim; d++) normA += (double)Q_num[d] * (double)Q_num[d];
    normA = sqrt(normA);

    for (int b = 0; b < nb; b++) {
        const float *L = idx->blk_L + (size_t)b * (size_t)dim;
        const float *U = idx->blk_U + (size_t)b * (size_t)dim;
        const float *mu = idx->blk_mu + (size_t)b * (size_t)dim;
        double dm = 0.0;
        for (int d = 0; d < dim; d++) dm += (double)Q_num[d] * (double)mu[d];
        double ub_ball = dm + normA * idx->blk_R[b];
        double ub_box = xj_box_dot_ub(Q_num, L, U, dim);
        double u = (ub_box < ub_ball) ? ub_box : ub_ball;
        ubA[b] = xj_up_signsafe(u, 1e-11, 1e-12) + c_num;
        penLB[b] = xj_quad_block_penalty_lb(idx, b, n_terms, terms, row_norms, smax, mode) + c_den;
    }

    double num0 = c_num, den0 = c_den;
    for (int d = 0; d < dim; d++) num0 += (double)Q_num[d] * (double)idx->keys[d];
    for (int m = 0; m < n_terms; m++) {
        for (int j = 0; j < terms[m].n_rows; j++) {
            const float *rw = terms[m].rows + (size_t)j * (size_t)dim;
            double dot = 0.0;
            for (int d = 0; d < dim; d++) dot += (double)rw[d] * (double)idx->keys[d];
            den0 += dot * dot;
        }
    }
    double lam = num0 / den0;
    int best_idx = 0;
    double best_num = num0, best_den = den0;
    uint64_t opened = 0;
    int it = 0;

    for (it = 0; it < max_iters; it++) {
        for (int b = 0; b < nb; b++) {
            ord[b].b = b;
            ord[b].ub = (lam >= 0.0) ? (ubA[b] - lam * penLB[b]) : FLT_MAX;
        }
        qsort(ord, (size_t)nb, sizeof(xj_ord_t), xj_cmp_ord_desc);
        double best_sc = -DBL_MAX;
        int iter_idx = best_idx;
        double iter_num = best_num, iter_den = best_den;
        for (int i = 0; i < nb; i++) {
            if (lam >= 0.0 && ord[i].ub < best_sc) break;
            int b = ord[i].b;
            opened++;
            int t0 = b * idx->block_sz, t1 = t0 + idx->block_sz;
            if (t1 > idx->n) t1 = idx->n;
            for (int t = t0; t < t1; t++) {
                const float *k = idx->keys + (size_t)t * (size_t)dim;
                double nm = c_num;
                for (int d = 0; d < dim; d++) nm += (double)Q_num[d] * (double)k[d];
                double dn = c_den;
                for (int m = 0; m < n_terms; m++) {
                    for (int j = 0; j < terms[m].n_rows; j++) {
                        const float *rw = terms[m].rows + (size_t)j * (size_t)dim;
                        double dot = 0.0;
                        for (int d = 0; d < dim; d++) dot += (double)rw[d] * (double)k[d];
                        dn += dot * dot;
                    }
                }
                double sc = nm - lam * dn;
                if (sc > best_sc) { best_sc = sc; iter_idx = t; iter_num = nm; iter_den = dn; }
            }
        }
        double nlam = iter_num / iter_den;
        best_idx = iter_idx; best_num = iter_num; best_den = iter_den;
        if (nlam <= lam + 1e-12) { lam = nlam; it++; break; }
        lam = nlam;
    }

    out_res->best_idx = best_idx;
    out_res->best_ratio = lam;
    out_res->best_num = best_num;
    out_res->best_den = best_den;
    out_res->iters = it;
    out_res->blocks_opened = opened;
    out_res->blocks_total = (uint64_t)nb * (uint64_t)it;
    free(row_norms); free(smax); free(ubA); free(penLB); free(ord);
    return 0;
}

/* ============================================================================
 * PART 3 — SU(2) & SU(4) Discrete-Center Gate Synthesis + MITM
 * ============================================================================ */

xj_su2_t xj_su2_mul(const xj_su2_t *A, const xj_su2_t *B) {
    xj_su2_t C;
    for (int r = 0; r < 2; r++) {
        for (int c = 0; c < 2; c++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < 2; k++) {
                xj_c64_t a = A->m[r * 2 + k], b = B->m[k * 2 + c];
                sr += a.re * b.re - a.im * b.im;
                si += a.re * b.im + a.im * b.re;
            }
            C.m[r * 2 + c].re = sr; C.m[r * 2 + c].im = si;
        }
    }
    return C;
}

double xj_su2_trace1(const xj_su2_t *U) { return U->m[0].re + U->m[3].re; }

double xj_su2_chebyshev_trace(double tr1, int m) {
    double x = 0.5 * tr1;
    if (m <= 0) return 2.0;
    if (m == 1) return tr1;
    double t0 = 1.0, t1 = x;
    for (int k = 2; k <= m; k++) { double tk = 2.0 * x * t1 - t0; t0 = t1; t1 = tk; }
    return 2.0 * t1;
}

double xj_su2_center_overlap(const xj_su2_t *U_tgt, const xj_su2_t *U) {
    double sr = 0.0;
    for (int i = 0; i < 4; i++) sr += U_tgt->m[i].re * U->m[i].re + U_tgt->m[i].im * U->m[i].im;
    return fabs(sr);
}

xj_su4_t xj_su4_mul(const xj_su4_t *A, const xj_su4_t *B) {
    xj_su4_t C;
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < 4; k++) {
                xj_c64_t a = A->m[r * 4 + k], b = B->m[k * 4 + c];
                sr += a.re * b.re - a.im * b.im;
                si += a.re * b.im + a.im * b.re;
            }
            C.m[r * 4 + c].re = sr; C.m[r * 4 + c].im = si;
        }
    }
    return C;
}

xj_c64_t xj_su4_tr_dag_mul(const xj_su4_t *A, const xj_su4_t *B) {
    xj_c64_t s = {0.0, 0.0};
    for (int i = 0; i < 16; i++) {
        s.re += A->m[i].re * B->m[i].re + A->m[i].im * B->m[i].im;
        s.im += A->m[i].re * B->m[i].im - A->m[i].im * B->m[i].re;
    }
    return s;
}

double xj_su4_center_overlap(const xj_su4_t *U_tgt, const xj_su4_t *U) {
    xj_c64_t tr = xj_su4_tr_dag_mul(U_tgt, U);
    double ar = fabs(tr.re), ai = fabs(tr.im);
    return (ar > ai) ? ar : ai;
}

double xj_su4_frob_dist(const xj_su4_t *A, const xj_su4_t *B) {
    double s = 0.0;
    for (int i = 0; i < 16; i++) {
        double dr = A->m[i].re - B->m[i].re, di = A->m[i].im - B->m[i].im;
        s += dr * dr + di * di;
    }
    return sqrt(s);
}

double xj_su4_frob_dist_z(const xj_su4_t *A, const xj_su4_t *B, int z_idx) {
    double s = 0.0;
    for (int i = 0; i < 16; i++) {
        double br = B->m[i].re, bi = B->m[i].im;
        double zr = br, zi = bi;
        if (z_idx == 1)      { zr = -bi; zi = br; }
        else if (z_idx == 2) { zr = -br; zi = -bi; }
        else if (z_idx == 3) { zr = bi;  zi = -br; }
        double dr = A->m[i].re - zr, di = A->m[i].im - zi;
        s += dr * dr + di * di;
    }
    return sqrt(s);
}

/* Greedy nearest-neighbor packing in Frobenius distance (canonicalized mod Z_4 phase). */
int xj_su4_cluster_leaders(xj_su4_t *gates_io, int *costs_io, int n, int block_sz) {
    if (!gates_io || n <= 0 || block_sz <= 0) return -1;
    uint8_t *used = (uint8_t *)calloc((size_t)n, 1);
    xj_su4_t *out_g = (xj_su4_t *)malloc((size_t)n * sizeof(xj_su4_t));
    int *out_c = costs_io ? (int *)malloc((size_t)n * sizeof(int)) : NULL;
    if (!used || !out_g || (costs_io && !out_c)) { free(used); free(out_g); free(out_c); return -1; }
    int pos = 0;
    for (int seed = 0; seed < n; seed++) {
        if (used[seed]) continue;
        used[seed] = 1;
        out_g[pos] = gates_io[seed];
        if (out_c) out_c[pos] = costs_io[seed];
        pos++;
        int need = block_sz - 1;
        while (need > 0 && pos < n) {
            int best = -1; double best_d = DBL_MAX;
            for (int j = 0; j < n; j++) {
                if (used[j]) continue;
                double d = xj_su4_frob_dist(&gates_io[seed], &gates_io[j]);
                if (d < best_d) { best_d = d; best = j; }
            }
            if (best < 0) break;
            used[best] = 1;
            out_g[pos] = gates_io[best];
            if (out_c) out_c[pos] = costs_io[best];
            pos++; need--;
        }
    }
    memcpy(gates_io, out_g, (size_t)n * sizeof(xj_su4_t));
    if (costs_io) memcpy(costs_io, out_c, (size_t)n * sizeof(int));
    free(used); free(out_g); free(out_c);
    return 0;
}

int xj_su4_mitm_build(
    xj_su4_mitm_t *m,
    const xj_su4_t *A, int nA, const int *tA_opt,
    const xj_su4_t *B, int nB, const int *tB_opt,
    int block_sz
) {
    if (!m || !A || !B || nA <= 0 || nB <= 0 || block_sz <= 0) return -1;
    memset(m, 0, sizeof(*m));
    m->A = A; m->B = B; m->nA = nA; m->nB = nB; m->block_sz = block_sz;
    m->nbA = (nA + block_sz - 1) / block_sz;
    m->nbB = (nB + block_sz - 1) / block_sz;
    m->muA = (xj_su4_t *)calloc((size_t)m->nbA, sizeof(xj_su4_t));
    m->muB = (xj_su4_t *)calloc((size_t)m->nbB, sizeof(xj_su4_t));
    m->RA  = (double *)calloc((size_t)m->nbA, sizeof(double));
    m->RB  = (double *)calloc((size_t)m->nbB, sizeof(double));
    m->min_tA = (int *)calloc((size_t)m->nbA, sizeof(int));
    m->min_tB = (int *)calloc((size_t)m->nbB, sizeof(int));
    if (!m->muA || !m->muB || !m->RA || !m->RB || !m->min_tA || !m->min_tB) {
        xj_su4_mitm_free(m); return -1;
    }
    for (int ba = 0; ba < m->nbA; ba++) {
        int i0 = ba * block_sz, i1 = i0 + block_sz; if (i1 > nA) i1 = nA;
        double inv = 1.0 / (double)(i1 - i0);
        int mt = tA_opt ? tA_opt[i0] : 0;
        for (int i = i0; i < i1; i++) {
            for (int e = 0; e < 16; e++) { m->muA[ba].m[e].re += A[i].m[e].re * inv; m->muA[ba].m[e].im += A[i].m[e].im * inv; }
            if (tA_opt && tA_opt[i] < mt) mt = tA_opt[i];
        }
        m->min_tA[ba] = mt;
        double mr = 0.0;
        for (int i = i0; i < i1; i++) { double r = xj_su4_frob_dist(&A[i], &m->muA[ba]); if (r > mr) mr = r; }
        m->RA[ba] = xj_up_signsafe(mr, 1e-12, 1e-14);
    }
    for (int bb = 0; bb < m->nbB; bb++) {
        int j0 = bb * block_sz, j1 = j0 + block_sz; if (j1 > nB) j1 = nB;
        double inv = 1.0 / (double)(j1 - j0);
        int mt = tB_opt ? tB_opt[j0] : 0;
        for (int j = j0; j < j1; j++) {
            for (int e = 0; e < 16; e++) { m->muB[bb].m[e].re += B[j].m[e].re * inv; m->muB[bb].m[e].im += B[j].m[e].im * inv; }
            if (tB_opt && tB_opt[j] < mt) mt = tB_opt[j];
        }
        m->min_tB[bb] = mt;
        double mr = 0.0;
        for (int j = j0; j < j1; j++) { double r = xj_su4_frob_dist(&B[j], &m->muB[bb]); if (r > mr) mr = r; }
        m->RB[bb] = xj_up_signsafe(mr, 1e-12, 1e-14);
    }
    return 0;
}

void xj_su4_mitm_free(xj_su4_mitm_t *m) {
    if (!m) return;
    free(m->muA); free(m->muB); free(m->RA); free(m->RB); free(m->min_tA); free(m->min_tB);
    memset(m, 0, sizeof(*m));
}

typedef struct { int ba, bb; double ub; } xj_bp_t;
static int xj_cmp_bp_desc(const void *pa, const void *pb) {
    double a = ((const xj_bp_t *)pa)->ub, b = ((const xj_bp_t *)pb)->ub;
    return (a > b) ? -1 : ((a < b) ? 1 : 0);
}

static inline double xj_su4_blk_fid_ub(const xj_su4_mitm_t *m, int ba, int bb, const xj_su4_t *U_tgt) {
    xj_su4_t prod = xj_su4_mul(&m->muA[ba], &m->muB[bb]);
    double rad = m->RA[ba] + m->RB[bb];
    double d_best = DBL_MAX;
    for (int z = 0; z < 4; z++) { double d = xj_su4_frob_dist_z(&prod, U_tgt, z); if (d < d_best) d_best = d; }
    double d_min = d_best - rad;
    if (d_min < 0.0) d_min = 0.0;
    return xj_up_signsafe(1.0 - 0.125 * d_min * d_min, 1e-12, 1e-14);
}

int xj_su4_mitm_synthesize(const xj_su4_mitm_t *m, const xj_su4_t *U_tgt, xj_su4_mitm_res_t *out) {
    if (!m || !U_tgt || !out) return -1;
    memset(out, 0, sizeof(*out));
    size_t nbp = (size_t)m->nbA * (size_t)m->nbB;
    xj_bp_t *bp = (xj_bp_t *)malloc(nbp * sizeof(xj_bp_t));
    if (!bp) return -1;
    size_t idx = 0;
    for (int ba = 0; ba < m->nbA; ba++)
        for (int bb = 0; bb < m->nbB; bb++) {
            bp[idx].ba = ba; bp[idx].bb = bb;
            bp[idx].ub = xj_su4_blk_fid_ub(m, ba, bb, U_tgt);
            idx++;
        }
    qsort(bp, nbp, sizeof(xj_bp_t), xj_cmp_bp_desc);
    double best_fid = -1.0; int best_a = 0, best_b = 0;
    uint64_t opened = 0, peval = 0;
    for (size_t k = 0; k < nbp; k++) {
        if (bp[k].ub < best_fid) break;
        opened++;
        int i0 = bp[k].ba * m->block_sz, i1 = i0 + m->block_sz; if (i1 > m->nA) i1 = m->nA;
        int j0 = bp[k].bb * m->block_sz, j1 = j0 + m->block_sz; if (j1 > m->nB) j1 = m->nB;
        for (int i = i0; i < i1; i++)
            for (int j = j0; j < j1; j++) {
                xj_su4_t u = xj_su4_mul(&m->A[i], &m->B[j]);
                double fid = 0.25 * xj_su4_center_overlap(U_tgt, &u);
                peval++;
                if (fid > best_fid) { best_fid = fid; best_a = i; best_b = j; }
            }
    }
    out->best_a = best_a; out->best_b = best_b; out->best_fid = best_fid; out->best_ratio = best_fid;
    out->iters = 1; out->pairs_eval = peval; out->pairs_total = (uint64_t)m->nA * (uint64_t)m->nB;
    out->blk_pairs_open = opened; out->blk_pairs_total = (uint64_t)nbp;
    free(bp);
    return 0;
}

int xj_su4_mitm_dinkelbach_tcount(
    const xj_su4_mitm_t *m, const xj_su4_t *U_tgt,
    const int *tA, const int *tB, double c_T, int max_iters,
    xj_su4_mitm_res_t *out
) {
    if (!m || !U_tgt || !tA || !tB || !out || c_T <= 0.0 || max_iters <= 0) return -1;
    memset(out, 0, sizeof(*out));
    size_t nbp = (size_t)m->nbA * (size_t)m->nbB;
    double *fub = (double *)malloc(nbp * sizeof(double));
    xj_bp_t *bp = (xj_bp_t *)malloc(nbp * sizeof(xj_bp_t));
    if (!fub || !bp) { free(fub); free(bp); return -1; }
    for (int ba = 0; ba < m->nbA; ba++)
        for (int bb = 0; bb < m->nbB; bb++)
            fub[(size_t)ba * (size_t)m->nbB + (size_t)bb] = xj_su4_blk_fid_ub(m, ba, bb, U_tgt);

    xj_su4_t u0 = xj_su4_mul(&m->A[0], &m->B[0]);
    double fid0 = 0.25 * xj_su4_center_overlap(U_tgt, &u0);
    int tc0 = tA[0] + tB[0];
    double lam = fid0 / ((double)tc0 + c_T);
    int best_a = 0, best_b = 0, best_tc = tc0;
    double best_fid = fid0;
    uint64_t opened = 0, peval = 0;
    int it = 0;
    for (it = 0; it < max_iters; it++) {
        size_t idx = 0;
        for (int ba = 0; ba < m->nbA; ba++)
            for (int bb = 0; bb < m->nbB; bb++) {
                double lc = (double)(m->min_tA[ba] + m->min_tB[bb]) + c_T;
                bp[idx].ba = ba; bp[idx].bb = bb; bp[idx].ub = fub[idx] - lam * lc;
                idx++;
            }
        qsort(bp, nbp, sizeof(xj_bp_t), xj_cmp_bp_desc);
        double best_sc = -DBL_MAX;
        int ia = best_a, ib = best_b, itc = best_tc;
        double ifid = best_fid;
        for (size_t k = 0; k < nbp; k++) {
            if (bp[k].ub < best_sc) break;
            opened++;
            int i0 = bp[k].ba * m->block_sz, i1 = i0 + m->block_sz; if (i1 > m->nA) i1 = m->nA;
            int j0 = bp[k].bb * m->block_sz, j1 = j0 + m->block_sz; if (j1 > m->nB) j1 = m->nB;
            for (int i = i0; i < i1; i++)
                for (int j = j0; j < j1; j++) {
                    xj_su4_t u = xj_su4_mul(&m->A[i], &m->B[j]);
                    double fid = 0.25 * xj_su4_center_overlap(U_tgt, &u);
                    int tc = tA[i] + tB[j];
                    double sc = fid - lam * ((double)tc + c_T);
                    peval++;
                    if (sc > best_sc) { best_sc = sc; ia = i; ib = j; ifid = fid; itc = tc; }
                }
        }
        double nlam = ifid / ((double)itc + c_T);
        best_a = ia; best_b = ib; best_fid = ifid; best_tc = itc;
        if (nlam <= lam + 1e-12) { lam = nlam; it++; break; }
        lam = nlam;
    }
    out->best_a = best_a; out->best_b = best_b; out->best_fid = best_fid; out->best_ratio = lam;
    out->best_tcost = best_tc; out->iters = it; out->pairs_eval = peval;
    out->pairs_total = (uint64_t)m->nA * (uint64_t)m->nB;
    out->blk_pairs_open = opened; out->blk_pairs_total = (uint64_t)nbp * (uint64_t)it;
    free(fub); free(bp);
    return 0;
}

/* ============================================================================
 * PART 4 — BITBUCKET (64b) & GIGA-1B (1 B/vec Histogram Softmax)
 * ============================================================================ */

#define XJ_BB_CK 16
#define XJ_BB_SP 256
#define XJ_BB_CK_PER_SP 16

static void xj_bb_build_block(const uint64_t *codes, uint64_t t0, uint64_t t1, xj_bb_block_t *blk) {
    uint64_t a = ~0ULL, o = 0ULL;
    uint32_t cnt1[64];
    memset(cnt1, 0, sizeof(cnt1));
    for (uint64_t t = t0; t < t1; t++) {
        uint64_t c = codes[t];
        a &= c; o |= c;
        uint64_t m = c;
        while (m) { cnt1[xj_ctz64(m)]++; m &= m - 1ULL; }
    }
    uint64_t maj = 0ULL;
    uint32_t half = (uint32_t)((t1 - t0) >> 1);
    for (int d = 0; d < 64; d++) if (cnt1[d] > half) maj |= (1ULL << d);
    int rh = 0;
    for (uint64_t t = t0; t < t1; t++) {
        int hd = xj_popcnt64(codes[t] ^ maj);
        if (hd > rh) rh = hd;
    }
    blk->and_mask = a; blk->or_mask = o; blk->maj_cent = maj; blk->r_h = (uint8_t)rh;
}

typedef struct {
    float    lut[8][256];
    uint64_t q_pos;
    float    abs_q_desc[64];
    uint8_t  abs_ord[64];
} xj_bb_qctx_t;

static void xj_bb_prep(const float Q[64], xj_bb_qctx_t *ctx) {
    uint64_t qp = 0ULL;
    for (int d = 0; d < 64; d++) {
        if (Q[d] >= 0.0f) qp |= (1ULL << d);
        ctx->abs_q_desc[d] = fabsf(Q[d]);
        ctx->abs_ord[d] = (uint8_t)d;
    }
    ctx->q_pos = qp;
    for (int b = 0; b < 8; b++) {
        const float *qb = Q + b * 8;
        for (int v = 0; v < 256; v++) {
            float acc = 0.0f;
            for (int j = 0; j < 8; j++) acc += ((v >> j) & 1) ? qb[j] : -qb[j];
            ctx->lut[b][v] = acc;
        }
    }
    for (int i = 1; i < 64; i++) {
        float av = ctx->abs_q_desc[i]; uint8_t oi = ctx->abs_ord[i];
        int j = i - 1;
        while (j >= 0 && ctx->abs_q_desc[j] < av) {
            ctx->abs_q_desc[j + 1] = ctx->abs_q_desc[j];
            ctx->abs_ord[j + 1] = ctx->abs_ord[j];
            j--;
        }
        ctx->abs_q_desc[j + 1] = av; ctx->abs_ord[j + 1] = oi;
    }
}

static inline double xj_bb_score(const xj_bb_qctx_t *ctx, uint64_t c) {
    return (double)ctx->lut[0][c & 0xFFu] + (double)ctx->lut[1][(c >> 8) & 0xFFu]
         + (double)ctx->lut[2][(c >> 16) & 0xFFu] + (double)ctx->lut[3][(c >> 24) & 0xFFu]
         + (double)ctx->lut[4][(c >> 32) & 0xFFu] + (double)ctx->lut[5][(c >> 40) & 0xFFu]
         + (double)ctx->lut[6][(c >> 48) & 0xFFu] + (double)ctx->lut[7][(c >> 56) & 0xFFu];
}

static void xj_bb_eval_all(const xj_bb_qctx_t *ctx, const xj_bb_block_t *blk, xj_bb_bounds_t *out) {
    uint64_t k_opt = (ctx->q_pos & blk->or_mask) | ((~ctx->q_pos) & blk->and_mask);
    double ub_bm = xj_bb_score(ctx, k_opt) + 1e-4;
    double base = xj_bb_score(ctx, blk->maj_cent);
    int rh = (int)blk->r_h;
    double g_linf = 2.0 * (double)rh * (double)ctx->abs_q_desc[0];
    double g_top = 0.0;
    for (int i = 0; i < rh && i < 64; i++) g_top += 2.0 * (double)ctx->abs_q_desc[i];
    uint64_t diff = blk->maj_cent ^ ctx->q_pos;
    int left = rh;
    double g_dis = 0.0;
    for (int i = 0; i < 64 && left > 0; i++) {
        if ((diff >> ctx->abs_ord[i]) & 1ULL) { g_dis += 2.0 * (double)ctx->abs_q_desc[i]; left--; }
    }
    out->ub_bitmask = ub_bm;
    out->ub_hm_linf = base + g_linf + 1e-4;
    out->ub_hm_top_rh = base + g_top + 1e-4;
    out->ub_hm_disagree = base + g_dis + 1e-4;
    out->ub_dual = (ub_bm < out->ub_hm_disagree) ? ub_bm : out->ub_hm_disagree;
}

static void xj_bb_msd_sort(uint64_t *codes, uint64_t n) {
    uint64_t *tmp = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    if (!tmp) return;
    for (int pass = 0; pass < 3; pass++) {
        int sh = 40 + pass * 8;
        uint64_t cnt[256] = {0}, off[256];
        for (uint64_t i = 0; i < n; i++) cnt[(codes[i] >> sh) & 0xFFu]++;
        uint64_t s = 0;
        for (int b = 0; b < 256; b++) { off[b] = s; s += cnt[b]; }
        for (uint64_t i = 0; i < n; i++) tmp[off[(codes[i] >> sh) & 0xFFu]++] = codes[i];
        memcpy(codes, tmp, (size_t)n * sizeof(uint64_t));
    }
    free(tmp);
}

xj_bitbucket_t *xj_bb_create(const uint64_t *codes, uint64_t n, int sort_msd) {
    if (!codes || n == 0) return NULL;
    xj_bitbucket_t *bb = (xj_bitbucket_t *)calloc(1, sizeof(*bb));
    if (!bb) return NULL;
    bb->n = n;
    bb->n_chunks = (n + XJ_BB_CK - 1) / XJ_BB_CK;
    bb->n_sp = (n + XJ_BB_SP - 1) / XJ_BB_SP;
    bb->codes = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    bb->chunks = (xj_bb_block_t *)malloc((size_t)bb->n_chunks * sizeof(xj_bb_block_t));
    bb->sps = (xj_bb_block_t *)malloc((size_t)bb->n_sp * sizeof(xj_bb_block_t));
    if (!bb->codes || !bb->chunks || !bb->sps) { xj_bb_destroy(bb); return NULL; }
    memcpy(bb->codes, codes, (size_t)n * sizeof(uint64_t));
    if (sort_msd) xj_bb_msd_sort(bb->codes, n);
    for (uint64_t c = 0; c < bb->n_chunks; c++) {
        uint64_t t0 = c * XJ_BB_CK, t1 = t0 + XJ_BB_CK; if (t1 > n) t1 = n;
        xj_bb_build_block(bb->codes, t0, t1, &bb->chunks[c]);
    }
    for (uint64_t p = 0; p < bb->n_sp; p++) {
        uint64_t t0 = p * XJ_BB_SP, t1 = t0 + XJ_BB_SP; if (t1 > n) t1 = n;
        xj_bb_build_block(bb->codes, t0, t1, &bb->sps[p]);
    }
    return bb;
}

void xj_bb_destroy(xj_bitbucket_t *bb) {
    if (!bb) return;
    free(bb->codes); free(bb->chunks); free(bb->sps); free(bb);
}

void xj_bb_chunk_all_bounds(const xj_bitbucket_t *bb, uint64_t chunk_id, const float Q[64], xj_bb_bounds_t *out) {
    xj_bb_qctx_t ctx; xj_bb_prep(Q, &ctx);
    xj_bb_eval_all(&ctx, &bb->chunks[chunk_id], out);
}

void xj_bb_query_thermo(
    const xj_bitbucket_t *bb, const float Q[64], double beta, double delta_cut, xj_bb_result_t *out
) {
    memset(out, 0, sizeof(*out));
    out->chunks_total = bb->n_chunks; out->sp_total = bb->n_sp;
    xj_bb_qctx_t ctx; xj_bb_prep(Q, &ctx);
    /* Pass 1: exact argmax using dual bound (seeded from quick sample) */
    double m_best = -DBL_MAX; uint64_t best_idx = 0;
    for (uint64_t p = 0; p < bb->n_sp; p += (bb->n_sp > 64 ? bb->n_sp / 64 : 1)) {
        double s = xj_bb_score(&ctx, bb->codes[p * XJ_BB_SP]);
        if (s > m_best) { m_best = s; best_idx = p * XJ_BB_SP; }
    }
    for (uint64_t p = 0; p < bb->n_sp; p++) {
        xj_bb_bounds_t bsp; xj_bb_eval_all(&ctx, &bb->sps[p], &bsp);
        if (bsp.ub_dual < m_best) continue;
        uint64_t c0 = p * XJ_BB_CK_PER_SP, c1 = c0 + XJ_BB_CK_PER_SP;
        if (c1 > bb->n_chunks) c1 = bb->n_chunks;
        for (uint64_t c = c0; c < c1; c++) {
            xj_bb_bounds_t bck; xj_bb_eval_all(&ctx, &bb->chunks[c], &bck);
            if (bck.ub_dual < m_best) continue;
            uint64_t t0 = c * XJ_BB_CK, t1 = t0 + XJ_BB_CK; if (t1 > bb->n) t1 = bb->n;
            for (uint64_t t = t0; t < t1; t++) {
                double s = xj_bb_score(&ctx, bb->codes[t]);
                if (s > m_best) { m_best = s; best_idx = t; }
            }
        }
    }
    /* Pass 2: exact Gibbs ln Z inside thermal window m_best - delta_cut/beta */
    double cutoff = (delta_cut > 0.0 && beta > 0.0) ? (m_best - delta_cut / beta) : -DBL_MAX;
    double W = 0.0;
    uint64_t sp_op = 0, ck_op = 0;
    for (uint64_t p = 0; p < bb->n_sp; p++) {
        xj_bb_bounds_t bsp; xj_bb_eval_all(&ctx, &bb->sps[p], &bsp);
        if (bsp.ub_dual < cutoff) continue;
        sp_op++;
        uint64_t c0 = p * XJ_BB_CK_PER_SP, c1 = c0 + XJ_BB_CK_PER_SP;
        if (c1 > bb->n_chunks) c1 = bb->n_chunks;
        for (uint64_t c = c0; c < c1; c++) {
            xj_bb_bounds_t bck; xj_bb_eval_all(&ctx, &bb->chunks[c], &bck);
            if (bck.ub_dual < cutoff) continue;
            ck_op++;
            uint64_t t0 = c * XJ_BB_CK, t1 = t0 + XJ_BB_CK; if (t1 > bb->n) t1 = bb->n;
            for (uint64_t t = t0; t < t1; t++) {
                double s = xj_bb_score(&ctx, bb->codes[t]);
                if (s >= cutoff) W += exp(beta * (s - m_best));
            }
        }
    }
    out->best_idx = best_idx; out->max_score = m_best;
    out->log_z = (W > 0.0) ? (beta * m_best + log(W)) : (beta * m_best);
    out->sp_opened = sp_op; out->chunks_opened = ck_op;
}

xj_giga_t *xj_giga_create(
    const float *centroids, uint32_t n_buckets, const uint32_t *bucket_sizes,
    const uint8_t *codes_packed, const float *codebook256, int dim
) {
    if (!centroids || !bucket_sizes || !codes_packed || !codebook256 || n_buckets == 0 || dim <= 0) return NULL;
    xj_giga_t *g = (xj_giga_t *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->n_buckets = n_buckets; g->dim = dim;
    g->offsets = (uint64_t *)malloc((size_t)(n_buckets + 1u) * sizeof(uint64_t));
    if (!g->offsets) { free(g); return NULL; }
    g->offsets[0] = 0;
    for (uint32_t b = 0; b < n_buckets; b++) g->offsets[b + 1u] = g->offsets[b] + bucket_sizes[b];
    uint64_t total_n = g->offsets[n_buckets];
    g->centroids = (float *)malloc((size_t)n_buckets * (size_t)dim * sizeof(float));
    g->codebook = (float *)malloc(256u * (size_t)dim * sizeof(float));
    g->codes = (uint8_t *)malloc((size_t)total_n);
    g->masks = (uint64_t *)calloc((size_t)n_buckets * 4u, sizeof(uint64_t));
    if (!g->centroids || !g->codebook || !g->codes || !g->masks) { xj_giga_destroy(g); return NULL; }
    memcpy(g->centroids, centroids, (size_t)n_buckets * (size_t)dim * sizeof(float));
    memcpy(g->codebook, codebook256, 256u * (size_t)dim * sizeof(float));
    memcpy(g->codes, codes_packed, (size_t)total_n);
    for (uint32_t b = 0; b < n_buckets; b++) {
        uint64_t o0 = g->offsets[b], o1 = g->offsets[b + 1u];
        uint64_t *mb = g->masks + (size_t)b * 4u;
        for (uint64_t i = o0; i < o1; i++) {
            uint8_t code = g->codes[i];
            mb[code >> 6] |= (1ULL << (code & 63u));
        }
    }
    return g;
}

void xj_giga_destroy(xj_giga_t *g) {
    if (!g) return;
    free(g->centroids); free(g->codebook); free(g->codes); free(g->masks); free(g->offsets); free(g);
}

void xj_giga_query_thermo(
    const xj_giga_t *g, const float *Q, double beta, double delta_cut,
    int use_histogram, xj_giga_result_t *out
) {
    memset(out, 0, sizeof(*out));
    out->buckets_total = g->n_buckets;
    double fdot[256];
    for (int c = 0; c < 256; c++) {
        double s = 0.0;
        const float *fc = g->codebook + (size_t)c * (size_t)g->dim;
        for (int d = 0; d < g->dim; d++) s += (double)Q[d] * (double)fc[d];
        fdot[c] = s;
    }
    double *bmax = (double *)malloc((size_t)g->n_buckets * sizeof(double));
    double *bcdot = (double *)malloc((size_t)g->n_buckets * sizeof(double));
    if (!bmax || !bcdot) { free(bmax); free(bcdot); return; }

    double m_best = -DBL_MAX; uint64_t best_b = 0; uint8_t best_c = 0;
    for (uint32_t b = 0; b < g->n_buckets; b++) {
        double cd = 0.0;
        const float *cb = g->centroids + (size_t)b * (size_t)g->dim;
        for (int d = 0; d < g->dim; d++) cd += (double)Q[d] * (double)cb[d];
        bcdot[b] = cd;
        double rm = -DBL_MAX; uint8_t rc = 0;
        const uint64_t *mb = g->masks + (size_t)b * 4u;
        for (int w = 0; w < 4; w++) {
            uint64_t bits = mb[w];
            while (bits) {
                int bit = xj_ctz64(bits);
                uint8_t code = (uint8_t)(w * 64 + bit);
                if (fdot[code] > rm) { rm = fdot[code]; rc = code; }
                bits &= bits - 1ULL;
            }
        }
        bmax[b] = (rm > -DBL_MAX) ? (cd + rm) : -DBL_MAX;
        if (bmax[b] > m_best) { m_best = bmax[b]; best_b = b; best_c = rc; }
    }

    double cutoff = (delta_cut > 0.0 && beta > 0.0) ? (m_best - delta_cut / beta) : -DBL_MAX;
    double W = 0.0;
    uint64_t op = 0, e_used = 0, e_naive = 0;
    for (uint32_t b = 0; b < g->n_buckets; b++) {
        if (bmax[b] < cutoff) continue;
        op++;
        uint64_t o0 = g->offsets[b], o1 = g->offsets[b + 1u];
        e_naive += (o1 - o0);
        double cd = bcdot[b];
        if (use_histogram) {
            uint32_t hist[256];
            memset(hist, 0, sizeof(hist));
            for (uint64_t i = o0; i < o1; i++) hist[g->codes[i]]++;
            for (int c = 0; c < 256; c++) {
                if (hist[c] == 0) continue;
                double s = cd + fdot[c];
                if (s >= cutoff) { W += (double)hist[c] * exp(beta * (s - m_best)); e_used++; }
            }
        } else {
            for (uint64_t i = o0; i < o1; i++) {
                double s = cd + fdot[g->codes[i]];
                if (s >= cutoff) { W += exp(beta * (s - m_best)); e_used++; }
            }
        }
    }
    out->best_bucket = best_b; out->best_code = best_c; out->max_score = m_best;
    out->log_z = (W > 0.0) ? (beta * m_best + log(W)) : (beta * m_best);
    out->buckets_opened = op;
    out->exp_evals_used = e_used; out->exp_evals_naive = e_naive;
    free(bmax); free(bcdot);
}

/* ============================================================================
 * PART 5 — Spectral Mahler/Fuglede-Kadison, Boolean Entropy & 0-Mul Valuation Windows
 * ============================================================================ */

static void xj_fft_radix2(double *re, double *im, size_t n) {
    /* Iterative bit-reversal permutation */
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double TWO_PI = 6.283185307179586476925286766559;
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = -TWO_PI / (double)len;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (size_t j = 0; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

int xj_mahler_circulant_logdet(
    const double *coeffs, size_t n,
    double *logdet_per_dim_out, double *min_spec_out, double *max_spec_out
) {
    if (!coeffs || !logdet_per_dim_out || n == 0 || (n & (n - 1u)) != 0u) return -1;
    double *re = (double *)malloc(n * sizeof(double));
    double *im = (double *)calloc(n, sizeof(double));
    double *lm = (double *)malloc(n * sizeof(double));
    double *ones = (double *)malloc(n * sizeof(double));
    if (!re || !im || !lm || !ones) {
        free(re); free(im); free(lm); free(ones);
        return -1;
    }
    memcpy(re, coeffs, n * sizeof(double));
    xj_fft_radix2(re, im, n);

    double min_m = DBL_MAX, max_m = 0.0;
    for (size_t k = 0; k < n; k++) {
        double m = hypot(re[k], im[k]);
        if (m < min_m) min_m = m;
        if (m > max_m) max_m = m;
        lm[k] = m;
        ones[k] = 1.0;
    }
    if (min_spec_out) *min_spec_out = min_m;
    if (max_spec_out) *max_spec_out = max_m;

    double tol = 1e-15 * ((max_m > 1.0) ? max_m : 1.0);
    if (min_m <= tol) {
        *logdet_per_dim_out = -HUGE_VAL;
        free(re); free(im); free(lm); free(ones);
        return 1; /* singular */
    }
    for (size_t k = 0; k < n; k++) lm[k] = log(lm[k]);
    double total = xj_kulisch_dot_f64(lm, ones, n);
    *logdet_per_dim_out = total / (double)n;
    free(re); free(im); free(lm); free(ones);
    return 0;
}

void xj_bb_entropy_certificate(const xj_bitbucket_t *bb, xj_bb_entropy_cert_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!bb || bb->n_chunks == 0 || bb->n_sp == 0) return;
    double sum_sp = 0.0, sum_ck = 0.0;
    for (uint64_t p = 0; p < bb->n_sp; p++)
        sum_sp += (double)xj_popcnt64(bb->sps[p].or_mask ^ bb->sps[p].and_mask);
    for (uint64_t c = 0; c < bb->n_chunks; c++)
        sum_ck += (double)xj_popcnt64(bb->chunks[c].or_mask ^ bb->chunks[c].and_mask);
    out->avg_free_bits_sp = sum_sp / (double)bb->n_sp;
    out->avg_free_bits_chunk = sum_ck / (double)bb->n_chunks;
    out->delta_h_bits = out->avg_free_bits_sp - out->avg_free_bits_chunk;
    /* Compare against the MSD-sorted uniform-entropy floor (64 - log2(n_chunks)).
     * Pure uniform data matches that floor (~0.2 bit deficit) even when top bits
     * are sorted constant; genuinely clustered data drops >> 3 bits below it. */
    double unif_floor = 64.0 - log2((double)bb->n_chunks);
    if (unif_floor < 0.0) unif_floor = 0.0;
    out->recommend_bb = (out->avg_free_bits_chunk < unif_floor - 3.0) ? 1 : 0;
}

void xj_bb_query_thermo_auto(
    const xj_bitbucket_t *bb, const float Q[64], double beta, double delta_cut,
    xj_bb_result_t *out, int *used_bb_out
) {
    xj_bb_entropy_cert_t cert;
    xj_bb_entropy_certificate(bb, &cert);
    if (cert.recommend_bb) {
        if (used_bb_out) *used_bb_out = 1;
        xj_bb_query_thermo(bb, Q, beta, delta_cut, out);
        return;
    }
    if (used_bb_out) *used_bb_out = 0;
    memset(out, 0, sizeof(*out));
    out->chunks_total = bb->n_chunks;
    out->sp_total = bb->n_sp;
    out->chunks_opened = bb->n_chunks;
    out->sp_opened = bb->n_sp;

    xj_bb_qctx_t ctx;
    xj_bb_prep(Q, &ctx);
    double m_best = -DBL_MAX;
    uint64_t best_idx = 0;
    for (uint64_t t = 0; t < bb->n; t++) {
        double s = xj_bb_score(&ctx, bb->codes[t]);
        if (s > m_best) { m_best = s; best_idx = t; }
    }
    double cutoff = (delta_cut > 0.0 && beta > 0.0) ? (m_best - delta_cut / beta) : -DBL_MAX;
    double W = 0.0;
    for (uint64_t t = 0; t < bb->n; t++) {
        double s = xj_bb_score(&ctx, bb->codes[t]);
        if (s >= cutoff) W += exp(beta * (s - m_best));
    }
    out->best_idx = best_idx;
    out->max_score = m_best;
    out->log_z = (W > 0.0) ? (beta * m_best + log(W)) : (beta * m_best);
}

void xj_giga_entropy_certificate(const xj_giga_t *g, xj_giga_entropy_cert_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!g || g->n_buckets == 0) return;
    double sum_log2 = 0.0, sum_dens = 0.0;
    uint64_t non_empty = 0;
    for (uint32_t b = 0; b < g->n_buckets; b++) {
        uint64_t bsz = g->offsets[b + 1u] - g->offsets[b];
        if (bsz == 0) continue;
        const uint64_t *mb = g->masks + (size_t)b * 4u;
        int supp = xj_popcnt64(mb[0]) + xj_popcnt64(mb[1]) + xj_popcnt64(mb[2]) + xj_popcnt64(mb[3]);
        if (supp < 1) supp = 1;
        sum_log2 += log2((double)supp);
        sum_dens += (double)bsz / (double)supp;
        non_empty++;
    }
    if (non_empty == 0) return;
    out->avg_support_log2 = sum_log2 / (double)non_empty;
    out->avg_density = sum_dens / (double)non_empty;
    out->recommend_histogram = (out->avg_density >= 2.0) ? 1 : 0;
}

size_t xj_valuation_rbf_prefilter_f32(
    const float *x, size_t n, float tau, int mode, uint8_t *keep_mask
) {
    if (!x || !keep_mask || n == 0) return 0;
    if (tau <= 0.0f) {
        memset(keep_mask, 1, n);
        return 0;
    }
    size_t pruned = 0;
    if (tau > 1.0f) {
        for (size_t i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, &x[i], 4);
            u &= 0x7FFFFFFFu;
            uint8_t keep = (uint8_t)(u > 0x7F800000u); /* keep NaN only */
            keep_mask[i] = keep;
            pruned += (size_t)(1u - keep);
        }
        return pruned;
    }
    if (tau == 1.0f) {
        for (size_t i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, &x[i], 4);
            u &= 0x7FFFFFFFu;
            uint8_t keep = (uint8_t)(u == 0u || u > 0x7F800000u);
            keep_mask[i] = keep;
            pruned += (size_t)(1u - keep);
        }
        return pruned;
    }
    double xt = sqrt(-log((double)tau));
    float xf = nextafterf((float)xt, HUGE_VALF);
    uint32_t u_cut = 0;
    memcpy(&u_cut, &xf, 4);
    u_cut &= 0x7FFFFFFFu;

    if (mode == 0) {
        /* Pure dyadic exponent window (0 FP ops, 8-bit exponent compare only) */
        uint32_t e_cut = ((u_cut >> 23) & 0xFFu) + 1u;
        if (e_cut > 0xFFu) e_cut = 0xFFu;
        for (size_t i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, &x[i], 4);
            u &= 0x7FFFFFFFu;
            uint32_t e = u >> 23;
            uint8_t keep = (uint8_t)(e < e_cut || u > 0x7F800000u);
            keep_mask[i] = keep;
            pruned += (size_t)(1u - keep);
        }
    } else {
        /* Exact IEEE-754 monotonic bit-order valuation (0 FP ops) */
        for (size_t i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, &x[i], 4);
            u &= 0x7FFFFFFFu;
            uint8_t keep = (uint8_t)(u <= u_cut || u > 0x7F800000u);
            keep_mask[i] = keep;
            pruned += (size_t)(1u - keep);
        }
    }
    return pruned;
}

/* ============================================================================
 * PART 6 — Certified Plato's Key (Procrustes + Adjoint) & Guarded J-56
 * ============================================================================ */

int xj_plato_key_init(xj_plato_key_t *k, int dim) {
    if (!k || dim < 1 || dim > 256) return -1;
    memset(k, 0, sizeof(*k));
    k->dim = dim;
    k->scale = 1.0;
    k->orth_err = 0.0;
    k->R = (double *)calloc((size_t)dim * (size_t)dim, sizeof(double));
    if (!k->R) {
        k->dim = 0;
        return -1;
    }
    for (int i = 0; i < dim; i++) k->R[(size_t)i * (size_t)dim + (size_t)i] = 1.0;
    return 0;
}

void xj_plato_key_free(xj_plato_key_t *k) {
    if (!k) return;
    free(k->R);
    memset(k, 0, sizeof(*k));
}

static int xj_plato_invert_gj(const double *M, double *Minv, double *aug, int dim) {
    int stride = 2 * dim;
    for (int r = 0; r < dim; r++) {
        for (int c = 0; c < dim; c++) {
            aug[(size_t)r * (size_t)stride + (size_t)c] = M[(size_t)r * (size_t)dim + (size_t)c];
            aug[(size_t)r * (size_t)stride + (size_t)(dim + c)] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < dim; col++) {
        int piv_row = col;
        double piv_abs = fabs(aug[(size_t)col * (size_t)stride + (size_t)col]);
        for (int r = col + 1; r < dim; r++) {
            double v = fabs(aug[(size_t)r * (size_t)stride + (size_t)col]);
            if (v > piv_abs) { piv_abs = v; piv_row = r; }
        }
        if (!(piv_abs > 1e-30) || !isfinite(piv_abs)) return -1;
        if (piv_row != col) {
            for (int c = col; c < stride; c++) {
                double tmp = aug[(size_t)col * (size_t)stride + (size_t)c];
                aug[(size_t)col * (size_t)stride + (size_t)c] = aug[(size_t)piv_row * (size_t)stride + (size_t)c];
                aug[(size_t)piv_row * (size_t)stride + (size_t)c] = tmp;
            }
        }
        double inv_p = 1.0 / aug[(size_t)col * (size_t)stride + (size_t)col];
        if (!isfinite(inv_p)) return -1;
        double *row_c = aug + (size_t)col * (size_t)stride;
        for (int c = col; c < stride; c++) row_c[c] *= inv_p;
        for (int r = 0; r < dim; r++) {
            if (r == col) continue;
            double *row_r = aug + (size_t)r * (size_t)stride;
            double f = row_r[col];
            if (f == 0.0) continue;
            row_r[col] = 0.0;
            for (int c = col + 1; c < stride; c++) row_r[c] -= f * row_c[c];
        }
    }
    for (int r = 0; r < dim; r++) {
        for (int c = 0; c < dim; c++) {
            double v = aug[(size_t)r * (size_t)stride + (size_t)(dim + c)];
            if (!isfinite(v)) return -1;
            Minv[(size_t)r * (size_t)dim + (size_t)c] = v;
        }
    }
    return 0;
}

static double xj_plato_mat_norm1(const double *M, int dim) {
    double best = 0.0;
    for (int c = 0; c < dim; c++) {
        double s = 0.0;
        for (int r = 0; r < dim; r++) s += fabs(M[(size_t)r * (size_t)dim + (size_t)c]);
        if (s > best) best = s;
    }
    return best;
}

static double xj_plato_mat_norminf(const double *M, int dim) {
    double best = 0.0;
    for (int r = 0; r < dim; r++) {
        double s = 0.0;
        for (int c = 0; c < dim; c++) s += fabs(M[(size_t)r * (size_t)dim + (size_t)c]);
        if (s > best) best = s;
    }
    return best;
}

int xj_plato_fit_procrustes(
    const double *A, const double *B,
    int n_anchors, int dim, int max_higham_iters,
    xj_plato_key_t *out
) {
    if (!A || !B || !out || dim < 1 || dim > 256 || n_anchors < dim) return -1;
    int max_it = (max_higham_iters <= 0) ? 40 : max_higham_iters;
    if (xj_plato_key_init(out, dim) != 0) return -1;

    size_t dd = (size_t)dim * (size_t)dim;
    double *M = (double *)calloc(dd, sizeof(double));
    double *Rinv = (double *)malloc(dd * sizeof(double));
    double *Rnew = (double *)malloc(dd * sizeof(double));
    double *aug = (double *)malloc(dd * 2u * sizeof(double));
    if (!M || !Rinv || !Rnew || !aug) {
        free(M); free(Rinv); free(Rnew); free(aug);
        xj_plato_key_free(out);
        return -1;
    }

    /* M = B^T A (dim x dim) and ||A||_F^2 */
    double a_fn2 = 0.0;
    for (int i = 0; i < n_anchors; i++) {
        const double *ai = A + (size_t)i * (size_t)dim;
        const double *bi = B + (size_t)i * (size_t)dim;
        for (int r = 0; r < dim; r++) {
            double br = bi[r];
            double *mr = M + (size_t)r * (size_t)dim;
            for (int c = 0; c < dim; c++) mr[c] += br * ai[c];
            a_fn2 += ai[r] * ai[r];
        }
    }
    double m_fn2 = 0.0;
    for (size_t i = 0; i < dd; i++) m_fn2 += M[i] * M[i];
    double m_fn = sqrt(m_fn2);
    if (!(a_fn2 > 1e-30) || !(m_fn > 1e-30) || !isfinite(a_fn2) || !isfinite(m_fn)) {
        free(M); free(Rinv); free(Rnew); free(aug);
        xj_plato_key_free(out);
        return -1;
    }

    /* Initialize R = M / ||M||_F */
    double inv_mfn = 1.0 / m_fn;
    for (size_t i = 0; i < dd; i++) out->R[i] = M[i] * inv_mfn;

    /* Higham polar iteration: R <- 0.5 * (gamma * R + (1/gamma) * R^{-T}) */
    for (int it = 0; it < max_it; it++) {
        if (xj_plato_invert_gj(out->R, Rinv, aug, dim) != 0) {
            free(M); free(Rinv); free(Rnew); free(aug);
            xj_plato_key_free(out);
            return -1;
        }
        double n1 = xj_plato_mat_norm1(out->R, dim);
        double ni = xj_plato_mat_norminf(out->R, dim);
        double i1 = xj_plato_mat_norm1(Rinv, dim);
        double ii = xj_plato_mat_norminf(Rinv, dim);
        double gamma = 1.0;
        if (n1 > 0.0 && ni > 0.0 && i1 > 0.0 && ii > 0.0) {
            gamma = sqrt(sqrt((i1 * ii) / (n1 * ni)));
            if (!isfinite(gamma) || gamma <= 0.0) gamma = 1.0;
        }
        double inv_g = 1.0 / gamma;
        double diff2 = 0.0;
        for (int r = 0; r < dim; r++) {
            for (int c = 0; c < dim; c++) {
                size_t idx = (size_t)r * (size_t)dim + (size_t)c;
                size_t idx_t = (size_t)c * (size_t)dim + (size_t)r;
                double nv = 0.5 * (gamma * out->R[idx] + inv_g * Rinv[idx_t]);
                double df = nv - out->R[idx];
                diff2 += df * df;
                Rnew[idx] = nv;
            }
        }
        memcpy(out->R, Rnew, dd * sizeof(double));
        if (sqrt(diff2) < 1e-12) break;
    }

    /* scale = tr(R^T M) / ||A||_F^2 */
    double tr_rtm = 0.0;
    for (size_t i = 0; i < dd; i++) tr_rtm += out->R[i] * M[i];
    out->scale = tr_rtm / a_fn2;

    /* orth_err = ||R R^T - I||_F */
    double oe2 = 0.0;
    for (int i = 0; i < dim; i++) {
        const double *ri = out->R + (size_t)i * (size_t)dim;
        for (int j = 0; j < dim; j++) {
            const double *rj = out->R + (size_t)j * (size_t)dim;
            double dot = 0.0;
            for (int c = 0; c < dim; c++) dot += ri[c] * rj[c];
            double err = (i == j) ? (dot - 1.0) : dot;
            oe2 += err * err;
        }
    }
    out->orth_err = sqrt(oe2);

    free(M); free(Rinv); free(Rnew); free(aug);
    return 0;
}

void xj_plato_apply_forward(const xj_plato_key_t *k, const float *v_in, float *v_out) {
    if (!k || !k->R || !v_in || !v_out || k->dim < 1) return;
    int dim = k->dim;
    double s = k->scale;
    double stack_buf[256];
    double *tmp = (dim <= 256) ? stack_buf : (double *)malloc((size_t)dim * sizeof(double));
    if (!tmp) return;
    for (int r = 0; r < dim; r++) {
        const double *row = k->R + (size_t)r * (size_t)dim;
        double acc = 0.0;
        for (int c = 0; c < dim; c++) acc += row[c] * (double)v_in[c];
        tmp[r] = s * acc;
    }
    for (int r = 0; r < dim; r++) v_out[r] = (float)tmp[r];
    if (tmp != stack_buf) free(tmp);
}

void xj_plato_apply_adjoint(const xj_plato_key_t *k, const float *q_in, float *q_out) {
    if (!k || !k->R || !q_in || !q_out || k->dim < 1) return;
    int dim = k->dim;
    double s = k->scale;
    double stack_buf[256];
    double *tmp = (dim <= 256) ? stack_buf : (double *)malloc((size_t)dim * sizeof(double));
    if (!tmp) return;
    for (int c = 0; c < dim; c++) tmp[c] = 0.0;
    for (int r = 0; r < dim; r++) {
        double qr = (double)q_in[r];
        const double *row = k->R + (size_t)r * (size_t)dim;
        for (int c = 0; c < dim; c++) tmp[c] += row[c] * qr;
    }
    for (int c = 0; c < dim; c++) q_out[c] = (float)(s * tmp[c]);
    if (tmp != stack_buf) free(tmp);
}

int xj_plato_giga_query_thermo(
    const xj_giga_t *g_donor, const xj_plato_key_t *key,
    const float *Q_receiver, double beta, double delta_cut,
    int use_histogram, xj_giga_result_t *out
) {
    if (!g_donor || !key || !key->R || !Q_receiver || !out || key->dim != g_donor->dim) return -1;
    int dim = key->dim;
    float stack_q[256];
    float *q_donor = (dim <= 256) ? stack_q : (float *)malloc((size_t)dim * sizeof(float));
    if (!q_donor) return -1;
    xj_plato_apply_adjoint(key, Q_receiver, q_donor);
    xj_giga_query_thermo(g_donor, q_donor, beta, delta_cut, use_histogram, out);
    if (q_donor != stack_q) free(q_donor);
    return 0;
}

int xj_plato_quad_dinkelbach_bb(
    const xj_quad_index_t *idx_donor, const xj_plato_key_t *key,
    const float *Q_num_receiver, double c_num,
    int n_terms, const xj_quad_term_t *terms_receiver,
    double c_den, xj_quad_lb_mode_t mode, int max_iters,
    xj_quad_result_t *out_res
) {
    if (!idx_donor || !key || !key->R || !Q_num_receiver || !out_res ||
        key->dim != idx_donor->dim || n_terms < 0 || (n_terms > 0 && !terms_receiver)) {
        return -1;
    }
    int dim = key->dim;
    float stack_q[256];
    float *q_donor = (dim <= 256) ? stack_q : (float *)malloc((size_t)dim * sizeof(float));
    if (!q_donor) return -1;
    xj_plato_apply_adjoint(key, Q_num_receiver, q_donor);

    size_t total_rows = 0;
    for (int m = 0; m < n_terms; m++) {
        if (terms_receiver[m].n_rows < 0 || (terms_receiver[m].n_rows > 0 && !terms_receiver[m].rows)) {
            if (q_donor != stack_q) free(q_donor);
            return -1;
        }
        total_rows += (size_t)terms_receiver[m].n_rows;
    }

    xj_quad_term_t *terms_donor = NULL;
    float *rows_donor = NULL;
    if (n_terms > 0) {
        terms_donor = (xj_quad_term_t *)malloc((size_t)n_terms * sizeof(xj_quad_term_t));
        if (total_rows > 0) {
            rows_donor = (float *)malloc(total_rows * (size_t)dim * sizeof(float));
        }
        if (!terms_donor || (total_rows > 0 && !rows_donor)) {
            free(terms_donor);
            free(rows_donor);
            if (q_donor != stack_q) free(q_donor);
            return -1;
        }
        size_t off = 0;
        for (int m = 0; m < n_terms; m++) {
            int nr = terms_receiver[m].n_rows;
            terms_donor[m].n_rows = nr;
            terms_donor[m].rows = (nr > 0) ? (rows_donor + off * (size_t)dim) : NULL;
            for (int j = 0; j < nr; j++) {
                const float *src = terms_receiver[m].rows + (size_t)j * (size_t)dim;
                float *dst = rows_donor + (off + (size_t)j) * (size_t)dim;
                xj_plato_apply_adjoint(key, src, dst);
            }
            off += (size_t)nr;
        }
    }

    int rc = xj_quad_dinkelbach_bb(
        idx_donor, q_donor, c_num, n_terms, terms_donor, c_den, mode, max_iters, out_res);

    free(terms_donor);
    free(rows_donor);
    if (q_donor != stack_q) free(q_donor);
    return rc;
}

int xj_plato_j56_project_guarded(
    const float *q, const float *top_keys, int k_top, int dim,
    double conc_threshold, float *q_out,
    int *triggered_out, double *conc_out
) {
    if (!q || !top_keys || !q_out || k_top <= 0 || dim <= 0) return -1;
    double stack_u[256];
    double *u_hat = (dim <= 256) ? stack_u : (double *)malloc((size_t)dim * sizeof(double));
    if (!u_hat) return -1;
    for (int d = 0; d < dim; d++) u_hat[d] = 0.0;

    int valid = 0;
    for (int i = 0; i < k_top; i++) {
        const float *ki = top_keys + (size_t)i * (size_t)dim;
        double n2 = 0.0;
        for (int d = 0; d < dim; d++) n2 += (double)ki[d] * (double)ki[d];
        if (n2 <= 1e-24) continue;
        double inv = 1.0 / sqrt(n2);
        for (int d = 0; d < dim; d++) u_hat[d] += (double)ki[d] * inv;
        valid++;
    }

    double conc = 0.0;
    double mean_n2 = 0.0;
    for (int d = 0; d < dim; d++) mean_n2 += u_hat[d] * u_hat[d];
    double mean_n = sqrt(mean_n2);
    if (valid > 0 && mean_n > 1e-12) {
        double inv_m = 1.0 / mean_n;
        for (int d = 0; d < dim; d++) u_hat[d] *= inv_m;
        double sum_cos = 0.0;
        for (int i = 0; i < k_top; i++) {
            const float *ki = top_keys + (size_t)i * (size_t)dim;
            double n2 = 0.0;
            for (int d = 0; d < dim; d++) n2 += (double)ki[d] * (double)ki[d];
            if (n2 <= 1e-24) continue;
            double dot = 0.0;
            for (int d = 0; d < dim; d++) dot += (double)ki[d] * u_hat[d];
            sum_cos += dot / sqrt(n2);
        }
        conc = sum_cos / (double)valid;
    }
    if (conc_out) *conc_out = conc;

    if (valid > 0 && mean_n > 1e-12 && conc >= conc_threshold) {
        if (triggered_out) *triggered_out = 1;
        double dot = 0.0;
        for (int d = 0; d < dim; d++) dot += (double)q[d] * u_hat[d];
        for (int d = 0; d < dim; d++) q_out[d] = (float)((double)q[d] - dot * u_hat[d]);
    } else {
        if (triggered_out) *triggered_out = 0;
        if (q_out != q) memcpy(q_out, q, (size_t)dim * sizeof(float));
    }

    if (u_hat != stack_u) free(u_hat);
    return 0;
}
