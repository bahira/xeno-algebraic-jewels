/*
 * bench_kulisch_mt_parity.c — Must-Have #5: Kulisch92 0-ULP Multi-Thread & Permutation Invariance
 *
 * Strictly measured C99/gnu11 benchmark linking src/xeno_jewels.c (MIT License).
 * Evaluates xj_kulisch_dot_f64 and xj_kulisch_dot_f32 vs naive FP64/FP32 across:
 *   - 1T forward
 *   - 1T reverse
 *   - 8 random Fisher-Yates permutations
 *   - Simulated 4T & 8T chunked parallel reductions:
 *       (a) naive partial-double reduction (naive FP64 / FP32)
 *       (b) chunk-local xj_kulisch_dot rounded to double before final sum (honest boundary test!)
 *       (c) exact 92-limb superaccumulator parallel merge (true MT Kulisch92)
 *   - Real-shaped d=896 (Qwen2.5-0.5B hidden size) dot products with 1e6 outlier channels
 *
 * Outputs JSON to results/kulisch_mt_parity.json (or argv[1] if passed).
 */
#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng = 0x5EED202612280005ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double ru01(void) {
    return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
}
static uint64_t d2u(double d) {
    uint64_t u;
    memcpy(&u, &d, 8);
    return u;
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

/* IEEE-754 ordered-magnitude distance in ULPs (handles +/-0 cleanly). */
static uint64_t ulp_diff_f64(double a, double b) {
    if (a == b) return 0ULL;
    if (isnan(a) || isnan(b)) return UINT64_MAX;
    uint64_t ua = d2u(a), ub = d2u(b);
    int64_t ia = (ua >> 63) ? -(int64_t)(ua & 0x7FFFFFFFFFFFFFFFULL) : (int64_t)ua;
    int64_t ib = (ub >> 63) ? -(int64_t)(ub & 0x7FFFFFFFFFFFFFFFULL) : (int64_t)ub;
    uint64_t d = (ia >= ib) ? (uint64_t)(ia - ib) : (uint64_t)(ib - ia);
    return d;
}

/* ============================================================================
 * Reference 92-limb exact superaccumulator for true MT chunk-and-merge parity.
 * Mirrors src/xeno_jewels.c base-2^48 representation so 4T/8T threads accumulate
 * into thread-local limbs[92] and merge by exact integer addition before a
 * single final rounding to IEEE-754 double.
 * ============================================================================ */
#define MT_LIMBS 92
#define MT_BIAS 2252

static inline int64_t mt_floor_div_48(int64_t v) {
    if (v >= 0) return v / (1LL << 48);
    uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
    uint64_t q = (mag - 1ULL) >> 48;
    return -((int64_t)q + 1LL);
}

static void mt_flush_limbs(int64_t limbs[MT_LIMBS]) {
    const int64_t mask = (1LL << 48) - 1LL;
    for (int k = 0; k + 1 < MT_LIMBS; k++) {
        int64_t carry = mt_floor_div_48(limbs[k]);
        limbs[k] &= mask;
        limbs[k + 1] += carry;
    }
}

static void mt_add_exact_prod_f64(int64_t limbs[MT_LIMBS], double ai, double bi) {
#if defined(__SIZEOF_INT128__)
    if (ai == 0.0 || bi == 0.0 || !isfinite(ai) || !isfinite(bi)) return;
    int ea = 0, eb = 0;
    double fa = frexp(ai, &ea), fb = frexp(bi, &eb);
    int neg = (fa < 0.0) != (fb < 0.0);
    uint64_t ma = (uint64_t)ldexp(fabs(fa), 53);
    uint64_t mb = (uint64_t)ldexp(fabs(fb), 53);
    __uint128_t prod = (__uint128_t)ma * (__uint128_t)mb;
    int te = (ea + eb) - 106 + MT_BIAS;
    if (te < 0 || te > (MT_LIMBS * 48 - 160)) return;
    int li = te / 48, bo = te % 48;
    const __uint128_t mask48 = ((__uint128_t)1 << 48) - 1u;
    __uint128_t lo = prod << bo;
    __uint128_t hi = (bo > 22) ? (prod >> (128 - bo)) : 0u;
    int64_t s = neg ? -1LL : 1LL;
    limbs[li]     += s * (int64_t)(lo & mask48);
    limbs[li + 1] += s * (int64_t)((lo >> 48) & mask48);
    __uint128_t w2 = (lo >> 96) | (hi << 32);
    limbs[li + 2] += s * (int64_t)(w2 & mask48);
    limbs[li + 3] += s * (int64_t)(w2 >> 48);
#else
    (void)limbs; (void)ai; (void)bi;
#endif
}

static double mt_limbs_to_double(int64_t limbs[MT_LIMBS]) {
    mt_flush_limbs(limbs);
    int top = MT_LIMBS - 1;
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
            if (limbs[k] != 0) total += ldexp((double)limbs[k], k * 48 - MT_BIAS);
        }
        return -total;
    }
    for (int k = top; k >= 0; k--) {
        if (limbs[k] != 0) total += ldexp((double)limbs[k], k * 48 - MT_BIAS);
    }
    return total;
}

static double kulisch_mt_chunked_f64(const double *a, const double *b, size_t n, int n_threads) {
    int64_t global_limbs[MT_LIMBS];
    memset(global_limbs, 0, sizeof(global_limbs));
    int64_t *local = (int64_t *)calloc((size_t)n_threads * MT_LIMBS, sizeof(int64_t));
    for (int t = 0; t < n_threads; t++) {
        size_t s = (n * (size_t)t) / (size_t)n_threads;
        size_t e = (n * (size_t)(t + 1)) / (size_t)n_threads;
        int64_t *L = local + (size_t)t * MT_LIMBS;
        size_t count = 0;
        for (size_t i = s; i < e; i++) {
            mt_add_exact_prod_f64(L, a[i], b[i]);
            if ((++count & 16383u) == 0u) mt_flush_limbs(L);
        }
        mt_flush_limbs(L);
    }
    for (int t = 0; t < n_threads; t++) {
        const int64_t *L = local + (size_t)t * MT_LIMBS;
        for (int k = 0; k < MT_LIMBS; k++) global_limbs[k] += L[k];
    }
    free(local);
    return mt_limbs_to_double(global_limbs);
}

static double naive_dot_f64(const double *a, const double *b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static double naive_dot_chunked_f64(const double *a, const double *b, size_t n, int n_threads) {
    double total = 0.0;
    for (int t = 0; t < n_threads; t++) {
        size_t s = (n * (size_t)t) / (size_t)n_threads;
        size_t e = (n * (size_t)(t + 1)) / (size_t)n_threads;
        double part = 0.0;
        for (size_t i = s; i < e; i++) part += a[i] * b[i];
        total += part;
    }
    return total;
}

static double kulisch_rounded_chunks_f64(const double *a, const double *b, size_t n, int n_threads) {
    double total = 0.0;
    for (int t = 0; t < n_threads; t++) {
        size_t s = (n * (size_t)t) / (size_t)n_threads;
        size_t e = (n * (size_t)(t + 1)) / (size_t)n_threads;
        total += xj_kulisch_dot_f64(a + s, b + s, e - s);
    }
    return total;
}

static double naive_dot_f32_as_f64(const float *a, const float *b, size_t n) {
    float s = 0.0f;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return (double)s;
}

static double naive_dot_chunked_f32(const float *a, const float *b, size_t n, int n_threads) {
    float total = 0.0f;
    for (int t = 0; t < n_threads; t++) {
        size_t s = (n * (size_t)t) / (size_t)n_threads;
        size_t e = (n * (size_t)(t + 1)) / (size_t)n_threads;
        float part = 0.0f;
        for (size_t i = s; i < e; i++) part += a[i] * b[i];
        total += part;
    }
    return (double)total;
}

static double kulisch_mt_chunked_f32(const float *a, const float *b, size_t n, int n_threads) {
    int64_t global_limbs[MT_LIMBS];
    memset(global_limbs, 0, sizeof(global_limbs));
    int64_t *local = (int64_t *)calloc((size_t)n_threads * MT_LIMBS, sizeof(int64_t));
    for (int t = 0; t < n_threads; t++) {
        size_t s = (n * (size_t)t) / (size_t)n_threads;
        size_t e = (n * (size_t)(t + 1)) / (size_t)n_threads;
        int64_t *L = local + (size_t)t * MT_LIMBS;
        size_t count = 0;
        for (size_t i = s; i < e; i++) {
            mt_add_exact_prod_f64(L, (double)a[i], (double)b[i]);
            if ((++count & 16383u) == 0u) mt_flush_limbs(L);
        }
        mt_flush_limbs(L);
    }
    for (int t = 0; t < n_threads; t++) {
        const int64_t *L = local + (size_t)t * MT_LIMBS;
        for (int k = 0; k < MT_LIMBS; k++) global_limbs[k] += L[k];
    }
    free(local);
    return mt_limbs_to_double(global_limbs);
}

static void shuffle_pairs_f64(double *a, double *b, size_t n) {
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = (size_t)(next_u64() % (i + 1));
        double ta = a[i]; a[i] = a[j]; a[j] = ta;
        double tb = b[i]; b[i] = b[j]; b[j] = tb;
    }
}

static void shuffle_pairs_f32(float *a, float *b, size_t n) {
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = (size_t)(next_u64() % (i + 1));
        float ta = a[i]; a[i] = a[j]; a[j] = ta;
        float tb = b[i]; b[i] = b[j]; b[j] = tb;
    }
}

static int count_unique_u64(const uint64_t *vals, int n) {
    int uniq = 0;
    for (int i = 0; i < n; i++) {
        int seen = 0;
        for (int j = 0; j < i; j++) {
            if (vals[j] == vals[i]) { seen = 1; break; }
        }
        if (!seen) uniq++;
    }
    return uniq;
}

static uint64_t max_ulp_spread(const double *vals, int n) {
    uint64_t mx = 0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            uint64_t d = ulp_diff_f64(vals[i], vals[j]);
            if (d > mx) mx = d;
        }
    }
    return mx;
}

static double max_abs_err(const double *vals, int n, double truth) {
    double mx = 0.0;
    for (int i = 0; i < n; i++) {
        double e = fabs(vals[i] - truth);
        if (e > mx) mx = e;
    }
    return mx;
}

typedef struct {
    const char *name;
    size_t n;
    double exact_sum;
    double cond_num;
    double kulisch_ref;
    uint64_t kulisch_ref_hex;
    int kulisch_unique_hex;        /* across 12 schedules (fwd, rev, 8 perms, 4T-limb, 8T-limb) */
    uint64_t kulisch_max_ulp_diff;
    double kulisch_max_abs_err;
    int kulisch_api_perm_unique_hex; /* strictly xj_kulisch_dot across fwd/rev/8 perms (10 orders) */
    int kulisch_rounded_chunk_unique_hex; /* honest check: rounding chunks before final add */
    double kulisch_rounded_chunk_max_abs_err;
    int naive_unique_hex;
    uint64_t naive_max_ulp_diff;
    double naive_max_abs_err;
    double naive_fwd_val;
    double naive_rev_val;
    double naive_4t_val;
    double naive_8t_val;
    double kulisch_ms_per_call;
    double naive_ms_per_call;
} parity_case_t;

static parity_case_t run_f64_case(
    const char *name, const double *a0, const double *b0, size_t n, double exact_sum)
{
    parity_case_t r;
    memset(&r, 0, sizeof(r));
    r.name = name;
    r.n = n;
    r.exact_sum = exact_sum;

    /* Compute condition number via exact magnitude sum (no overflow issues at 1e20) */
    long double abssum = 0.0L;
    for (size_t i = 0; i < n; i++) abssum += fabsl((long double)a0[i] * (long double)b0[i]);
    r.cond_num = (double)(abssum / (exact_sum != 0.0 ? fabsl((long double)exact_sum) : 1.0L));

    double *a = (double *)malloc(n * sizeof(double));
    double *b = (double *)malloc(n * sizeof(double));

    double k_vals[12], n_vals[12], k_rc_vals[4];
    uint64_t k_hex[12], n_hex[12], k_rc_hex[4];
    int idx = 0;

    /* 0: 1T forward */
    memcpy(a, a0, n * sizeof(double));
    memcpy(b, b0, n * sizeof(double));
    double t0 = now_ms();
    k_vals[idx] = xj_kulisch_dot_f64(a, b, n);
    r.kulisch_ms_per_call = now_ms() - t0;
    t0 = now_ms();
    n_vals[idx] = naive_dot_f64(a, b, n);
    r.naive_ms_per_call = now_ms() - t0;
    k_hex[idx] = d2u(k_vals[idx]);
    n_hex[idx] = d2u(n_vals[idx]);
    r.naive_fwd_val = n_vals[idx];
    idx++;

    /* 1: 1T reverse */
    for (size_t i = 0; i < n; i++) { a[i] = a0[n - 1 - i]; b[i] = b0[n - 1 - i]; }
    k_vals[idx] = xj_kulisch_dot_f64(a, b, n);
    n_vals[idx] = naive_dot_f64(a, b, n);
    k_hex[idx] = d2u(k_vals[idx]);
    n_hex[idx] = d2u(n_vals[idx]);
    r.naive_rev_val = n_vals[idx];
    idx++;

    /* 2..9: 8 random Fisher-Yates permutations */
    for (int p = 0; p < 8; p++) {
        memcpy(a, a0, n * sizeof(double));
        memcpy(b, b0, n * sizeof(double));
        shuffle_pairs_f64(a, b, n);
        k_vals[idx] = xj_kulisch_dot_f64(a, b, n);
        n_vals[idx] = naive_dot_f64(a, b, n);
        k_hex[idx] = d2u(k_vals[idx]);
        n_hex[idx] = d2u(n_vals[idx]);
        if (p == 0) {
            /* Also evaluate chunked reductions on a shuffled copy where pairs split across threads! */
            k_rc_vals[0] = kulisch_rounded_chunks_f64(a, b, n, 4);
            k_rc_vals[1] = kulisch_rounded_chunks_f64(a, b, n, 8);
            k_rc_hex[0] = d2u(k_rc_vals[0]);
            k_rc_hex[1] = d2u(k_rc_vals[1]);
            k_vals[10] = kulisch_mt_chunked_f64(a, b, n, 4);
            k_vals[11] = kulisch_mt_chunked_f64(a, b, n, 8);
            n_vals[10] = naive_dot_chunked_f64(a, b, n, 4);
            n_vals[11] = naive_dot_chunked_f64(a, b, n, 8);
            k_hex[10] = d2u(k_vals[10]);
            k_hex[11] = d2u(k_vals[11]);
            n_hex[10] = d2u(n_vals[10]);
            n_hex[11] = d2u(n_vals[11]);
            r.naive_4t_val = n_vals[10];
            r.naive_8t_val = n_vals[11];
        }
        idx++;
    }

    /* Forward chunk-rounded check (pairs contiguous unless split at boundary) */
    k_rc_vals[2] = kulisch_rounded_chunks_f64(a0, b0, n, 4);
    k_rc_vals[3] = kulisch_rounded_chunks_f64(a0, b0, n, 8);
    k_rc_hex[2] = d2u(k_rc_vals[2]);
    k_rc_hex[3] = d2u(k_rc_vals[3]);

    r.kulisch_ref = k_vals[0];
    r.kulisch_ref_hex = k_hex[0];
    r.kulisch_api_perm_unique_hex = count_unique_u64(k_hex, 10);
    r.kulisch_unique_hex = count_unique_u64(k_hex, 12);
    r.kulisch_max_ulp_diff = max_ulp_spread(k_vals, 12);
    r.kulisch_max_abs_err = max_abs_err(k_vals, 12, exact_sum);
    r.kulisch_rounded_chunk_unique_hex = count_unique_u64(k_rc_hex, 4);
    r.kulisch_rounded_chunk_max_abs_err = max_abs_err(k_rc_vals, 4, exact_sum);
    r.naive_unique_hex = count_unique_u64(n_hex, 12);
    r.naive_max_ulp_diff = max_ulp_spread(n_vals, 12);
    r.naive_max_abs_err = max_abs_err(n_vals, 12, exact_sum);

    free(a);
    free(b);
    return r;
}

static parity_case_t run_f32_case(
    const char *name, const float *a0, const float *b0, size_t n, double exact_sum)
{
    parity_case_t r;
    memset(&r, 0, sizeof(r));
    r.name = name;
    r.n = n;
    r.exact_sum = exact_sum;

    long double abssum = 0.0L;
    for (size_t i = 0; i < n; i++) abssum += fabsl((long double)a0[i] * (long double)b0[i]);
    r.cond_num = (double)(abssum / (exact_sum != 0.0 ? fabsl((long double)exact_sum) : 1.0L));

    float *a = (float *)malloc(n * sizeof(float));
    float *b = (float *)malloc(n * sizeof(float));

    double k_vals[12], n_vals[12];
    uint64_t k_hex[12], n_hex[12];
    int idx = 0;

    memcpy(a, a0, n * sizeof(float));
    memcpy(b, b0, n * sizeof(float));
    double t0 = now_ms();
    k_vals[idx] = xj_kulisch_dot_f32(a, b, n);
    r.kulisch_ms_per_call = now_ms() - t0;
    t0 = now_ms();
    n_vals[idx] = naive_dot_f32_as_f64(a, b, n);
    r.naive_ms_per_call = now_ms() - t0;
    k_hex[idx] = d2u(k_vals[idx]);
    n_hex[idx] = d2u(n_vals[idx]);
    r.naive_fwd_val = n_vals[idx];
    idx++;

    for (size_t i = 0; i < n; i++) { a[i] = a0[n - 1 - i]; b[i] = b0[n - 1 - i]; }
    k_vals[idx] = xj_kulisch_dot_f32(a, b, n);
    n_vals[idx] = naive_dot_f32_as_f64(a, b, n);
    k_hex[idx] = d2u(k_vals[idx]);
    n_hex[idx] = d2u(n_vals[idx]);
    r.naive_rev_val = n_vals[idx];
    idx++;

    for (int p = 0; p < 8; p++) {
        memcpy(a, a0, n * sizeof(float));
        memcpy(b, b0, n * sizeof(float));
        shuffle_pairs_f32(a, b, n);
        k_vals[idx] = xj_kulisch_dot_f32(a, b, n);
        n_vals[idx] = naive_dot_f32_as_f64(a, b, n);
        k_hex[idx] = d2u(k_vals[idx]);
        n_hex[idx] = d2u(n_vals[idx]);
        if (p == 0) {
            k_vals[10] = kulisch_mt_chunked_f32(a, b, n, 4);
            k_vals[11] = kulisch_mt_chunked_f32(a, b, n, 8);
            n_vals[10] = naive_dot_chunked_f32(a, b, n, 4);
            n_vals[11] = naive_dot_chunked_f32(a, b, n, 8);
            k_hex[10] = d2u(k_vals[10]);
            k_hex[11] = d2u(k_vals[11]);
            n_hex[10] = d2u(n_vals[10]);
            n_hex[11] = d2u(n_vals[11]);
            r.naive_4t_val = n_vals[10];
            r.naive_8t_val = n_vals[11];
        }
        idx++;
    }

    r.kulisch_ref = k_vals[0];
    r.kulisch_ref_hex = k_hex[0];
    r.kulisch_api_perm_unique_hex = count_unique_u64(k_hex, 10);
    r.kulisch_unique_hex = count_unique_u64(k_hex, 12);
    r.kulisch_max_ulp_diff = max_ulp_spread(k_vals, 12);
    r.kulisch_max_abs_err = max_abs_err(k_vals, 12, exact_sum);
    r.naive_unique_hex = count_unique_u64(n_hex, 12);
    r.naive_max_ulp_diff = max_ulp_spread(n_vals, 12);
    r.naive_max_abs_err = max_abs_err(n_vals, 12, exact_sum);

    free(a);
    free(b);
    return r;
}

static void print_case_json(FILE *fp, const parity_case_t *r, int has_rc, int comma) {
    fprintf(fp, "    {\n");
    fprintf(fp, "      \"name\": \"%s\",\n", r->name);
    fprintf(fp, "      \"n\": %zu,\n", r->n);
    fprintf(fp, "      \"exact_sum\": %.17g,\n", r->exact_sum);
    fprintf(fp, "      \"condition_number\": %.4e,\n", r->cond_num);
    fprintf(fp, "      \"kulisch_ref\": %.17g,\n", r->kulisch_ref);
    fprintf(fp, "      \"kulisch_ref_hex\": \"0x%016llx\",\n", (unsigned long long)r->kulisch_ref_hex);
    fprintf(fp, "      \"kulisch_api_perm_unique_hex\": %d,\n", r->kulisch_api_perm_unique_hex);
    fprintf(fp, "      \"kulisch_unique_hex_all_12\": %d,\n", r->kulisch_unique_hex);
    fprintf(fp, "      \"kulisch_max_ulp_diff\": %llu,\n", (unsigned long long)r->kulisch_max_ulp_diff);
    fprintf(fp, "      \"kulisch_max_abs_err\": %.6e,\n", r->kulisch_max_abs_err);
    if (has_rc) {
        fprintf(fp, "      \"kulisch_rounded_chunk_unique_hex\": %d,\n", r->kulisch_rounded_chunk_unique_hex);
        fprintf(fp, "      \"kulisch_rounded_chunk_max_abs_err\": %.6e,\n", r->kulisch_rounded_chunk_max_abs_err);
    }
    fprintf(fp, "      \"naive_unique_hex_all_12\": %d,\n", r->naive_unique_hex);
    fprintf(fp, "      \"naive_max_ulp_diff\": \"%llu\",\n", (unsigned long long)r->naive_max_ulp_diff);
    fprintf(fp, "      \"naive_max_abs_err\": %.6e,\n", r->naive_max_abs_err);
    fprintf(fp, "      \"naive_fwd\": %.17g,\n", r->naive_fwd_val);
    fprintf(fp, "      \"naive_rev\": %.17g,\n", r->naive_rev_val);
    fprintf(fp, "      \"naive_4t\": %.17g,\n", r->naive_4t_val);
    fprintf(fp, "      \"naive_8t\": %.17g,\n", r->naive_8t_val);
    fprintf(fp, "      \"kulisch_ms\": %.4f,\n", r->kulisch_ms_per_call);
    fprintf(fp, "      \"naive_ms\": %.4f,\n", r->naive_ms_per_call);
    fprintf(fp, "      \"pass_0ulp\": %s\n",
            (r->kulisch_unique_hex == 1 && r->kulisch_max_ulp_diff == 0ULL && r->kulisch_max_abs_err == 0.0)
                ? "true" : "false");
    fprintf(fp, "    }%s\n", comma ? "," : "");
}

int main(int argc, char **argv) {
    const char *out_path = (argc > 1) ? argv[1] : "results/kulisch_mt_parity.json";
    const size_t N = 65536;
    const size_t half_pairs = 32760; /* 65520 cancellation elements + 16 signal elements = 65536 */

    double *a64 = (double *)malloc(N * sizeof(double));
    double *b64 = (double *)malloc(N * sizeof(double));
    float  *a32 = (float  *)malloc(N * sizeof(float));
    float  *b32 = (float  *)malloc(N * sizeof(float));

    /* Case 1: N=65536, large 1e16 cancellation pairs + exact 1.0 signal */
    for (size_t i = 0; i < 16; i++) {
        a64[i] = 0.0625;
        b64[i] = 1.0;
    }
    for (size_t k = 0; k < half_pairs; k++) {
        double mag = 1.0e16 + (double)(k % 4096) * 2.0e12;
        size_t idx = 16 + 2 * k;
        a64[idx]     =  mag; b64[idx]     = 1.0;
        a64[idx + 1] = -mag; b64[idx + 1] = 1.0;
    }
    parity_case_t c1 = run_f64_case("f64_cancel_1e16_pairs_n65536", a64, b64, N, 1.0);

    /* Case 2: N=65536, cond ~ 1.0e15 exact, non-trivial 106-bit product pairs */
    for (size_t i = 0; i < 16; i++) {
        a64[i] = 0.0625;
        b64[i] = 1.0;
    }
    double per_elem_target = 1.0e15 / (double)(2 * half_pairs); /* ~1.526e10 */
    for (size_t k = 0; k < half_pairs; k++) {
        /* Exact opposing factors -> exact 106-bit products cancel identically to 0 */
        double x = (per_elem_target / 1000.0) * (0.5 + ru01());
        double y = 1000.0 + (double)(k % 257) * 0.125 + ru01() * 1e-3;
        size_t idx = 16 + 2 * k;
        a64[idx]     =  x; b64[idx]     = y;
        a64[idx + 1] = -x; b64[idx + 1] = y;
    }
    parity_case_t c2 = run_f64_case("f64_cancel_cond1e15_106bit_n65536", a64, b64, N, 1.0);

    /* Case 3: N=65536, FP32 cancellation pairs (~1e7) + exact 1.0 signal */
    for (size_t i = 0; i < 16; i++) {
        a32[i] = 0.0625f;
        b32[i] = 1.0f;
    }
    for (size_t k = 0; k < half_pairs; k++) {
        float mag = (float)(1.0e7 + (double)(k % 2048) * 1024.0);
        size_t idx = 16 + 2 * k;
        a32[idx]     =  mag; b32[idx]     = 1.0f;
        a32[idx + 1] = -mag; b32[idx + 1] = 1.0f;
    }
    parity_case_t c3 = run_f32_case("f32_cancel_1e7_pairs_n65536", a32, b32, N, 1.0);

    /* Case 4: Qwen2.5-0.5B d=896 dot products with 1e6 outlier channels (16 trials) */
    const size_t D = 896;
    const int n_trials = 16;
    int d896_f64_all_0ulp = 1;
    int d896_f32_all_0ulp = 1;
    int d896_f64_naive_varied = 0;
    int d896_f32_naive_varied = 0;
    double d896_f64_naive_max_err = 0.0;
    double d896_f64_kulisch_max_err = 0.0;
    double d896_f32_naive_max_err = 0.0;
    double d896_f32_kulisch_max_err = 0.0;
    uint64_t d896_f64_naive_max_ulp = 0ULL;
    uint64_t d896_f32_naive_max_ulp = 0ULL;

    double *da = (double *)malloc(D * sizeof(double));
    double *db = (double *)malloc(D * sizeof(double));
    float  *fa = (float  *)malloc(D * sizeof(float));
    float  *fb = (float  *)malloc(D * sizeof(float));

    for (int t = 0; t < n_trials; t++) {
        /* 4 outlier pairs of magnitude 1e6 * 1e6 = 1e12 (FP32 loses small signal completely!)
         * Plus 8 exact pairs of 1e8 * 1e8 = 1e16 in FP64 outlier variant. */
        double exact_val = 1.0 + (double)t * 0.25;
        for (size_t i = 0; i < D; i++) {
            da[i] = 0.0; db[i] = 0.0;
            fa[i] = 0.0f; fb[i] = 0.0f;
        }
        /* Small signal channels summing to exact_val */
        da[0] = exact_val; db[0] = 1.0;
        fa[0] = (float)exact_val; fb[0] = 1.0f;
        /* Injected outlier channels: 1e6 * 1e6 = 1e12 (exact in FP64 & FP32 for 1e6? Check: 1e6 < 2^20 exact!) */
        double o_mag = 1.0e6 + (double)t * 16.0;
        float  o_f32 = (float)(1.0e6 + (double)t * 16.0);
        for (int o = 0; o < 4; o++) {
            size_t p = 10 + (size_t)o * 200;
            /* For FP64 test, use 1e8 * 1e8 = 1e16 outlier spike to exceed 53-bit mantissa;
             * for FP32 test, use 1e6 * 1e6 = 1e12 outlier spike (exceeds 24-bit mantissa). */
            da[p]     =  o_mag * 100.0; db[p]     =  1.0e8;
            da[p + 1] = -o_mag * 100.0; db[p + 1] =  1.0e8;
            fa[p]     =  o_f32;         fb[p]     =  1.0e6f;
            fa[p + 1] = -o_f32;         fb[p + 1] =  1.0e6f;
        }
        /* Remaining channels: mild cancelling noise */
        for (size_t i = 16; i < D - 1; i += 2) {
            if (da[i] != 0.0 || da[i + 1] != 0.0) continue;
            double v = ((double)((int)(next_u64() % 2048) - 1024)) * 0.0009765625; /* exact /1024 */
            da[i] = v; db[i] = 1.0; da[i + 1] = -v; db[i + 1] = 1.0;
            fa[i] = (float)v; fb[i] = 1.0f; fa[i + 1] = -(float)v; fb[i + 1] = 1.0f;
        }

        parity_case_t r64 = run_f64_case("d896_f64", da, db, D, exact_val);
        parity_case_t r32 = run_f32_case("d896_f32", fa, fb, D, exact_val);
        if (r64.kulisch_unique_hex != 1 || r64.kulisch_max_ulp_diff != 0ULL || r64.kulisch_max_abs_err != 0.0)
            d896_f64_all_0ulp = 0;
        if (r32.kulisch_unique_hex != 1 || r32.kulisch_max_ulp_diff != 0ULL || r32.kulisch_max_abs_err != 0.0)
            d896_f32_all_0ulp = 0;
        if (r64.naive_unique_hex > 1) d896_f64_naive_varied++;
        if (r32.naive_unique_hex > 1) d896_f32_naive_varied++;
        if (r64.naive_max_abs_err > d896_f64_naive_max_err) d896_f64_naive_max_err = r64.naive_max_abs_err;
        if (r64.kulisch_max_abs_err > d896_f64_kulisch_max_err) d896_f64_kulisch_max_err = r64.kulisch_max_abs_err;
        if (r32.naive_max_abs_err > d896_f32_naive_max_err) d896_f32_naive_max_err = r32.naive_max_abs_err;
        if (r32.kulisch_max_abs_err > d896_f32_kulisch_max_err) d896_f32_kulisch_max_err = r32.kulisch_max_abs_err;
        if (r64.naive_max_ulp_diff > d896_f64_naive_max_ulp) d896_f64_naive_max_ulp = r64.naive_max_ulp_diff;
        if (r32.naive_max_ulp_diff > d896_f32_naive_max_ulp) d896_f32_naive_max_ulp = r32.naive_max_ulp_diff;
    }

    int all_pass =
        (c1.kulisch_unique_hex == 1 && c1.kulisch_max_ulp_diff == 0ULL && c1.kulisch_max_abs_err == 0.0) &&
        (c2.kulisch_unique_hex == 1 && c2.kulisch_max_ulp_diff == 0ULL && c2.kulisch_max_abs_err == 0.0) &&
        (c3.kulisch_unique_hex == 1 && c3.kulisch_max_ulp_diff == 0ULL && c3.kulisch_max_abs_err == 0.0) &&
        d896_f64_all_0ulp && d896_f32_all_0ulp;

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot write %s\n", out_path);
        return 1;
    }
    fprintf(fp, "{\n");
    fprintf(fp, "  \"benchmark\": \"kulisch_mt_parity\",\n");
    fprintf(fp, "  \"schedules_tested\": [\"1T_fwd\", \"1T_rev\", \"8x_fisher_yates_perm\", \"4T_chunked\", \"8T_chunked\"],\n");
    fprintf(fp, "  \"n_schedules_per_case\": 12,\n");
    fprintf(fp, "  \"mt_merge_note\": \"Exact 4T/8T invariance requires merging unrounded 92-limb base-2^48 accumulators before a single final rounding to double; rounding per-chunk xj_kulisch_dot outputs before summing can lose signal when cancelling pairs cross chunk boundaries (measured explicitly in kulisch_rounded_chunk_*).\",\n");
    fprintf(fp, "  \"cases\": [\n");
    print_case_json(fp, &c1, 1, 1);
    print_case_json(fp, &c2, 1, 1);
    print_case_json(fp, &c3, 0, 0);
    fprintf(fp, "  ],\n");
    fprintf(fp, "  \"transformer_d896_outliers\": {\n");
    fprintf(fp, "    \"dim\": %zu,\n", D);
    fprintf(fp, "    \"trials\": %d,\n", n_trials);
    fprintf(fp, "    \"f64_outlier_scale\": \"1e8 * 1e8 = 1e16\",\n");
    fprintf(fp, "    \"f32_outlier_scale\": \"1e6 * 1e6 = 1e12\",\n");
    fprintf(fp, "    \"f64_kulisch_all_0ulp\": %s,\n", d896_f64_all_0ulp ? "true" : "false");
    fprintf(fp, "    \"f64_kulisch_max_abs_err\": %.6e,\n", d896_f64_kulisch_max_err);
    fprintf(fp, "    \"f64_naive_trials_varied\": %d,\n", d896_f64_naive_varied);
    fprintf(fp, "    \"f64_naive_max_ulp_diff\": \"%llu\",\n", (unsigned long long)d896_f64_naive_max_ulp);
    fprintf(fp, "    \"f64_naive_max_abs_err\": %.6e,\n", d896_f64_naive_max_err);
    fprintf(fp, "    \"f32_kulisch_all_0ulp\": %s,\n", d896_f32_all_0ulp ? "true" : "false");
    fprintf(fp, "    \"f32_kulisch_max_abs_err\": %.6e,\n", d896_f32_kulisch_max_err);
    fprintf(fp, "    \"f32_naive_trials_varied\": %d,\n", d896_f32_naive_varied);
    fprintf(fp, "    \"f32_naive_max_ulp_diff\": \"%llu\",\n", (unsigned long long)d896_f32_naive_max_ulp);
    fprintf(fp, "    \"f32_naive_max_abs_err\": %.6e\n", d896_f32_naive_max_err);
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"all_pass_0ulp\": %s\n", all_pass ? "true" : "false");
    fprintf(fp, "}\n");
    fclose(fp);

    printf("bench_kulisch_mt_parity -> %s\n", out_path);
    printf("  c1 (f64 1e16): kulisch_uniq=%d max_ulp=%llu max_err=%.3e hex=0x%016llx | naive_uniq=%d max_err=%.3e | rc_uniq=%d rc_err=%.3e\n",
           c1.kulisch_unique_hex, (unsigned long long)c1.kulisch_max_ulp_diff, c1.kulisch_max_abs_err,
           (unsigned long long)c1.kulisch_ref_hex, c1.naive_unique_hex, c1.naive_max_abs_err,
           c1.kulisch_rounded_chunk_unique_hex, c1.kulisch_rounded_chunk_max_abs_err);
    printf("  c2 (f64 cond~1e15 106b): kulisch_uniq=%d max_ulp=%llu max_err=%.3e | naive_uniq=%d max_err=%.3e | rc_uniq=%d rc_err=%.3e\n",
           c2.kulisch_unique_hex, (unsigned long long)c2.kulisch_max_ulp_diff, c2.kulisch_max_abs_err,
           c2.naive_unique_hex, c2.naive_max_abs_err,
           c2.kulisch_rounded_chunk_unique_hex, c2.kulisch_rounded_chunk_max_abs_err);
    printf("  c3 (f32 1e7): kulisch_uniq=%d max_ulp=%llu max_err=%.3e | naive_uniq=%d max_err=%.3e\n",
           c3.kulisch_unique_hex, (unsigned long long)c3.kulisch_max_ulp_diff, c3.kulisch_max_abs_err,
           c3.naive_unique_hex, c3.naive_max_abs_err);
    printf("  d896 (16 trials): f64_0ulp=%d (naive_varied=%d, max_err=%.3e) | f32_0ulp=%d (naive_varied=%d, max_err=%.3e)\n",
           d896_f64_all_0ulp, d896_f64_naive_varied, d896_f64_naive_max_err,
           d896_f32_all_0ulp, d896_f32_naive_varied, d896_f32_naive_max_err);
    printf("  all_pass_0ulp=%s\n", all_pass ? "true" : "false");

    free(a64); free(b64); free(a32); free(b32);
    free(da); free(db); free(fa); free(fb);
    return all_pass ? 0 : 2;
}
