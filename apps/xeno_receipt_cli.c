/*
 * xeno_receipt_cli.c — Zero-Dependency BF16 / Compute-Receipt Audit CLI
 *
 * Usage:
 *   xeno_receipt_cli audit-demo [out_receipt.json]
 *   xeno_receipt_cli audit-prod [out_receipt.json]
 *   xeno_receipt_cli sign-bf16 <W.bf16> <x.bf16> <rows> <cols> <seed1_hex> <seed2_hex> <out_y.u64> <out_receipt.json>
 *   xeno_receipt_cli sign-bf16 --csprng <W.bf16> <x.bf16> <rows> <cols> <out_y.u64> <out_receipt.json>
 *   xeno_receipt_cli verify-bf16 <W.bf16> <x.bf16> <y.u64> <rows> <cols> <seed1_hex> <seed2_hex>
 *
 * Exit codes:
 *   0 = VERIFIED (all Freivalds trials pass over F_{2^61-1})
 *   2 = TAMPERED (mismatch detected — P[miss] <= 2^-61 per uniform trial)
 *   1 = usage / IO / CSPRNG error
 *
 * Threat model: integrity only (NOT confidentiality). audit-prod and sign-bf16 --csprng
 * commit SHA-256(shape || W || x || y_m61) BEFORE drawing fresh OS CSPRNG challenges
 * (BCryptGenRandom on Windows, getrandom() / /dev/urandom on Linux/POSIX).
 */
#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__linux__)
#include <sys/random.h>
#endif

/* ============================================================================
 * Compact FIPS 180-4 SHA-256 (zero external deps)
 * ============================================================================ */
typedef struct {
    uint32_t h[8];
    uint64_t len_bits;
    uint8_t  buf[64];
    size_t   buf_len;
} xj_sha256_t;

static const uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t ror32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_block(xj_sha256_t *ctx, const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[i * 4] << 24) | ((uint32_t)b[i * 4 + 1] << 16) |
               ((uint32_t)b[i * 4 + 2] << 8) | (uint32_t)b[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ror32(w[i - 15], 7) ^ ror32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ror32(w[i - 2], 17) ^ ror32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->h[0], c0 = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
        uint32_t maj = (a & c0) ^ (a & c) ^ (c0 & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = c0; c0 = a; a = t1 + t2;
    }
    ctx->h[0] += a; ctx->h[1] += c0; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f;  ctx->h[6] += g; ctx->h[7] += h;
}

static void sha256_init(xj_sha256_t *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u; ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu; ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->len_bits = 0;
    ctx->buf_len = 0;
}

static void sha256_update(xj_sha256_t *ctx, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    ctx->len_bits += (uint64_t)n * 8ULL;
    while (n > 0) {
        size_t take = 64u - ctx->buf_len;
        if (take > n) take = n;
        memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += take; p += take; n -= take;
        if (ctx->buf_len == 64u) { sha256_block(ctx, ctx->buf); ctx->buf_len = 0; }
    }
}

static void sha256_final(xj_sha256_t *ctx, uint8_t out[32]) {
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        while (ctx->buf_len < 64u) ctx->buf[ctx->buf_len++] = 0;
        sha256_block(ctx, ctx->buf);
        ctx->buf_len = 0;
    }
    while (ctx->buf_len < 56u) ctx->buf[ctx->buf_len++] = 0;
    for (int i = 7; i >= 0; i--) ctx->buf[ctx->buf_len++] = (uint8_t)(ctx->len_bits >> (i * 8));
    sha256_block(ctx, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)(ctx->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(ctx->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(ctx->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(ctx->h[i]);
    }
}

static void sha256_hex(const uint8_t dig[32], char hex[65]) {
    static const char H[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[i * 2]     = H[(dig[i] >> 4) & 0xFu];
        hex[i * 2 + 1] = H[dig[i] & 0xFu];
    }
    hex[64] = '\0';
}

static int sha256_self_test(void) {
    xj_sha256_t ctx;
    uint8_t dig[32];
    char hex[65];
    sha256_init(&ctx);
    sha256_update(&ctx, "abc", 3);
    sha256_final(&ctx, dig);
    sha256_hex(dig, hex);
    return strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0 ? 0 : -1;
}

static void compute_commitment_hex(size_t rows, size_t cols,
                                   const uint16_t *W, const uint16_t *x, const uint64_t *y,
                                   char hex[65]) {
    uint64_t hdr[2] = {(uint64_t)rows, (uint64_t)cols};
    xj_sha256_t ctx;
    uint8_t dig[32];
    sha256_init(&ctx);
    sha256_update(&ctx, "xeno.bf16.commit.v1", 19);
    sha256_update(&ctx, hdr, sizeof(hdr));
    sha256_update(&ctx, W, rows * cols * sizeof(uint16_t));
    sha256_update(&ctx, x, cols * sizeof(uint16_t));
    sha256_update(&ctx, y, rows * sizeof(uint64_t));
    sha256_final(&ctx, dig);
    sha256_hex(dig, hex);
}

/* ============================================================================
 * OS CSPRNG (hard-fail, never falls back to weak PRNG)
 * ============================================================================ */
static int os_csprng_u64(uint64_t *out, const char **source_out) {
#ifdef _WIN32
    typedef LONG (WINAPI *bcrypt_fn_t)(void *, unsigned char *, unsigned long, unsigned long);
    HMODULE h = LoadLibraryA("bcrypt.dll");
    if (!h) return -1;
    FARPROC sym = GetProcAddress(h, "BCryptGenRandom");
    bcrypt_fn_t fn = NULL;
    memcpy(&fn, &sym, sizeof(fn));
    if (!fn) return -1;
    unsigned char buf[8];
    /* BCRYPT_USE_SYSTEM_PREFERRED_RNG = 0x00000002 */
    LONG st = fn(NULL, buf, 8u, 2u);
    if (st != 0) return -1;
    memcpy(out, buf, 8);
    if (source_out) *source_out = "windows_BCryptGenRandom";
    return 0;
#else
    unsigned char buf[8];
    size_t got = 0;
#ifdef __linux__
    while (got < 8) {
        ssize_t r = getrandom(buf + got, 8 - got, 0);
        if (r > 0) { got += (size_t)r; continue; }
        if (r < 0 && errno == EINTR) continue;
        if (r < 0 && errno == ENOSYS) break; /* fallback to /dev/urandom */
        return -1;
    }
    if (got == 8) {
        memcpy(out, buf, 8);
        if (source_out) *source_out = "linux_getrandom";
        return 0;
    }
#endif
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return -1;
    size_t rd = fread(buf, 1, 8, f);
    fclose(f);
    if (rd != 8) return -1;
    memcpy(out, buf, 8);
    if (source_out) *source_out = "posix_dev_urandom";
    return 0;
#endif
}

/* ============================================================================
 * Helpers & Receipt Emission
 * ============================================================================ */
static uint64_t g_rng = 0x434C495245435431ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static int read_file_exact(const char *path, void *buf, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t got = fread(buf, 1, bytes, f);
    fclose(f);
    return (got == bytes) ? 0 : -1;
}
static int write_file_exact(const char *path, const void *buf, size_t bytes) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t put = fwrite(buf, 1, bytes, f);
    fclose(f);
    return (put == bytes) ? 0 : -1;
}

static int emit_receipt(const char *path, size_t rows, size_t cols, uint64_t s1, uint64_t s2,
                        int passed, double verify_ms, const uint64_t *y,
                        const char *commit_hex, const char *csprng_src, const char *proto,
                        int sha_ok) {
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "{\n"
               "  \"schema\": \"xeno.freivalds.bf16.receipt.v1\",\n"
               "  \"field_prime\": \"2^61 - 1 (2305843009213693951)\",\n"
               "  \"bf16_scale\": \"2^134 (exact integer embedding, normal & subnormal safe)\",\n"
               "  \"matrix_shape\": [%zu, %zu],\n"
               "  \"challenge_seeds\": [\"0x%016llx\", \"0x%016llx\"],\n"
               "  \"trials_passed\": %d,\n"
               "  \"soundness_error_bound\": \"<= 2^-122 (1.88e-37)\",\n"
               "  \"verify_ms\": %.4f,\n"
               "  \"y_head_m61\": [%llu, %llu, %llu, %llu]",
            rows, cols,
            (unsigned long long)s1, (unsigned long long)s2,
            passed, verify_ms,
            (unsigned long long)(rows > 0 ? y[0] : 0ULL),
            (unsigned long long)(rows > 1 ? y[1] : 0ULL),
            (unsigned long long)(rows > 2 ? y[2] : 0ULL),
            (unsigned long long)(rows > 3 ? y[3] : 0ULL));
    if (commit_hex && csprng_src && proto) {
        fprintf(f, ",\n"
                   "  \"commitment_sha256\": \"%s\",\n"
                   "  \"csprng_source\": \"%s\",\n"
                   "  \"challenge_protocol\": \"%s\",\n"
                   "  \"sha256_self_test\": \"%s\"\n",
                commit_hex, csprng_src, proto, sha_ok ? "PASS" : "FAIL");
    } else {
        fprintf(f, "\n");
    }
    fprintf(f, "}\n");
    fclose(f);
    return 0;
}

static int run_audit(const char *out_json, int use_prod) {
    int sha_ok = (sha256_self_test() == 0);
    if (!sha_ok) {
        fprintf(stderr, "[xeno_receipt_cli] SHA-256 self-test FAILED\n");
        return 1;
    }

    const size_t R = 256, C = 512;
    uint16_t *W = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    uint16_t *x = (uint16_t *)malloc(C * sizeof(uint16_t));
    uint64_t *y = (uint64_t *)malloc(R * sizeof(uint64_t));
    if (!W || !x || !y) { free(W); free(x); free(y); return 1; }

    for (size_t i = 0; i < R * C; i++) {
        float v = ((float)(int64_t)(next_u64() % 2001ULL) - 1000.0f) * 1e-4f;
        W[i] = f32_to_bf16(v);
    }
    /* Inject BF16 subnormal values into x to verify normal+subnormal safety */
    for (size_t j = 0; j < C; j++) {
        float v = (j < 4) ? ldexpf(1.0f + (float)j, -133)
                          : (((float)(int64_t)(next_u64() % 2001ULL) - 1000.0f) * 1e-3f);
        x[j] = f32_to_bf16(v);
    }
    for (size_t i = 0; i < R; i++) y[i] = xj_bf16_dot_m61(W + i * C, x, C);

    /* Commit SHA-256(shape || W || x || y_m61) BEFORE drawing challenge seeds */
    char commit_hex[65];
    compute_commitment_hex(R, C, W, x, y, commit_hex);

    uint64_t s1 = 0xA1B2C3D4E5F60718ULL, s2 = 0x9988776655443322ULL;
    const char *csprng_src = "deterministic_demo_seed";
    const char *proto = "deterministic_demo";
    if (use_prod) {
        if (os_csprng_u64(&s1, &csprng_src) != 0 || os_csprng_u64(&s2, &csprng_src) != 0) {
            fprintf(stderr, "[xeno_receipt_cli] OS CSPRNG failed — aborting (no weak fallback)\n");
            free(W); free(x); free(y);
            return 1;
        }
        proto = "post_commitment_os_csprng";
    }

    double t0 = now_ms();
    int ok1 = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s1);
    int ok2 = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s2);
    double vms = now_ms() - t0;

    /* Tamper check: flip 1 LSB in y[133] */
    y[133] ^= 1ULL;
    int t_ok1 = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s1);
    int t_ok2 = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s2);
    y[133] ^= 1ULL;

    if (out_json) {
        emit_receipt(out_json, R, C, s1, s2, ok1 + ok2, vms, y,
                     use_prod ? commit_hex : NULL,
                     use_prod ? csprng_src : NULL,
                     use_prod ? proto : NULL,
                     sha_ok);
    }
    int verified = (ok1 == 1 && ok2 == 1 && t_ok1 == 0 && t_ok2 == 0);
    if (use_prod) {
        printf("[xeno_receipt_cli] audit-prod %zux%zu: honest=%d/2 (%.4f ms), csprng=%s, commit=%.16s..., sha256=PASS, tampered_1bit_caught=%s\n",
               R, C, ok1 + ok2, vms, csprng_src, commit_hex, (t_ok1 == 0 && t_ok2 == 0) ? "YES (2/2)" : "NO");
    } else {
        printf("[xeno_receipt_cli] audit-demo %zux%zu: honest=%d/2 (%.4f ms), tampered_1bit_caught=%s\n",
               R, C, ok1 + ok2, vms, (t_ok1 == 0 && t_ok2 == 0) ? "YES (2/2)" : "NO");
    }
    free(W); free(x); free(y);
    return verified ? 0 : 2;
}

static int cmd_sign(int argc, char **argv) {
    int use_csprng = (argc >= 3 && strcmp(argv[2], "--csprng") == 0);
    if (use_csprng && argc != 9) return 1;
    if (!use_csprng && argc != 10) return 1;
    if (sha256_self_test() != 0) return 1;

    const char *w_path   = use_csprng ? argv[3] : argv[2];
    const char *x_path   = use_csprng ? argv[4] : argv[3];
    size_t R             = strtoull(use_csprng ? argv[5] : argv[4], NULL, 10);
    size_t C             = strtoull(use_csprng ? argv[6] : argv[5], NULL, 10);
    const char *y_path   = use_csprng ? argv[7] : argv[8];
    const char *rec_path = use_csprng ? argv[8] : argv[9];

    uint16_t *W = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    uint16_t *x = (uint16_t *)malloc(C * sizeof(uint16_t));
    uint64_t *y = (uint64_t *)malloc(R * sizeof(uint64_t));
    if (!W || !x || !y || read_file_exact(w_path, W, R * C * 2) != 0 || read_file_exact(x_path, x, C * 2) != 0) {
        free(W); free(x); free(y); return 1;
    }
    for (size_t i = 0; i < R; i++) y[i] = xj_bf16_dot_m61(W + i * C, x, C);

    char commit_hex[65];
    compute_commitment_hex(R, C, W, x, y, commit_hex);

    uint64_t s1 = 0, s2 = 0;
    const char *csprng_src = "caller_supplied_hex";
    const char *proto = "caller_supplied_seeds";
    if (use_csprng) {
        if (os_csprng_u64(&s1, &csprng_src) != 0 || os_csprng_u64(&s2, &csprng_src) != 0) {
            fprintf(stderr, "[xeno_receipt_cli] OS CSPRNG failed\n");
            free(W); free(x); free(y); return 1;
        }
        proto = "post_commitment_os_csprng";
    } else {
        s1 = strtoull(argv[6], NULL, 16);
        s2 = strtoull(argv[7], NULL, 16);
    }

    double t0 = now_ms();
    int p = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s1) + xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s2);
    double vms = now_ms() - t0;
    int rc = (write_file_exact(y_path, y, R * 8) == 0 &&
              emit_receipt(rec_path, R, C, s1, s2, p, vms, y, commit_hex, csprng_src, proto, 1) == 0 &&
              p == 2) ? 0 : 1;
    free(W); free(x); free(y);
    return rc;
}

static int cmd_verify(int argc, char **argv) {
    if (argc != 9) return 1;
    size_t R = strtoull(argv[5], NULL, 10), C = strtoull(argv[6], NULL, 10);
    uint64_t s1 = strtoull(argv[7], NULL, 16), s2 = strtoull(argv[8], NULL, 16);
    uint16_t *W = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    uint16_t *x = (uint16_t *)malloc(C * sizeof(uint16_t));
    uint64_t *y = (uint64_t *)malloc(R * sizeof(uint64_t));
    if (!W || !x || !y ||
        read_file_exact(argv[2], W, R * C * 2) != 0 ||
        read_file_exact(argv[3], x, C * 2) != 0 ||
        read_file_exact(argv[4], y, R * 8) != 0) {
        free(W); free(x); free(y); return 1;
    }
    double t0 = now_ms();
    int p = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s1) + xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s2);
    double vms = now_ms() - t0;
    printf("%s (trials_passed=%d/2, verify_ms=%.4f)\n", p == 2 ? "VERIFIED" : "TAMPERED", p, vms);
    free(W); free(x); free(y);
    return (p == 2) ? 0 : 2;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: xeno_receipt_cli audit-demo [out.json] | audit-prod [out.json] | sign-bf16 [--csprng] ... | verify-bf16 ...\n");
        return 1;
    }
    if (strcmp(argv[1], "audit-demo") == 0) return run_audit(argc > 2 ? argv[2] : NULL, 0);
    if (strcmp(argv[1], "audit-prod") == 0) return run_audit(argc > 2 ? argv[2] : NULL, 1);
    if (strcmp(argv[1], "sign-bf16") == 0)  return cmd_sign(argc, argv);
    if (strcmp(argv[1], "verify-bf16") == 0) return cmd_verify(argc, argv);
    fprintf(stderr, "unknown subcommand: %s\n", argv[1]);
    return 1;
}
