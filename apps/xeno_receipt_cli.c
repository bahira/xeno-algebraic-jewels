/*
 * xeno_receipt_cli.c — Zero-Dependency BF16 / Compute-Receipt Audit CLI
 *
 * Usage:
 *   xeno_receipt_cli audit-demo [out_receipt.json]
 *   xeno_receipt_cli sign-bf16 <W.bf16> <x.bf16> <rows> <cols> <seed1_hex> <seed2_hex> <out_y.u64> <out_receipt.json>
 *   xeno_receipt_cli verify-bf16 <W.bf16> <x.bf16> <y.u64> <rows> <cols> <seed1_hex> <seed2_hex>
 *
 * Exit codes:
 *   0 = VERIFIED (all Freivalds trials pass over F_{2^61-1})
 *   2 = TAMPERED (mismatch detected — P[miss] <= 2^-61 per uniform trial)
 *   1 = usage / IO error
 *
 * Threat model: integrity only (NOT confidentiality). Production verifiers MUST
 * supply fresh CSPRNG seeds generated AFTER receiving the prover's commitment.
 */
#define _POSIX_C_SOURCE 200809L
#include "xeno_jewels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t g_rng = 0x434C495245435431ULL;
static uint64_t next_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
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
                        int passed, double verify_ms, const uint64_t *y) {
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
               "  \"y_head_m61\": [%llu, %llu, %llu, %llu]\n"
               "}\n",
            rows, cols,
            (unsigned long long)s1, (unsigned long long)s2,
            passed, verify_ms,
            (unsigned long long)(rows > 0 ? y[0] : 0ULL),
            (unsigned long long)(rows > 1 ? y[1] : 0ULL),
            (unsigned long long)(rows > 2 ? y[2] : 0ULL),
            (unsigned long long)(rows > 3 ? y[3] : 0ULL));
    fclose(f);
    return 0;
}

static int cmd_audit_demo(const char *out_json) {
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
        float v = (j < 4) ? ldexpf(1.0f + (float)j, -133) : (((float)(int64_t)(next_u64() % 2001ULL) - 1000.0f) * 1e-3f);
        x[j] = f32_to_bf16(v);
    }
    for (size_t i = 0; i < R; i++) y[i] = xj_bf16_dot_m61(W + i * C, x, C);

    uint64_t s1 = 0xA1B2C3D4E5F60718ULL, s2 = 0x9988776655443322ULL;
    double t0 = now_ms();
    int ok1 = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s1);
    int ok2 = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s2);
    double vms = now_ms() - t0;

    /* Tamper check: flip 1 LSB in y[133] */
    y[133] ^= 1ULL;
    int t_ok1 = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s1);
    int t_ok2 = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s2);
    y[133] ^= 1ULL;

    if (out_json) emit_receipt(out_json, R, C, s1, s2, ok1 + ok2, vms, y);
    int verified = (ok1 == 1 && ok2 == 1 && t_ok1 == 0 && t_ok2 == 0);
    printf("[xeno_receipt_cli] audit-demo %zux%zu: honest=%d/2 (%.4f ms), tampered_1bit_caught=%s\n",
           R, C, ok1 + ok2, vms, (t_ok1 == 0 && t_ok2 == 0) ? "YES (2/2)" : "NO");
    free(W); free(x); free(y);
    return verified ? 0 : 2;
}

static int cmd_sign(int argc, char **argv) {
    if (argc != 10) return 1;
    size_t R = strtoull(argv[4], NULL, 10), C = strtoull(argv[5], NULL, 10);
    uint64_t s1 = strtoull(argv[6], NULL, 16), s2 = strtoull(argv[7], NULL, 16);
    uint16_t *W = (uint16_t *)malloc(R * C * sizeof(uint16_t));
    uint16_t *x = (uint16_t *)malloc(C * sizeof(uint16_t));
    uint64_t *y = (uint64_t *)malloc(R * sizeof(uint64_t));
    if (!W || !x || !y || read_file_exact(argv[2], W, R * C * 2) != 0 || read_file_exact(argv[3], x, C * 2) != 0) {
        free(W); free(x); free(y); return 1;
    }
    for (size_t i = 0; i < R; i++) y[i] = xj_bf16_dot_m61(W + i * C, x, C);
    double t0 = now_ms();
    int p = xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s1) + xj_freivalds_bf16_matvec_f61(W, x, y, R, C, s2);
    double vms = now_ms() - t0;
    int rc = (write_file_exact(argv[8], y, R * 8) == 0 && emit_receipt(argv[9], R, C, s1, s2, p, vms, y) == 0 && p == 2) ? 0 : 1;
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
        fprintf(stderr, "usage: xeno_receipt_cli audit-demo [out.json] | sign-bf16 ... | verify-bf16 ...\n");
        return 1;
    }
    if (strcmp(argv[1], "audit-demo") == 0) return cmd_audit_demo(argc > 2 ? argv[2] : NULL);
    if (strcmp(argv[1], "sign-bf16") == 0)  return cmd_sign(argc, argv);
    if (strcmp(argv[1], "verify-bf16") == 0) return cmd_verify(argc, argv);
    fprintf(stderr, "unknown subcommand: %s\n", argv[1]);
    return 1;
}
