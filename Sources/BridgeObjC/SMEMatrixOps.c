// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

#include "SMEMatrixOps.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#if defined(__aarch64__) && defined(__clang__) && (__clang_major__ >= 19)
#define RNB_HAS_SME_ASM 1
#else
#define RNB_HAS_SME_ASM 0
#endif

static double rnb_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int rnb_sysctl_int(const char *name) {
    int v = 0;
    size_t sz = sizeof(v);
    if (sysctlbyname(name, &v, &sz, NULL, 0) != 0) return 0;
    return v;
}

static void rnb_ref_gemm_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += A[i * K + k] * B[k * N + j];
            C[i * N + j] = acc;
        }
    }
}

// OCP FP8 E4M3FN conversion helpers for numerical verification against FP32 CPU reference
static float fp8_e4m3_to_f32(uint8_t u) {
    int s = (u >> 7) & 1;
    int e = (u >> 3) & 0xF;
    int m = u & 0x7;
    if (e == 0xF && m == 0x7) return NAN;
    float val = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return s ? -val : val;
}

static uint8_t f32_to_fp8_e4m3(float x) {
    int s = x < 0 ? 1 : 0;
    float ax = fabsf(x);
    if (ax == 0.0f) return (uint8_t)(s << 7);
    int best_u = 0;
    float best_err = 1e30f;
    for (int u = 0; u < 127; u++) {
        float v = fp8_e4m3_to_f32((uint8_t)u);
        float err = fabsf(v - ax);
        if (err < best_err) { best_err = err; best_u = u; }
    }
    return (uint8_t)((s << 7) | best_u);
}

static double rnb_cosine(const float *got, const float *ref, int n, float *outMaxErr) {
    double dot = 0, na = 0, nb = 0;
    float maxE = 0;
    for (int i = 0; i < n; i++) {
        double a = got[i], b = ref[i];
        if (!isfinite(a) || !isfinite(b)) {
            if (outMaxErr) *outMaxErr = INFINITY;
            return 0.0;
        }
        dot += a * b; na += a * a; nb += b * b;
        float e = fabsf(got[i] - ref[i]);
        if (e > maxE) maxE = e;
    }
    if (outMaxErr) *outMaxErr = maxE;
    return (na > 0 && nb > 0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
}

#if RNB_HAS_SME_ASM

// ARMv9 FPMR encoding: F8S1 = E4M3 (1) in bits [2:0], F8S2 = E4M3 (1) in bits [5:3] => 0x9
#define RNB_FPMR_E4M3_E4M3 ((uint64_t)0x9ULL)

__attribute__((target("sme,sme2")))
__arm_locally_streaming
static uint32_t rnb_get_svl_bytes(void) {
    uint64_t svl = 0;
    __asm__ volatile("rdvl %0, #1" : "=r"(svl));
    return (uint32_t)svl;
}

// SME2 FP32 GEMM: 32x32 tile (4 ZA32 tiles at SVL=64B). M, N multiples of 32; K multiple of 2.
__attribute__((target("sme,sme2")))
__arm_locally_streaming __arm_new("za")
static void rnb_sme_gemm_f32_kernel(
    const float * restrict Ap, const float * restrict Bp, float * restrict C,
    int M, int N, int K
) {
    const int sv = 16;
    const int mBlk = 32, nBlk = 32;
    const size_t rowStrideBytes = (size_t)N * sizeof(float);
    for (int mt = 0; mt < M / mBlk; mt++) {
        const float *aBase = Ap + (size_t)mt * K * mBlk;
        for (int nt = 0; nt < N / nBlk; nt++) {
            const float *bBase = Bp + (size_t)nt * K * nBlk;
            float *c0 = C + (size_t)(mt * mBlk) * N + nt * nBlk;
            float *c1 = c0 + sv;
            float *c2 = c0 + (size_t)sv * N;
            float *c3 = c2 + sv;
            const float *ap = aBase;
            const float *bp = bBase;
            int64_t kRem = K;
            uint64_t rIdx = 0;
            __asm__ volatile(
                "ptrue p0.s\n"
                "zero {za}\n"
                "1:\n"
                "ldr z0, [%[ap], #0, mul vl]\n"
                "ldr z1, [%[ap], #1, mul vl]\n"
                "ldr z2, [%[bp], #0, mul vl]\n"
                "ldr z3, [%[bp], #1, mul vl]\n"
                "fmopa za0.s, p0/m, p0/m, z0.s, z2.s\n"
                "fmopa za1.s, p0/m, p0/m, z0.s, z3.s\n"
                "fmopa za2.s, p0/m, p0/m, z1.s, z2.s\n"
                "fmopa za3.s, p0/m, p0/m, z1.s, z3.s\n"
                "add %[ap], %[ap], #128\n"
                "add %[bp], %[bp], #128\n"
                "subs %[kRem], %[kRem], #1\n"
                "b.ne 1b\n"
                "mov w12, #0\n"
                "2:\n"
                "st1w {za0h.s[w12, 0]}, p0, [%[c0]]\n"
                "st1w {za1h.s[w12, 0]}, p0, [%[c1]]\n"
                "st1w {za2h.s[w12, 0]}, p0, [%[c2]]\n"
                "st1w {za3h.s[w12, 0]}, p0, [%[c3]]\n"
                "add %[c0], %[c0], %[stride]\n"
                "add %[c1], %[c1], %[stride]\n"
                "add %[c2], %[c2], %[stride]\n"
                "add %[c3], %[c3], %[stride]\n"
                "add w12, w12, #1\n"
                "cmp w12, #16\n"
                "b.ne 2b\n"
                : [ap] "+r"(ap), [bp] "+r"(bp), [kRem] "+r"(kRem),
                  [c0] "+r"(c0), [c1] "+r"(c1), [c2] "+r"(c2), [c3] "+r"(c3),
                  [rIdx] "+r"(rIdx)
                : [stride] "r"(rowStrideBytes)
                : "w12", "p0", "z0", "z1", "z2", "z3", "cc", "memory"
            );
        }
    }
}

// SME2.1 FP16 GEMM: 64x32 tile (2 ZA16 tiles at SVL=64B), 4x K-unrolled. M mult of 64, N mult of 32, K mult of 4.
__attribute__((target("sme,sme2,sme-f16f16")))
__arm_locally_streaming __arm_new("za")
static void rnb_sme_gemm_f16_kernel(
    const __fp16 * restrict Ap, const __fp16 * restrict Bp, __fp16 * restrict C,
    int M, int N, int K
) {
    const int sv = 32;
    const int mBlk = 64, nBlk = 32;
    const size_t rowStrideBytes = (size_t)N * sizeof(__fp16);
    for (int mt = 0; mt < M / mBlk; mt++) {
        const __fp16 *aBase = Ap + (size_t)mt * K * mBlk;
        for (int nt = 0; nt < N / nBlk; nt++) {
            const __fp16 *bBase = Bp + (size_t)nt * K * nBlk;
            __fp16 *c0 = C + (size_t)(mt * mBlk) * N + nt * nBlk;
            __fp16 *c1 = c0 + (size_t)sv * N;
            const __fp16 *ap = aBase;
            const __fp16 *bp = bBase;
            int64_t kQuads = K / 4;
            __asm__ volatile(
                "ptrue p0.h\n"
                "zero {za}\n"
                "1:\n"
                "ldr z0, [%[ap], #0, mul vl]\n"
                "ldr z1, [%[ap], #1, mul vl]\n"
                "ldr z2, [%[bp], #0, mul vl]\n"
                "fmopa za0.h, p0/m, p0/m, z0.h, z2.h\n"
                "fmopa za1.h, p0/m, p0/m, z1.h, z2.h\n"
                "ldr z3, [%[ap], #2, mul vl]\n"
                "ldr z4, [%[ap], #3, mul vl]\n"
                "ldr z5, [%[bp], #1, mul vl]\n"
                "fmopa za0.h, p0/m, p0/m, z3.h, z5.h\n"
                "fmopa za1.h, p0/m, p0/m, z4.h, z5.h\n"
                "ldr z0, [%[ap], #4, mul vl]\n"
                "ldr z1, [%[ap], #5, mul vl]\n"
                "ldr z2, [%[bp], #2, mul vl]\n"
                "fmopa za0.h, p0/m, p0/m, z0.h, z2.h\n"
                "fmopa za1.h, p0/m, p0/m, z1.h, z2.h\n"
                "ldr z3, [%[ap], #6, mul vl]\n"
                "ldr z4, [%[ap], #7, mul vl]\n"
                "ldr z5, [%[bp], #3, mul vl]\n"
                "fmopa za0.h, p0/m, p0/m, z3.h, z5.h\n"
                "fmopa za1.h, p0/m, p0/m, z4.h, z5.h\n"
                "add %[ap], %[ap], #512\n"
                "add %[bp], %[bp], #256\n"
                "subs %[kQuads], %[kQuads], #1\n"
                "b.ne 1b\n"
                "mov w12, #0\n"
                "2:\n"
                "st1h {za0h.h[w12, 0]}, p0, [%[c0]]\n"
                "st1h {za1h.h[w12, 0]}, p0, [%[c1]]\n"
                "add %[c0], %[c0], %[stride]\n"
                "add %[c1], %[c1], %[stride]\n"
                "add w12, w12, #1\n"
                "cmp w12, #32\n"
                "b.ne 2b\n"
                : [ap] "+r"(ap), [bp] "+r"(bp), [kQuads] "+r"(kQuads),
                  [c0] "+r"(c0), [c1] "+r"(c1)
                : [stride] "r"(rowStrideBytes)
                : "w12", "p0", "z0", "z1", "z2", "z3", "z4", "z5", "cc", "memory"
            );
        }
    }
}

// SME2.1 FP8 E4M3 -> FP16 GEMM: 64x32 tile (2 ZA16 tiles, 2-way widening fmopa), 4x K-unrolled.
// Sets FPMR ONCE outside the K-loop (avoiding Clang's per-instruction `msr FPMR` stall!).
// M multiple of 64, N multiple of 32, K multiple of 8.
__attribute__((target("sme,sme2,sme-f8f16,fp8")))
__arm_locally_streaming __arm_new("za")
static void rnb_sme_gemm_fp8_f16_kernel(
    const uint8_t * restrict Ap, const uint8_t * restrict Bp, __fp16 * restrict C,
    int M, int N, int K, uint64_t fpmr
) {
    const int sv16 = 32, sv8 = 64;
    const int mBlk = 64, nBlk = 32;
    const int kPairs = K / 2;
    const size_t rowStrideBytes = (size_t)N * sizeof(__fp16);

    // Program FPMR once for the entire GEMM call!
    __asm__ volatile("msr FPMR, %0" :: "r"(fpmr));

    for (int mt = 0; mt < M / mBlk; mt++) {
        const uint8_t *aBase = Ap + (size_t)mt * kPairs * (2 * sv8);
        for (int nt = 0; nt < N / nBlk; nt++) {
            const uint8_t *bBase = Bp + (size_t)nt * kPairs * sv8;
            __fp16 *c0 = C + (size_t)(mt * mBlk) * N + nt * nBlk;
            __fp16 *c1 = c0 + (size_t)sv16 * N;
            const uint8_t *ap = aBase;
            const uint8_t *bp = bBase;
            int64_t kQuadPairs = kPairs / 4;
            __asm__ volatile(
                "ptrue p0.b\n"
                "ptrue p1.h\n"
                "zero {za}\n"
                "1:\n"
                "ldr z0, [%[ap], #0, mul vl]\n"
                "ldr z1, [%[ap], #1, mul vl]\n"
                "ldr z2, [%[bp], #0, mul vl]\n"
                "fmopa za0.h, p0/m, p0/m, z0.b, z2.b\n"
                "fmopa za1.h, p0/m, p0/m, z1.b, z2.b\n"
                "ldr z3, [%[ap], #2, mul vl]\n"
                "ldr z4, [%[ap], #3, mul vl]\n"
                "ldr z5, [%[bp], #1, mul vl]\n"
                "fmopa za0.h, p0/m, p0/m, z3.b, z5.b\n"
                "fmopa za1.h, p0/m, p0/m, z4.b, z5.b\n"
                "ldr z0, [%[ap], #4, mul vl]\n"
                "ldr z1, [%[ap], #5, mul vl]\n"
                "ldr z2, [%[bp], #2, mul vl]\n"
                "fmopa za0.h, p0/m, p0/m, z0.b, z2.b\n"
                "fmopa za1.h, p0/m, p0/m, z1.b, z2.b\n"
                "ldr z3, [%[ap], #6, mul vl]\n"
                "ldr z4, [%[ap], #7, mul vl]\n"
                "ldr z5, [%[bp], #3, mul vl]\n"
                "fmopa za0.h, p0/m, p0/m, z3.b, z5.b\n"
                "fmopa za1.h, p0/m, p0/m, z4.b, z5.b\n"
                "add %[ap], %[ap], #512\n"
                "add %[bp], %[bp], #256\n"
                "subs %[kQP], %[kQP], #1\n"
                "b.ne 1b\n"
                "mov w12, #0\n"
                "2:\n"
                "st1h {za0h.h[w12, 0]}, p1, [%[c0]]\n"
                "st1h {za1h.h[w12, 0]}, p1, [%[c1]]\n"
                "add %[c0], %[c0], %[stride]\n"
                "add %[c1], %[c1], %[stride]\n"
                "add w12, w12, #1\n"
                "cmp w12, #32\n"
                "b.ne 2b\n"
                : [ap] "+r"(ap), [bp] "+r"(bp), [kQP] "+r"(kQuadPairs),
                  [c0] "+r"(c0), [c1] "+r"(c1)
                : [stride] "r"(rowStrideBytes)
                : "w12", "p0", "p1", "z0", "z1", "z2", "z3", "z4", "z5", "cc", "memory"
            );
        }
    }
}

typedef struct RNBSMEBenchArg {
    int mode; // 0=f32, 1=f16, 2=fp8_f16
    int qos;
    int N;
    double durationSec;
    double tflops;
    uint64_t fpmr;
} RNBSMEBenchArg;

static void *rnb_sme_bench_worker(void *p) {
    RNBSMEBenchArg *a = (RNBSMEBenchArg *)p;
    pthread_set_qos_class_self_np((qos_class_t)a->qos, 0);
    int N = a->N;
    double flops = 2.0 * N * (double)N * N;

    size_t elemA = (a->mode == 0) ? 4 : ((a->mode == 1) ? 2 : 1);
    size_t elemC = (a->mode == 0) ? 4 : 2;
    void *A = calloc((size_t)N * N, elemA);
    void *B = calloc((size_t)N * N, elemA);
    void *C = calloc((size_t)N * N, elemC);
    if (!A || !B || !C) { free(A); free(B); free(C); return NULL; }

    if (a->mode == 0) {
        float *af = (float *)A, *bf = (float *)B;
        for (int i = 0; i < N * N; i++) { af[i] = 0.01f + (float)(i & 7) * 0.002f; bf[i] = 0.01f + (float)((i * 3) & 7) * 0.002f; }
    } else if (a->mode == 1) {
        __fp16 *ah = (__fp16 *)A, *bh = (__fp16 *)B;
        for (int i = 0; i < N * N; i++) { ah[i] = (__fp16)(0.01f + (float)(i & 7) * 0.002f); bh[i] = (__fp16)(0.01f + (float)((i * 3) & 7) * 0.002f); }
    } else {
        uint8_t *a8 = (uint8_t *)A, *b8 = (uint8_t *)B;
        uint8_t lut[4] = {0x28, 0x2C, 0x30, 0x34};
        for (int i = 0; i < N * N; i++) { a8[i] = lut[i & 3]; b8[i] = lut[(i * 3) & 3]; }
    }

    if (a->mode == 0) rnb_sme_gemm_f32_kernel((const float *)A, (const float *)B, (float *)C, N, N, N);
    else if (a->mode == 1) rnb_sme_gemm_f16_kernel((const __fp16 *)A, (const __fp16 *)B, (__fp16 *)C, N, N, N);
    else rnb_sme_gemm_fp8_f16_kernel((const uint8_t *)A, (const uint8_t *)B, (__fp16 *)C, N, N, N, a->fpmr);

    double t0 = rnb_now_sec(), dl = t0 + a->durationSec;
    int iters = 0;
    while (rnb_now_sec() < dl) {
        if (a->mode == 0) rnb_sme_gemm_f32_kernel((const float *)A, (const float *)B, (float *)C, N, N, N);
        else if (a->mode == 1) rnb_sme_gemm_f16_kernel((const __fp16 *)A, (const __fp16 *)B, (__fp16 *)C, N, N, N);
        else rnb_sme_gemm_fp8_f16_kernel((const uint8_t *)A, (const uint8_t *)B, (__fp16 *)C, N, N, N, a->fpmr);
        iters++;
    }
    a->tflops = (iters * flops) / (rnb_now_sec() - t0) * 1e-12;
    free(A); free(B); free(C);
    return NULL;
}

static double rnb_sme_bench_dispatch(int mode, int matrixN, double durationSec) {
    // 1 User-Interactive thread (saturates >95% of the big Super/Performance SME2.1 unit while leaving
    // the second Super core completely free for GPU & ANE submission threads!) +
    // 1 Background thread (saturates the Efficiency cluster SME2.1 unit).
    int nThreads = (rnb_sysctl_int("hw.nperflevels") >= 2) ? 2 : 1;
    pthread_t th[2];
    RNBSMEBenchArg args[2];
    for (int i = 0; i < nThreads; i++) {
        args[i].mode = mode;
        args[i].qos = (i == 0) ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_BACKGROUND;
        args[i].N = matrixN;
        args[i].durationSec = durationSec;
        args[i].tflops = 0.0;
        args[i].fpmr = RNB_FPMR_E4M3_E4M3;
        pthread_create(&th[i], NULL, rnb_sme_bench_worker, &args[i]);
    }
    double total = 0.0;
    for (int i = 0; i < nThreads; i++) {
        pthread_join(th[i], NULL);
        total += args[i].tflops;
    }
    return total;
}

#endif // RNB_HAS_SME_ASM

RNBSMECapabilities rnb_sme_capabilities(void) {
    RNBSMECapabilities cap;
    memset(&cap, 0, sizeof(cap));
    cap.perfLevels = rnb_sysctl_int("hw.nperflevels");
#if RNB_HAS_SME_ASM
    cap.hasSME2     = rnb_sysctl_int("hw.optional.arm.FEAT_SME2") != 0;
    cap.hasSMEF16F16 = rnb_sysctl_int("hw.optional.arm.FEAT_SME_F16F16") != 0;
    cap.hasSMEF8F16 = rnb_sysctl_int("hw.optional.arm.FEAT_SME_F8F16") != 0;
    cap.hasSMEF8F32 = rnb_sysctl_int("hw.optional.arm.FEAT_SME_F8F32") != 0;
    if (cap.hasSME2) {
        cap.svlBytes = rnb_get_svl_bytes();
    }
#endif
    return cap;
}

double rnb_sme_verify_fp8_f16(float *outMaxErr) {
    RNBSMECapabilities cap = rnb_sme_capabilities();
    if (!cap.hasSMEF8F16 || cap.svlBytes != 64) { if (outMaxErr) *outMaxErr = 0; return 0.0; }
#if RNB_HAS_SME_ASM
    const int M = 128, N = 128, K = 128;
    uint8_t *A8 = calloc(M * K, 1), *B8 = calloc(K * N, 1);
    float *Af = calloc(M * K, 4), *Bf = calloc(K * N, 4), *ref = calloc(M * N, 4);
    for (int i = 0; i < M * K; i++) { A8[i] = f32_to_fp8_e4m3(sinf((float)i * 0.17f) * 0.5f); Af[i] = fp8_e4m3_to_f32(A8[i]); }
    for (int i = 0; i < K * N; i++) { B8[i] = f32_to_fp8_e4m3(cosf((float)i * 0.13f) * 0.5f); Bf[i] = fp8_e4m3_to_f32(B8[i]); }
    rnb_ref_gemm_f32(Af, Bf, ref, M, N, K);

    uint8_t *Ap = calloc(M * K, 1), *Bp = calloc(K * N, 1);
    for (int mt = 0; mt < M / 64; mt++)
        for (int kp = 0; kp < K / 2; kp++)
            for (int h = 0; h < 2; h++)
                for (int r = 0; r < 32; r++)
                    for (int j = 0; j < 2; j++)
                        Ap[(mt * (K / 2) + kp) * 128 + h * 64 + r * 2 + j] = A8[(mt * 64 + h * 32 + r) * K + kp * 2 + j];
    for (int nt = 0; nt < N / 32; nt++)
        for (int kp = 0; kp < K / 2; kp++)
            for (int c = 0; c < 32; c++)
                for (int j = 0; j < 2; j++)
                    Bp[(nt * (K / 2) + kp) * 64 + c * 2 + j] = B8[(kp * 2 + j) * N + nt * 32 + c];

    __fp16 *C16 = calloc(M * N, 2);
    rnb_sme_gemm_fp8_f16_kernel(Ap, Bp, C16, M, N, K, RNB_FPMR_E4M3_E4M3);
    float *got = calloc(M * N, 4);
    for (int i = 0; i < M * N; i++) got[i] = (float)C16[i];
    double cosv = rnb_cosine(got, ref, M * N, outMaxErr);
    free(A8); free(B8); free(Af); free(Bf); free(ref); free(Ap); free(Bp); free(C16); free(got);
    return cosv;
#else
    return 0.0;
#endif
}

double rnb_sme_verify_f16(float *outMaxErr) {
    RNBSMECapabilities cap = rnb_sme_capabilities();
    if (!cap.hasSMEF16F16 || cap.svlBytes != 64) { if (outMaxErr) *outMaxErr = 0; return 0.0; }
#if RNB_HAS_SME_ASM
    const int M = 128, N = 128, K = 128;
    __fp16 *A16 = calloc(M * K, 2), *B16 = calloc(K * N, 2);
    float *Af = calloc(M * K, 4), *Bf = calloc(K * N, 4), *ref = calloc(M * N, 4);
    for (int i = 0; i < M * K; i++) { A16[i] = (__fp16)(sinf((float)i * 0.17f) * 0.5f); Af[i] = (float)A16[i]; }
    for (int i = 0; i < K * N; i++) { B16[i] = (__fp16)(cosf((float)i * 0.13f) * 0.5f); Bf[i] = (float)B16[i]; }
    rnb_ref_gemm_f32(Af, Bf, ref, M, N, K);

    __fp16 *Ap = calloc(M * K, 2), *Bp = calloc(K * N, 2), *C16 = calloc(M * N, 2);
    for (int mt = 0; mt < M / 64; mt++)
        for (int k = 0; k < K; k++)
            for (int r = 0; r < 64; r++) Ap[(mt * K + k) * 64 + r] = A16[(mt * 64 + r) * K + k];
    for (int nt = 0; nt < N / 32; nt++)
        for (int k = 0; k < K; k++)
            for (int c = 0; c < 32; c++) Bp[(nt * K + k) * 32 + c] = B16[k * N + nt * 32 + c];
    rnb_sme_gemm_f16_kernel(Ap, Bp, C16, M, N, K);
    float *got = calloc(M * N, 4);
    for (int i = 0; i < M * N; i++) got[i] = (float)C16[i];
    double cosv = rnb_cosine(got, ref, M * N, outMaxErr);
    free(A16); free(B16); free(Af); free(Bf); free(ref); free(Ap); free(Bp); free(C16); free(got);
    return cosv;
#else
    return 0.0;
#endif
}

double rnb_sme_verify_f32(float *outMaxErr) {
    RNBSMECapabilities cap = rnb_sme_capabilities();
    if (!cap.hasSME2 || cap.svlBytes != 64) { if (outMaxErr) *outMaxErr = 0; return 0.0; }
#if RNB_HAS_SME_ASM
    const int M = 128, N = 128, K = 128;
    float *A = calloc(M * K, 4), *B = calloc(K * N, 4), *ref = calloc(M * N, 4);
    for (int i = 0; i < M * K; i++) A[i] = sinf((float)i * 0.17f) * 0.5f;
    for (int i = 0; i < K * N; i++) B[i] = cosf((float)i * 0.13f) * 0.5f;
    rnb_ref_gemm_f32(A, B, ref, M, N, K);

    float *Ap = calloc(M * K, 4), *Bp = calloc(K * N, 4), *C = calloc(M * N, 4);
    for (int mt = 0; mt < M / 32; mt++)
        for (int k = 0; k < K; k++)
            for (int r = 0; r < 32; r++) Ap[(mt * K + k) * 32 + r] = A[(mt * 32 + r) * K + k];
    for (int nt = 0; nt < N / 32; nt++)
        for (int k = 0; k < K; k++)
            for (int c = 0; c < 32; c++) Bp[(nt * K + k) * 32 + c] = B[k * N + nt * 32 + c];
    rnb_sme_gemm_f32_kernel(Ap, Bp, C, M, N, K);
    double cosv = rnb_cosine(C, ref, M * N, outMaxErr);
    free(A); free(B); free(ref); free(Ap); free(Bp); free(C);
    return cosv;
#else
    return 0.0;
#endif
}

double rnb_sme_bench_fp8_f16(int matrixN, double durationSec) {
    RNBSMECapabilities cap = rnb_sme_capabilities();
    if (!cap.hasSMEF8F16 || cap.svlBytes != 64 || matrixN <= 0 || (matrixN % 64) != 0) return 0.0;
#if RNB_HAS_SME_ASM
    return rnb_sme_bench_dispatch(2, matrixN, durationSec);
#else
    return 0.0;
#endif
}

double rnb_sme_bench_f16(int matrixN, double durationSec) {
    RNBSMECapabilities cap = rnb_sme_capabilities();
    if (!cap.hasSMEF16F16 || cap.svlBytes != 64 || matrixN <= 0 || (matrixN % 64) != 0) return 0.0;
#if RNB_HAS_SME_ASM
    return rnb_sme_bench_dispatch(1, matrixN, durationSec);
#else
    return 0.0;
#endif
}

double rnb_sme_bench_f32(int matrixN, double durationSec) {
    RNBSMECapabilities cap = rnb_sme_capabilities();
    if (!cap.hasSME2 || cap.svlBytes != 64 || matrixN <= 0 || (matrixN % 32) != 0) return 0.0;
#if RNB_HAS_SME_ASM
    return rnb_sme_bench_dispatch(0, matrixN, durationSec);
#else
    return 0.0;
#endif
}
