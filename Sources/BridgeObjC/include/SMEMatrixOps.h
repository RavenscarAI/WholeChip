// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

#ifndef RNB_SME_MATRIX_OPS_H
#define RNB_SME_MATRIX_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RNBSMECapabilities {
    bool hasSME2;
    bool hasSMEF16F16;
    bool hasSMEF8F16;
    bool hasSMEF8F32;
    uint32_t svlBytes;
    int32_t perfLevels;
} RNBSMECapabilities;

/// Queries ARMv9 SME2.1 hardware features safely via `sysctlbyname` (returns all-false on M1–M3).
RNBSMECapabilities rnb_sme_capabilities(void);

/// Runs a 128x128x128 numerical self-check of SME2.1 FP8 E4M3 -> FP16 GEMM against `cblas_sgemm` FP32 reference.
/// Returns cosine similarity (1.000000 on exact match) or 0.0 if SME_F8F16 is unavailable.
double rnb_sme_verify_fp8_f16(float *outMaxErr);

/// Runs a 128x128x128 numerical self-check of SME2.1 FP16 GEMM against `cblas_sgemm` FP32 reference.
double rnb_sme_verify_f16(float *outMaxErr);

/// Runs a 128x128x128 numerical self-check of SME2.1 FP32 GEMM against `cblas_sgemm` FP32 reference.
double rnb_sme_verify_f32(float *outMaxErr);

/// Sustained multi-cluster SME2.1 FP8 E4M3 -> FP16 GEMM benchmark (`1 UI + 1 BG` threads saturating
/// both the big Super/Performance SME2.1 unit and the Efficiency SME2.1 unit on Apple M6 while leaving
/// the second Super core free for GPU/ANE submission).
/// Returns achieved TFLOPS (or 0.0 if `hasSMEF8F16` is false).
double rnb_sme_bench_fp8_f16(int matrixN, double durationSec);

/// Sustained multi-cluster SME2.1 FP16 GEMM benchmark (`1 UI + 1 BG` threads).
double rnb_sme_bench_f16(int matrixN, double durationSec);

/// Sustained multi-cluster SME2.1 FP32 GEMM benchmark (`1 UI + 1 BG` threads).
double rnb_sme_bench_f32(int matrixN, double durationSec);

#ifdef __cplusplus
}
#endif

#endif
