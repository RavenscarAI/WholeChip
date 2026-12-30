// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import BridgeObjC
import Foundation

/// Portable Swift interface to Apple Silicon ARMv9 SME2.1 multi-cluster matrix engines (M4/M5/M6).
/// Safely reports `hasSME2 == false` on M1–M3 with zero illegal instructions.
public struct SMECapabilities: Equatable, Sendable {
    public let hasSME2: Bool
    public let hasSMEF16F16: Bool
    public let hasSMEF8F16: Bool
    public let hasSMEF8F32: Bool
    public let svlBytes: Int
    public let perfLevels: Int
}

public enum SMEMatrix {
    public static func capabilities() -> SMECapabilities {
        let raw = rnb_sme_capabilities()
        return SMECapabilities(
            hasSME2: raw.hasSME2,
            hasSMEF16F16: raw.hasSMEF16F16,
            hasSMEF8F16: raw.hasSMEF8F16,
            hasSMEF8F32: raw.hasSMEF8F32,
            svlBytes: Int(raw.svlBytes),
            perfLevels: Int(raw.perfLevels)
        )
    }

    public static func verifyFP8() -> (cosine: Double, maxError: Float) {
        var maxErr: Float = 0
        let cos = rnb_sme_verify_fp8_f16(&maxErr)
        return (cos, maxErr)
    }

    public static func verifyFP16() -> (cosine: Double, maxError: Float) {
        var maxErr: Float = 0
        let cos = rnb_sme_verify_f16(&maxErr)
        return (cos, maxErr)
    }

    public static func verifyFP32() -> (cosine: Double, maxError: Float) {
        var maxErr: Float = 0
        let cos = rnb_sme_verify_f32(&maxErr)
        return (cos, maxErr)
    }

    public static func benchmarkFP8(matrixN: Int = 1024, durationSec: Double) -> Double {
        rnb_sme_bench_fp8_f16(Int32(matrixN), durationSec)
    }

    public static func benchmarkFP16(matrixN: Int = 1024, durationSec: Double) -> Double {
        rnb_sme_bench_f16(Int32(matrixN), durationSec)
    }

    public static func benchmarkFP32(matrixN: Int = 1024, durationSec: Double) -> Double {
        rnb_sme_bench_f32(Int32(matrixN), durationSec)
    }
}
