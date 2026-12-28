// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Foundation
import Metal

/// Quantization bit-width for MLX-compatible asymmetric groupwise (`groupSize = 64`) weights.
public enum QuantBits: Int, Codable, Sendable {
    case q2 = 2
    case q3 = 3
    case q4 = 4
}

/// GPU-resident MLX-format groupwise quantized matrix (`[outRows, inCols]`, `groupSize = 64`).
/// Exact memory layout matches `mlx-community/*-MLX-{2,3,4}bit` `.safetensors` (`weight`, `scales`, `biases`)
/// for zero-repack loading on Apple Silicon unified memory.
/// Supports optional sub-buffer byte offsets (`weightOffset`, `scalesOffset`, `biasesOffset`) so
/// packed layers can share a single contiguous `MTLBuffer` slab.
public final class QuantizedMetalMatrix: @unchecked Sendable {
    public let rows: Int
    public let cols: Int
    public let bits: QuantBits
    public let groupSize: Int = 64
    public let weightBuffer: MTLBuffer
    public let scalesBuffer: MTLBuffer
    public let biasesBuffer: MTLBuffer
    public let weightOffset: Int
    public let scalesOffset: Int
    public let biasesOffset: Int

    public var totalBytes: Int {
        let groups = cols / groupSize
        let packedWordsPerRow: Int
        switch bits {
        case .q4: packedWordsPerRow = cols / 8
        case .q2: packedWordsPerRow = cols / 16
        case .q3: packedWordsPerRow = (cols / 32) * 3
        }
        return rows * packedWordsPerRow * 4 + 2 * rows * groups * 2
    }

    public init(
        device: MTLDevice,
        rows: Int,
        cols: Int,
        bits: QuantBits,
        weightBuffer: MTLBuffer,
        scalesBuffer: MTLBuffer,
        biasesBuffer: MTLBuffer,
        weightOffset: Int = 0,
        scalesOffset: Int = 0,
        biasesOffset: Int = 0
    ) {
        self.rows = rows
        self.cols = cols
        self.bits = bits
        self.weightBuffer = weightBuffer
        self.scalesBuffer = scalesBuffer
        self.biasesBuffer = biasesBuffer
        self.weightOffset = weightOffset
        self.scalesOffset = scalesOffset
        self.biasesOffset = biasesOffset
    }

    /// Allocates a quantized matrix directly on unified memory (filled with deterministic non-zero patterns
    /// for full-scale un-cached memory-bandwidth benchmarks without blowing RAM during init).
    public static func allocateDeterministic(
        device: MTLDevice,
        rows: Int,
        cols: Int,
        bits: QuantBits,
        seed: UInt32
    ) throws -> QuantizedMetalMatrix {
        precondition(cols % 64 == 0, "cols (\(cols)) must be a multiple of 64")
        let groups = cols / 64
        let packedWordsPerRow: Int
        switch bits {
        case .q4: packedWordsPerRow = cols / 8
        case .q2: packedWordsPerRow = cols / 16
        case .q3: packedWordsPerRow = (cols / 32) * 3
        }
        let wBytes = rows * packedWordsPerRow * 4
        let sbBytes = rows * groups * 2
        guard let wBuf = device.makeBuffer(length: wBytes, options: .storageModeShared),
              let sBuf = device.makeBuffer(length: sbBytes, options: .storageModeShared),
              let bBuf = device.makeBuffer(length: sbBytes, options: .storageModeShared)
        else {
            throw NSError(domain: "WholeChip.QuantizedMetalMatrix", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Failed to allocate \(wBytes + 2 * sbBytes) bytes for Q\(bits.rawValue) [\(rows), \(cols)]"
            ])
        }

        // Fast deterministic fill so every layer has unique non-zero weights (prevents OS zero-page dedup!)
        let wPtr = wBuf.contents().bindMemory(to: UInt32.self, capacity: rows * packedWordsPerRow)
        let sPtr = sBuf.contents().bindMemory(to: Float16.self, capacity: rows * groups)
        let bPtr = bBuf.contents().bindMemory(to: Float16.self, capacity: rows * groups)
        let totalWords = rows * packedWordsPerRow
        var x: UInt32 = seed ^ 0x9E3779B9
        let chunk = 4096
        var idx = 0
        while idx < totalWords {
            x = x &* 1664525 &+ 1013904223
            let end = min(idx + chunk, totalWords)
            var v = x
            for j in idx..<end {
                v ^= v << 13; v ^= v >> 17; v ^= v << 5
                wPtr[j] = v
            }
            idx = end
        }
        let scaleVal = Float16(0.015 / sqrt(Float(cols) / 256.0))
        let biasVal = Float16(-0.5 * Float((1 << bits.rawValue) - 1) * Float(scaleVal))
        let totalSB = rows * groups
        for i in 0..<totalSB {
            sPtr[i] = scaleVal
            bPtr[i] = biasVal
        }
        return QuantizedMetalMatrix(
            device: device, rows: rows, cols: cols, bits: bits,
            weightBuffer: wBuf, scalesBuffer: sBuf, biasesBuffer: bBuf
        )
    }

    /// Quantizes an fp32 row-major `[rows, cols]` matrix into exact MLX `Q2`/`Q3`/`Q4` `groupSize=64` layout.
    public static func quantize(
        device: MTLDevice,
        from fp32: [Float],
        rows: Int,
        cols: Int,
        bits: QuantBits
    ) throws -> QuantizedMetalMatrix {
        precondition(fp32.count == rows * cols && cols % 64 == 0)
        let G = 64
        let groups = cols / G
        let maxQ = Float((1 << bits.rawValue) - 1)
        let packedWordsPerRow: Int
        switch bits {
        case .q4: packedWordsPerRow = cols / 8
        case .q2: packedWordsPerRow = cols / 16
        case .q3: packedWordsPerRow = (cols / 32) * 3
        }
        var packed = [UInt32](repeating: 0, count: rows * packedWordsPerRow)
        var scales = [Float16](repeating: 0, count: rows * groups)
        var biases = [Float16](repeating: 0, count: rows * groups)

        for r in 0..<rows {
            for g in 0..<groups {
                var lo = Float.greatestFiniteMagnitude
                var hi = -Float.greatestFiniteMagnitude
                let rowOff = r * cols + g * G
                for j in 0..<G {
                    let v = fp32[rowOff + j]
                    if v < lo { lo = v }
                    if v > hi { hi = v }
                }
                let sc16 = Float16(max((hi - lo) / maxQ, 1e-6))
                let bi16 = Float16(lo)
                scales[r * groups + g] = sc16
                biases[r * groups + g] = bi16
                let scF = Float(sc16), biF = Float(bi16)
                for j in 0..<G {
                    let k = g * G + j
                    let q = UInt32(max(0, min(Int(maxQ), Int(roundf((fp32[r * cols + k] - biF) / scF)))))
                    switch bits {
                    case .q4:
                        packed[r * packedWordsPerRow + (k / 8)] |= (q << ((k % 8) * 4))
                    case .q2:
                        packed[r * packedWordsPerRow + (k / 16)] |= (q << ((k % 16) * 2))
                    case .q3:
                        let blk = k / 32
                        let bitOff = (k % 32) * 3
                        let wordInBlk = bitOff / 32
                        let shift = bitOff % 32
                        let base = r * packedWordsPerRow + blk * 3
                        packed[base + wordInBlk] |= (q << shift)
                        if shift > 29 {
                            packed[base + wordInBlk + 1] |= (q >> (32 - shift))
                        }
                    }
                }
            }
        }
        guard let wBuf = device.makeBuffer(bytes: packed, length: packed.count * 4, options: .storageModeShared),
              let sBuf = device.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared),
              let bBuf = device.makeBuffer(bytes: biases, length: biases.count * 2, options: .storageModeShared)
        else {
            throw NSError(domain: "WholeChip.QuantizedMetalMatrix", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Failed to create Metal buffers for quantized matrix"
            ])
        }
        return QuantizedMetalMatrix(
            device: device, rows: rows, cols: cols, bits: bits,
            weightBuffer: wBuf, scalesBuffer: sBuf, biasesBuffer: bBuf
        )
    }
}

/// High-throughput Metal compute library for Muse Glimmer 1.5 (30B) and general quantized LLM serving:
/// - Multi-row factored Q2/Q3/Q4 `M=1` GEMV (~125–152 GB/s on M6) + Fused `W1+W3+SwiGLU` QMV
/// - Metal 4.1 Hardware NAX `uint2b_format`/`uint4b_format` Split-K4 / Split-K8 / M=8 `matmul2d`
/// - Zero-barrier Split-K4 `simdgroup_half8x8` Metal 3.0 `M=9..16` GEMM + 4-row X-reuse `M=2..8` GEMM
/// - SIMD-parallel & Split-K8 FlashDecoding 16:1 GQA Sliding-Window Gated Attention (67×–435× faster!)
/// - Fused ResidualAdd + RMSNorm + NAX `sumX`, Fused RoPE + KV-cache write, Fused SwiGLU + `sumX`, 2-stage Argmax
public final class QuantizedMetalOps: @unchecked Sendable {
    public let device: MTLDevice

    // Public legacy pipelines (kept 100% compatible with existing direct dispatch callers)
    public let pQmv2: MTLComputePipelineState
    public let pQmv3: MTLComputePipelineState
    public let pQmv4: MTLComputePipelineState
    public let pQmm2M8: MTLComputePipelineState
    public let pQmm4M8: MTLComputePipelineState
    public let pQmm2M16: MTLComputePipelineState
    public let pQmm3M16: MTLComputePipelineState
    public let pQmm4M16: MTLComputePipelineState
    public let pNAXPrecomputeSumX: MTLComputePipelineState?
    public let pNAXQ2SplitK8: MTLComputePipelineState?
    public let pNAXQ4SplitK8: MTLComputePipelineState?
    public var hasMetal41NAX: Bool { pNAXQ2SplitK8 != nil && pNAXQ4SplitK8 != nil }
    public let pQuantEmbedGather: MTLComputePipelineState
    public let pRMSNorm: MTLComputePipelineState
    public let pRoPELocal: MTLComputePipelineState
    public let pKVCacheWrite: MTLComputePipelineState
    public let pGatedGQAAttn: MTLComputePipelineState
    public let pSwiGLU: MTLComputePipelineState
    public let pAddInPlace: MTLComputePipelineState
    public let pCopyBuf: MTLComputePipelineState
    public let pArgmaxRows: MTLComputePipelineState

    // Additional optimized internal pipelines invoked via high-level `encode*` helpers
    private let pQmv2GateUpSwiGLU: MTLComputePipelineState
    private let pQmv4GateUpSwiGLU: MTLComputePipelineState
    private let pQmm2M4: MTLComputePipelineState
    private let pQmm4M4: MTLComputePipelineState
    private let pNAXQ2SplitK4: MTLComputePipelineState?
    private let pNAXQ4SplitK4: MTLComputePipelineState?
    private let pRMSNormSumX: MTLComputePipelineState
    private let pAddRMSNorm: MTLComputePipelineState
    private let pAddRMSNormSumX: MTLComputePipelineState
    private let pFusedRoPEKVWrite: MTLComputePipelineState
    private let pGQAAttnSimd: MTLComputePipelineState
    private let pGQAAttnSplitK8: MTLComputePipelineState
    private let pSwiGLUVec4: MTLComputePipelineState
    private let pSwiGLUSumX: MTLComputePipelineState
    private let pAddInPlaceVec4: MTLComputePipelineState
    private let pArgmaxStage1: MTLComputePipelineState
    private let pArgmaxStage2: MTLComputePipelineState

    private let bufNAXSumX: MTLBuffer?
    // Tiny scratch for 2-stage parallel argmax (up to 16 rows x 64 partials x 8 bytes = 8 KB)
    private let bufArgmaxPartVal: MTLBuffer
    private let bufArgmaxPartIdx: MTLBuffer

    public init(device: MTLDevice, forceMetal3: Bool = false) throws {
        self.device = device
        let lib = try device.makeLibrary(source: Self.mslSource, options: nil)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "WholeChip.QuantizedMetalOps", code: 1, userInfo: [
                    NSLocalizedDescriptionKey: "Missing MSL kernel \(name)"
                ])
            }
            return try device.makeComputePipelineState(function: fn)
        }
        pQmv2 = try pipe("qmv_q2_g64")
        pQmv3 = try pipe("qmv_q3_g64")
        pQmv4 = try pipe("qmv_q4_g64")
        pQmv2GateUpSwiGLU = try pipe("qmv_q2_g64_gate_up_swiglu")
        pQmv4GateUpSwiGLU = try pipe("qmv_q4_g64_gate_up_swiglu")
        pQmm2M4 = try pipe("qmm_q2_g64_m4_4row")
        pQmm4M4 = try pipe("qmm_q4_g64_m4_4row")
        pQmm2M8 = try pipe("qmm_q2_g64_m8_4row")
        pQmm4M8 = try pipe("qmm_q4_g64_m8_4row")
        pQmm2M16 = try pipe("qmm_q2_g64_m16_sk4")
        pQmm3M16 = try pipe("qmm_q3_g64_m16_v2")
        pQmm4M16 = try pipe("qmm_q4_g64_m16_sk4")
        pQuantEmbedGather = try pipe("quant_embed_gather_f16")
        pRMSNorm = try pipe("muse_rmsnorm_f16")
        pRMSNormSumX = try pipe("muse_rmsnorm_sumx_f16")
        pAddRMSNorm = try pipe("muse_add_rmsnorm_f16")
        pAddRMSNormSumX = try pipe("muse_add_rmsnorm_sumx_f16")
        pRoPELocal = try pipe("muse_rope_f16")
        pKVCacheWrite = try pipe("muse_kv_write_f16")
        pFusedRoPEKVWrite = try pipe("muse_fused_rope_kv_write_f16")
        pGatedGQAAttn = try pipe("muse_gated_gqa_attn_f16")
        pGQAAttnSimd = try pipe("muse_gqa_attn_simd_f16")
        pGQAAttnSplitK8 = try pipe("muse_gqa_attn_splitk8_f16")
        pSwiGLU = try pipe("muse_swiglu_f16")
        pSwiGLUVec4 = try pipe("muse_swiglu_vec4_f16")
        pSwiGLUSumX = try pipe("muse_swiglu_sumx_f16")
        pAddInPlace = try pipe("muse_add_inplace_f16")
        pAddInPlaceVec4 = try pipe("muse_add_inplace_vec4_f16")
        pCopyBuf = try pipe("muse_copy_f16")
        pArgmaxRows = try pipe("muse_argmax_rows_f16")
        pArgmaxStage1 = try pipe("muse_argmax_stage1_f16")
        pArgmaxStage2 = try pipe("muse_argmax_stage2_f16")

        guard let pv = device.makeBuffer(length: 32 * 64 * 4, options: .storageModeShared),
              let pi = device.makeBuffer(length: 32 * 64 * 4, options: .storageModeShared)
        else {
            throw NSError(domain: "WholeChip.QuantizedMetalOps", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Failed to allocate argmax scratch buffers"
            ])
        }
        self.bufArgmaxPartVal = pv
        self.bufArgmaxPartIdx = pi

        // Dynamically compile Metal 4.1 Hardware NAX `uint2b_format` / `uint4b_format` kernels on M6+ (graceful fallback on older Macs)
        if !forceMetal3, let v41 = MTLLanguageVersion(rawValue: 0x40001) {
            let naxOpts = MTLCompileOptions()
            naxOpts.languageVersion = v41
            if let naxLib = try? device.makeLibrary(source: Self.metal41NAXSource, options: naxOpts),
               let fnSum = naxLib.makeFunction(name: "nax_precompute_x_group_sums"),
               let fnQ2SK8 = naxLib.makeFunction(name: "nax_hwq2_splitk8"),
               let fnQ4SK8 = naxLib.makeFunction(name: "nax_hwq4_shuf_splitk8"),
               let fnQ2SK4 = naxLib.makeFunction(name: "nax_hwq2_splitk4"),
               let fnQ4SK4 = naxLib.makeFunction(name: "nax_hwq4_splitk4"),
               let pSum = try? device.makeComputePipelineState(function: fnSum),
               let pQ2_8 = try? device.makeComputePipelineState(function: fnQ2SK8),
               let pQ4_8 = try? device.makeComputePipelineState(function: fnQ4SK8),
               let pQ2_4 = try? device.makeComputePipelineState(function: fnQ2SK4),
               let pQ4_4 = try? device.makeComputePipelineState(function: fnQ4SK4),
               let sumBuf = device.makeBuffer(length: 16 * 1024 * 4, options: .storageModeShared)
            {
                self.pNAXPrecomputeSumX = pSum
                self.pNAXQ2SplitK8 = pQ2_8
                self.pNAXQ4SplitK8 = pQ4_8
                self.pNAXQ2SplitK4 = pQ2_4
                self.pNAXQ4SplitK4 = pQ4_4
                self.bufNAXSumX = sumBuf
            } else {
                self.pNAXPrecomputeSumX = nil
                self.pNAXQ2SplitK8 = nil; self.pNAXQ4SplitK8 = nil
                self.pNAXQ2SplitK4 = nil; self.pNAXQ4SplitK4 = nil
                self.bufNAXSumX = nil
            }
        } else {
            self.pNAXPrecomputeSumX = nil
            self.pNAXQ2SplitK8 = nil; self.pNAXQ4SplitK8 = nil
            self.pNAXQ2SplitK4 = nil; self.pNAXQ4SplitK4 = nil
            self.bufNAXSumX = nil
        }
    }

    public func encodePrecomputeSumX(
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        m: Int,
        k: Int,
        xOffset: Int = 0
    ) {
        // Only needed when Metal 4.1 NAX path will execute (M = 9..16); M = 2..8 uses faster register 4-row kernels!
        guard m >= 9, m <= 16, k % 64 == 0, (k / 64) <= 1024,
              let pSum = pNAXPrecomputeSumX, let sumBuf = bufNAXSumX else { return }
        let numGroups = k >> 6
        var sumDims = SIMD2<UInt32>(UInt32(m), UInt32(numGroups))
        enc.setComputePipelineState(pSum)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(sumBuf, offset: 0, index: 1)
        enc.setBytes(&sumDims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)
        enc.dispatchThreads(MTLSize(width: numGroups, height: m, depth: 1), threadsPerThreadgroup: MTLSize(width: min(32, numGroups), height: 1, depth: 1))
    }

    /// Dispatches the fastest quantized matmul `Y[M, N] = X[M, K] @ W[N, K]^T` for `M` tokens.
    /// Honors `w.weightOffset`, `w.scalesOffset`, `w.biasesOffset` for single-slab streaming buffers!
    public func encodeLinear(
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        w: QuantizedMetalMatrix,
        y: MTLBuffer,
        m: Int,
        sumXPrecomputed: Bool = false,
        xOffset: Int = 0,
        yOffset: Int = 0
    ) {
        let N = w.rows
        let K = w.cols
        if m == 1 {
            var dims = (UInt32(1), UInt32(N), UInt32(K))
            enc.setBuffer(x, offset: xOffset, index: 0)
            enc.setBuffer(w.weightBuffer, offset: w.weightOffset, index: 1)
            enc.setBuffer(w.scalesBuffer, offset: w.scalesOffset, index: 2)
            enc.setBuffer(w.biasesBuffer, offset: w.biasesOffset, index: 3)
            enc.setBuffer(y, offset: yOffset, index: 4)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 5)
            switch w.bits {
            case .q2:
                // 4 rows/simdgroup, 4 sg/TG = 16 rows/TG (125-149 GB/s on M6!)
                enc.setComputePipelineState(pQmv2)
                enc.dispatchThreadgroups(MTLSize(width: (N + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            case .q4:
                // 2 rows/simdgroup, 4 sg/TG = 8 rows/TG (132-152 GB/s on M6!)
                enc.setComputePipelineState(pQmv4)
                enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            case .q3:
                // 1 row/simdgroup, 4 sg/TG = 4 rows/TG
                enc.setComputePipelineState(pQmv3)
                enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            return
        }

        // Fast 4-row X-reuse register kernels for M = 2..8 on Q2 & Q4 (72-81 GB/s Q2, 114-125 GB/s Q4, zero sumX needed!)
        if m <= 8 && (w.bits == .q2 || w.bits == .q4) {
            var dims = (UInt32(m), UInt32(N), UInt32(K))
            if m <= 4 {
                enc.setComputePipelineState(w.bits == .q2 ? pQmm2M4 : pQmm4M4)
            } else {
                enc.setComputePipelineState(w.bits == .q2 ? pQmm2M8 : pQmm4M8)
            }
            enc.setBuffer(x, offset: xOffset, index: 0)
            enc.setBuffer(w.weightBuffer, offset: w.weightOffset, index: 1)
            enc.setBuffer(w.scalesBuffer, offset: w.scalesOffset, index: 2)
            enc.setBuffer(w.biasesBuffer, offset: w.biasesOffset, index: 3)
            enc.setBuffer(y, offset: yOffset, index: 4)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }

        // Metal 4.1 Hardware NAX `uint2b_format` / `uint4b_format` Split-K4 / Split-K8 path for M = 9..16
        if m >= 9, m <= 16, K % 64 == 0, (K / 64) <= 1024,
           let sumBuf = bufNAXSumX,
           w.bits == .q2 || w.bits == .q4
        {
            let useSK8 = (K >= 12288)
            let chosenPipe: MTLComputePipelineState? = useSK8
                ? ((w.bits == .q2) ? pNAXQ2SplitK8 : pNAXQ4SplitK8)
                : ((w.bits == .q2) ? pNAXQ2SplitK4 : pNAXQ4SplitK4)
            let tgWidth = useSK8 ? 256 : 128
            if let pNAX = chosenPipe {
                if !sumXPrecomputed {
                    encodePrecomputeSumX(encoder: enc, x: x, m: m, k: K, xOffset: xOffset)
                }
                var dims = SIMD3<UInt32>(UInt32(m), UInt32(N), UInt32(K))
                enc.setComputePipelineState(pNAX)
                enc.setBuffer(x, offset: xOffset, index: 0)
                enc.setBuffer(w.weightBuffer, offset: w.weightOffset, index: 1)
                enc.setBuffer(w.scalesBuffer, offset: w.scalesOffset, index: 2)
                enc.setBuffer(w.biasesBuffer, offset: w.biasesOffset, index: 3)
                enc.setBuffer(sumBuf, offset: 0, index: 4)
                enc.setBuffer(y, offset: yOffset, index: 5)
                enc.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (N + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1))
                return
            }
        }

        // Tiled simdgroup_half8x8 Metal 3.0 path in chunks of 16 tokens (supports M=9..16 verify & long prompt prefill!)
        let p: MTLComputePipelineState
        let rowsPerTG: Int
        switch w.bits {
        case .q2: p = pQmm2M16; rowsPerTG = 16
        case .q3: p = pQmm3M16; rowsPerTG = 64
        case .q4: p = pQmm4M16; rowsPerTG = 16
        }
        enc.setComputePipelineState(p)
        var mOff = 0
        while mOff < m {
            let chunkM = min(16, m - mOff)
            var dims = (UInt32(chunkM), UInt32(N), UInt32(K))
            enc.setBuffer(x, offset: xOffset + mOff * K * 2, index: 0)
            enc.setBuffer(w.weightBuffer, offset: w.weightOffset, index: 1)
            enc.setBuffer(w.scalesBuffer, offset: w.scalesOffset, index: 2)
            enc.setBuffer(w.biasesBuffer, offset: w.biasesOffset, index: 3)
            enc.setBuffer(y, offset: yOffset + mOff * N * 2, index: 4)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + rowsPerTG - 1) / rowsPerTG, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            mOff += chunkM
        }
    }

    // MARK: - High-Level Fused & SIMD-Parallel Transformer Encoders

    /// Vectorized `half4` + `simd_sum` RMSNorm. When `precomputeSumX` is true (and Metal 4.1 NAX is active
    /// with `2 <= m <= 16`, `d % 64 == 0`), computes `bufNAXSumX` in the SAME pass with zero extra memory reads!
    public func encodeRMSNorm(
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        gamma: MTLBuffer,
        out: MTLBuffer,
        m: Int,
        d: Int,
        eps: Float,
        precomputeSumX: Bool = false
    ) {
        var rp = (UInt32(m), UInt32(d), eps)
        if precomputeSumX, m >= 9, m <= 16, d % 64 == 0, (d / 64) <= 1024, let sumBuf = bufNAXSumX {
            enc.setComputePipelineState(pRMSNormSumX)
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(gamma, offset: 0, index: 1)
            enc.setBuffer(out, offset: 0, index: 2)
            enc.setBuffer(sumBuf, offset: 0, index: 3)
            enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 4)
        } else {
            enc.setComputePipelineState(pRMSNorm)
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(gamma, offset: 0, index: 1)
            enc.setBuffer(out, offset: 0, index: 2)
            enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 3)
        }
        enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Fused `x += residual` + `out = RMSNorm(x, gamma)` (+ optional NAX `sumX` precomputation) in ONE dispatch!
    /// Eliminates `pAddInPlace`, `pRMSNorm`, and `encodePrecomputeSumX` (3 dispatches -> 1, 2.5x less memory traffic).
    public func encodeFusedAddRMSNorm(
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        residual: MTLBuffer,
        gamma: MTLBuffer,
        out: MTLBuffer,
        m: Int,
        d: Int,
        eps: Float,
        precomputeSumX: Bool = false
    ) {
        var rp = (UInt32(m), UInt32(d), eps)
        if precomputeSumX, m >= 9, m <= 16, d % 64 == 0, (d / 64) <= 1024, let sumBuf = bufNAXSumX {
            enc.setComputePipelineState(pAddRMSNormSumX)
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(residual, offset: 0, index: 1)
            enc.setBuffer(gamma, offset: 0, index: 2)
            enc.setBuffer(out, offset: 0, index: 3)
            enc.setBuffer(sumBuf, offset: 0, index: 4)
            enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 5)
        } else {
            enc.setComputePipelineState(pAddRMSNorm)
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(residual, offset: 0, index: 1)
            enc.setBuffer(gamma, offset: 0, index: 2)
            enc.setBuffer(out, offset: 0, index: 3)
            enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 4)
        }
        enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Fused Local-RoPE (on Q and K when `applyRoPE == true`) + Ring-Buffer KV-Cache Write (K and V) in ONE dispatch!
    public func encodeFusedRoPEKVWrite(
        encoder enc: MTLComputeCommandEncoder,
        q: MTLBuffer,
        k: MTLBuffer,
        v: MTLBuffer,
        kCache: MTLBuffer,
        vCache: MTLBuffer,
        m: Int,
        qHeads: Int,
        kvHeads: Int,
        headDim: Int,
        startPos: Int,
        capacity: Int,
        theta: Float,
        applyRoPE: Bool
    ) {
        let halfHD = headDim >> 1
        var fp = (
            UInt32(m), UInt32(qHeads), UInt32(kvHeads), UInt32(headDim),
            UInt32(startPos), UInt32(capacity), UInt32(applyRoPE ? 1 : 0), Float(log2(theta))
        )
        enc.setComputePipelineState(pFusedRoPEKVWrite)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(k, offset: 0, index: 1)
        enc.setBuffer(v, offset: 0, index: 2)
        enc.setBuffer(kCache, offset: 0, index: 3)
        enc.setBuffer(vCache, offset: 0, index: 4)
        enc.setBytes(&fp, length: MemoryLayout.size(ofValue: fp), index: 5)
        // Dispatch over max(qHeads, kvHeads) * halfHD * m (for global layers only kvHeads * halfHD * m is needed!)
        let activeHeads = applyRoPE ? max(qHeads, kvHeads) : kvHeads
        let total = m * activeHeads * halfHD
        let tg = min(pFusedRoPEKVWrite.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: total, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    /// SIMD-parallel & Split-K8 FlashDecoding 16:1 GQA Sliding-Window/Global Gated Attention.
    /// 67x–435x faster than legacy 1-thread/head `pGatedGQAAttn`, with zero register spill and coalesced `half4` loads!
    public func encodeGatedGQAAttention(
        encoder enc: MTLComputeCommandEncoder,
        q: MTLBuffer,
        gate: MTLBuffer,
        kCache: MTLBuffer,
        vCache: MTLBuffer,
        out: MTLBuffer,
        m: Int,
        qHeads: Int,
        kvHeads: Int,
        headDim: Int,
        startPos: Int,
        capacity: Int,
        windowSize: Int,
        hasGate: Bool,
        scale: Float
    ) {
        var ap = (
            UInt32(m), UInt32(qHeads), UInt32(kvHeads), UInt32(headDim),
            UInt32(startPos), UInt32(capacity), UInt32(windowSize), UInt32(hasGate ? 1 : 0), scale
        )
        let totalHeads = m * qHeads
        let maxSeqLen = windowSize > 0 ? min(startPos + m, windowSize) : (startPos + m)
        // Split-K8 FlashDecoding dominates for small M (M<=4) or medium/long context (seqLen>=256) on HD=64/128!
        let useSplitK8 = (headDim == 128 || headDim == 64) && (m <= 4 || maxSeqLen >= 256)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(gate, offset: 0, index: 1)
        enc.setBuffer(kCache, offset: 0, index: 2)
        enc.setBuffer(vCache, offset: 0, index: 3)
        enc.setBuffer(out, offset: 0, index: 4)
        enc.setBytes(&ap, length: MemoryLayout.size(ofValue: ap), index: 5)
        if useSplitK8 {
            enc.setComputePipelineState(pGQAAttnSplitK8)
            enc.dispatchThreadgroups(MTLSize(width: totalHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pGQAAttnSimd)
            enc.dispatchThreadgroups(MTLSize(width: (totalHeads + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    /// Fused SwiGLU FFN Gate+Up projection (`out = silu(x @ w1^T) * (x @ w3^T)`).
    /// - For `M == 1` (`Q2`/`Q4`): ONE fused QMV kernel reading `x` ONCE, writing `out` directly (zero `h1`/`h3` DRAM traffic!).
    /// - For `M >= 2`: runs optimal quantized linears + fused `half4` `SwiGLU` (and optionally computes NAX `sumX`
    ///   for `w2` inside the SwiGLU kernel itself!).
    public func encodeFusedGateUpSwiGLU(
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        w1: QuantizedMetalMatrix,
        w3: QuantizedMetalMatrix,
        h1Scratch: MTLBuffer,
        h3Scratch: MTLBuffer,
        out: MTLBuffer,
        m: Int,
        sumXPrecomputed: Bool = false,
        precomputeOutSumX: Bool = false
    ) {
        let N = w1.rows
        let K = w1.cols
        if m == 1 && w1.bits == w3.bits && (w1.bits == .q2 || w1.bits == .q4) {
            var dims = (UInt32(1), UInt32(N), UInt32(K))
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(w1.weightBuffer, offset: w1.weightOffset, index: 1)
            enc.setBuffer(w1.scalesBuffer, offset: w1.scalesOffset, index: 2)
            enc.setBuffer(w1.biasesBuffer, offset: w1.biasesOffset, index: 3)
            enc.setBuffer(w3.weightBuffer, offset: w3.weightOffset, index: 4)
            enc.setBuffer(w3.scalesBuffer, offset: w3.scalesOffset, index: 5)
            enc.setBuffer(w3.biasesBuffer, offset: w3.biasesOffset, index: 6)
            enc.setBuffer(out, offset: 0, index: 7)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 8)
            if w1.bits == .q2 {
                // 2 pairs (4 rows total) per sg, 4 sg/TG = 8 hidden rows/TG
                enc.setComputePipelineState(pQmv2GateUpSwiGLU)
                enc.dispatchThreadgroups(MTLSize(width: (N + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                // 1 pair (2 rows total) per sg, 4 sg/TG = 4 hidden rows/TG
                enc.setComputePipelineState(pQmv4GateUpSwiGLU)
                enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            return
        }

        if !sumXPrecomputed && m >= 2 {
            encodePrecomputeSumX(encoder: enc, x: x, m: m, k: K)
        }
        encodeLinear(encoder: enc, x: x, w: w1, y: h1Scratch, m: m, sumXPrecomputed: true)
        encodeLinear(encoder: enc, x: x, w: w3, y: h3Scratch, m: m, sumXPrecomputed: true)

        if precomputeOutSumX, m >= 9, m <= 16, N % 64 == 0, (N / 64) <= 1024, let sumBuf = bufNAXSumX {
            let numGroups = N >> 6
            var sp = SIMD2<UInt32>(UInt32(m), UInt32(numGroups))
            enc.setComputePipelineState(pSwiGLUSumX)
            enc.setBuffer(h1Scratch, offset: 0, index: 0)
            enc.setBuffer(h3Scratch, offset: 0, index: 1)
            enc.setBuffer(out, offset: 0, index: 2)
            enc.setBuffer(sumBuf, offset: 0, index: 3)
            enc.setBytes(&sp, length: MemoryLayout<SIMD2<UInt32>>.size, index: 4)
            // 16 half-warps (256 threads) per TG -> 16 groups per TG along width, m rows along height
            enc.dispatchThreadgroups(MTLSize(width: (numGroups + 15) / 16, height: m, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else if (m * N) % 4 == 0 {
            var n4 = UInt32((m * N) >> 2)
            enc.setComputePipelineState(pSwiGLUVec4)
            enc.setBuffer(h1Scratch, offset: 0, index: 0)
            enc.setBuffer(h3Scratch, offset: 0, index: 1)
            enc.setBuffer(out, offset: 0, index: 2)
            enc.setBytes(&n4, length: 4, index: 3)
            let tg = min(pSwiGLUVec4.maxTotalThreadsPerThreadgroup, 256)
            enc.dispatchThreads(MTLSize(width: Int(n4), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        } else {
            var n = UInt32(m * N)
            enc.setComputePipelineState(pSwiGLU)
            enc.setBuffer(h1Scratch, offset: 0, index: 0)
            enc.setBuffer(h3Scratch, offset: 0, index: 1)
            enc.setBuffer(out, offset: 0, index: 2)
            enc.setBytes(&n, length: 4, index: 3)
            let tg = min(pSwiGLU.maxTotalThreadsPerThreadgroup, 256)
            enc.dispatchThreads(MTLSize(width: m * N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        }
    }

    /// Vectorized `half4` in-place residual add `a += b`.
    public func encodeAddInPlace(
        encoder enc: MTLComputeCommandEncoder,
        a: MTLBuffer,
        b: MTLBuffer,
        count: Int
    ) {
        if count % 4 == 0 {
            var n4 = UInt32(count >> 2)
            enc.setComputePipelineState(pAddInPlaceVec4)
            enc.setBuffer(a, offset: 0, index: 0)
            enc.setBuffer(b, offset: 0, index: 1)
            enc.setBytes(&n4, length: 4, index: 2)
            let tg = min(pAddInPlaceVec4.maxTotalThreadsPerThreadgroup, 256)
            enc.dispatchThreads(MTLSize(width: Int(n4), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        } else {
            var n = UInt32(count)
            enc.setComputePipelineState(pAddInPlace)
            enc.setBuffer(a, offset: 0, index: 0)
            enc.setBuffer(b, offset: 0, index: 1)
            enc.setBytes(&n, length: 4, index: 2)
            let tg = min(pAddInPlace.maxTotalThreadsPerThreadgroup, 256)
            enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        }
    }

    /// High-bandwidth 2-stage multi-TG `half4` + `simd_max` argmax over `[m, vocabSize]`.
    public func encodeArgmaxRows(
        encoder enc: MTLComputeCommandEncoder,
        logits: MTLBuffer,
        outTokens: MTLBuffer,
        m: Int,
        vocabSize: Int
    ) {
        if vocabSize >= 32768 && m <= 32 {
            let numParts = 64
            var dims = (UInt32(m), UInt32(vocabSize), UInt32(numParts))
            enc.setComputePipelineState(pArgmaxStage1)
            enc.setBuffer(logits, offset: 0, index: 0)
            enc.setBuffer(bufArgmaxPartVal, offset: 0, index: 1)
            enc.setBuffer(bufArgmaxPartIdx, offset: 0, index: 2)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 3)
            enc.dispatchThreadgroups(MTLSize(width: numParts, height: m, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            enc.setComputePipelineState(pArgmaxStage2)
            enc.setBuffer(bufArgmaxPartVal, offset: 0, index: 0)
            enc.setBuffer(bufArgmaxPartIdx, offset: 0, index: 1)
            enc.setBuffer(outTokens, offset: 0, index: 2)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 3)
            enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        } else {
            var dims = (UInt32(m), UInt32(vocabSize), UInt32(0))
            enc.setComputePipelineState(pArgmaxRows)
            enc.setBuffer(logits, offset: 0, index: 0)
            enc.setBuffer(outTokens, offset: 0, index: 1)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 2)
            enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    // MARK: - Complete Runtime-Compiled MSL Kernel Suite

    private static let mslSource = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    struct QDims { uint M; uint N; uint K; };
    struct RMSP { uint M; uint D; float eps; };
    struct RoPEP { uint M; uint numHeads; uint headDim; uint startPos; float theta; };
    struct KVW { uint M; uint kvHeads; uint headDim; uint startPos; uint capacity; };
    struct FusedRoPEKVP {
        uint M; uint qHeads; uint kvHeads; uint headDim;
        uint startPos; uint capacity; uint applyRoPE; float log2Theta;
    };
    struct AttnP {
        uint M; uint qHeads; uint kvHeads; uint headDim;
        uint startPos; uint capacity; uint windowSize; uint hasGate; float scale;
    };
    struct EmbedP { uint M; uint D; uint bits; };

    // ==================== QUANTIZED M=1 GEMV KERNELS (MLX groupSize=64) ====================

    // 2-row-per-simdgroup Q4 M=1 GEMV (uint2 = 16 weights/lane, factored sc*dot + bi*sumX -> 132-152 GB/s on M6!)
    kernel void qmv_q4_g64(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 2;
        if (row0 >= p.N) return;
        uint r1 = min(row0 + 1, p.N - 1);
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 3;
        uint gInWave = lane >> 2; // 0..7
        uint sub = lane & 3;      // 0..3 -> uint2 = 16 elems

        float a0 = 0.0f, a1 = 0.0f;
        for (uint gBase = 0; gBase < numGroups; gBase += 8) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint kBase = (g << 6) + (sub << 4);
                half4 x0 = *(device const half4*)(X + kBase + 0);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                half4 x2 = *(device const half4*)(X + kBase + 8);
                half4 x3 = *(device const half4*)(X + kBase + 12);
                half4 sx4 = (x0 + x1) + (x2 + x3);
                float sx = float(sx4.x + sx4.y) + float(sx4.z + sx4.w);
                uint wOff = g * 8 + sub * 2;

                {
                    uint2 pk2 = *(device const uint2*)(W + row0 * wStride + wOff);
                    uint pk = pk2.x;
                    half4 qs = x0 * half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu));
                    qs += x1 * half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu));
                    pk = pk2.y;
                    qs += x2 * half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu));
                    qs += x3 * half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu));
                    float qd = float(qs.x + qs.y) + float(qs.z + qs.w);
                    uint sbi = row0 * numGroups + g;
                    a0 = fma(qd, float(S[sbi]), fma(sx, float(B[sbi]), a0));
                }
                {
                    uint2 pk2 = *(device const uint2*)(W + r1 * wStride + wOff);
                    uint pk = pk2.x;
                    half4 qs = x0 * half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu));
                    qs += x1 * half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu));
                    pk = pk2.y;
                    qs += x2 * half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu));
                    qs += x3 * half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu));
                    float qd = float(qs.x + qs.y) + float(qs.z + qs.w);
                    uint sbi = r1 * numGroups + g;
                    a1 = fma(qd, float(S[sbi]), fma(sx, float(B[sbi]), a1));
                }
            }
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (lane == 0) {
            Y[row0] = half(a0);
            if (row0 + 1 < p.N) Y[row0 + 1] = half(a1);
        }
    }

    // 4-row-per-simdgroup Q2 M=1 GEMV (4 lanes/group, 1 uint32 = 16 weights/lane, factored sc*dot + bi*sumX -> 125-149 GB/s!)
    kernel void qmv_q2_g64(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 >= p.N) return;
        uint r1 = min(row0 + 1, p.N - 1);
        uint r2 = min(row0 + 2, p.N - 1);
        uint r3 = min(row0 + 3, p.N - 1);
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 4;
        uint gInWave = lane >> 2; // 0..7
        uint sub = lane & 3;      // 0..3 -> 1 uint32 = 16 elems

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint gBase = 0; gBase < numGroups; gBase += 8) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint kBase = (g << 6) + (sub << 4);
                half4 x0 = *(device const half4*)(X + kBase + 0);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                half4 x2 = *(device const half4*)(X + kBase + 8);
                half4 x3 = *(device const half4*)(X + kBase + 12);
                half4 sx4 = (x0 + x1) + (x2 + x3);
                float sx = float(sx4.x + sx4.y) + float(sx4.z + sx4.w);
                uint wOff = g * 4 + sub;

                #define QMV_Q2_ROW(ACC, R) { \\
                    uint pk = W[(R) * wStride + wOff]; \\
                    half4 qs = x0 * half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)); \\
                    qs += x1 * half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)); \\
                    qs += x2 * half4(half((pk >> 16) & 3u), half((pk >> 18) & 3u), half((pk >> 20) & 3u), half((pk >> 22) & 3u)); \\
                    qs += x3 * half4(half((pk >> 24) & 3u), half((pk >> 26) & 3u), half((pk >> 28) & 3u), half((pk >> 30) & 3u)); \\
                    float qd = float(qs.x + qs.y) + float(qs.z + qs.w); \\
                    uint sbi = (R) * numGroups + g; \\
                    ACC = fma(qd, float(S[sbi]), fma(sx, float(B[sbi]), ACC)); \\
                }
                QMV_Q2_ROW(a0, row0);
                QMV_Q2_ROW(a1, r1);
                QMV_Q2_ROW(a2, r2);
                QMV_Q2_ROW(a3, r3);
                #undef QMV_Q2_ROW
            }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            Y[row0] = half(a0);
            if (row0 + 1 < p.N) Y[row0 + 1] = half(a1);
            if (row0 + 2 < p.N) Y[row0 + 2] = half(a2);
            if (row0 + 3 < p.N) Y[row0 + 3] = half(a3);
        }
    }

    // Fused W1 + W3 + SwiGLU Q2 M=1 GEMV (reads X ONCE, zero H1/H3 intermediate buffers!)
    kernel void qmv_q2_g64_gate_up_swiglu(
        device const half* X [[buffer(0)]],
        device const uint* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]], device const half* B1 [[buffer(3)]],
        device const uint* W3 [[buffer(4)]], device const half* S3 [[buffer(5)]], device const half* B3 [[buffer(6)]],
        device half* Y [[buffer(7)]],
        constant QDims& p [[buffer(8)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 2;
        if (row0 >= p.N) return;
        uint row1 = min(row0 + 1, p.N - 1);
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 4;
        uint gInWave = lane >> 2;
        uint sub = lane & 3;

        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (uint gBase = 0; gBase < numGroups; gBase += 8) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint kBase = (g << 6) + (sub << 4);
                half4 x0 = *(device const half4*)(X + kBase + 0);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                half4 x2 = *(device const half4*)(X + kBase + 8);
                half4 x3 = *(device const half4*)(X + kBase + 12);
                half4 sx4 = (x0 + x1) + (x2 + x3);
                float sx = float(sx4.x + sx4.y) + float(sx4.z + sx4.w);
                uint wOff = g * 4 + sub;

                #define QMV_Q2_PAIR(ACC, WBUF, SBUF, BBUF, R) { \\
                    uint pk = WBUF[(R) * wStride + wOff]; \\
                    half4 qs = x0 * half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)); \\
                    qs += x1 * half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)); \\
                    qs += x2 * half4(half((pk >> 16) & 3u), half((pk >> 18) & 3u), half((pk >> 20) & 3u), half((pk >> 22) & 3u)); \\
                    qs += x3 * half4(half((pk >> 24) & 3u), half((pk >> 26) & 3u), half((pk >> 28) & 3u), half((pk >> 30) & 3u)); \\
                    float qd = float(qs.x + qs.y) + float(qs.z + qs.w); \\
                    uint sbi = (R) * numGroups + g; \\
                    ACC = fma(qd, float(SBUF[sbi]), fma(sx, float(BBUF[sbi]), ACC)); \\
                }
                QMV_Q2_PAIR(g0, W1, S1, B1, row0);
                QMV_Q2_PAIR(g1, W1, S1, B1, row1);
                QMV_Q2_PAIR(u0, W3, S3, B3, row0);
                QMV_Q2_PAIR(u1, W3, S3, B3, row1);
                #undef QMV_Q2_PAIR
            }
        }
        g0 = simd_sum(g0); g1 = simd_sum(g1);
        u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (lane == 0) {
            Y[row0] = half((g0 / (1.0f + exp(-g0))) * u0);
            if (row0 + 1 < p.N) Y[row0 + 1] = half((g1 / (1.0f + exp(-g1))) * u1);
        }
    }

    // Fused W1 + W3 + SwiGLU Q4 M=1 GEMV (reads X ONCE, zero H1/H3 intermediate buffers!)
    kernel void qmv_q4_g64_gate_up_swiglu(
        device const half* X [[buffer(0)]],
        device const uint* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]], device const half* B1 [[buffer(3)]],
        device const uint* W3 [[buffer(4)]], device const half* S3 [[buffer(5)]], device const half* B3 [[buffer(6)]],
        device half* Y [[buffer(7)]],
        constant QDims& p [[buffer(8)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 3;
        uint gInWave = lane >> 2;
        uint sub = lane & 3;

        float gAcc = 0.0f, uAcc = 0.0f;
        for (uint gBase = 0; gBase < numGroups; gBase += 8) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint kBase = (g << 6) + (sub << 4);
                half4 x0 = *(device const half4*)(X + kBase + 0);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                half4 x2 = *(device const half4*)(X + kBase + 8);
                half4 x3 = *(device const half4*)(X + kBase + 12);
                half4 sx4 = (x0 + x1) + (x2 + x3);
                float sx = float(sx4.x + sx4.y) + float(sx4.z + sx4.w);
                uint wOff = row * wStride + g * 8 + sub * 2;
                uint sbi = row * numGroups + g;

                #define QMV_Q4_PAIR(ACC, WBUF, SBUF, BBUF) { \\
                    uint2 pk2 = *(device const uint2*)(WBUF + wOff); \\
                    uint pk = pk2.x; \\
                    half4 qs = x0 * half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)); \\
                    qs += x1 * half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)); \\
                    pk = pk2.y; \\
                    qs += x2 * half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)); \\
                    qs += x3 * half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)); \\
                    float qd = float(qs.x + qs.y) + float(qs.z + qs.w); \\
                    ACC = fma(qd, float(SBUF[sbi]), fma(sx, float(BBUF[sbi]), ACC)); \\
                }
                QMV_Q4_PAIR(gAcc, W1, S1, B1);
                QMV_Q4_PAIR(uAcc, W3, S3, B3);
                #undef QMV_Q4_PAIR
            }
        }
        gAcc = simd_sum(gAcc);
        uAcc = simd_sum(uAcc);
        if (lane == 0) {
            Y[row] = half((gAcc / (1.0f + exp(-gAcc))) * uAcc);
        }
    }

    // Vectorized half4 Q3 M=1 GEMV (eliminates float q[32] stack spill!)
    kernel void qmv_q3_g64(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wRow = row * ((p.K >> 5) * 3);
        uint sbRow = row * numGroups;

        float acc = 0.0f;
        uint gInWave = lane >> 1;
        uint halfG = lane & 1;
        for (uint gBase = 0; gBase < numGroups; gBase += 16) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint base = wRow + (g * 2 + halfG) * 3;
                uint w0 = W[base + 0], w1 = W[base + 1], w2 = W[base + 2];
                uint kBase = (g << 6) + (halfG << 5);
                half4 x0 = *(device const half4*)(X + kBase + 0);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                half4 x2 = *(device const half4*)(X + kBase + 8);
                half4 x3 = *(device const half4*)(X + kBase + 12);
                half4 x4 = *(device const half4*)(X + kBase + 16);
                half4 x5 = *(device const half4*)(X + kBase + 20);
                half4 x6 = *(device const half4*)(X + kBase + 24);
                half4 x7 = *(device const half4*)(X + kBase + 28);
                half4 sx4 = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
                half4 qs = x0 * half4(half(w0 & 7u), half((w0 >> 3) & 7u), half((w0 >> 6) & 7u), half((w0 >> 9) & 7u));
                qs += x1 * half4(half((w0 >> 12) & 7u), half((w0 >> 15) & 7u), half((w0 >> 18) & 7u), half((w0 >> 21) & 7u));
                qs += x2 * half4(half((w0 >> 24) & 7u), half((w0 >> 27) & 7u), half(((w0 >> 30) | ((w1 & 1u) << 2)) & 7u), half((w1 >> 1) & 7u));
                qs += x3 * half4(half((w1 >> 4) & 7u), half((w1 >> 7) & 7u), half((w1 >> 10) & 7u), half((w1 >> 13) & 7u));
                qs += x4 * half4(half((w1 >> 16) & 7u), half((w1 >> 19) & 7u), half((w1 >> 22) & 7u), half((w1 >> 25) & 7u));
                qs += x5 * half4(half((w1 >> 28) & 7u), half(((w1 >> 31) | ((w2 & 3u) << 1)) & 7u), half((w2 >> 2) & 7u), half((w2 >> 5) & 7u));
                qs += x6 * half4(half((w2 >> 8) & 7u), half((w2 >> 11) & 7u), half((w2 >> 14) & 7u), half((w2 >> 17) & 7u));
                qs += x7 * half4(half((w2 >> 20) & 7u), half((w2 >> 23) & 7u), half((w2 >> 26) & 7u), half((w2 >> 29) & 7u));
                float sx = float(sx4.x + sx4.y) + float(sx4.z + sx4.w);
                float sqx = float(qs.x + qs.y) + float(qs.z + qs.w);
                acc = fma(sqx, float(S[sbRow + g]), fma(sx, float(B[sbRow + g]), acc));
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) Y[row] = half(acc);
    }

    // ==================== METAL 3.0 4-ROW X-REUSE M=2..8 KERNELS ====================

    template<uint MAX_M>
    inline void qmm_q2_m_4row_impl(
        device const half* X, device const uint* W, device const half* S, device const half* B,
        device half* Y, constant QDims& p, uint tgId, uint sgId, uint lane
    ) {
        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 >= p.N) return;
        uint r1 = min(row0 + 1, p.N - 1);
        uint r2 = min(row0 + 2, p.N - 1);
        uint r3 = min(row0 + 3, p.N - 1);
        uint numGroups = p.K >> 6;
        device const ushort* W16 = (device const ushort*)W;
        uint wStride16 = p.K >> 3;

        float f0[MAX_M], f1[MAX_M], f2[MAX_M], f3[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { f0[m] = 0; f1[m] = 0; f2[m] = 0; f3[m] = 0; }

        uint gInWave = lane >> 3;
        uint sub = lane & 7;
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint wOff = g * 8 + sub;
                uint kBase = (g << 6) + (sub << 3);

                half4 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
                #define UNPACK_Q2_16(RA, RB, R) { \\
                    half sc = S[(R) * numGroups + g], bi = B[(R) * numGroups + g]; \\
                    ushort pk = W16[(R) * wStride16 + wOff]; \\
                    RA = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi; \\
                    RB = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi; \\
                }
                UNPACK_Q2_16(r0a, r0b, row0);
                UNPACK_Q2_16(r1a, r1b, r1);
                UNPACK_Q2_16(r2a, r2b, r2);
                UNPACK_Q2_16(r3a, r3b, r3);
                #undef UNPACK_Q2_16

                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    uint ms = min(m, p.M - 1);
                    device const half* xm = X + ms * p.K + kBase;
                    half4 xa = *(device const half4*)(xm);
                    half4 xb = *(device const half4*)(xm + 4);
                    half4 t0 = xa * r0a + xb * r0b;
                    half4 t1 = xa * r1a + xb * r1b;
                    half4 t2 = xa * r2a + xb * r2b;
                    half4 t3 = xa * r3a + xb * r3b;
                    f0[m] += float(t0.x + t0.y) + float(t0.z + t0.w);
                    f1[m] += float(t1.x + t1.y) + float(t1.z + t1.w);
                    f2[m] += float(t2.x + t2.y) + float(t2.z + t2.w);
                    f3[m] += float(t3.x + t3.y) + float(t3.z + t3.w);
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            float s0 = simd_sum(f0[m]);
            float s1 = simd_sum(f1[m]);
            float s2 = simd_sum(f2[m]);
            float s3 = simd_sum(f3[m]);
            if (lane == 0 && m < p.M) {
                Y[m * p.N + row0] = half(s0);
                if (row0 + 1 < p.N) Y[m * p.N + row0 + 1] = half(s1);
                if (row0 + 2 < p.N) Y[m * p.N + row0 + 2] = half(s2);
                if (row0 + 3 < p.N) Y[m * p.N + row0 + 3] = half(s3);
            }
        }
    }

    template<uint MAX_M>
    inline void qmm_q4_m_4row_impl(
        device const half* X, device const uint* W, device const half* S, device const half* B,
        device half* Y, constant QDims& p, uint tgId, uint sgId, uint lane
    ) {
        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 >= p.N) return;
        uint r1 = min(row0 + 1, p.N - 1);
        uint r2 = min(row0 + 2, p.N - 1);
        uint r3 = min(row0 + 3, p.N - 1);
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 3;

        float f0[MAX_M], f1[MAX_M], f2[MAX_M], f3[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { f0[m] = 0; f1[m] = 0; f2[m] = 0; f3[m] = 0; }

        uint gInWave = lane >> 3;
        uint sub = lane & 7;
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint wOff = g * 8 + sub;
                uint kBase = (g << 6) + (sub << 3);

                half4 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
                #define UNPACK_Q4_32(RA, RB, R) { \\
                    half sc = S[(R) * numGroups + g], bi = B[(R) * numGroups + g]; \\
                    uint pk = W[(R) * wStride + wOff]; \\
                    RA = half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)) * sc + bi; \\
                    RB = half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)) * sc + bi; \\
                }
                UNPACK_Q4_32(r0a, r0b, row0);
                UNPACK_Q4_32(r1a, r1b, r1);
                UNPACK_Q4_32(r2a, r2b, r2);
                UNPACK_Q4_32(r3a, r3b, r3);
                #undef UNPACK_Q4_32

                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    uint ms = min(m, p.M - 1);
                    device const half* xm = X + ms * p.K + kBase;
                    half4 xa = *(device const half4*)(xm);
                    half4 xb = *(device const half4*)(xm + 4);
                    half4 t0 = xa * r0a + xb * r0b;
                    half4 t1 = xa * r1a + xb * r1b;
                    half4 t2 = xa * r2a + xb * r2b;
                    half4 t3 = xa * r3a + xb * r3b;
                    f0[m] += float(t0.x + t0.y) + float(t0.z + t0.w);
                    f1[m] += float(t1.x + t1.y) + float(t1.z + t1.w);
                    f2[m] += float(t2.x + t2.y) + float(t2.z + t2.w);
                    f3[m] += float(t3.x + t3.y) + float(t3.z + t3.w);
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            float s0 = simd_sum(f0[m]);
            float s1 = simd_sum(f1[m]);
            float s2 = simd_sum(f2[m]);
            float s3 = simd_sum(f3[m]);
            if (lane == 0 && m < p.M) {
                Y[m * p.N + row0] = half(s0);
                if (row0 + 1 < p.N) Y[m * p.N + row0 + 1] = half(s1);
                if (row0 + 2 < p.N) Y[m * p.N + row0 + 2] = half(s2);
                if (row0 + 3 < p.N) Y[m * p.N + row0 + 3] = half(s3);
            }
        }
    }

    kernel void qmm_q2_g64_m4_4row(device const half* X [[buffer(0)]], device const uint* W [[buffer(1)]], device const half* S [[buffer(2)]], device const half* B [[buffer(3)]], device half* Y [[buffer(4)]], constant QDims& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        qmm_q2_m_4row_impl<4>(X, W, S, B, Y, p, tgId, sgId, lane);
    }
    kernel void qmm_q2_g64_m8_4row(device const half* X [[buffer(0)]], device const uint* W [[buffer(1)]], device const half* S [[buffer(2)]], device const half* B [[buffer(3)]], device half* Y [[buffer(4)]], constant QDims& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        qmm_q2_m_4row_impl<8>(X, W, S, B, Y, p, tgId, sgId, lane);
    }
    kernel void qmm_q4_g64_m4_4row(device const half* X [[buffer(0)]], device const uint* W [[buffer(1)]], device const half* S [[buffer(2)]], device const half* B [[buffer(3)]], device half* Y [[buffer(4)]], constant QDims& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        qmm_q4_m_4row_impl<4>(X, W, S, B, Y, p, tgId, sgId, lane);
    }
    kernel void qmm_q4_g64_m8_4row(device const half* X [[buffer(0)]], device const uint* W [[buffer(1)]], device const half* S [[buffer(2)]], device const half* B [[buffer(3)]], device half* Y [[buffer(4)]], constant QDims& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        qmm_q4_m_4row_impl<8>(X, W, S, B, Y, p, tgId, sgId, lane);
    }

    // ==================== METAL 3.0 ZERO-BARRIER SPLIT-K4 M=9..16 SIMDGROUP_HALF8X8 ====================

    // Split-K=4 Q2 M=16: 4 simdgroups each own their own K-quarter (ZERO cross-SG barriers in K loop!), BN=16, 10 KB union smem!
    kernel void qmm_q2_g64_m16_sk4(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        constexpr uint STR32 = 40;
        uint rowBase = tgId * 16;
        if (rowBase >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 4;
        uint gStart = (sgId * numGroups) >> 2;
        uint gEnd   = ((sgId + 1) * numGroups) >> 2;

        threadgroup union {
            struct {
                half sX[4][16 * STR32];
                half sW[4][16 * STR32];
            } t;
            float red[4 * 16 * 16];
        } smem;
        threadgroup half* sX = smem.t.sX[sgId];
        threadgroup half* sW = smem.t.sW[sgId];

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);

        uint rLocal = lane >> 1;
        uint wSub = lane & 1;
        uint rGlobal = rowBase + rLocal;
        uint mIdx = lane >> 1;
        uint k16 = (lane & 1) << 4;

        for (uint g = gStart; g < gEnd; g++) {
            half sc = (rGlobal < p.N) ? S[rGlobal * numGroups + g] : half(0);
            half bi = (rGlobal < p.N) ? B[rGlobal * numGroups + g] : half(0);
            uint wBase = rGlobal * wStride + g * 4;
            uint w0 = (rGlobal < p.N) ? W[wBase + wSub] : 0u;
            uint w1 = (rGlobal < p.N) ? W[wBase + 2 + wSub] : 0u;

            #pragma unroll
            for (uint hg = 0; hg < 2; hg++) {
                uint kOff = (g << 6) + (hg << 5);
                uint wCur = (hg == 0) ? w0 : w1;
                threadgroup half4* sxDst = (threadgroup half4*)(sX + mIdx * STR32 + k16);
                if (mIdx < p.M) {
                    device const half4* xSrc = (device const half4*)(X + mIdx * p.K + kOff + k16);
                    sxDst[0] = xSrc[0]; sxDst[1] = xSrc[1]; sxDst[2] = xSrc[2]; sxDst[3] = xSrc[3];
                } else {
                    sxDst[0] = half4(0); sxDst[1] = half4(0); sxDst[2] = half4(0); sxDst[3] = half4(0);
                }
                threadgroup half4* dst4 = (threadgroup half4*)(sW + rLocal * STR32 + wSub * 16);
                if (rGlobal < p.N) {
                    dst4[0] = half4(half(wCur & 3u), half((wCur >> 2) & 3u), half((wCur >> 4) & 3u), half((wCur >> 6) & 3u)) * sc + bi;
                    dst4[1] = half4(half((wCur >> 8) & 3u), half((wCur >> 10) & 3u), half((wCur >> 12) & 3u), half((wCur >> 14) & 3u)) * sc + bi;
                    dst4[2] = half4(half((wCur >> 16) & 3u), half((wCur >> 18) & 3u), half((wCur >> 20) & 3u), half((wCur >> 22) & 3u)) * sc + bi;
                    dst4[3] = half4(half((wCur >> 24) & 3u), half((wCur >> 26) & 3u), half((wCur >> 28) & 3u), half((wCur >> 30) & 3u)) * sc + bi;
                } else {
                    dst4[0] = half4(0); dst4[1] = half4(0); dst4[2] = half4(0); dst4[3] = half4(0);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, sX + 0 * STR32 + kk, STR32);
                    simdgroup_load(a1, sX + 8 * STR32 + kk, STR32);
                    simdgroup_load(b0, sW + 0 * STR32 + kk, STR32, ulong2(0, 0), true);
                    simdgroup_load(b1, sW + 8 * STR32 + kk, STR32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(c00, a0, b0, c00);
                    simdgroup_multiply_accumulate(c01, a0, b1, c01);
                    simdgroup_multiply_accumulate(c10, a1, b0, c10);
                    simdgroup_multiply_accumulate(c11, a1, b1, c11);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* myRed = smem.red + sgId * 256;
        simdgroup_store(c00, myRed + 0 * 16 + 0, 16);
        simdgroup_store(c01, myRed + 0 * 16 + 8, 16);
        simdgroup_store(c10, myRed + 8 * 16 + 0, 16);
        simdgroup_store(c11, myRed + 8 * 16 + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint elemBase = sgId * 64 + lane;
        for (uint k = 0; k < 2; k++) {
            uint elem = elemBase + k * 32;
            uint m = elem >> 4;
            uint n = elem & 15;
            uint rGlob = rowBase + n;
            if (m < p.M && rGlob < p.N) {
                Y[m * p.N + rGlob] = half(smem.red[elem] + smem.red[256 + elem] + smem.red[512 + elem] + smem.red[768 + elem]);
            }
        }
    }

    // Split-K=4 Q4 M=16: zero cross-SG barriers in K loop, BN=16, 10 KB union smem!
    kernel void qmm_q4_g64_m16_sk4(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        constexpr uint STR32 = 40;
        uint rowBase = tgId * 16;
        if (rowBase >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 3;
        uint gStart = (sgId * numGroups) >> 2;
        uint gEnd   = ((sgId + 1) * numGroups) >> 2;

        threadgroup union {
            struct {
                half sX[4][16 * STR32];
                half sW[4][16 * STR32];
            } t;
            float red[4 * 16 * 16];
        } smem;
        threadgroup half* sX = smem.t.sX[sgId];
        threadgroup half* sW = smem.t.sW[sgId];

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);

        uint rLocal = lane >> 1;
        uint wSub = lane & 1;
        uint rGlobal = rowBase + rLocal;
        uint mIdx = lane >> 1;
        uint k16 = (lane & 1) << 4;

        for (uint g = gStart; g < gEnd; g++) {
            half sc = (rGlobal < p.N) ? S[rGlobal * numGroups + g] : half(0);
            half bi = (rGlobal < p.N) ? B[rGlobal * numGroups + g] : half(0);
            uint wBase = rGlobal * wStride + g * 8;

            #pragma unroll
            for (uint hg = 0; hg < 2; hg++) {
                uint kOff = (g << 6) + (hg << 5);
                threadgroup half4* sxDst = (threadgroup half4*)(sX + mIdx * STR32 + k16);
                if (mIdx < p.M) {
                    device const half4* xSrc = (device const half4*)(X + mIdx * p.K + kOff + k16);
                    sxDst[0] = xSrc[0]; sxDst[1] = xSrc[1]; sxDst[2] = xSrc[2]; sxDst[3] = xSrc[3];
                } else {
                    sxDst[0] = half4(0); sxDst[1] = half4(0); sxDst[2] = half4(0); sxDst[3] = half4(0);
                }
                threadgroup half4* dst4 = (threadgroup half4*)(sW + rLocal * STR32 + wSub * 16);
                if (rGlobal < p.N) {
                    uint2 pk = *(device const uint2*)(W + wBase + hg * 4 + wSub * 2);
                    uint w0 = pk.x, w1 = pk.y;
                    dst4[0] = half4(half(w0 & 0xFu), half((w0 >> 4) & 0xFu), half((w0 >> 8) & 0xFu), half((w0 >> 12) & 0xFu)) * sc + bi;
                    dst4[1] = half4(half((w0 >> 16) & 0xFu), half((w0 >> 20) & 0xFu), half((w0 >> 24) & 0xFu), half((w0 >> 28) & 0xFu)) * sc + bi;
                    dst4[2] = half4(half(w1 & 0xFu), half((w1 >> 4) & 0xFu), half((w1 >> 8) & 0xFu), half((w1 >> 12) & 0xFu)) * sc + bi;
                    dst4[3] = half4(half((w1 >> 16) & 0xFu), half((w1 >> 20) & 0xFu), half((w1 >> 24) & 0xFu), half((w1 >> 28) & 0xFu)) * sc + bi;
                } else {
                    dst4[0] = half4(0); dst4[1] = half4(0); dst4[2] = half4(0); dst4[3] = half4(0);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0; kk < 32; kk += 8) {
                    simdgroup_half8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, sX + 0 * STR32 + kk, STR32);
                    simdgroup_load(a1, sX + 8 * STR32 + kk, STR32);
                    simdgroup_load(b0, sW + 0 * STR32 + kk, STR32, ulong2(0, 0), true);
                    simdgroup_load(b1, sW + 8 * STR32 + kk, STR32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(c00, a0, b0, c00);
                    simdgroup_multiply_accumulate(c01, a0, b1, c01);
                    simdgroup_multiply_accumulate(c10, a1, b0, c10);
                    simdgroup_multiply_accumulate(c11, a1, b1, c11);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* myRed = smem.red + sgId * 256;
        simdgroup_store(c00, myRed + 0 * 16 + 0, 16);
        simdgroup_store(c01, myRed + 0 * 16 + 8, 16);
        simdgroup_store(c10, myRed + 8 * 16 + 0, 16);
        simdgroup_store(c11, myRed + 8 * 16 + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint elemBase = sgId * 64 + lane;
        for (uint k = 0; k < 2; k++) {
            uint elem = elemBase + k * 32;
            uint m = elem >> 4;
            uint n = elem & 15;
            uint rGlob = rowBase + n;
            if (m < p.M && rGlob < p.N) {
                Y[m * p.N + rGlob] = half(smem.red[elem] + smem.red[256 + elem] + smem.red[512 + elem] + smem.red[768 + elem]);
            }
        }
    }

    inline void unpack32_3bit(uint w0, uint w1, uint w2, half sc, half bi, threadgroup half* dst) {
        dst[0]  = half(w0 & 7u) * sc + bi;
        dst[1]  = half((w0 >> 3) & 7u) * sc + bi;
        dst[2]  = half((w0 >> 6) & 7u) * sc + bi;
        dst[3]  = half((w0 >> 9) & 7u) * sc + bi;
        dst[4]  = half((w0 >> 12) & 7u) * sc + bi;
        dst[5]  = half((w0 >> 15) & 7u) * sc + bi;
        dst[6]  = half((w0 >> 18) & 7u) * sc + bi;
        dst[7]  = half((w0 >> 21) & 7u) * sc + bi;
        dst[8]  = half((w0 >> 24) & 7u) * sc + bi;
        dst[9]  = half((w0 >> 27) & 7u) * sc + bi;
        dst[10] = half(((w0 >> 30) | ((w1 & 1u) << 2)) & 7u) * sc + bi;
        dst[11] = half((w1 >> 1) & 7u) * sc + bi;
        dst[12] = half((w1 >> 4) & 7u) * sc + bi;
        dst[13] = half((w1 >> 7) & 7u) * sc + bi;
        dst[14] = half((w1 >> 10) & 7u) * sc + bi;
        dst[15] = half((w1 >> 13) & 7u) * sc + bi;
        dst[16] = half((w1 >> 16) & 7u) * sc + bi;
        dst[17] = half((w1 >> 19) & 7u) * sc + bi;
        dst[18] = half((w1 >> 22) & 7u) * sc + bi;
        dst[19] = half((w1 >> 25) & 7u) * sc + bi;
        dst[20] = half((w1 >> 28) & 7u) * sc + bi;
        dst[21] = half(((w1 >> 31) | ((w2 & 3u) << 1)) & 7u) * sc + bi;
        dst[22] = half((w2 >> 2) & 7u) * sc + bi;
        dst[23] = half((w2 >> 5) & 7u) * sc + bi;
        dst[24] = half((w2 >> 8) & 7u) * sc + bi;
        dst[25] = half((w2 >> 11) & 7u) * sc + bi;
        dst[26] = half((w2 >> 14) & 7u) * sc + bi;
        dst[27] = half((w2 >> 17) & 7u) * sc + bi;
        dst[28] = half((w2 >> 20) & 7u) * sc + bi;
        dst[29] = half((w2 >> 23) & 7u) * sc + bi;
        dst[30] = half((w2 >> 26) & 7u) * sc + bi;
        dst[31] = half((w2 >> 29) & 7u) * sc + bi;
    }

    kernel void qmm_q3_g64_m16_v2(
        device const half* X [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* Y [[buffer(4)]],
        constant QDims& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        constexpr uint STRIDE = 72;
        uint sgRowBase = tgId * 64 + sgId * 16;
        uint numGroups = p.K >> 6;
        uint wStride = (p.K >> 5) * 3;

        threadgroup union {
            struct { half sX[16 * STRIDE]; half sWAll[4 * 16 * STRIDE]; } t;
            float sOutAll[4 * 16 * 16];
        } smem;
        threadgroup half* sW = smem.t.sWAll + sgId * (16 * STRIDE);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                if (mIdx < p.M) {
                    *(threadgroup half4*)(smem.t.sX + mIdx * STRIDE + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                    *(threadgroup half4*)(smem.t.sX + mIdx * STRIDE + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
                } else {
                    *(threadgroup half4*)(smem.t.sX + mIdx * STRIDE + k8)     = half4(0);
                    *(threadgroup half4*)(smem.t.sX + mIdx * STRIDE + k8 + 4) = half4(0);
                }
            }
            {
                uint rLocal = lane >> 1;
                uint halfG = lane & 1;
                uint rGlobal = sgRowBase + rLocal;
                threadgroup half* dst = sW + rLocal * STRIDE + halfG * 32;
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    uint base = rGlobal * wStride + (g * 2 + halfG) * 3;
                    unpack32_3bit(W[base], W[base + 1], W[base + 2], sc, bi, dst);
                } else {
                    for (uint j = 0; j < 32; j++) dst[j] = half(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, smem.t.sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, smem.t.sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sW + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* sOut = smem.sOutAll + sgId * 256;
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 256; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
    }

    // ==================== MUSE GLIMMER 1.5 TRANSFORMER OPS ====================

    kernel void quant_embed_gather_f16(
        device const uint* tokens [[buffer(0)]],
        device const uint* W [[buffer(1)]],
        device const half* S [[buffer(2)]],
        device const half* B [[buffer(3)]],
        device half* out [[buffer(4)]],
        constant EmbedP& p [[buffer(5)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint total = p.M * p.D;
        if (gid >= total) return;
        uint m = gid / p.D;
        uint c = gid % p.D;
        uint tok = tokens[m];
        uint numGroups = p.D >> 6;
        uint g = c >> 6;
        float sc = float(S[tok * numGroups + g]);
        float bi = float(B[tok * numGroups + g]);
        uint q = 0;
        if (p.bits == 4) {
            uint pk = W[tok * (p.D >> 3) + (c >> 3)];
            q = (pk >> ((c & 7) * 4)) & 0xFu;
        } else if (p.bits == 2) {
            uint pk = W[tok * (p.D >> 4) + (c >> 4)];
            q = (pk >> ((c & 15) * 2)) & 3u;
        } else {
            uint blk = c >> 5;
            uint bitOff = (c & 31) * 3;
            uint wIdx = bitOff >> 5;
            uint shift = bitOff & 31;
            uint base = tok * ((p.D >> 5) * 3) + blk * 3;
            q = (W[base + wIdx] >> shift) & 7u;
            if (shift > 29) q |= ((W[base + wIdx + 1] << (32 - shift)) & 7u);
        }
        out[gid] = half(float(q) * sc + bi);
    }

    // Vectorized half4 + simd_sum 256-thread RMSNorm (1 barrier instead of 8!)
    kernel void muse_rmsnorm_f16(
        device const half* x [[buffer(0)]],
        device const float* gamma [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant RMSP& p [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (m >= p.M) return;
        uint base = m * p.D;
        uint d4 = p.D >> 2;
        device const half4* x4 = (device const half4*)(x + base);
        float ss = 0.0f;
        for (uint c = tid; c < d4; c += 256) {
            float4 v = float4(x4[c]);
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        threadgroup float sgSum[8];
        if (lane == 0) sgSum[sgId] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = (sgId == 0) ? simd_sum(lane < 8 ? sgSum[lane] : 0.0f) : 0.0f;
        threadgroup float invRms;
        if (tid == 0) invRms = rsqrt(total / float(p.D) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r = invRms;

        device const float4* g4 = (device const float4*)gamma;
        device half4* o4 = (device half4*)(out + base);
        for (uint c = tid; c < d4; c += 256) {
            o4[c] = half4(float4(x4[c]) * r * g4[c]);
        }
    }

    // Fused RMSNorm + NAX group-sum precomputation in ONE pass (16 lanes = 1 group of 64 elements!)
    kernel void muse_rmsnorm_sumx_f16(
        device const half* x [[buffer(0)]],
        device const float* gamma [[buffer(1)]],
        device half* out [[buffer(2)]],
        device float* sumX [[buffer(3)]],
        constant RMSP& p [[buffer(4)]],
        uint m [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (m >= p.M) return;
        uint base = m * p.D;
        uint d4 = p.D >> 2;
        device const half4* x4 = (device const half4*)(x + base);
        float ss = 0.0f;
        for (uint c = tid; c < d4; c += 256) {
            float4 v = float4(x4[c]);
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        threadgroup float sgSum[8];
        if (lane == 0) sgSum[sgId] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = (sgId == 0) ? simd_sum(lane < 8 ? sgSum[lane] : 0.0f) : 0.0f;
        threadgroup float invRms;
        if (tid == 0) invRms = rsqrt(total / float(p.D) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r = invRms;

        uint numGroups = p.D >> 6;
        uint hw = tid >> 4;     // 0..15 half-warps
        uint hl = tid & 15;     // 0..15 -> 16 half4s = 64 elements = 1 group!
        device const float4* g4 = (device const float4*)gamma;
        device half4* o4 = (device half4*)(out + base);
        for (uint g = hw; g < numGroups; g += 16) {
            uint c = (g << 4) + hl;
            half4 ov = half4(float4(x4[c]) * r * g4[c]);
            o4[c] = ov;
            float s = float(ov.x + ov.y) + float(ov.z + ov.w);
            s += simd_shuffle_xor(s, 8);
            s += simd_shuffle_xor(s, 4);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 1);
            if (hl == 0) sumX[m * numGroups + g] = s;
        }
    }

    // Fused Residual-Add (x += res) + RMSNorm (out = norm(x) * gamma) in ONE dispatch!
    kernel void muse_add_rmsnorm_f16(
        device half* x [[buffer(0)]],
        device const half* res [[buffer(1)]],
        device const float* gamma [[buffer(2)]],
        device half* out [[buffer(3)]],
        constant RMSP& p [[buffer(4)]],
        uint m [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (m >= p.M) return;
        uint base = m * p.D;
        uint d4 = p.D >> 2;
        device half4* x4 = (device half4*)(x + base);
        device const half4* r4 = (device const half4*)(res + base);
        float ss = 0.0f;
        for (uint c = tid; c < d4; c += 256) {
            half4 xv = half4(float4(x4[c]) + float4(r4[c]));
            x4[c] = xv;
            float4 fv = float4(xv);
            ss += dot(fv, fv);
        }
        ss = simd_sum(ss);
        threadgroup float sgSum[8];
        if (lane == 0) sgSum[sgId] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = (sgId == 0) ? simd_sum(lane < 8 ? sgSum[lane] : 0.0f) : 0.0f;
        threadgroup float invRms;
        if (tid == 0) invRms = rsqrt(total / float(p.D) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r = invRms;

        device const float4* g4 = (device const float4*)gamma;
        device half4* o4 = (device half4*)(out + base);
        for (uint c = tid; c < d4; c += 256) {
            o4[c] = half4(float4(x4[c]) * r * g4[c]);
        }
    }

    // Fused Residual-Add (x += res) + RMSNorm + NAX group-sum precomputation in ONE dispatch!
    kernel void muse_add_rmsnorm_sumx_f16(
        device half* x [[buffer(0)]],
        device const half* res [[buffer(1)]],
        device const float* gamma [[buffer(2)]],
        device half* out [[buffer(3)]],
        device float* sumX [[buffer(4)]],
        constant RMSP& p [[buffer(5)]],
        uint m [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (m >= p.M) return;
        uint base = m * p.D;
        uint d4 = p.D >> 2;
        device half4* x4 = (device half4*)(x + base);
        device const half4* r4 = (device const half4*)(res + base);
        float ss = 0.0f;
        for (uint c = tid; c < d4; c += 256) {
            half4 xv = half4(float4(x4[c]) + float4(r4[c]));
            x4[c] = xv;
            float4 fv = float4(xv);
            ss += dot(fv, fv);
        }
        ss = simd_sum(ss);
        threadgroup float sgSum[8];
        if (lane == 0) sgSum[sgId] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = (sgId == 0) ? simd_sum(lane < 8 ? sgSum[lane] : 0.0f) : 0.0f;
        threadgroup float invRms;
        if (tid == 0) invRms = rsqrt(total / float(p.D) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r = invRms;

        uint numGroups = p.D >> 6;
        uint hw = tid >> 4;
        uint hl = tid & 15;
        device const float4* g4 = (device const float4*)gamma;
        device half4* o4 = (device half4*)(out + base);
        for (uint g = hw; g < numGroups; g += 16) {
            uint c = (g << 4) + hl;
            half4 ov = half4(float4(x4[c]) * r * g4[c]);
            o4[c] = ov;
            float s = float(ov.x + ov.y) + float(ov.z + ov.w);
            s += simd_shuffle_xor(s, 8);
            s += simd_shuffle_xor(s, 4);
            s += simd_shuffle_xor(s, 2);
            s += simd_shuffle_xor(s, 1);
            if (hl == 0) sumX[m * numGroups + g] = s;
        }
    }

    // Legacy RoPE kernel (kept for direct callers; uses fast exp2 instead of pow)
    kernel void muse_rope_f16(
        device half* vec [[buffer(0)]],
        constant RoPEP& p [[buffer(1)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint halfHD = p.headDim >> 1;
        uint total = p.M * p.numHeads * halfHD;
        if (gid >= total) return;
        uint i = gid % halfHD;
        uint rem = gid / halfHD;
        uint h = rem % p.numHeads;
        uint m = rem / p.numHeads;
        float pos = float(p.startPos + m);
        float invFreq = exp2((-2.0f * float(i) / float(p.headDim)) * log2(p.theta));
        float ang = pos * invFreq;
        float cs = cos(ang), sn = sin(ang);
        uint base = (m * p.numHeads + h) * p.headDim;
        float x0 = float(vec[base + i]);
        float x1 = float(vec[base + i + halfHD]);
        vec[base + i]          = half(x0 * cs - x1 * sn);
        vec[base + i + halfHD] = half(x0 * sn + x1 * cs);
    }

    // Legacy KV cache write kernel (kept for direct callers)
    kernel void muse_kv_write_f16(
        device const half* K [[buffer(0)]],
        device const half* V [[buffer(1)]],
        device half* kCache [[buffer(2)]],
        device half* vCache [[buffer(3)]],
        constant KVW& p [[buffer(4)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint kvDim = p.kvHeads * p.headDim;
        uint total = p.M * kvDim;
        if (gid >= total) return;
        uint m = gid / kvDim;
        uint c = gid % kvDim;
        uint slot = (p.startPos + m) % p.capacity;
        kCache[slot * kvDim + c] = K[gid];
        vCache[slot * kvDim + c] = V[gid];
    }

    // Fused Q-RoPE + K-RoPE + Ring-Buffer KV-Cache Write (3 dispatches -> 1, fast exp2!)
    kernel void muse_fused_rope_kv_write_f16(
        device half* Q [[buffer(0)]],
        device const half* K [[buffer(1)]],
        device const half* V [[buffer(2)]],
        device half* kCache [[buffer(3)]],
        device half* vCache [[buffer(4)]],
        constant FusedRoPEKVP& p [[buffer(5)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint halfHD = p.headDim >> 1;
        uint activeHeads = (p.applyRoPE != 0) ? max(p.qHeads, p.kvHeads) : p.kvHeads;
        uint total = p.M * activeHeads * halfHD;
        if (gid >= total) return;
        uint i = gid % halfHD;
        uint rem = gid / halfHD;
        uint h = rem % activeHeads;
        uint m = rem / activeHeads;
        uint pos = p.startPos + m;

        if (p.applyRoPE != 0) {
            float invFreq = exp2((-2.0f * float(i) / float(p.headDim)) * p.log2Theta);
            float ang = float(pos) * invFreq;
            float cs = cos(ang), sn = sin(ang);
            if (h < p.qHeads) {
                uint qBase = (m * p.qHeads + h) * p.headDim;
                float q0 = float(Q[qBase + i]);
                float q1 = float(Q[qBase + i + halfHD]);
                Q[qBase + i]          = half(q0 * cs - q1 * sn);
                Q[qBase + i + halfHD] = half(q0 * sn + q1 * cs);
            }
            if (h < p.kvHeads) {
                uint kvDim = p.kvHeads * p.headDim;
                uint kBase = (m * p.kvHeads + h) * p.headDim;
                uint slot = pos % p.capacity;
                uint dstBase = slot * kvDim + h * p.headDim;
                float k0 = float(K[kBase + i]);
                float k1 = float(K[kBase + i + halfHD]);
                kCache[dstBase + i]          = half(k0 * cs - k1 * sn);
                kCache[dstBase + i + halfHD] = half(k0 * sn + k1 * cs);
                vCache[dstBase + i]          = V[kBase + i];
                vCache[dstBase + i + halfHD] = V[kBase + i + halfHD];
            }
        } else if (h < p.kvHeads) {
            uint kvDim = p.kvHeads * p.headDim;
            uint kBase = (m * p.kvHeads + h) * p.headDim;
            uint slot = pos % p.capacity;
            uint dstBase = slot * kvDim + h * p.headDim;
            kCache[dstBase + i]          = K[kBase + i];
            kCache[dstBase + i + halfHD] = K[kBase + i + halfHD];
            vCache[dstBase + i]          = V[kBase + i];
            vCache[dstBase + i + halfHD] = V[kBase + i + halfHD];
        }
    }

    // SIMD-parallel 16:1 GQA Sliding-Window/Global Gated FlashAttention (1 simdgroup = 32 lanes per (m, qHead), 4 sg/TG)
    kernel void muse_gqa_attn_simd_f16(
        device const half* Q [[buffer(0)]],
        device const half* gate [[buffer(1)]],
        device const half* kCache [[buffer(2)]],
        device const half* vCache [[buffer(3)]],
        device half* out [[buffer(4)]],
        constant AttnP& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint idx = tgId * 4 + sgId;
        if (idx >= p.M * p.qHeads) return;
        uint h = idx % p.qHeads;
        uint m = idx / p.qHeads;
        uint kvh = (h * p.kvHeads) / p.qHeads;
        uint pos = p.startPos + m;
        uint startKey = (p.windowSize > 0 && pos + 1 > p.windowSize) ? (pos + 1 - p.windowSize) : 0;

        uint qBase = (m * p.qHeads + h) * p.headDim;
        uint kvDim = p.kvHeads * p.headDim;
        uint kvhOff = kvh * p.headDim;

        if (p.headDim == 128) {
            uint u4 = lane * 4;
            float4 qReg = float4(*(device const half4*)(Q + qBase + u4)) * p.scale;
            float4 acc = float4(0.0f);
            float mMax = -1e30f, lSum = 0.0f;
            for (uint j = startKey; j <= pos; j++) {
                uint slot = j % p.capacity;
                uint kvBase = slot * kvDim + kvhOff + u4;
                float4 k4 = float4(*(device const half4*)(kCache + kvBase));
                float sc = simd_sum(dot(qReg, k4));
                float newMax = max(mMax, sc);
                float alpha = exp(mMax - newMax);
                float e = exp(sc - newMax);
                lSum = lSum * alpha + e;
                float4 v4 = float4(*(device const half4*)(vCache + kvBase));
                acc = acc * alpha + e * v4;
                mMax = newMax;
            }
            float invL = 1.0f / max(lSum, 1e-12f);
            float4 val = acc * invL;
            if (p.hasGate != 0) {
                float4 g4 = float4(*(device const half4*)(gate + qBase + u4));
                val *= 1.0f / (1.0f + exp(-g4));
            }
            *(device half4*)(out + qBase + u4) = half4(val);
        } else if (p.headDim == 64) {
            uint u2 = lane * 2;
            float2 qReg = float2(*(device const half2*)(Q + qBase + u2)) * p.scale;
            float2 acc = float2(0.0f);
            float mMax = -1e30f, lSum = 0.0f;
            for (uint j = startKey; j <= pos; j++) {
                uint slot = j % p.capacity;
                uint kvBase = slot * kvDim + kvhOff + u2;
                float2 k2 = float2(*(device const half2*)(kCache + kvBase));
                float sc = simd_sum(dot(qReg, k2));
                float newMax = max(mMax, sc);
                float alpha = exp(mMax - newMax);
                float e = exp(sc - newMax);
                lSum = lSum * alpha + e;
                float2 v2 = float2(*(device const half2*)(vCache + kvBase));
                acc = acc * alpha + e * v2;
                mMax = newMax;
            }
            float invL = 1.0f / max(lSum, 1e-12f);
            float2 val = acc * invL;
            if (p.hasGate != 0) {
                float2 g2 = float2(*(device const half2*)(gate + qBase + u2));
                val *= 1.0f / (1.0f + exp(-g2));
            }
            *(device half2*)(out + qBase + u2) = half2(val);
        } else {
            float qReg[8] = {0,0,0,0,0,0,0,0};
            float acc[8] = {0,0,0,0,0,0,0,0};
            uint nElem = 0;
            for (uint u = lane; u < p.headDim; u += 32) qReg[nElem++] = float(Q[qBase + u]) * p.scale;
            float mMax = -1e30f, lSum = 0.0f;
            for (uint j = startKey; j <= pos; j++) {
                uint slot = j % p.capacity;
                uint kvBase = slot * kvDim + kvhOff;
                float d = 0.0f;
                for (uint c = 0; c < nElem; c++) d += qReg[c] * float(kCache[kvBase + lane + c * 32]);
                float sc = simd_sum(d);
                float newMax = max(mMax, sc);
                float alpha = exp(mMax - newMax);
                float e = exp(sc - newMax);
                lSum = lSum * alpha + e;
                for (uint c = 0; c < nElem; c++) acc[c] = acc[c] * alpha + e * float(vCache[kvBase + lane + c * 32]);
                mMax = newMax;
            }
            float invL = 1.0f / max(lSum, 1e-12f);
            for (uint c = 0; c < nElem; c++) {
                uint u = lane + c * 32;
                float val = acc[c] * invL;
                if (p.hasGate != 0) {
                    float gv = float(gate[qBase + u]);
                    val *= 1.0f / (1.0f + exp(-gv));
                }
                out[qBase + u] = half(val);
            }
        }
    }

    // Split-K8 FlashDecoding 16:1 GQA Attention (8 simdgroups per (m, qHead) splitting KV sequence -> 136x-435x faster!)
    kernel void muse_gqa_attn_splitk8_f16(
        device const half* Q [[buffer(0)]],
        device const half* gate [[buffer(1)]],
        device const half* kCache [[buffer(2)]],
        device const half* vCache [[buffer(3)]],
        device half* out [[buffer(4)]],
        constant AttnP& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (tgId >= p.M * p.qHeads) return;
        uint h = tgId % p.qHeads;
        uint m = tgId / p.qHeads;
        uint kvh = (h * p.kvHeads) / p.qHeads;
        uint pos = p.startPos + m;
        uint startKey = (p.windowSize > 0 && pos + 1 > p.windowSize) ? (pos + 1 - p.windowSize) : 0;
        uint seqLen = pos + 1 - startKey;

        uint qBase = (m * p.qHeads + h) * p.headDim;
        uint kvDim = p.kvHeads * p.headDim;
        uint kvhOff = kvh * p.headDim;
        uint cStart = startKey + (sgId * seqLen) / 8;
        uint cEnd   = startKey + ((sgId + 1) * seqLen) / 8;

        threadgroup float sMax[8];
        threadgroup float sSum[8];

        if (p.headDim == 128) {
            threadgroup float4 sAcc4[8][32];
            uint u4 = lane * 4;
            float4 qReg = float4(*(device const half4*)(Q + qBase + u4)) * p.scale;
            float4 acc = float4(0.0f);
            float mMax = -1e30f, lSum = 0.0f;
            for (uint j = cStart; j < cEnd; j++) {
                uint slot = j % p.capacity;
                uint kvBase = slot * kvDim + kvhOff + u4;
                float4 k4 = float4(*(device const half4*)(kCache + kvBase));
                float sc = simd_sum(dot(qReg, k4));
                float newMax = max(mMax, sc);
                float alpha = exp(mMax - newMax);
                float e = exp(sc - newMax);
                lSum = lSum * alpha + e;
                float4 v4 = float4(*(device const half4*)(vCache + kvBase));
                acc = acc * alpha + e * v4;
                mMax = newMax;
            }
            if (lane == 0) { sMax[sgId] = mMax; sSum[sgId] = lSum; }
            sAcc4[sgId][lane] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgId == 0) {
                float gMax = sMax[0];
                #pragma unroll
                for (uint s = 1; s < 8; s++) gMax = max(gMax, sMax[s]);
                float gSum = 0.0f;
                float4 gAcc = float4(0.0f);
                #pragma unroll
                for (uint s = 0; s < 8; s++) {
                    float w = (sSum[s] > 0.0f) ? exp(sMax[s] - gMax) : 0.0f;
                    gSum += sSum[s] * w;
                    gAcc += sAcc4[s][lane] * w;
                }
                float4 val = gAcc * (1.0f / max(gSum, 1e-12f));
                if (p.hasGate != 0) {
                    float4 g4 = float4(*(device const half4*)(gate + qBase + u4));
                    val *= 1.0f / (1.0f + exp(-g4));
                }
                *(device half4*)(out + qBase + u4) = half4(val);
            }
        } else {
            // HD == 64
            threadgroup float2 sAcc2[8][32];
            uint u2 = lane * 2;
            float2 qReg = float2(*(device const half2*)(Q + qBase + u2)) * p.scale;
            float2 acc = float2(0.0f);
            float mMax = -1e30f, lSum = 0.0f;
            for (uint j = cStart; j < cEnd; j++) {
                uint slot = j % p.capacity;
                uint kvBase = slot * kvDim + kvhOff + u2;
                float2 k2 = float2(*(device const half2*)(kCache + kvBase));
                float sc = simd_sum(dot(qReg, k2));
                float newMax = max(mMax, sc);
                float alpha = exp(mMax - newMax);
                float e = exp(sc - newMax);
                lSum = lSum * alpha + e;
                float2 v2 = float2(*(device const half2*)(vCache + kvBase));
                acc = acc * alpha + e * v2;
                mMax = newMax;
            }
            if (lane == 0) { sMax[sgId] = mMax; sSum[sgId] = lSum; }
            sAcc2[sgId][lane] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgId == 0) {
                float gMax = sMax[0];
                #pragma unroll
                for (uint s = 1; s < 8; s++) gMax = max(gMax, sMax[s]);
                float gSum = 0.0f;
                float2 gAcc = float2(0.0f);
                #pragma unroll
                for (uint s = 0; s < 8; s++) {
                    float w = (sSum[s] > 0.0f) ? exp(sMax[s] - gMax) : 0.0f;
                    gSum += sSum[s] * w;
                    gAcc += sAcc2[s][lane] * w;
                }
                float2 val = gAcc * (1.0f / max(gSum, 1e-12f));
                if (p.hasGate != 0) {
                    float2 g2 = float2(*(device const half2*)(gate + qBase + u2));
                    val *= 1.0f / (1.0f + exp(-g2));
                }
                *(device half2*)(out + qBase + u2) = half2(val);
            }
        }
    }

    // Legacy 1-thread-per-(m,qHead) GQA attention (kept for direct `ops.pGatedGQAAttn` callers; vectorized half4!)
    kernel void muse_gated_gqa_attn_f16(
        device const half* Q [[buffer(0)]],
        device const half* gate [[buffer(1)]],
        device const half* kCache [[buffer(2)]],
        device const half* vCache [[buffer(3)]],
        device half* out [[buffer(4)]],
        constant AttnP& p [[buffer(5)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint total = p.M * p.qHeads;
        if (gid >= total) return;
        uint h = gid % p.qHeads;
        uint m = gid / p.qHeads;
        uint kvh = (h * p.kvHeads) / p.qHeads;
        uint pos = p.startPos + m;
        uint startKey = (p.windowSize > 0 && pos + 1 > p.windowSize) ? (pos + 1 - p.windowSize) : 0;

        uint qBase = (m * p.qHeads + h) * p.headDim;
        uint kvDim = p.kvHeads * p.headDim;
        uint hd4 = min(p.headDim, 128u) >> 2;

        float4 qReg[32];
        float4 acc[32];
        device const half4* q4 = (device const half4*)(Q + qBase);
        for (uint u = 0; u < hd4; u++) {
            qReg[u] = float4(q4[u]) * p.scale;
            acc[u] = float4(0.0f);
        }

        float mMax = -1e30f, lSum = 0.0f;
        for (uint j = startKey; j <= pos; j++) {
            uint slot = j % p.capacity;
            uint kvBase = slot * kvDim + kvh * p.headDim;
            device const half4* k4 = (device const half4*)(kCache + kvBase);
            float sc = 0.0f;
            for (uint u = 0; u < hd4; u++) sc += dot(qReg[u], float4(k4[u]));
            float newMax = max(mMax, sc);
            float alpha = exp(mMax - newMax);
            float e = exp(sc - newMax);
            lSum = lSum * alpha + e;
            device const half4* v4 = (device const half4*)(vCache + kvBase);
            for (uint u = 0; u < hd4; u++) acc[u] = acc[u] * alpha + e * float4(v4[u]);
            mMax = newMax;
        }

        float invL = 1.0f / max(lSum, 1e-12f);
        device const half4* g4 = (device const half4*)(gate + qBase);
        device half4* o4 = (device half4*)(out + qBase);
        for (uint u = 0; u < hd4; u++) {
            float4 val = acc[u] * invL;
            if (p.hasGate != 0) val *= 1.0f / (1.0f + exp(-float4(g4[u])));
            o4[u] = half4(val);
        }
    }

    kernel void muse_swiglu_f16(
        device const half* h1 [[buffer(0)]],
        device const half* h3 [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant uint& n [[buffer(3)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= n) return;
        float v1 = float(h1[i]);
        out[i] = half((v1 / (1.0f + exp(-v1))) * float(h3[i]));
    }

    kernel void muse_swiglu_vec4_f16(
        device const half4* h1 [[buffer(0)]],
        device const half4* h3 [[buffer(1)]],
        device half4* out [[buffer(2)]],
        constant uint& n4 [[buffer(3)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= n4) return;
        float4 v1 = float4(h1[i]);
        float4 v3 = float4(h3[i]);
        out[i] = half4((v1 / (1.0f + exp(-v1))) * v3);
    }

    // Fused SwiGLU + NAX group-sum precomputation for W2 in ONE pass (16 half-warps/TG -> 16 groups/TG!)
    kernel void muse_swiglu_sumx_f16(
        device const half* h1 [[buffer(0)]],
        device const half* h3 [[buffer(1)]],
        device half* out [[buffer(2)]],
        device float* sumX [[buffer(3)]],
        constant uint2& d [[buffer(4)]], // (M, numGroups)
        uint2 tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        uint m = tgId.y;
        uint numGroups = d.y;
        uint g = tgId.x * 16 + (tid >> 4);
        uint hl = tid & 15;
        if (m >= d.x || g >= numGroups) return;
        uint c4 = (m * (numGroups << 4)) + (g << 4) + hl;
        float4 v1 = float4(((device const half4*)h1)[c4]);
        float4 v3 = float4(((device const half4*)h3)[c4]);
        half4 ov = half4((v1 / (1.0f + exp(-v1))) * v3);
        ((device half4*)out)[c4] = ov;
        float s = float(ov.x + ov.y) + float(ov.z + ov.w);
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);
        if (hl == 0) sumX[m * numGroups + g] = s;
    }

    kernel void muse_add_inplace_f16(
        device half* a [[buffer(0)]],
        device const half* b [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= n) return;
        a[i] = half(float(a[i]) + float(b[i]));
    }

    kernel void muse_add_inplace_vec4_f16(
        device half4* a [[buffer(0)]],
        device const half4* b [[buffer(1)]],
        constant uint& n4 [[buffer(2)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= n4) return;
        a[i] = half4(float4(a[i]) + float4(b[i]));
    }

    kernel void muse_copy_f16(
        device const half* src [[buffer(0)]],
        device half* dst [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= n) return;
        dst[i] = src[i];
    }

    // Vectorized half4 + simd_max 256-thread argmax per row (also used for legacy direct dispatch)
    kernel void muse_argmax_rows_f16(
        device const half* logits [[buffer(0)]],
        device uint* outTokens [[buffer(1)]],
        constant QDims& p [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (row >= p.M) return;
        uint base = row * p.N;
        float bestV = -1e30f;
        uint bestI = 0;
        uint v4 = p.N >> 2;
        device const half4* l4 = (device const half4*)(logits + base);
        for (uint c = tid; c < v4; c += 256) {
            half4 h = l4[c];
            uint idx0 = c << 2;
            float f0 = float(h.x), f1 = float(h.y), f2 = float(h.z), f3 = float(h.w);
            if (f0 > bestV) { bestV = f0; bestI = idx0; }
            if (f1 > bestV) { bestV = f1; bestI = idx0 + 1; }
            if (f2 > bestV) { bestV = f2; bestI = idx0 + 2; }
            if (f3 > bestV) { bestV = f3; bestI = idx0 + 3; }
        }
        if (tid == 0) {
            for (uint v = (v4 << 2); v < p.N; v++) {
                float lv = float(logits[base + v]);
                if (lv > bestV) { bestV = lv; bestI = v; }
            }
        }
        #pragma unroll
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bestV, off);
            uint oi = simd_shuffle_down(bestI, off);
            if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        threadgroup float sgVal[8];
        threadgroup uint sgIdx[8];
        if (lane == 0) { sgVal[sgId] = bestV; sgIdx[sgId] = bestI; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0) {
            float v = (lane < 8) ? sgVal[lane] : -1e30f;
            uint idx = (lane < 8) ? sgIdx[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (uint off = 4; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                uint oi = simd_shuffle_down(idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) outTokens[row] = idx;
        }
    }

    // 2-stage multi-TG argmax for huge V=202,048 logits (64 TGs x 256 threads reading half4!)
    kernel void muse_argmax_stage1_f16(
        device const half* logits [[buffer(0)]],
        device float* partVal [[buffer(1)]],
        device uint* partIdx [[buffer(2)]],
        constant QDims& p [[buffer(3)]], // (M, V, numParts)
        uint2 tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgId.y;
        uint part = tgId.x;
        uint numParts = p.K;
        if (row >= p.M || part >= numParts) return;
        uint v4 = p.N >> 2;
        uint chunk = (v4 + numParts - 1) / numParts;
        uint start4 = part * chunk;
        uint end4 = min(v4, start4 + chunk);

        uint base = row * p.N;
        device const half4* l4 = (device const half4*)(logits + base);
        float bestV = -1e30f;
        uint bestI = 0xFFFFFFFFu;
        for (uint c = start4 + tid; c < end4; c += 256) {
            half4 h = l4[c];
            uint idx0 = c << 2;
            float f0 = float(h.x), f1 = float(h.y), f2 = float(h.z), f3 = float(h.w);
            if (f0 > bestV) { bestV = f0; bestI = idx0; }
            if (f1 > bestV) { bestV = f1; bestI = idx0 + 1; }
            if (f2 > bestV) { bestV = f2; bestI = idx0 + 2; }
            if (f3 > bestV) { bestV = f3; bestI = idx0 + 3; }
        }
        if (part == numParts - 1 && tid == 0) {
            for (uint v = (v4 << 2); v < p.N; v++) {
                float lv = float(logits[base + v]);
                if (lv > bestV) { bestV = lv; bestI = v; }
            }
        }
        #pragma unroll
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bestV, off);
            uint oi = simd_shuffle_down(bestI, off);
            if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
        }
        threadgroup float sgVal[8];
        threadgroup uint sgIdx[8];
        if (lane == 0) { sgVal[sgId] = bestV; sgIdx[sgId] = bestI; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0) {
            float v = (lane < 8) ? sgVal[lane] : -1e30f;
            uint idx = (lane < 8) ? sgIdx[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (uint off = 4; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                uint oi = simd_shuffle_down(idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                partVal[row * numParts + part] = v;
                partIdx[row * numParts + part] = idx;
            }
        }
    }

    kernel void muse_argmax_stage2_f16(
        device const float* partVal [[buffer(0)]],
        device const uint* partIdx [[buffer(1)]],
        device uint* outTokens [[buffer(2)]],
        constant QDims& p [[buffer(3)]], // (M, V, numParts)
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (row >= p.M) return;
        uint numParts = p.K;
        float v = (tid < numParts) ? partVal[row * numParts + tid] : -1e30f;
        uint idx = (tid < numParts) ? partIdx[row * numParts + tid] : 0xFFFFFFFFu;
        #pragma unroll
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            uint oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        threadgroup float sgVal[2];
        threadgroup uint sgIdx[2];
        if (lane == 0) { sgVal[sgId] = v; sgIdx[sgId] = idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint bestI = (sgVal[1] > sgVal[0] || (sgVal[1] == sgVal[0] && sgIdx[1] < sgIdx[0])) ? sgIdx[1] : sgIdx[0];
            outTokens[row] = bestI;
        }
    }
    """

    /// Metal 4.1 (`0x40001`) Native Hardware NAX `uint2b_format` & `uint4b_format` Split-K4 / Split-K8 / M=8 `matmul2d` kernels
    /// for Apple M6+ (`applegpu_g18g`, macOS 27.2+). Zero software bit-unpacking — packed 2-bit and 4-bit MLX
    /// `groupSize=64` weights feed straight into the M6 NAX matrix engine!
    private static let metal41NAXSource = """
    #include <metal_stdlib>
    #include <metal_packed_numeric>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;

    kernel void nax_precompute_x_group_sums(
        device const half* X [[buffer(0)]],
        device float* sumX [[buffer(1)]],
        constant uint2& d [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint g = gid.x, m = gid.y;
        if (g >= d.y || m >= d.x) return;
        device const half4* xr4 = (device const half4*)(X + m * (d.y << 6) + (g << 6));
        half4 s4 = half4(0);
        #pragma unroll
        for (uint j = 0; j < 16; j += 4) {
            s4 += (xr4[j] + xr4[j + 1]) + (xr4[j + 2] + xr4[j + 3]);
        }
        sumX[m * d.y + g] = float(s4.x + s4.y) + float(s4.z + s4.w);
    }

    // Split-K4 M=9..16 NAX kernel: 128 threads (4 sg), 8 KB TG mem (2x occupancy vs Split-K8!), parallel 4-sg reduction!
    template<typename QFmt>
    inline void nax_hwq_splitk4_impl(
        device half* X_ptr, device uchar* W_ptr, device half* S_ptr, device half* B_ptr,
        device const float* sumX_ptr, device half* Y_ptr, uint3 d,
        uint tgId, uint sgId, uint lane, threadgroup float* red
    ) {
        int M = int(d.x), N = int(d.y), K = int(d.z);
        int nBase = int(tgId) * 32;
        if (nBase >= N) return;
        int numGroups = K >> 6;
        int gStart = (int(sgId) * numGroups) >> 2;
        int gEnd   = ((int(sgId) + 1) * numGroups) >> 2;

        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X_ptr, dextents<int32_t, 2>(K, M));
        auto W = tensor<device QFmt, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(K, N));
        constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto mA0 = A.slice(0, 0);
        auto mW0 = W.slice(0, nBase);
        auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA0)>, remove_addrspace_t<decltype(mW0)>, float>();
        auto tmp = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA0)>, remove_addrspace_t<decltype(mW0)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        ushort nLoc[16], mLoc[16];
        bool valid[16];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                nLoc[i] = ushort(idx[0]);
                mLoc[i] = ushort(idx[1]);
                valid[i] = (nBase + int(idx[0]) < N) && (int(idx[1]) < M);
            } else { nLoc[i] = 0; mLoc[i] = 0; valid[i] = false; }
        }

        bool fast2x8 = (acc.get_capacity() == 16) &&
            (mLoc[0] == mLoc[1] && mLoc[0] == mLoc[2] && mLoc[0] == mLoc[3] &&
             mLoc[4] == mLoc[5] && mLoc[4] == mLoc[6] && mLoc[4] == mLoc[7] &&
             mLoc[0] == mLoc[8] && mLoc[0] == mLoc[9] && mLoc[0] == mLoc[10] && mLoc[0] == mLoc[11] &&
             mLoc[4] == mLoc[12] && mLoc[4] == mLoc[13] && mLoc[4] == mLoc[14] && mLoc[4] == mLoc[15] &&
             nLoc[0] == nLoc[4] && nLoc[1] == nLoc[5] && nLoc[2] == nLoc[6] && nLoc[3] == nLoc[7] &&
             nLoc[8] == nLoc[12] && nLoc[9] == nLoc[13] && nLoc[10] == nLoc[14] && nLoc[11] == nLoc[15]);

        int myRow = nBase + int(lane);
        bool rowValid = myRow < N;
        int sbRowBase = rowValid ? myRow * numGroups : 0;
        bool mRowValid = int(lane) < M;
        int sxRowBase = mRowValid ? int(lane) * numGroups : 0;

        if (fast2x8) {
            for (int g = gStart; g < gEnd; g++) {
                float myS = rowValid ? float(S_ptr[sbRowBase + g]) : 0.0f;
                float myB = rowValid ? float(B_ptr[sbRowBase + g]) : 0.0f;
                float mySX = mRowValid ? sumX_ptr[sxRowBase + g] : 0.0f;
                int kOff = g << 6;
                auto mA = A.slice(kOff, 0);
                auto mW = W.slice(kOff, nBase);
                op.run(mA, mW, tmp);
                float sx0 = simd_shuffle(mySX, mLoc[0]);
                float sx1 = simd_shuffle(mySX, mLoc[4]);
                #pragma clang loop unroll(full)
                for (uint16_t j = 0; j < 4; ++j) {
                    float sc = simd_shuffle(myS, nLoc[j]);
                    float bi = simd_shuffle(myB, nLoc[j]);
                    acc[j]     = fma(tmp[j],     sc, fma(bi, sx0, acc[j]));
                    acc[j + 4] = fma(tmp[j + 4], sc, fma(bi, sx1, acc[j + 4]));
                }
                #pragma clang loop unroll(full)
                for (uint16_t j = 8; j < 12; ++j) {
                    float sc = simd_shuffle(myS, nLoc[j]);
                    float bi = simd_shuffle(myB, nLoc[j]);
                    acc[j]     = fma(tmp[j],     sc, fma(bi, sx0, acc[j]));
                    acc[j + 4] = fma(tmp[j + 4], sc, fma(bi, sx1, acc[j + 4]));
                }
            }
        } else {
            for (int g = gStart; g < gEnd; g++) {
                float myS = rowValid ? float(S_ptr[sbRowBase + g]) : 0.0f;
                float myB = rowValid ? float(B_ptr[sbRowBase + g]) : 0.0f;
                float mySX = mRowValid ? sumX_ptr[sxRowBase + g] : 0.0f;
                int kOff = g << 6;
                auto mA = A.slice(kOff, 0);
                auto mW = W.slice(kOff, nBase);
                op.run(mA, mW, tmp);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    float sc = simd_shuffle(myS, nLoc[i]);
                    float bi = simd_shuffle(myB, nLoc[i]);
                    float sx = simd_shuffle(mySX, mLoc[i]);
                    acc[i] = fma(tmp[i], sc, fma(bi, sx, acc[i]));
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (valid[i]) red[int(sgId) * 512 + int(mLoc[i]) * 32 + int(nLoc[i])] = acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel 4-simdgroup reduction (128 elems/sg = 4 elems/lane!)
        int elemBase = int(sgId) * 128 + int(lane);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int elem = elemBase + k * 32;
            int m = elem >> 5;
            int n = elem & 31;
            int rG = nBase + n;
            if (m < M && rG < N) {
                Y_ptr[m * N + rG] = half((red[elem] + red[512 + elem]) + (red[1024 + elem] + red[1536 + elem]));
            }
        }
    }

    // Split-K4 M=2..8 NAX kernel: matmul2d_descriptor(8, 32, 64), 4 KB TG mem, 2x fewer FMAs & shuffles!
    template<typename QFmt>
    inline void nax_hwq_m8_splitk4_impl(
        device half* X_ptr, device uchar* W_ptr, device half* S_ptr, device half* B_ptr,
        device const float* sumX_ptr, device half* Y_ptr, uint3 d,
        uint tgId, uint sgId, uint lane, threadgroup float* red
    ) {
        int M = int(d.x), N = int(d.y), K = int(d.z);
        int nBase = int(tgId) * 32;
        if (nBase >= N) return;
        int numGroups = K >> 6;
        int gStart = (int(sgId) * numGroups) >> 2;
        int gEnd   = ((int(sgId) + 1) * numGroups) >> 2;

        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X_ptr, dextents<int32_t, 2>(K, M));
        auto W = tensor<device QFmt, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(K, N));
        constexpr auto desc = matmul2d_descriptor(8, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto mA0 = A.slice(0, 0);
        auto mW0 = W.slice(0, nBase);
        auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA0)>, remove_addrspace_t<decltype(mW0)>, float>();
        auto tmp = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA0)>, remove_addrspace_t<decltype(mW0)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        ushort nLoc[16], mLoc[16];
        bool valid[16];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                nLoc[i] = ushort(idx[0]);
                mLoc[i] = ushort(idx[1]);
                valid[i] = (nBase + int(idx[0]) < N) && (int(idx[1]) < M);
            } else { nLoc[i] = 0; mLoc[i] = 0; valid[i] = false; }
        }

        int myRow = nBase + int(lane);
        bool rowValid = myRow < N;
        int sbRowBase = rowValid ? myRow * numGroups : 0;
        bool mRowValid = int(lane) < M;
        int sxRowBase = mRowValid ? int(lane) * numGroups : 0;

        for (int g = gStart; g < gEnd; g++) {
            float myS = rowValid ? float(S_ptr[sbRowBase + g]) : 0.0f;
            float myB = rowValid ? float(B_ptr[sbRowBase + g]) : 0.0f;
            float mySX = mRowValid ? sumX_ptr[sxRowBase + g] : 0.0f;
            int kOff = g << 6;
            auto mA = A.slice(kOff, 0);
            auto mW = W.slice(kOff, nBase);
            op.run(mA, mW, tmp);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                float sc = simd_shuffle(myS, nLoc[i]);
                float bi = simd_shuffle(myB, nLoc[i]);
                float sx = simd_shuffle(mySX, mLoc[i]);
                acc[i] = fma(tmp[i], sc, fma(bi, sx, acc[i]));
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (valid[i]) red[int(sgId) * 256 + int(mLoc[i]) * 32 + int(nLoc[i])] = acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int elemBase = int(sgId) * 64 + int(lane);
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int elem = elemBase + k * 32;
            int m = elem >> 5;
            int n = elem & 31;
            int rG = nBase + n;
            if (m < M && rG < N) {
                Y_ptr[m * N + rG] = half((red[elem] + red[256 + elem]) + (red[512 + elem] + red[768 + elem]));
            }
        }
    }

    // Split-K8 NAX kernel for large-K matrices (e.g. W2 K=19968) with parallel 8-sg reduction & branchless fast2x8!
    template<typename QFmt>
    inline void nax_hwq_splitk8_impl(
        device half* X_ptr, device uchar* W_ptr, device half* S_ptr, device half* B_ptr,
        device const float* sumX_ptr, device half* Y_ptr, uint3 d,
        uint tgId, uint sgId, uint lane, threadgroup float* red
    ) {
        int M = int(d.x), N = int(d.y), K = int(d.z);
        int nBase = int(tgId) * 32;
        if (nBase >= N) return;
        int numGroups = K >> 6;
        int gStart = (int(sgId) * numGroups) >> 3;
        int gEnd   = ((int(sgId) + 1) * numGroups) >> 3;

        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X_ptr, dextents<int32_t, 2>(K, M));
        auto W = tensor<device QFmt, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(K, N));
        constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto mA0 = A.slice(0, 0);
        auto mW0 = W.slice(0, nBase);
        auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA0)>, remove_addrspace_t<decltype(mW0)>, float>();
        auto tmp = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA0)>, remove_addrspace_t<decltype(mW0)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        ushort nLoc[16], mLoc[16];
        bool valid[16];
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                nLoc[i] = ushort(idx[0]);
                mLoc[i] = ushort(idx[1]);
                valid[i] = (nBase + int(idx[0]) < N) && (int(idx[1]) < M);
            } else { nLoc[i] = 0; mLoc[i] = 0; valid[i] = false; }
        }

        bool fast2x8 = (acc.get_capacity() == 16) &&
            (mLoc[0] == mLoc[1] && mLoc[0] == mLoc[2] && mLoc[0] == mLoc[3] &&
             mLoc[4] == mLoc[5] && mLoc[4] == mLoc[6] && mLoc[4] == mLoc[7] &&
             mLoc[0] == mLoc[8] && mLoc[0] == mLoc[9] && mLoc[0] == mLoc[10] && mLoc[0] == mLoc[11] &&
             mLoc[4] == mLoc[12] && mLoc[4] == mLoc[13] && mLoc[4] == mLoc[14] && mLoc[4] == mLoc[15] &&
             nLoc[0] == nLoc[4] && nLoc[1] == nLoc[5] && nLoc[2] == nLoc[6] && nLoc[3] == nLoc[7] &&
             nLoc[8] == nLoc[12] && nLoc[9] == nLoc[13] && nLoc[10] == nLoc[14] && nLoc[11] == nLoc[15]);

        int myRow = nBase + int(lane);
        bool rowValid = myRow < N;
        int sbRowBase = rowValid ? myRow * numGroups : 0;
        bool mRowValid = int(lane) < M;
        int sxRowBase = mRowValid ? int(lane) * numGroups : 0;

        if (fast2x8) {
            for (int g = gStart; g < gEnd; g++) {
                float myS = rowValid ? float(S_ptr[sbRowBase + g]) : 0.0f;
                float myB = rowValid ? float(B_ptr[sbRowBase + g]) : 0.0f;
                float mySX = mRowValid ? sumX_ptr[sxRowBase + g] : 0.0f;
                int kOff = g << 6;
                auto mA = A.slice(kOff, 0);
                auto mW = W.slice(kOff, nBase);
                op.run(mA, mW, tmp);
                float sx0 = simd_shuffle(mySX, mLoc[0]);
                float sx1 = simd_shuffle(mySX, mLoc[4]);
                #pragma clang loop unroll(full)
                for (uint16_t j = 0; j < 4; ++j) {
                    float sc = simd_shuffle(myS, nLoc[j]);
                    float bi = simd_shuffle(myB, nLoc[j]);
                    acc[j]     = fma(tmp[j],     sc, fma(bi, sx0, acc[j]));
                    acc[j + 4] = fma(tmp[j + 4], sc, fma(bi, sx1, acc[j + 4]));
                }
                #pragma clang loop unroll(full)
                for (uint16_t j = 8; j < 12; ++j) {
                    float sc = simd_shuffle(myS, nLoc[j]);
                    float bi = simd_shuffle(myB, nLoc[j]);
                    acc[j]     = fma(tmp[j],     sc, fma(bi, sx0, acc[j]));
                    acc[j + 4] = fma(tmp[j + 4], sc, fma(bi, sx1, acc[j + 4]));
                }
            }
        } else {
            for (int g = gStart; g < gEnd; g++) {
                float myS = rowValid ? float(S_ptr[sbRowBase + g]) : 0.0f;
                float myB = rowValid ? float(B_ptr[sbRowBase + g]) : 0.0f;
                float mySX = mRowValid ? sumX_ptr[sxRowBase + g] : 0.0f;
                int kOff = g << 6;
                auto mA = A.slice(kOff, 0);
                auto mW = W.slice(kOff, nBase);
                op.run(mA, mW, tmp);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    float sc = simd_shuffle(myS, nLoc[i]);
                    float bi = simd_shuffle(myB, nLoc[i]);
                    float sx = simd_shuffle(mySX, mLoc[i]);
                    acc[i] = fma(tmp[i], sc, fma(bi, sx, acc[i]));
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (valid[i]) red[int(sgId) * 512 + int(mLoc[i]) * 32 + int(nLoc[i])] = acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel 8-simdgroup reduction (64 elems/sg = 2 elems/lane!)
        int elemBase = int(sgId) * 64 + int(lane);
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            int elem = elemBase + k * 32;
            int m = elem >> 5;
            int n = elem & 31;
            int rG = nBase + n;
            if (m < M && rG < N) {
                float sum = (red[elem] + red[512 + elem]) + (red[1024 + elem] + red[1536 + elem])
                          + (red[2048 + elem] + red[2560 + elem]) + (red[3072 + elem] + red[3584 + elem]);
                Y_ptr[m * N + rG] = half(sum);
            }
        }
    }

    kernel void nax_hwq2_splitk4(
        device half* X_ptr [[buffer(0)]], device uchar* W_ptr [[buffer(1)]], device half* S_ptr [[buffer(2)]], device half* B_ptr [[buffer(3)]],
        device const float* sumX_ptr [[buffer(4)]], device half* Y_ptr [[buffer(5)]], constant uint3& d [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    ) {
        threadgroup float red[4 * 16 * 32];
        nax_hwq_splitk4_impl<uint2b_format>(X_ptr, W_ptr, S_ptr, B_ptr, sumX_ptr, Y_ptr, d, tgId, sgId, lane, red);
    }

    kernel void nax_hwq4_splitk4(
        device half* X_ptr [[buffer(0)]], device uchar* W_ptr [[buffer(1)]], device half* S_ptr [[buffer(2)]], device half* B_ptr [[buffer(3)]],
        device const float* sumX_ptr [[buffer(4)]], device half* Y_ptr [[buffer(5)]], constant uint3& d [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    ) {
        threadgroup float red[4 * 16 * 32];
        nax_hwq_splitk4_impl<uint4b_format>(X_ptr, W_ptr, S_ptr, B_ptr, sumX_ptr, Y_ptr, d, tgId, sgId, lane, red);
    }

    kernel void nax_hwq2_m8_splitk4(
        device half* X_ptr [[buffer(0)]], device uchar* W_ptr [[buffer(1)]], device half* S_ptr [[buffer(2)]], device half* B_ptr [[buffer(3)]],
        device const float* sumX_ptr [[buffer(4)]], device half* Y_ptr [[buffer(5)]], constant uint3& d [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    ) {
        threadgroup float red[4 * 8 * 32];
        nax_hwq_m8_splitk4_impl<uint2b_format>(X_ptr, W_ptr, S_ptr, B_ptr, sumX_ptr, Y_ptr, d, tgId, sgId, lane, red);
    }

    kernel void nax_hwq4_m8_splitk4(
        device half* X_ptr [[buffer(0)]], device uchar* W_ptr [[buffer(1)]], device half* S_ptr [[buffer(2)]], device half* B_ptr [[buffer(3)]],
        device const float* sumX_ptr [[buffer(4)]], device half* Y_ptr [[buffer(5)]], constant uint3& d [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    ) {
        threadgroup float red[4 * 8 * 32];
        nax_hwq_m8_splitk4_impl<uint4b_format>(X_ptr, W_ptr, S_ptr, B_ptr, sumX_ptr, Y_ptr, d, tgId, sgId, lane, red);
    }

    kernel void nax_hwq2_splitk8(
        device half* X_ptr [[buffer(0)]], device uchar* W_ptr [[buffer(1)]], device half* S_ptr [[buffer(2)]], device half* B_ptr [[buffer(3)]],
        device const float* sumX_ptr [[buffer(4)]], device half* Y_ptr [[buffer(5)]], constant uint3& d [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    ) {
        threadgroup float red[8 * 16 * 32];
        nax_hwq_splitk8_impl<uint2b_format>(X_ptr, W_ptr, S_ptr, B_ptr, sumX_ptr, Y_ptr, d, tgId, sgId, lane, red);
    }

    kernel void nax_hwq4_shuf_splitk8(
        device half* X_ptr [[buffer(0)]], device uchar* W_ptr [[buffer(1)]], device half* S_ptr [[buffer(2)]], device half* B_ptr [[buffer(3)]],
        device const float* sumX_ptr [[buffer(4)]], device half* Y_ptr [[buffer(5)]], constant uint3& d [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    ) {
        threadgroup float red[8 * 16 * 32];
        nax_hwq_splitk8_impl<uint4b_format>(X_ptr, W_ptr, S_ptr, B_ptr, sumX_ptr, Y_ptr, d, tgId, sgId, lane, red);
    }
    """
}
