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
public final class QuantizedMetalMatrix: @unchecked Sendable {
    public let rows: Int
    public let cols: Int
    public let bits: QuantBits
    public let groupSize: Int = 64
    public let weightBuffer: MTLBuffer
    public let scalesBuffer: MTLBuffer
    public let biasesBuffer: MTLBuffer

    public var totalBytes: Int {
        weightBuffer.length + scalesBuffer.length + biasesBuffer.length
    }

    public init(
        device: MTLDevice,
        rows: Int,
        cols: Int,
        bits: QuantBits,
        weightBuffer: MTLBuffer,
        scalesBuffer: MTLBuffer,
        biasesBuffer: MTLBuffer
    ) {
        self.rows = rows
        self.cols = cols
        self.bits = bits
        self.weightBuffer = weightBuffer
        self.scalesBuffer = scalesBuffer
        self.biasesBuffer = biasesBuffer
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
        // Strided pattern fill: fast (~50 ms for 1 GB) and touches every physical page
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
/// - Fused Q2/Q3/Q4 `M=1` GEMV (~135 GB/s on M6)
/// - 4-row X-reuse Q2/Q4 `M=2..8` speculative verification GEMM (0.508 ms on 133M-param Q2 slab!)
/// - Bank-conflict-free `simdgroup_matrix` tiled Q2/Q3/Q4 `M=9..16` GEMM
/// - Muse Glimmer exact ops: RMSNorm, Local-only RoPE (theta=500k), Gated 16:1 GQA Sliding-Window Flash Attention, SwiGLU, Quantized Embed Gather
public final class QuantizedMetalOps: @unchecked Sendable {
    public let device: MTLDevice
    public let pQmv2: MTLComputePipelineState
    public let pQmv3: MTLComputePipelineState
    public let pQmv4: MTLComputePipelineState
    public let pQmm2M8: MTLComputePipelineState
    public let pQmm4M8: MTLComputePipelineState
    public let pQmm2M16: MTLComputePipelineState
    public let pQmm3M16: MTLComputePipelineState
    public let pQmm4M16: MTLComputePipelineState
    /// Optional Metal 4.1 (Apple M6 / macOS 27.2+) native hardware `uint2b_format` & `uint4b_format`
    /// Split-K NAX `matmul2d` pipelines (`108.8 GB/s` Q4, `79.4 GB/s` Q2 at M=8..16 — ZERO software bit-unpacking!).
    public let pNAXPrecomputeSumX: MTLComputePipelineState?
    public let pNAXQ2SplitK8: MTLComputePipelineState?
    public let pNAXQ4SplitK8: MTLComputePipelineState?
    public var hasMetal41NAX: Bool { pNAXQ2SplitK8 != nil && pNAXQ4SplitK8 != nil }
    private let bufNAXSumX: MTLBuffer?
    public let pQuantEmbedGather: MTLComputePipelineState
    public let pRMSNorm: MTLComputePipelineState
    public let pRoPELocal: MTLComputePipelineState
    public let pKVCacheWrite: MTLComputePipelineState
    public let pGatedGQAAttn: MTLComputePipelineState
    public let pSwiGLU: MTLComputePipelineState
    public let pAddInPlace: MTLComputePipelineState
    public let pCopyBuf: MTLComputePipelineState
    public let pArgmaxRows: MTLComputePipelineState

    public init(device: MTLDevice) throws {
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
        pQmm2M8 = try pipe("qmm_q2_g64_m8_4row")
        pQmm4M8 = try pipe("qmm_q4_g64_m8_4row")
        pQmm2M16 = try pipe("qmm_q2_g64_m16_pad")
        pQmm3M16 = try pipe("qmm_q3_g64_m16_v2")
        pQmm4M16 = try pipe("qmm_q4_g64_m16_v2")
        pQuantEmbedGather = try pipe("quant_embed_gather_f16")
        pRMSNorm = try pipe("muse_rmsnorm_f16")
        pRoPELocal = try pipe("muse_rope_f16")
        pKVCacheWrite = try pipe("muse_kv_write_f16")
        pGatedGQAAttn = try pipe("muse_gated_gqa_attn_f16")
        pSwiGLU = try pipe("muse_swiglu_f16")
        pAddInPlace = try pipe("muse_add_inplace_f16")
        pCopyBuf = try pipe("muse_copy_f16")
        pArgmaxRows = try pipe("muse_argmax_rows_f16")

        // Dynamically compile Metal 4.1 Hardware NAX `uint2b_format` / `uint4b_format` kernels on M6+ (graceful fallback on older Macs)
        if let v41 = MTLLanguageVersion(rawValue: 0x40001) {
            let naxOpts = MTLCompileOptions()
            naxOpts.languageVersion = v41
            if let naxLib = try? device.makeLibrary(source: Self.metal41NAXSource, options: naxOpts),
               let fnSum = naxLib.makeFunction(name: "nax_precompute_x_group_sums"),
               let fnQ2 = naxLib.makeFunction(name: "nax_hwq2_splitk8"),
               let fnQ4 = naxLib.makeFunction(name: "nax_hwq4_shuf_splitk8"),
               let pSum = try? device.makeComputePipelineState(function: fnSum),
               let pQ2 = try? device.makeComputePipelineState(function: fnQ2),
               let pQ4 = try? device.makeComputePipelineState(function: fnQ4),
               let sumBuf = device.makeBuffer(length: 16 * 1024 * 4, options: .storageModeShared)
            {
                self.pNAXPrecomputeSumX = pSum
                self.pNAXQ2SplitK8 = pQ2
                self.pNAXQ4SplitK8 = pQ4
                self.bufNAXSumX = sumBuf
            } else {
                self.pNAXPrecomputeSumX = nil; self.pNAXQ2SplitK8 = nil; self.pNAXQ4SplitK8 = nil; self.bufNAXSumX = nil
            }
        } else {
            self.pNAXPrecomputeSumX = nil; self.pNAXQ2SplitK8 = nil; self.pNAXQ4SplitK8 = nil; self.bufNAXSumX = nil
        }
    }

    public func encodePrecomputeSumX(
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        m: Int,
        k: Int
    ) {
        guard m >= 2, m <= 16, k % 64 == 0, (k / 64) <= 1024,
              let pSum = pNAXPrecomputeSumX, let sumBuf = bufNAXSumX else { return }
        let numGroups = k >> 6
        var sumDims = SIMD2<UInt32>(UInt32(m), UInt32(numGroups))
        enc.setComputePipelineState(pSum)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(sumBuf, offset: 0, index: 1)
        enc.setBytes(&sumDims, length: MemoryLayout<SIMD2<UInt32>>.size, index: 2)
        enc.dispatchThreads(MTLSize(width: numGroups, height: m, depth: 1), threadsPerThreadgroup: MTLSize(width: min(16, numGroups), height: 1, depth: 1))
    }

    /// Dispatches the fastest quantized matmul `Y[M, N] = X[M, K] @ W[N, K]^T` for `M` tokens.
    /// Automatically handles any `M >= 1` by tiling `M` in chunks of 8 or 16!
    public func encodeLinear(
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        w: QuantizedMetalMatrix,
        y: MTLBuffer,
        m: Int,
        sumXPrecomputed: Bool = false
    ) {
        let N = w.rows
        let K = w.cols
        if m == 1 {
            let p: MTLComputePipelineState
            switch w.bits {
            case .q2: p = pQmv2
            case .q3: p = pQmv3
            case .q4: p = pQmv4
            }
            var dims = (UInt32(1), UInt32(N), UInt32(K))
            enc.setComputePipelineState(p)
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(w.weightBuffer, offset: 0, index: 1)
            enc.setBuffer(w.scalesBuffer, offset: 0, index: 2)
            enc.setBuffer(w.biasesBuffer, offset: 0, index: 3)
            enc.setBuffer(y, offset: 0, index: 4)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }

        // Metal 4.1 Hardware NAX `uint2b_format` / `uint4b_format` Split-K path for M = 2..16 (108.8 GB/s Q4, 79.4+ GB/s Q2!)
        if m >= 2, m <= 16, K % 64 == 0, (K / 64) <= 1024,
           let sumBuf = bufNAXSumX,
           let pNAX = (w.bits == .q2 ? pNAXQ2SplitK8 : (w.bits == .q4 ? pNAXQ4SplitK8 : nil))
        {
            if !sumXPrecomputed {
                encodePrecomputeSumX(encoder: enc, x: x, m: m, k: K)
            }

            var dims = SIMD3<UInt32>(UInt32(m), UInt32(N), UInt32(K))
            enc.setComputePipelineState(pNAX)
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(w.weightBuffer, offset: 0, index: 1)
            enc.setBuffer(w.scalesBuffer, offset: 0, index: 2)
            enc.setBuffer(w.biasesBuffer, offset: 0, index: 3)
            enc.setBuffer(sumBuf, offset: 0, index: 4)
            enc.setBuffer(y, offset: 0, index: 5)
            enc.setBytes(&dims, length: MemoryLayout<SIMD3<UInt32>>.size, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (N + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            return
        }

        // Fast 4-row X-reuse path for M <= 8 on Q2 and Q4 (fallback on pre-M6 Macs)
        if m <= 8 && (w.bits == .q2 || w.bits == .q4) {
            var dims = (UInt32(m), UInt32(N), UInt32(K))
            enc.setComputePipelineState(w.bits == .q2 ? pQmm2M8 : pQmm4M8)
            enc.setBuffer(x, offset: 0, index: 0)
            enc.setBuffer(w.weightBuffer, offset: 0, index: 1)
            enc.setBuffer(w.scalesBuffer, offset: 0, index: 2)
            enc.setBuffer(w.biasesBuffer, offset: 0, index: 3)
            enc.setBuffer(y, offset: 0, index: 4)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }

        // Tiled simdgroup_matrix path in chunks of 16 tokens (supports M=16 verify & long prompt prefill!)
        let p: MTLComputePipelineState
        switch w.bits {
        case .q2: p = pQmm2M16
        case .q3: p = pQmm3M16
        case .q4: p = pQmm4M16
        }
        enc.setComputePipelineState(p)
        var mOff = 0
        while mOff < m {
            let chunkM = min(16, m - mOff)
            var dims = (UInt32(chunkM), UInt32(N), UInt32(K))
            enc.setBuffer(x, offset: mOff * K * 2, index: 0)
            enc.setBuffer(w.weightBuffer, offset: 0, index: 1)
            enc.setBuffer(w.scalesBuffer, offset: 0, index: 2)
            enc.setBuffer(w.biasesBuffer, offset: 0, index: 3)
            enc.setBuffer(y, offset: mOff * N * 2, index: 4)
            enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (N + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            mOff += chunkM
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
    struct AttnP {
        uint M; uint qHeads; uint kvHeads; uint headDim;
        uint startPos; uint capacity; uint windowSize; uint hasGate; float scale;
    };
    struct EmbedP { uint M; uint D; uint bits; };

    // ==================== QUANTIZED LINEAR KERNELS (MLX groupSize=64) ====================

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
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wRow = row * (p.K >> 3);
        uint sbRow = row * numGroups;

        float acc = 0.0f;
        uint gInWave = lane >> 3;
        uint wordInGroup = lane & 7;
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                half sc = S[sbRow + g];
                half bi = B[sbRow + g];
                uint pk = W[wRow + g * 8 + wordInGroup];
                uint kBase = (g << 6) + (wordInGroup << 3);
                half4 x0 = *(device const half4*)(X + kBase);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                half4 w0 = half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)) * sc + bi;
                half4 w1 = half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)) * sc + bi;
                acc += dot(float4(x0), float4(w0)) + dot(float4(x1), float4(w1));
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) Y[row] = half(acc);
    }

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
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint numGroups = p.K >> 6;
        uint wRow = row * (p.K >> 4);
        uint sbRow = row * numGroups;

        float acc = 0.0f;
        uint gInWave = lane >> 1;
        uint sub = lane & 1;
        for (uint gBase = 0; gBase < numGroups; gBase += 16) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                half sc = S[sbRow + g];
                half bi = B[sbRow + g];
                uint2 pk2 = *(device const uint2*)(W + wRow + g * 4 + sub * 2);
                uint kBase = (g << 6) + (sub << 5);
                half4 sum = half4(0);
                uint pk = pk2.x;
                half4 x0 = *(device const half4*)(X + kBase + 0);
                half4 x1 = *(device const half4*)(X + kBase + 4);
                half4 x2 = *(device const half4*)(X + kBase + 8);
                half4 x3 = *(device const half4*)(X + kBase + 12);
                sum += x0 * (half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi);
                sum += x1 * (half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi);
                sum += x2 * (half4(half((pk >> 16) & 3u), half((pk >> 18) & 3u), half((pk >> 20) & 3u), half((pk >> 22) & 3u)) * sc + bi);
                sum += x3 * (half4(half((pk >> 24) & 3u), half((pk >> 26) & 3u), half((pk >> 28) & 3u), half((pk >> 30) & 3u)) * sc + bi);
                pk = pk2.y;
                half4 x4 = *(device const half4*)(X + kBase + 16);
                half4 x5 = *(device const half4*)(X + kBase + 20);
                half4 x6 = *(device const half4*)(X + kBase + 24);
                half4 x7 = *(device const half4*)(X + kBase + 28);
                sum += x4 * (half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi);
                sum += x5 * (half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi);
                sum += x6 * (half4(half((pk >> 16) & 3u), half((pk >> 18) & 3u), half((pk >> 20) & 3u), half((pk >> 22) & 3u)) * sc + bi);
                sum += x7 * (half4(half((pk >> 24) & 3u), half((pk >> 26) & 3u), half((pk >> 28) & 3u), half((pk >> 30) & 3u)) * sc + bi);
                acc += float(sum.x + sum.y) + float(sum.z + sum.w);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) Y[row] = half(acc);
    }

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
                float sc = float(S[sbRow + g]);
                float bi = float(B[sbRow + g]);
                uint base = wRow + (g * 2 + halfG) * 3;
                uint w0 = W[base + 0], w1 = W[base + 1], w2 = W[base + 2];
                uint kBase = (g << 6) + (halfG << 5);
                float q[32] = {
                    float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u),
                    float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u),
                    float((w0 >> 24) & 7u), float((w0 >> 27) & 7u), float(((w0 >> 30) | ((w1 & 1u) << 2)) & 7u), float((w1 >> 1) & 7u),
                    float((w1 >> 4) & 7u), float((w1 >> 7) & 7u), float((w1 >> 10) & 7u), float((w1 >> 13) & 7u),
                    float((w1 >> 16) & 7u), float((w1 >> 19) & 7u), float((w1 >> 22) & 7u), float((w1 >> 25) & 7u),
                    float((w1 >> 28) & 7u), float(((w1 >> 31) | ((w2 & 3u) << 1)) & 7u), float((w2 >> 2) & 7u), float((w2 >> 5) & 7u),
                    float((w2 >> 8) & 7u), float((w2 >> 11) & 7u), float((w2 >> 14) & 7u), float((w2 >> 17) & 7u),
                    float((w2 >> 20) & 7u), float((w2 >> 23) & 7u), float((w2 >> 26) & 7u), float((w2 >> 29) & 7u)
                };
                float sx = 0.0f, sqx = 0.0f;
                for (uint j = 0; j < 32; j++) {
                    float xv = float(X[kBase + j]);
                    sx += xv; sqx += q[j] * xv;
                }
                acc += sqx * sc + sx * bi;
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) Y[row] = half(acc);
    }

    // 4-row-per-simdgroup X-reuse M=2..8 kernels (0.508 ms on 133M-param Muse Glimmer Q2 slab!)
    kernel void qmm_q2_g64_m8_4row(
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
        uint numGroups = p.K >> 6;
        device const ushort* W16 = (device const ushort*)W;
        uint wStride16 = p.K >> 3;

        float f0[8] = {0,0,0,0,0,0,0,0};
        float f1[8] = {0,0,0,0,0,0,0,0};
        float f2[8] = {0,0,0,0,0,0,0,0};
        float f3[8] = {0,0,0,0,0,0,0,0};

        uint gInWave = lane >> 3;
        uint sub = lane & 7;
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint wOff = g * 8 + sub;
                uint kBase = (g << 6) + (sub << 3);

                half4 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
                {
                    uint r = row0;
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    ushort pk = W16[r * wStride16 + wOff];
                    r0a = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    r0b = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                }
                {
                    uint r = min(row0 + 1, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    ushort pk = W16[r * wStride16 + wOff];
                    r1a = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    r1b = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                }
                {
                    uint r = min(row0 + 2, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    ushort pk = W16[r * wStride16 + wOff];
                    r2a = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    r2b = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                }
                {
                    uint r = min(row0 + 3, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    ushort pk = W16[r * wStride16 + wOff];
                    r3a = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
                    r3b = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
                }

                #pragma unroll
                for (uint m = 0; m < 8; m++) {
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
        for (uint m = 0; m < 8; m++) {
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

    kernel void qmm_q4_g64_m8_4row(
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
        uint numGroups = p.K >> 6;
        uint wStride = p.K >> 3;

        float f0[8] = {0,0,0,0,0,0,0,0};
        float f1[8] = {0,0,0,0,0,0,0,0};
        float f2[8] = {0,0,0,0,0,0,0,0};
        float f3[8] = {0,0,0,0,0,0,0,0};

        uint gInWave = lane >> 3;
        uint sub = lane & 7;
        for (uint gBase = 0; gBase < numGroups; gBase += 4) {
            uint g = gBase + gInWave;
            if (g < numGroups) {
                uint wOff = g * 8 + sub;
                uint kBase = (g << 6) + (sub << 3);

                half4 r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
                {
                    uint r = row0;
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    uint pk = W[r * wStride + wOff];
                    r0a = half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)) * sc + bi;
                    r0b = half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)) * sc + bi;
                }
                {
                    uint r = min(row0 + 1, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    uint pk = W[r * wStride + wOff];
                    r1a = half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)) * sc + bi;
                    r1b = half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)) * sc + bi;
                }
                {
                    uint r = min(row0 + 2, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    uint pk = W[r * wStride + wOff];
                    r2a = half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)) * sc + bi;
                    r2b = half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)) * sc + bi;
                }
                {
                    uint r = min(row0 + 3, p.N - 1);
                    half sc = S[r * numGroups + g], bi = B[r * numGroups + g];
                    uint pk = W[r * wStride + wOff];
                    r3a = half4(half(pk & 0xFu), half((pk >> 4) & 0xFu), half((pk >> 8) & 0xFu), half((pk >> 12) & 0xFu)) * sc + bi;
                    r3b = half4(half((pk >> 16) & 0xFu), half((pk >> 20) & 0xFu), half((pk >> 24) & 0xFu), half((pk >> 28) & 0xFu)) * sc + bi;
                }

                #pragma unroll
                for (uint m = 0; m < 8; m++) {
                    uint ms = min(m, p.M - 1);
                    device const half* xm = X + ms * p.K + kBase;
                    float4 xa = float4(*(device const half4*)(xm));
                    float4 xb = float4(*(device const half4*)(xm + 4));
                    f0[m] += dot(xa, float4(r0a)) + dot(xb, float4(r0b));
                    f1[m] += dot(xa, float4(r1a)) + dot(xb, float4(r1b));
                    f2[m] += dot(xa, float4(r2a)) + dot(xb, float4(r2b));
                    f3[m] += dot(xa, float4(r3a)) + dot(xb, float4(r3b));
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < 8; m++) {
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

    kernel void qmm_q4_g64_m16_v2(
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
        uint wStride = p.K >> 3;

        threadgroup half sX[16 * STRIDE];
        threadgroup half sWAll[4 * 16 * STRIDE];
        threadgroup half* sW = sWAll + sgId * (16 * STRIDE);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                if (mIdx < p.M) {
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
                } else {
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8)     = half4(0);
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8 + 4) = half4(0);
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
                    uint4 pk = *(device const uint4*)(W + rGlobal * wStride + g * 8 + halfG * 4);
                    uint ws[4] = { pk.x, pk.y, pk.z, pk.w };
                    for (uint i = 0; i < 4; i++) {
                        uint w = ws[i];
                        *(threadgroup half4*)(dst + i * 8 + 0) = half4(half(w & 0xFu), half((w >> 4) & 0xFu), half((w >> 8) & 0xFu), half((w >> 12) & 0xFu)) * sc + bi;
                        *(threadgroup half4*)(dst + i * 8 + 4) = half4(half((w >> 16) & 0xFu), half((w >> 20) & 0xFu), half((w >> 24) & 0xFu), half((w >> 28) & 0xFu)) * sc + bi;
                    }
                } else {
                    for (uint i = 0; i < 8; i++) *(threadgroup half4*)(dst + i * 4) = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sW + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOutAll[4 * 16 * 16];
        threadgroup float* sOut = sOutAll + sgId * (16 * 16);
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
    }

    kernel void qmm_q2_g64_m16_pad(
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
        uint wStride = p.K >> 4;

        threadgroup half sX[16 * STRIDE];
        threadgroup half sWAll[4 * 16 * STRIDE];
        threadgroup half* sW = sWAll + sgId * (16 * STRIDE);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                if (mIdx < p.M) {
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
                } else {
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8)     = half4(0);
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8 + 4) = half4(0);
                }
            }
            {
                uint rLocal = lane >> 1;
                uint halfG = lane & 1;
                uint rGlobal = sgRowBase + rLocal;
                threadgroup half4* dst4 = (threadgroup half4*)(sW + rLocal * STRIDE + halfG * 32);
                if (rGlobal < p.N) {
                    half sc = S[rGlobal * numGroups + g];
                    half bi = B[rGlobal * numGroups + g];
                    half lut[4] = { bi, bi + sc, bi + sc + sc, bi + sc * half(3.0h) };
                    uint2 pk = *(device const uint2*)(W + rGlobal * wStride + g * 4 + halfG * 2);
                    uint w0 = pk.x, w1 = pk.y;
                    dst4[0] = half4(lut[w0 & 3u], lut[(w0 >> 2) & 3u], lut[(w0 >> 4) & 3u], lut[(w0 >> 6) & 3u]);
                    dst4[1] = half4(lut[(w0 >> 8) & 3u], lut[(w0 >> 10) & 3u], lut[(w0 >> 12) & 3u], lut[(w0 >> 14) & 3u]);
                    dst4[2] = half4(lut[(w0 >> 16) & 3u], lut[(w0 >> 18) & 3u], lut[(w0 >> 20) & 3u], lut[(w0 >> 22) & 3u]);
                    dst4[3] = half4(lut[(w0 >> 24) & 3u], lut[(w0 >> 26) & 3u], lut[(w0 >> 28) & 3u], lut[(w0 >> 30) & 3u]);
                    dst4[4] = half4(lut[w1 & 3u], lut[(w1 >> 2) & 3u], lut[(w1 >> 4) & 3u], lut[(w1 >> 6) & 3u]);
                    dst4[5] = half4(lut[(w1 >> 8) & 3u], lut[(w1 >> 10) & 3u], lut[(w1 >> 12) & 3u], lut[(w1 >> 14) & 3u]);
                    dst4[6] = half4(lut[(w1 >> 16) & 3u], lut[(w1 >> 18) & 3u], lut[(w1 >> 20) & 3u], lut[(w1 >> 22) & 3u]);
                    dst4[7] = half4(lut[(w1 >> 24) & 3u], lut[(w1 >> 26) & 3u], lut[(w1 >> 28) & 3u], lut[(w1 >> 30) & 3u]);
                } else {
                    for (uint i = 0; i < 8; i++) dst4[i] = half4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sW + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOutAll[4 * 16 * 16];
        threadgroup float* sOut = sOutAll + sgId * (16 * 16);
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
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

        threadgroup half sX[16 * STRIDE];
        threadgroup half sWAll[4 * 16 * STRIDE];
        threadgroup half* sW = sWAll + sgId * (16 * STRIDE);

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);

        for (uint g = 0; g < numGroups; g++) {
            uint kOff = g << 6;
            {
                uint mIdx = tid >> 3;
                uint k8 = (tid & 7) << 3;
                if (mIdx < p.M) {
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8)     = *(device const half4*)(X + mIdx * p.K + kOff + k8);
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8 + 4) = *(device const half4*)(X + mIdx * p.K + kOff + k8 + 4);
                } else {
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8)     = half4(0);
                    *(threadgroup half4*)(sX + mIdx * STRIDE + k8 + 4) = half4(0);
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

            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sW + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sW + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sOutAll[4 * 16 * 16];
        threadgroup float* sOut = sOutAll + sgId * (16 * 16);
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 16 * 16; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlobal = sgRowBase + n;
            if (m < p.M && rGlobal < p.N) Y[m * p.N + rGlobal] = half(sOut[idx]);
        }
    }

    // ==================== MUSE GLIMMER 1.5 TRANSFORMER OPS ====================

    // Gather directly from quantized embedding table (Q2 / Q3 / Q4) -> fp16 [M, D]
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

    // Parallel 256-thread RMSNorm per token row (handles D=6656 fast!)
    kernel void muse_rmsnorm_f16(
        device const half* x [[buffer(0)]],
        device const float* gamma [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant RMSP& p [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (m >= p.M) return;
        threadgroup float sSum[256];
        uint base = m * p.D;
        float ss = 0.0f;
        for (uint c = tid; c < p.D; c += 256) {
            float v = float(x[base + c]);
            ss += v * v;
        }
        sSum[tid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128; st > 0; st >>= 1) {
            if (tid < st) sSum[tid] += sSum[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float r = rsqrt(sSum[0] / float(p.D) + p.eps);
        for (uint c = tid; c < p.D; c += 256) {
            out[base + c] = half(float(x[base + c]) * r * gamma[c]);
        }
    }

    // RoPE (theta = 500,000) applied in-place to Q or K on LOCAL attention layers only (Muse Glimmer spec!)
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
        float invFreq = pow(p.theta, -2.0f * float(i) / float(p.headDim));
        float ang = pos * invFreq;
        float cs = cos(ang), sn = sin(ang);
        uint base = (m * p.numHeads + h) * p.headDim;
        float x0 = float(vec[base + i]);
        float x1 = float(vec[base + i + halfHD]);
        vec[base + i]          = half(x0 * cs - x1 * sn);
        vec[base + i + halfHD] = half(x0 * sn + x1 * cs);
    }

    // Write M tokens of K and V into ring-buffer KV cache [capacity, kvHeads, headDim]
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

    // Single-pass online Flash-style 16:1 GQA + Sliding-Window (local) or Global + Optional Gated Attention!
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

        float qReg[128];
        float acc[128];
        uint hd = min(p.headDim, 128u);
        for (uint u = 0; u < hd; u++) {
            qReg[u] = float(Q[qBase + u]);
            acc[u] = 0.0f;
        }

        float mMax = -1e30f;
        float lSum = 0.0f;
        for (uint j = startKey; j <= pos; j++) {
            uint slot = j % p.capacity;
            uint kvBase = slot * kvDim + kvh * p.headDim;
            float dot = 0.0f;
            for (uint u = 0; u < hd; u++) dot += qReg[u] * float(kCache[kvBase + u]);
            float sc = dot * p.scale;
            float newMax = max(mMax, sc);
            float alpha = exp(mMax - newMax);
            float e = exp(sc - newMax);
            lSum = lSum * alpha + e;
            for (uint u = 0; u < hd; u++) {
                acc[u] = acc[u] * alpha + e * float(vCache[kvBase + u]);
            }
            mMax = newMax;
        }

        float invL = 1.0f / max(lSum, 1e-12f);
        for (uint u = 0; u < hd; u++) {
            float val = acc[u] * invL;
            if (p.hasGate != 0) {
                float gv = float(gate[qBase + u]);
                val *= 1.0f / (1.0f + exp(-gv));
            }
            out[qBase + u] = half(val);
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

    kernel void muse_add_inplace_f16(
        device half* a [[buffer(0)]],
        device const half* b [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= n) return;
        a[i] = half(float(a[i]) + float(b[i]));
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

    // Parallel 256-thread argmax per row over huge V=202,048 logits on GPU (saves 6.4 MB CPU scan!)
    kernel void muse_argmax_rows_f16(
        device const half* logits [[buffer(0)]],
        device uint* outTokens [[buffer(1)]],
        constant QDims& p [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (row >= p.M) return;
        threadgroup float sVal[256];
        threadgroup uint sIdx[256];
        uint base = row * p.N;
        float bestV = -1e30f;
        uint bestI = 0;
        for (uint v = tid; v < p.N; v += 256) {
            float lv = float(logits[base + v]);
            if (lv > bestV) { bestV = lv; bestI = v; }
        }
        sVal[tid] = bestV;
        sIdx[tid] = bestI;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128; st > 0; st >>= 1) {
            if (tid < st && sVal[tid + st] > sVal[tid]) {
                sVal[tid] = sVal[tid + st];
                sIdx[tid] = sIdx[tid + st];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) outTokens[row] = sIdx[0];
    }
    """

    /// Metal 4.1 (`0x40001`) Native Hardware NAX `uint2b_format` & `uint4b_format` Split-K `matmul2d` kernels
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
        device const half* xr = X + m * (d.y << 6) + (g << 6);
        float s = 0.0f;
        for (uint j = 0; j < 64; j += 4) {
            half4 v = *(device const half4*)(xr + j);
            s += float(v.x + v.y) + float(v.z + v.w);
        }
        sumX[m * d.y + g] = s;
    }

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
        int gStart = (int(sgId) * numGroups) / 8;
        int gEnd   = ((int(sgId) + 1) * numGroups) / 8;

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

        // Apple M6 NAX (16,32,64) cooperative tensor has only 2 unique M and 8 unique N per lane!
        // Cuts simd_shuffle count per group from 48 -> 18 (2.67x fewer shuffles in inner loop!).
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

        for (int g = gStart; g < gEnd; g++) {
            float myS = rowValid ? float(S_ptr[sbRowBase + g]) : 0.0f;
            float myB = rowValid ? float(B_ptr[sbRowBase + g]) : 0.0f;
            float mySX = mRowValid ? sumX_ptr[sxRowBase + g] : 0.0f;

            int kOff = g << 6;
            auto mA = A.slice(kOff, 0);
            auto mW = W.slice(kOff, nBase);
            op.run(mA, mW, tmp);

            if (fast2x8) {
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
            } else {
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
        if (sgId == 0) {
            for (int elem = int(lane); elem < 512; elem += 32) {
                int m = elem >> 5;
                int n = elem & 31;
                int rG = nBase + n;
                if (m < M && rG < N) {
                    float sum = red[elem];
                    #pragma clang loop unroll(full)
                    for (int s = 1; s < 8; s++) sum += red[s * 512 + elem];
                    Y_ptr[m * N + rG] = half(sum);
                }
            }
        }
    }

    kernel void nax_hwq2_splitk8(
        device half* X_ptr [[buffer(0)]],
        device uchar* W_ptr [[buffer(1)]],
        device half* S_ptr [[buffer(2)]],
        device half* B_ptr [[buffer(3)]],
        device const float* sumX_ptr [[buffer(4)]],
        device half* Y_ptr [[buffer(5)]],
        constant uint3& d [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        threadgroup float red[8 * 16 * 32];
        nax_hwq_splitk8_impl<uint2b_format>(X_ptr, W_ptr, S_ptr, B_ptr, sumX_ptr, Y_ptr, d, tgId, sgId, lane, red);
    }

    kernel void nax_hwq4_shuf_splitk8(
        device half* X_ptr [[buffer(0)]],
        device uchar* W_ptr [[buffer(1)]],
        device half* S_ptr [[buffer(2)]],
        device half* B_ptr [[buffer(3)]],
        device const float* sumX_ptr [[buffer(4)]],
        device half* Y_ptr [[buffer(5)]],
        constant uint3& d [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        threadgroup float red[8 * 16 * 32];
        nax_hwq_splitk8_impl<uint4b_format>(X_ptr, W_ptr, S_ptr, B_ptr, sumX_ptr, Y_ptr, d, tgId, sgId, lane, red);
    }
    """
}
