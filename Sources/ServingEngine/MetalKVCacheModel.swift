// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Engine
import Foundation
import HybridEngine
import Metal
import Reference

/// Fast KV-cached Metal GPU target model supporting BOTH single-token decode (`N = 1`)
/// and batched parallel speculative verification (`N = K + 1` tokens in ONE GPU pass).
///
/// Optimized execution architecture:
/// - **Single `MTLComputeCommandEncoder`** for the entire transformer forward pass.
/// - **Zero `RMSNorm` dispatches (57 → 0 on 28L!) & Zero Atomics**: `gammaAttn`/`gammaFFN`/
///   `finalGamma` are mathematically folded into `wQKV`/`w1`/`w3`/`wLMHead` at init; `Wo+ResAdd`
///   and `W2+ResAdd` write deterministic per-TG partial `sumSq` floats into L1-resident
///   `bufPartialSS` (<= 64 floats/row, 256 bytes), reduced in 1 `simd_sum` inside the consuming
///   `QKV` / `Gate+Up+SwiGLU` / `LMHead` kernel with zero serial 1-TG pipeline drains, zero
///   atomic contention, and zero `bufXn` traffic.
/// - **Pre-fused QKV weights** writing K and V directly into `kCache`/`vCache` at `startPos`.
/// - **Fused Gate+Up+SwiGLU** (`W1 + W3 + SiLU*Mul` in registers — zero intermediate H1/H3 traffic).
/// - **Fused `Wo + ResidualAdd + PartialSS` and `W2 + ResidualAdd + PartialSS`** in-place on `bufX`.
/// - **Fused `LMHead + Block-Argmax`** (when `!returnLogits`), eliminating full-vocab `bufLogits`
///   DRAM write/read traffic.
/// - **Metal 4.1 NAX `matmul2d` across ALL `M = 2..16`** (`TM=8` for `M=2..8`, `TM=16` for `M=9..16`,
///   `relaxed=false`, dynamic `.slice()`, native `N_tile=32`, 2-sg/4-sg L1 X-reuse, Split-K4 `Wo`/`W2`,
///   and 4-sg 128-row/TG fused `LMHead + Block-Argmax`), with exact `half4`-FMA `RegM4/M6/M9` &
///   `simdgroup_half8x8` Metal 3.0 fallbacks and Split-K2 `M = 1` FP16 GEMV.
public final class MetalKVCacheModel: @unchecked Sendable {
    public let config: LMModelConfig
    public let maxSeq: Int
    public let maxBatchTokens: Int
    public let device: MTLDevice
    private let queue: MTLCommandQueue

    // Core Metal 3.0 compute pipelines
    private let pEmbedGatherSS: MTLComputePipelineState
    private let pFlashAttn: MTLComputePipelineState
    private let pArgmax: MTLComputePipelineState
    private let pArgmaxStage2: MTLComputePipelineState

    // M=1 vectorized multi-row FP16 GEMV pipelines
    private let pQKVGemv: MTLComputePipelineState
    private let pGemvRes: MTLComputePipelineState
    private let pGemvResSK2: MTLComputePipelineState
    private let pGateUpSwiGLUGemv: MTLComputePipelineState
    private let pLMHeadGemv: MTLComputePipelineState
    private let pLMHeadGemvArgmax: MTLComputePipelineState

    // M=2..9 pure-register multi-row FP16 GEMM pipelines (exact M<=4, M<=6, M<=9 with half4 FMA!)
    private let pQKVRegM4: MTLComputePipelineState
    private let pQKVRegM6: MTLComputePipelineState
    private let pQKVRegM9: MTLComputePipelineState
    private let pGemmResRegM4: MTLComputePipelineState
    private let pGemmResRegM6: MTLComputePipelineState
    private let pGemmResRegM9: MTLComputePipelineState
    private let pGateUpSwiGLURegM4: MTLComputePipelineState
    private let pGateUpSwiGLURegM6: MTLComputePipelineState
    private let pGateUpSwiGLURegM9: MTLComputePipelineState
    private let pLMHeadRegM4: MTLComputePipelineState
    private let pLMHeadRegM6: MTLComputePipelineState
    private let pLMHeadRegM9: MTLComputePipelineState
    private let pLMHeadRegArgmaxM4: MTLComputePipelineState
    private let pLMHeadRegArgmaxM6: MTLComputePipelineState
    private let pLMHeadRegArgmaxM9: MTLComputePipelineState

    // M=10..16 Metal 3.0 simdgroup_half8x8 fallback pipelines
    private let pQKVGemmM3: MTLComputePipelineState
    private let pGemmResM3: MTLComputePipelineState
    private let pGateUpSwiGLUGemmM3: MTLComputePipelineState
    private let pLMHeadGemmM3: MTLComputePipelineState

    // Metal 4.1 Hardware NAX matmul2d FP16 pipelines (M=2..8 TM=8 and M=9..16 TM=16 on Apple M5/M6+)
    private let pQKVNAX8: MTLComputePipelineState?
    private let pQKVNAX16: MTLComputePipelineState?
    private let pGemmResNAX8: MTLComputePipelineState?
    private let pGemmResNAX16: MTLComputePipelineState?
    private let pGemmResNAXSK4_8: MTLComputePipelineState?
    private let pGemmResNAXSK4_16: MTLComputePipelineState?
    private let pGateUpSwiGLUNAX8: MTLComputePipelineState?
    private let pGateUpSwiGLUNAX16: MTLComputePipelineState?
    private let pLMHeadNAX8: MTLComputePipelineState?
    private let pLMHeadNAX16: MTLComputePipelineState?
    private let pLMHeadNAXArgmax8: MTLComputePipelineState?
    private let pLMHeadNAXArgmax16: MTLComputePipelineState?
    public var hasMetal41NAX: Bool {
        pQKVNAX8 != nil && pQKVNAX16 != nil &&
        pGemmResNAX8 != nil && pGemmResNAX16 != nil &&
        pGemmResNAXSK4_8 != nil && pGemmResNAXSK4_16 != nil &&
        pGateUpSwiGLUNAX8 != nil && pGateUpSwiGLUNAX16 != nil &&
        pLMHeadNAX8 != nil && pLMHeadNAX16 != nil &&
        pLMHeadNAXArgmax8 != nil && pLMHeadNAXArgmax16 != nil
    }
    public let naxCompileDiagnostic: String?

    private let wEmbed: MTLBuffer
    private let wLMHead: MTLBuffer // finalGamma pre-folded in FP32 before FP16 conversion

    private struct LayerBufs {
        let wQKV: MTLBuffer     // Contiguous [3*D, D] fp16 = [wq; wk; wv] with gammaAttn pre-folded
        let wo: MTLBuffer       // [D, D] fp16
        let w1: MTLBuffer       // [H, D] fp16 with gammaFFN pre-folded
        let w3: MTLBuffer       // [H, D] fp16 with gammaFFN pre-folded
        let w2: MTLBuffer       // [D, H] fp16
        // KV cache: [maxSeq, D] fp16
        let kCache: MTLBuffer
        let vCache: MTLBuffer
    }
    private let layers: [LayerBufs]

    // Pre-allocated scratch buffers sized for up to `maxBatchTokens` tokens at once
    private let bufTokens: MTLBuffer
    private let bufX: MTLBuffer
    private let bufPartialSS: MTLBuffer  // [maxBatchTokens, maxSSParts] deterministic per-TG partial sumSq (zero atomics!)
    private let maxSSParts: Int
    private let bufQ: MTLBuffer
    private let bufAttnOut: MTLBuffer
    private let bufGate: MTLBuffer
    private let bufLogits: MTLBuffer
    private let bufArgmaxPartVal: MTLBuffer
    private let bufArgmaxPartIdx: MTLBuffer
    private let maxArgmaxParts: Int
    private let bufArgmaxOut: MTLBuffer

    public init(config: LMModelConfig, weights: FullLMWeights, maxSeq: Int = 512, maxBatchTokens: Int = 16) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw EngineError.invalidInput(detail: "Metal device unavailable")
        }
        self.config = config
        self.maxSeq = maxSeq
        self.maxBatchTokens = maxBatchTokens
        self.device = dev
        self.queue = q

        let lib = try dev.makeLibrary(source: Self.mslSource, options: nil)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw EngineError.invalidInput(detail: "Missing MSL function \(name)")
            }
            return try dev.makeComputePipelineState(function: fn)
        }
        pEmbedGatherSS = try pipe("kv_embed_gather_ss_f16")
        pFlashAttn = try pipe("kv_flash_attn_simd_f16")
        pArgmax = try pipe("kv_argmax_simd_f16")
        pArgmaxStage2 = try pipe("kv_argmax_stage2_f16")
        pQKVGemv = try pipe("kv_qkv_gemv_f16")
        pGemvRes = try pipe("kv_gemv_res_f16")
        pGemvResSK2 = try pipe("kv_gemv_res_sk2_f16")
        pGateUpSwiGLUGemv = try pipe("kv_gate_up_swiglu_gemv_f16")
        pLMHeadGemv = try pipe("kv_lmhead_gemv_f16")
        pLMHeadGemvArgmax = try pipe("kv_lmhead_gemv_argmax_f16")
        pQKVRegM4 = try pipe("kv_qkv_reg_m4_f16")
        pQKVRegM6 = try pipe("kv_qkv_reg_m6_f16")
        pQKVRegM9 = try pipe("kv_qkv_reg_m9_f16")
        pGemmResRegM4 = try pipe("kv_gemm_res_reg_m4_f16")
        pGemmResRegM6 = try pipe("kv_gemm_res_reg_m6_f16")
        pGemmResRegM9 = try pipe("kv_gemm_res_reg_m9_f16")
        pGateUpSwiGLURegM4 = try pipe("kv_gate_up_swiglu_reg_m4_f16")
        pGateUpSwiGLURegM6 = try pipe("kv_gate_up_swiglu_reg_m6_f16")
        pGateUpSwiGLURegM9 = try pipe("kv_gate_up_swiglu_reg_m9_f16")
        pLMHeadRegM4 = try pipe("kv_lmhead_reg_m4_f16")
        pLMHeadRegM6 = try pipe("kv_lmhead_reg_m6_f16")
        pLMHeadRegM9 = try pipe("kv_lmhead_reg_m9_f16")
        pLMHeadRegArgmaxM4 = try pipe("kv_lmhead_reg_argmax_m4_f16")
        pLMHeadRegArgmaxM6 = try pipe("kv_lmhead_reg_argmax_m6_f16")
        pLMHeadRegArgmaxM9 = try pipe("kv_lmhead_reg_argmax_m9_f16")
        pQKVGemmM3 = try pipe("kv_qkv_gemm_m3_f16")
        pGemmResM3 = try pipe("kv_gemm_res_m3_f16")
        pGateUpSwiGLUGemmM3 = try pipe("kv_gate_up_swiglu_gemm_m3_f16")
        pLMHeadGemmM3 = try pipe("kv_lmhead_gemm_m3_f16")

        // Dynamically compile Metal 4.1 NAX matmul2d FP16 pipelines on M5/M6+ (graceful fallback on older Macs)
        var naxDiag: String? = nil
        var q8: MTLComputePipelineState? = nil, q16: MTLComputePipelineState? = nil
        var r8: MTLComputePipelineState? = nil, r16: MTLComputePipelineState? = nil
        var rsk8: MTLComputePipelineState? = nil, rsk16: MTLComputePipelineState? = nil
        var gu8: MTLComputePipelineState? = nil, gu16: MTLComputePipelineState? = nil
        var h8: MTLComputePipelineState? = nil, h16: MTLComputePipelineState? = nil
        var ha8: MTLComputePipelineState? = nil, ha16: MTLComputePipelineState? = nil
        if let v41 = MTLLanguageVersion(rawValue: 0x40001) {
            let naxOpts = MTLCompileOptions()
            naxOpts.languageVersion = v41
            do {
                let naxLib = try dev.makeLibrary(source: Self.metal41NAXSource, options: naxOpts)
                guard let fQ8 = naxLib.makeFunction(name: "kv_qkv_nax_m8_f16"),
                      let fQ16 = naxLib.makeFunction(name: "kv_qkv_nax_m16_f16"),
                      let fR8 = naxLib.makeFunction(name: "kv_gemm_res_nax_m8_f16"),
                      let fR16 = naxLib.makeFunction(name: "kv_gemm_res_nax_m16_f16"),
                      let fRSK8 = naxLib.makeFunction(name: "kv_gemm_res_nax_sk4_m8_f16"),
                      let fRSK16 = naxLib.makeFunction(name: "kv_gemm_res_nax_sk4_m16_f16"),
                      let fGU8 = naxLib.makeFunction(name: "kv_gate_up_swiglu_nax_m8_f16"),
                      let fGU16 = naxLib.makeFunction(name: "kv_gate_up_swiglu_nax_m16_f16"),
                      let fH8 = naxLib.makeFunction(name: "kv_lmhead_nax_m8_f16"),
                      let fH16 = naxLib.makeFunction(name: "kv_lmhead_nax_m16_f16"),
                      let fHA8 = naxLib.makeFunction(name: "kv_lmhead_nax_argmax_m8_f16"),
                      let fHA16 = naxLib.makeFunction(name: "kv_lmhead_nax_argmax_m16_f16")
                else {
                    throw EngineError.invalidInput(detail: "Missing NAX function")
                }
                q8 = try dev.makeComputePipelineState(function: fQ8)
                q16 = try dev.makeComputePipelineState(function: fQ16)
                r8 = try dev.makeComputePipelineState(function: fR8)
                r16 = try dev.makeComputePipelineState(function: fR16)
                rsk8 = try dev.makeComputePipelineState(function: fRSK8)
                rsk16 = try dev.makeComputePipelineState(function: fRSK16)
                gu8 = try dev.makeComputePipelineState(function: fGU8)
                gu16 = try dev.makeComputePipelineState(function: fGU16)
                h8 = try dev.makeComputePipelineState(function: fH8)
                h16 = try dev.makeComputePipelineState(function: fH16)
                ha8 = try dev.makeComputePipelineState(function: fHA8)
                ha16 = try dev.makeComputePipelineState(function: fHA16)
            } catch {
                naxDiag = "\(error)"
                q8 = nil; q16 = nil; r8 = nil; r16 = nil; rsk8 = nil; rsk16 = nil
                gu8 = nil; gu16 = nil; h8 = nil; h16 = nil; ha8 = nil; ha16 = nil
            }
        } else {
            naxDiag = "MTLLanguageVersion 4.1 unavailable"
        }
        self.pQKVNAX8 = q8; self.pQKVNAX16 = q16
        self.pGemmResNAX8 = r8; self.pGemmResNAX16 = r16
        self.pGemmResNAXSK4_8 = rsk8; self.pGemmResNAXSK4_16 = rsk16
        self.pGateUpSwiGLUNAX8 = gu8; self.pGateUpSwiGLUNAX16 = gu16
        self.pLMHeadNAX8 = h8; self.pLMHeadNAX16 = h16
        self.pLMHeadNAXArgmax8 = ha8; self.pLMHeadNAXArgmax16 = ha16
        self.naxCompileDiagnostic = naxDiag

        let d = config.dim, h = config.hidden, v = config.vocabSize

        func alloc(_ bytes: Int) throws -> MTLBuffer {
            guard let b = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw EngineError.invalidInput(detail: "Metal buffer alloc failed")
            }
            return b
        }
        /// Mathematically folds RMSNorm gamma into weight columns in FP32 before FP16 conversion:
        /// `(x * gamma) @ W^T == x @ (W * diag(gamma))^T`.
        func foldGamma(_ w: [Float], rows: Int, cols: Int, gamma: [Float]) -> [Float] {
            var out = [Float](repeating: 0, count: rows * cols)
            w.withUnsafeBufferPointer { wPtr in
                gamma.withUnsafeBufferPointer { gPtr in
                    out.withUnsafeMutableBufferPointer { oPtr in
                        let wb = wPtr.baseAddress!, gb = gPtr.baseAddress!, ob = oPtr.baseAddress!
                        for r in 0..<rows {
                            let base = r * cols
                            vDSP_vmul(wb.advanced(by: base), 1, gb, 1, ob.advanced(by: base), 1, vDSP_Length(cols))
                        }
                    }
                }
            }
            return out
        }
        func writeF16(_ src: [Float], to ptr: UnsafeMutableRawPointer) {
            src.withUnsafeBufferPointer { sPtr in
                var sBuf = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: sPtr.baseAddress!),
                    height: 1, width: vImagePixelCount(src.count), rowBytes: src.count * 4
                )
                var dBuf = vImage_Buffer(
                    data: ptr, height: 1, width: vImagePixelCount(src.count), rowBytes: src.count * 2
                )
                vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
            }
        }
        func uploadF16(_ src: [Float]) throws -> MTLBuffer {
            let b = try alloc(src.count * 2)
            writeF16(src, to: b.contents())
            return b
        }
        func uploadF16Concat(_ arrays: [[Float]]) throws -> MTLBuffer {
            let total = arrays.reduce(0) { $0 + $1.count }
            let b = try alloc(total * 2)
            var byteOff = 0
            for arr in arrays {
                writeF16(arr, to: b.contents().advanced(by: byteOff))
                byteOff += arr.count * 2
            }
            return b
        }

        wEmbed = try uploadF16(weights.embed)
        wLMHead = try uploadF16(foldGamma(weights.lmHead, rows: v, cols: d, gamma: weights.finalGamma))

        var lbs: [LayerBufs] = []
        lbs.reserveCapacity(config.numLayers)
        for l in 0..<config.numLayers {
            let bw = weights.layers[l]
            let wqF = foldGamma(bw.wq, rows: d, cols: d, gamma: bw.gammaAttn)
            let wkF = foldGamma(bw.wk, rows: d, cols: d, gamma: bw.gammaAttn)
            let wvF = foldGamma(bw.wv, rows: d, cols: d, gamma: bw.gammaAttn)
            let w1F = foldGamma(bw.w1, rows: h, cols: d, gamma: bw.gammaFFN)
            let w3F = foldGamma(bw.w3, rows: h, cols: d, gamma: bw.gammaFFN)
            lbs.append(LayerBufs(
                wQKV: try uploadF16Concat([wqF, wkF, wvF]),
                wo: try uploadF16(bw.wo),
                w1: try uploadF16(w1F),
                w3: try uploadF16(w3F),
                w2: try uploadF16(bw.w2),
                kCache: try alloc(maxSeq * d * 2),
                vCache: try alloc(maxSeq * d * 2)
            ))
        }
        self.layers = lbs

        bufTokens = try alloc(maxBatchTokens * 4)
        bufX = try alloc(maxBatchTokens * d * 2)
        // Worst-case number of partial sumSq entries per row (8 rows/TG for Reg/SK2 -> d/8, aligned to 64)
        maxSSParts = max(64, ((d + 7) / 8 + 63) & ~63)
        bufPartialSS = try alloc(maxBatchTokens * maxSSParts * 4)
        bufQ = try alloc(maxBatchTokens * d * 2)
        bufAttnOut = try alloc(maxBatchTokens * d * 2)
        bufGate = try alloc(maxBatchTokens * h * 2)
        bufLogits = try alloc(maxBatchTokens * v * 2)
        maxArgmaxParts = max(1, (v + 7) / 8)
        bufArgmaxPartVal = try alloc(maxBatchTokens * maxArgmaxParts * 4)
        bufArgmaxPartIdx = try alloc(maxBatchTokens * maxArgmaxParts * 4)
        bufArgmaxOut = try alloc(maxBatchTokens * 4)
    }

    /// Evaluates `tokens` placed at cache positions `startPos ..< startPos + tokens.count` in ONE Metal command buffer
    /// and ONE compute command encoder.
    /// Returns the greedy argmax token ID for each input position (and optionally full fp32 logits).
    public func forwardStep(tokens: [Int], startPos: Int, returnLogits: Bool = false) throws -> (argmax: [Int], logits: [Float]?) {
        let n = tokens.count
        guard n > 0 && n <= maxBatchTokens && startPos + n <= maxSeq else {
            throw EngineError.invalidInput(detail: "Invalid KV step: n=\(n), startPos=\(startPos), maxSeq=\(maxSeq)")
        }
        let d = config.dim, h = config.hidden, v = config.vocabSize
        let heads = config.heads, hd = d / heads
        let eps = config.rmsEps
        let useNAX = hasMetal41NAX && (d % 64 == 0) && (h % 32 == 0) && (d >= 64)
        let ssStride = UInt32(maxSSParts)

        let tokPtr = bufTokens.contents().bindMemory(to: UInt32.self, capacity: n)
        for i in 0..<n { tokPtr[i] = UInt32(tokens[i]) }

        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw EngineError.invalidInput(detail: "Failed creating Metal command buffer")
        }

        // 1. Fused Embed Gather + Layer 0 sumSq (writes 1 partial per row -> numSSParts = 1!)
        do {
            var p = (UInt32(n), UInt32(d), ssStride)
            enc.setComputePipelineState(pEmbedGatherSS)
            enc.setBuffer(bufTokens, offset: 0, index: 0)
            enc.setBuffer(wEmbed, offset: 0, index: 1)
            enc.setBuffer(bufX, offset: 0, index: 2)
            enc.setBuffer(bufPartialSS, offset: 0, index: 3)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
            enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        var curSSParts: UInt32 = 1

        let kvByteOff = startPos * d * 2
        let attnScale = Float(1.0 / sqrt(Float(hd)))

        // 2. All Transformer Layers in ONE single encoder (ZERO RMSNorm dispatches, ZERO atomics!)
        for l in 0..<config.numLayers {
            let lb = layers[l]

            // Fused QKV projection (reads bufX + bufPartialSS[0..<curSSParts], writes Q/K/V directly!)
            if n == 1 {
                var p = (UInt32(1), UInt32(d), UInt32(d), eps, curSSParts, ssStride)
                enc.setComputePipelineState(pQKVGemv)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(lb.wQKV, offset: 0, index: 1)
                enc.setBuffer(bufQ, offset: 0, index: 2)
                enc.setBuffer(lb.kCache, offset: kvByteOff, index: 3)
                enc.setBuffer(lb.vCache, offset: kvByteOff, index: 4)
                enc.setBuffer(bufPartialSS, offset: 0, index: 5)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 6)
                // 4 rows/sg, 4 sg/TG = 16 rows/TG -> 192 TGs for 3*1024
                enc.dispatchThreadgroups(MTLSize(width: (3 * d + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if useNAX, let pNAX = (n <= 8 ? pQKVNAX8 : pQKVNAX16) {
                let tileM = n <= 8 ? 8 : 16
                enc.setComputePipelineState(pNAX)
                var mOff = 0
                while mOff < n {
                    let chunk = min(tileM, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(d), eps, curSSParts, ssStride)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.wQKV, offset: 0, index: 1)
                    enc.setBuffer(bufQ, offset: mOff * d * 2, index: 2)
                    enc.setBuffer(lb.kCache, offset: (startPos + mOff) * d * 2, index: 3)
                    enc.setBuffer(lb.vCache, offset: (startPos + mOff) * d * 2, index: 4)
                    enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 5)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 6)
                    // 2 sg/TG x 32 rows = 64 rows/TG (2x L1 X reuse + shared sInvRms!)
                    enc.dispatchThreadgroups(MTLSize(width: (3 * d + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                    mOff += chunk
                }
            } else if n <= 9 {
                var p = (UInt32(n), UInt32(d), UInt32(d), eps, curSSParts, ssStride)
                enc.setComputePipelineState(n <= 4 ? pQKVRegM4 : (n <= 6 ? pQKVRegM6 : pQKVRegM9))
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(lb.wQKV, offset: 0, index: 1)
                enc.setBuffer(bufQ, offset: 0, index: 2)
                enc.setBuffer(lb.kCache, offset: kvByteOff, index: 3)
                enc.setBuffer(lb.vCache, offset: kvByteOff, index: 4)
                enc.setBuffer(bufPartialSS, offset: 0, index: 5)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (3 * d + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(pQKVGemmM3)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(d), eps, curSSParts, ssStride)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.wQKV, offset: 0, index: 1)
                    enc.setBuffer(bufQ, offset: mOff * d * 2, index: 2)
                    enc.setBuffer(lb.kCache, offset: (startPos + mOff) * d * 2, index: 3)
                    enc.setBuffer(lb.vCache, offset: (startPos + mOff) * d * 2, index: 4)
                    enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 5)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: (3 * d + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            }

            // SIMD-parallel Causal FlashAttention (1 sg/TG for full GPU core spread!)
            do {
                var ap = (UInt32(n), UInt32(startPos), UInt32(heads), UInt32(hd), attnScale)
                enc.setComputePipelineState(pFlashAttn)
                enc.setBuffer(bufQ, offset: 0, index: 0)
                enc.setBuffer(lb.kCache, offset: 0, index: 1)
                enc.setBuffer(lb.vCache, offset: 0, index: 2)
                enc.setBuffer(bufAttnOut, offset: 0, index: 3)
                enc.setBytes(&ap, length: MemoryLayout.size(ofValue: ap), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: n * heads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }

            // Fused Wo + Residual Add + Deterministic PartialSS: bufX += bufAttnOut @ Wo^T
            if n == 1 {
                let useSK2 = (d >= 512 && (d & 7) == 0)
                let numTGs = useSK2 ? ((d + 7) / 8) : ((d + 15) / 16)
                var p = (UInt32(1), UInt32(d), UInt32(d), ssStride)
                enc.setComputePipelineState(useSK2 ? pGemvResSK2 : pGemvRes)
                enc.setBuffer(bufAttnOut, offset: 0, index: 0)
                enc.setBuffer(lb.wo, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBuffer(bufPartialSS, offset: 0, index: 3)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: numTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                curSSParts = UInt32(numTGs)
            } else if useNAX,
                      let pNAX = (d >= 256 ? (n <= 8 ? pGemmResNAXSK4_8 : pGemmResNAXSK4_16) : (n <= 8 ? pGemmResNAX8 : pGemmResNAX16))
            {
                let useSK4 = (d >= 256)
                let tileM = n <= 8 ? 8 : 16
                let numTGs = (d + 31) / 32
                enc.setComputePipelineState(pNAX)
                var mOff = 0
                while mOff < n {
                    let chunk = min(tileM, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(d), ssStride)
                    enc.setBuffer(bufAttnOut, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.wo, offset: 0, index: 1)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 2)
                    enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 3)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: numTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: useSK4 ? 128 : 32, height: 1, depth: 1))
                    mOff += chunk
                }
                curSSParts = UInt32(numTGs)
            } else if n <= 9 {
                let numTGs = (d + 7) / 8
                var p = (UInt32(n), UInt32(d), UInt32(d), ssStride)
                enc.setComputePipelineState(n <= 4 ? pGemmResRegM4 : (n <= 6 ? pGemmResRegM6 : pGemmResRegM9))
                enc.setBuffer(bufAttnOut, offset: 0, index: 0)
                enc.setBuffer(lb.wo, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBuffer(bufPartialSS, offset: 0, index: 3)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: numTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                curSSParts = UInt32(numTGs)
            } else {
                let numTGs = (d + 63) / 64
                enc.setComputePipelineState(pGemmResM3)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(d), ssStride)
                    enc.setBuffer(bufAttnOut, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.wo, offset: 0, index: 1)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 2)
                    enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 3)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: numTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
                curSSParts = UInt32(numTGs)
            }

            // Fused SwiGLU FFN Gate+Up (reads bufX + bufPartialSS[0..<curSSParts], scales by invRms in registers!)
            if n == 1 {
                var p = (UInt32(1), UInt32(h), UInt32(d), eps, curSSParts, ssStride)
                enc.setComputePipelineState(pGateUpSwiGLUGemv)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(lb.w1, offset: 0, index: 1)
                enc.setBuffer(lb.w3, offset: 0, index: 2)
                enc.setBuffer(bufGate, offset: 0, index: 3)
                enc.setBuffer(bufPartialSS, offset: 0, index: 4)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (h + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if useNAX, let pNAX = (n <= 8 ? pGateUpSwiGLUNAX8 : pGateUpSwiGLUNAX16) {
                let tileM = n <= 8 ? 8 : 16
                enc.setComputePipelineState(pNAX)
                var mOff = 0
                while mOff < n {
                    let chunk = min(tileM, n - mOff)
                    var p = (UInt32(chunk), UInt32(h), UInt32(d), eps, curSSParts, ssStride)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.w1, offset: 0, index: 1)
                    enc.setBuffer(lb.w3, offset: 0, index: 2)
                    enc.setBuffer(bufGate, offset: mOff * h * 2, index: 3)
                    enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 4)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                    // 2 sg/TG x 32 rows = 64 hidden rows/TG (2x L1 X reuse + shared sInvRms!)
                    enc.dispatchThreadgroups(MTLSize(width: (h + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                    mOff += chunk
                }
            } else if n <= 9 {
                var p = (UInt32(n), UInt32(h), UInt32(d), eps, curSSParts, ssStride)
                enc.setComputePipelineState(n <= 4 ? pGateUpSwiGLURegM4 : (n <= 6 ? pGateUpSwiGLURegM6 : pGateUpSwiGLURegM9))
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(lb.w1, offset: 0, index: 1)
                enc.setBuffer(lb.w3, offset: 0, index: 2)
                enc.setBuffer(bufGate, offset: 0, index: 3)
                enc.setBuffer(bufPartialSS, offset: 0, index: 4)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (h + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(pGateUpSwiGLUGemmM3)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(h), UInt32(d), eps, curSSParts, ssStride)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.w1, offset: 0, index: 1)
                    enc.setBuffer(lb.w3, offset: 0, index: 2)
                    enc.setBuffer(bufGate, offset: mOff * h * 2, index: 3)
                    enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 4)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (h + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            }

            // Fused W2 + Residual Add + Deterministic PartialSS: bufX += bufGate @ W2^T
            if n == 1 {
                let useSK2 = (h >= 512 && (h & 7) == 0)
                let numTGs = useSK2 ? ((d + 7) / 8) : ((d + 15) / 16)
                var p = (UInt32(1), UInt32(d), UInt32(h), ssStride)
                enc.setComputePipelineState(useSK2 ? pGemvResSK2 : pGemvRes)
                enc.setBuffer(bufGate, offset: 0, index: 0)
                enc.setBuffer(lb.w2, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBuffer(bufPartialSS, offset: 0, index: 3)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: numTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                curSSParts = UInt32(numTGs)
            } else if useNAX,
                      let pNAX = (h >= 256 && h % 64 == 0 ? (n <= 8 ? pGemmResNAXSK4_8 : pGemmResNAXSK4_16) : (n <= 8 ? pGemmResNAX8 : pGemmResNAX16))
            {
                let useSK4 = (h >= 256 && h % 64 == 0)
                let tileM = n <= 8 ? 8 : 16
                let numTGs = (d + 31) / 32
                enc.setComputePipelineState(pNAX)
                var mOff = 0
                while mOff < n {
                    let chunk = min(tileM, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(h), ssStride)
                    enc.setBuffer(bufGate, offset: mOff * h * 2, index: 0)
                    enc.setBuffer(lb.w2, offset: 0, index: 1)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 2)
                    enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 3)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: numTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: useSK4 ? 128 : 32, height: 1, depth: 1))
                    mOff += chunk
                }
                curSSParts = UInt32(numTGs)
            } else if n <= 9 {
                let numTGs = (d + 7) / 8
                var p = (UInt32(n), UInt32(d), UInt32(h), ssStride)
                enc.setComputePipelineState(n <= 4 ? pGemmResRegM4 : (n <= 6 ? pGemmResRegM6 : pGemmResRegM9))
                enc.setBuffer(bufGate, offset: 0, index: 0)
                enc.setBuffer(lb.w2, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBuffer(bufPartialSS, offset: 0, index: 3)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: numTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                curSSParts = UInt32(numTGs)
            } else {
                let numTGs = (d + 63) / 64
                enc.setComputePipelineState(pGemmResM3)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(h), ssStride)
                    enc.setBuffer(bufGate, offset: mOff * h * 2, index: 0)
                    enc.setBuffer(lb.w2, offset: 0, index: 1)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 2)
                    enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 3)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: numTGs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
                curSSParts = UInt32(numTGs)
            }
        }

        // 3. Fused LM Head (+ Block-Argmax when !returnLogits -> zero bufLogits traffic!)
        var fusedArgmaxDone = false
        if n == 1 && !returnLogits {
            // 4 rows/sg x 4 sg = 16 rows/TG -> 2000 TGs for V=32000 (reads X ONCE, 4-row X reuse!)
            let numParts = (v + 15) / 16
            var p = (UInt32(1), UInt32(v), UInt32(d), eps, curSSParts, ssStride)
            enc.setComputePipelineState(pLMHeadGemvArgmax)
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(wLMHead, offset: 0, index: 1)
            enc.setBuffer(bufPartialSS, offset: 0, index: 2)
            enc.setBuffer(bufArgmaxPartVal, offset: 0, index: 3)
            enc.setBuffer(bufArgmaxPartIdx, offset: 0, index: 4)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
            enc.dispatchThreadgroups(MTLSize(width: numParts, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var s2 = (UInt32(1), UInt32(numParts))
            enc.setComputePipelineState(pArgmaxStage2)
            enc.setBuffer(bufArgmaxPartVal, offset: 0, index: 0)
            enc.setBuffer(bufArgmaxPartIdx, offset: 0, index: 1)
            enc.setBuffer(bufArgmaxOut, offset: 0, index: 2)
            enc.setBytes(&s2, length: MemoryLayout.size(ofValue: s2), index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            fusedArgmaxDone = true
        } else if n > 1 && !returnLogits && useNAX, let pNAX = (n <= 8 ? pLMHeadNAXArgmax8 : pLMHeadNAXArgmax16) {
            // 4 sg/TG x 32 rows = 128 rows/TG -> 250 TGs for V=32000 (4x L1 X reuse, 1-pass Stage-2!)
            let tileM = n <= 8 ? 8 : 16
            let numParts = (v + 127) / 128
            enc.setComputePipelineState(pNAX)
            var mOff = 0
            while mOff < n {
                let chunk = min(tileM, n - mOff)
                var p = (UInt32(chunk), UInt32(v), UInt32(d), eps, curSSParts, ssStride)
                enc.setBuffer(bufX, offset: mOff * d * 2, index: 0)
                enc.setBuffer(wLMHead, offset: 0, index: 1)
                enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 2)
                enc.setBuffer(bufArgmaxPartVal, offset: mOff * numParts * 4, index: 3)
                enc.setBuffer(bufArgmaxPartIdx, offset: mOff * numParts * 4, index: 4)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: numParts, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                mOff += chunk
            }
            var s2 = (UInt32(n), UInt32(numParts))
            enc.setComputePipelineState(pArgmaxStage2)
            enc.setBuffer(bufArgmaxPartVal, offset: 0, index: 0)
            enc.setBuffer(bufArgmaxPartIdx, offset: 0, index: 1)
            enc.setBuffer(bufArgmaxOut, offset: 0, index: 2)
            enc.setBytes(&s2, length: MemoryLayout.size(ofValue: s2), index: 3)
            enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            fusedArgmaxDone = true
        } else if n > 1 && n <= 9 && !returnLogits {
            // Fused Reg LMHead + Block-Argmax (Metal 3.0 path on M1-M4 Macs)
            let numParts = (v + 7) / 8
            var p = (UInt32(n), UInt32(v), UInt32(d), eps, curSSParts, ssStride)
            enc.setComputePipelineState(n <= 4 ? pLMHeadRegArgmaxM4 : (n <= 6 ? pLMHeadRegArgmaxM6 : pLMHeadRegArgmaxM9))
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(wLMHead, offset: 0, index: 1)
            enc.setBuffer(bufPartialSS, offset: 0, index: 2)
            enc.setBuffer(bufArgmaxPartVal, offset: 0, index: 3)
            enc.setBuffer(bufArgmaxPartIdx, offset: 0, index: 4)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
            enc.dispatchThreadgroups(MTLSize(width: numParts, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            var s2 = (UInt32(n), UInt32(numParts))
            enc.setComputePipelineState(pArgmaxStage2)
            enc.setBuffer(bufArgmaxPartVal, offset: 0, index: 0)
            enc.setBuffer(bufArgmaxPartIdx, offset: 0, index: 1)
            enc.setBuffer(bufArgmaxOut, offset: 0, index: 2)
            enc.setBytes(&s2, length: MemoryLayout.size(ofValue: s2), index: 3)
            enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            fusedArgmaxDone = true
        } else if n == 1 {
            var p = (UInt32(1), UInt32(v), UInt32(d), eps, curSSParts, ssStride)
            enc.setComputePipelineState(pLMHeadGemv)
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(wLMHead, offset: 0, index: 1)
            enc.setBuffer(bufLogits, offset: 0, index: 2)
            enc.setBuffer(bufPartialSS, offset: 0, index: 3)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (v + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if useNAX, let pNAX = (n <= 8 ? pLMHeadNAX8 : pLMHeadNAX16) {
            let tileM = n <= 8 ? 8 : 16
            enc.setComputePipelineState(pNAX)
            var mOff = 0
            while mOff < n {
                let chunk = min(tileM, n - mOff)
                var p = (UInt32(chunk), UInt32(v), UInt32(d), eps, curSSParts, ssStride)
                enc.setBuffer(bufX, offset: mOff * d * 2, index: 0)
                enc.setBuffer(wLMHead, offset: 0, index: 1)
                enc.setBuffer(bufLogits, offset: mOff * v * 2, index: 2)
                enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 3)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (v + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                mOff += chunk
            }
        } else if n <= 9 {
            var p = (UInt32(n), UInt32(v), UInt32(d), eps, curSSParts, ssStride)
            enc.setComputePipelineState(n <= 4 ? pLMHeadRegM4 : (n <= 6 ? pLMHeadRegM6 : pLMHeadRegM9))
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(wLMHead, offset: 0, index: 1)
            enc.setBuffer(bufLogits, offset: 0, index: 2)
            enc.setBuffer(bufPartialSS, offset: 0, index: 3)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (v + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            enc.setComputePipelineState(pLMHeadGemmM3)
            var mOff = 0
            while mOff < n {
                let chunk = min(16, n - mOff)
                var p = (UInt32(chunk), UInt32(v), UInt32(d), eps, curSSParts, ssStride)
                enc.setBuffer(bufX, offset: mOff * d * 2, index: 0)
                enc.setBuffer(wLMHead, offset: 0, index: 1)
                enc.setBuffer(bufLogits, offset: mOff * v * 2, index: 2)
                enc.setBuffer(bufPartialSS, offset: mOff * maxSSParts * 4, index: 3)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (v + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                mOff += chunk
            }
        }

        // 4. GPU SIMD-parallel Argmax (only when full logits were materialized)
        if !fusedArgmaxDone {
            var p = (UInt32(n), UInt32(v))
            enc.setComputePipelineState(pArgmax)
            enc.setBuffer(bufLogits, offset: 0, index: 0)
            enc.setBuffer(bufArgmaxOut, offset: 0, index: 1)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 2)
            enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            throw EngineError.invalidInput(detail: "Metal forward error: \(err.localizedDescription)")
        }

        let argPtr = bufArgmaxOut.contents().bindMemory(to: UInt32.self, capacity: n)
        let argmax = (0..<n).map { Int(argPtr[$0]) }
        if !returnLogits { return (argmax, nil) }

        var logitsOut = [Float](repeating: 0, count: n * v)
        logitsOut.withUnsafeMutableBufferPointer { dst in
            var sBuf = vImage_Buffer(data: bufLogits.contents(), height: 1, width: vImagePixelCount(n * v), rowBytes: n * v * 2)
            var dBuf = vImage_Buffer(data: dst.baseAddress!, height: 1, width: vImagePixelCount(n * v), rowBytes: n * v * 4)
            vImageConvert_Planar16FtoPlanarF(&sBuf, &dBuf, 0)
        }
        return (argmax, logitsOut)
    }

    // MARK: - Metal 3.0 Compute Kernels (Zero-Atomic PartialSS, FP16 GEMV, simdgroup_half8x8 GEMM, FlashAttn, Fused Argmax)

    private static let mslSource = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    struct Dim2 { uint N; uint D; };
    struct EmbedSSP { uint N; uint D; uint ssStride; };
    struct Dim3SS { uint M; uint N; uint K; uint ssStride; };
    struct Dim3RMS { uint M; uint N; uint K; float eps; uint ssParts; uint ssStride; };
    struct AttnP { uint N; uint startPos; uint H; uint HD; float scale; };

    inline float reduce_inv_rms(device const float* partialSS, uint m, uint ssParts, uint ssStride, uint K, float eps, uint lane) {
        device const float* row = partialSS + m * ssStride;
        float s = 0.0f;
        for (uint i = lane; i < ssParts; i += 32) s += row[i];
        return rsqrt(simd_sum(s) / float(K) + eps);
    }

    // Fused Embed Gather + Layer 0 sumSq computation (1 TG/token, 256 threads)
    kernel void kv_embed_gather_ss_f16(
        device const uint* tokens [[buffer(0)]],
        device const half* embed [[buffer(1)]],
        device half* out [[buffer(2)]],
        device float* partialSS [[buffer(3)]],
        constant EmbedSSP& p [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (row >= p.N) return;
        uint tok = tokens[row];
        uint outBase = row * p.D;
        uint embBase = tok * p.D;
        float ss = 0.0f;
        if ((p.D & 3u) == 0u) {
            uint d4 = p.D >> 2;
            device const half4* e4 = (device const half4*)(embed + embBase);
            device half4* o4 = (device half4*)(out + outBase);
            for (uint c = tid; c < d4; c += 256) {
                half4 h = e4[c];
                o4[c] = h;
                float4 fv = float4(h);
                ss += dot(fv, fv);
            }
        } else {
            for (uint c = tid; c < p.D; c += 256) {
                half h = embed[embBase + c];
                out[outBase + c] = h;
                float fv = float(h);
                ss += fv * fv;
            }
        }
        ss = simd_sum(ss);
        threadgroup float sgSum[8];
        if (lane == 0) sgSum[sgId] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = (sgId == 0) ? simd_sum(lane < 8 ? sgSum[lane] : 0.0f) : 0.0f;
        if (tid == 0) partialSS[row * p.ssStride] = total;
    }

    // SIMD-parallel Causal FlashAttention (1 simdgroup = 32 lanes per (token, head) -> full GPU core spread!)
    kernel void kv_flash_attn_simd_f16(
        device const half* Q [[buffer(0)]],
        device const half* kCache [[buffer(1)]],
        device const half* vCache [[buffer(2)]],
        device half* out [[buffer(3)]],
        constant AttnP& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint idx = tgId;
        if (idx >= p.N * p.H) return;
        uint i = idx / p.H;
        uint h = idx % p.H;
        uint D = p.H * p.HD;
        uint pos = p.startPos + i;
        uint qBase = i * D + h * p.HD;
        uint hOff = h * p.HD;

        if (p.HD == 64) {
            uint u2 = lane * 2;
            float2 qReg = float2(*(device const half2*)(Q + qBase + u2)) * p.scale;
            float2 acc = float2(0.0f);
            float mMax = -1e30f;
            float lSum = 0.0f;
            for (uint j = 0; j <= pos; j++) {
                uint kvBase = j * D + hOff + u2;
                float2 k2 = float2(*(device const half2*)(kCache + kvBase));
                float sc = simd_sum(dot(qReg, k2));
                float mNew = max(mMax, sc);
                float alpha = exp(mMax - mNew);
                float beta = exp(sc - mNew);
                lSum = lSum * alpha + beta;
                float2 v2 = float2(*(device const half2*)(vCache + kvBase));
                acc = acc * alpha + beta * v2;
                mMax = mNew;
            }
            float invL = 1.0f / max(lSum, 1e-12f);
            *(device half2*)(out + qBase + u2) = half2(acc * invL);
        } else if (p.HD == 128) {
            uint u4 = lane * 4;
            float4 qReg = float4(*(device const half4*)(Q + qBase + u4)) * p.scale;
            float4 acc = float4(0.0f);
            float mMax = -1e30f;
            float lSum = 0.0f;
            for (uint j = 0; j <= pos; j++) {
                uint kvBase = j * D + hOff + u4;
                float4 k4 = float4(*(device const half4*)(kCache + kvBase));
                float sc = simd_sum(dot(qReg, k4));
                float mNew = max(mMax, sc);
                float alpha = exp(mMax - mNew);
                float beta = exp(sc - mNew);
                lSum = lSum * alpha + beta;
                float4 v4 = float4(*(device const half4*)(vCache + kvBase));
                acc = acc * alpha + beta * v4;
                mMax = mNew;
            }
            float invL = 1.0f / max(lSum, 1e-12f);
            *(device half4*)(out + qBase + u4) = half4(acc * invL);
        } else {
            float qReg[8] = {0,0,0,0,0,0,0,0};
            float acc[8] = {0,0,0,0,0,0,0,0};
            uint nElem = 0;
            for (uint u = lane; u < p.HD; u += 32) {
                qReg[nElem++] = float(Q[qBase + u]) * p.scale;
            }
            float mMax = -1e30f, lSum = 0.0f;
            for (uint j = 0; j <= pos; j++) {
                uint kvBase = j * D + hOff;
                float d = 0.0f;
                for (uint c = 0; c < nElem; c++) d += qReg[c] * float(kCache[kvBase + lane + c * 32]);
                float sc = simd_sum(d);
                float mNew = max(mMax, sc);
                float alpha = exp(mMax - mNew);
                float beta = exp(sc - mNew);
                lSum = lSum * alpha + beta;
                for (uint c = 0; c < nElem; c++) {
                    acc[c] = acc[c] * alpha + beta * float(vCache[kvBase + lane + c * 32]);
                }
                mMax = mNew;
            }
            float invL = 1.0f / max(lSum, 1e-12f);
            for (uint c = 0; c < nElem; c++) {
                out[qBase + lane + c * 32] = half(acc[c] * invL);
            }
        }
    }

    // ==================== M=1 VECTORIZED MULTI-ROW FP16 GEMV ====================

    // Fused QKV M=1 GEMV with on-the-fly invRms scaling (4 rows/sg, 16 rows/TG, zero atomics!)
    kernel void kv_qkv_gemv_f16(
        device const half* X [[buffer(0)]],
        device const half* WQKV [[buffer(1)]],
        device half* outQ [[buffer(2)]],
        device half* outK [[buffer(3)]],
        device half* outV [[buffer(4)]],
        device const float* partialSS [[buffer(5)]],
        constant Dim3RMS& p [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint D = p.N;
        uint totalN = 3 * D;
        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 >= totalN) return;
        float invRms = reduce_inv_rms(partialSS, 0, p.ssParts, p.ssStride, p.K, p.eps, lane);
        uint r1 = min(row0 + 1, totalN - 1);
        uint r2 = min(row0 + 2, totalN - 1);
        uint r3 = min(row0 + 3, totalN - 1);
        uint K = p.K;
        device const half* w0 = WQKV + row0 * K;
        device const half* w1 = WQKV + r1 * K;
        device const half* w2 = WQKV + r2 * K;
        device const half* w3 = WQKV + r3 * K;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint kVecEnd = K & ~7u;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            float4 x0 = float4(*(device const half4*)(X + k));
            float4 x1 = float4(*(device const half4*)(X + k + 4));
            a0 += dot(x0, float4(*(device const half4*)(w0 + k))) + dot(x1, float4(*(device const half4*)(w0 + k + 4)));
            a1 += dot(x0, float4(*(device const half4*)(w1 + k))) + dot(x1, float4(*(device const half4*)(w1 + k + 4)));
            a2 += dot(x0, float4(*(device const half4*)(w2 + k))) + dot(x1, float4(*(device const half4*)(w2 + k + 4)));
            a3 += dot(x0, float4(*(device const half4*)(w3 + k))) + dot(x1, float4(*(device const half4*)(w3 + k + 4)));
        }
        if (lane == 0) {
            for (uint k = kVecEnd; k < K; k++) {
                float xv = float(X[k]);
                a0 += xv * float(w0[k]); a1 += xv * float(w1[k]);
                a2 += xv * float(w2[k]); a3 += xv * float(w3[k]);
            }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            float vals[4] = { a0 * invRms, a1 * invRms, a2 * invRms, a3 * invRms };
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint r = row0 + i;
                if (r < totalN) {
                    if (r < D) outQ[r] = half(vals[i]);
                    else if (r < 2 * D) outK[r - D] = half(vals[i]);
                    else outV[r - 2 * D] = half(vals[i]);
                }
            }
        }
    }

    // Fused GEMV + Residual Add + Deterministic PartialSS (4 rows/sg, 16 rows/TG, zero atomics!)
    kernel void kv_gemv_res_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        device float* partialSS [[buffer(3)]],
        constant Dim3SS& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 4;
        uint K = p.K;
        float ss = 0.0f;
        if (row0 < p.N) {
            uint r1 = min(row0 + 1, p.N - 1);
            uint r2 = min(row0 + 2, p.N - 1);
            uint r3 = min(row0 + 3, p.N - 1);
            device const half* w0 = W + row0 * K;
            device const half* w1 = W + r1 * K;
            device const half* w2 = W + r2 * K;
            device const half* w3 = W + r3 * K;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            uint kVecEnd = K & ~7u;
            for (uint k = lane * 8; k < kVecEnd; k += 256) {
                float4 x0 = float4(*(device const half4*)(X + k));
                float4 x1 = float4(*(device const half4*)(X + k + 4));
                a0 += dot(x0, float4(*(device const half4*)(w0 + k))) + dot(x1, float4(*(device const half4*)(w0 + k + 4)));
                a1 += dot(x0, float4(*(device const half4*)(w1 + k))) + dot(x1, float4(*(device const half4*)(w1 + k + 4)));
                a2 += dot(x0, float4(*(device const half4*)(w2 + k))) + dot(x1, float4(*(device const half4*)(w2 + k + 4)));
                a3 += dot(x0, float4(*(device const half4*)(w3 + k))) + dot(x1, float4(*(device const half4*)(w3 + k + 4)));
            }
            if (lane == 0) {
                for (uint k = kVecEnd; k < K; k++) {
                    float xv = float(X[k]);
                    a0 += xv * float(w0[k]); a1 += xv * float(w1[k]);
                    a2 += xv * float(w2[k]); a3 += xv * float(w3[k]);
                }
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            if (lane == 0) {
                float vals[4] = { a0, a1, a2, a3 };
                #pragma unroll
                for (uint i = 0; i < 4; i++) {
                    uint r = row0 + i;
                    if (r < p.N) {
                        half nv = half(float(Y[r]) + vals[i]);
                        Y[r] = nv;
                        float fv = float(nv);
                        ss += fv * fv;
                    }
                }
            }
        }
        threadgroup float sgSS[4];
        if (lane == 0) sgSS[sgId] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0 && lane == 0) {
            partialSS[tgId] = (sgSS[0] + sgSS[1]) + (sgSS[2] + sgSS[3]);
        }
    }

    // High-occupancy Split-K2 Fused GEMV + Residual Add + Deterministic PartialSS for Wo & W2!
    // 4 sg/TG = 2 N-groups (4 rows each = 8 rows/TG -> 128 TGs for D=1024!) x 2 K-halves (4x X-reuse + 2x TGs!)
    kernel void kv_gemv_res_sk2_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        device float* partialSS [[buffer(3)]],
        constant Dim3SS& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint nGrp = sgId & 1u;   // 0 or 1 -> 4 rows each = 8 rows/TG
        uint kHalf = sgId >> 1;  // 0 or 1 -> splits K in half
        uint row0 = tgId * 8 + nGrp * 4;
        uint K = p.K;
        uint kMid = (K >> 1) & ~7u;
        uint kStart = kHalf == 0 ? 0u : kMid;
        uint kEnd   = kHalf == 0 ? kMid : (K & ~7u);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (row0 < p.N) {
            uint r1 = min(row0 + 1, p.N - 1);
            uint r2 = min(row0 + 2, p.N - 1);
            uint r3 = min(row0 + 3, p.N - 1);
            device const half* w0 = W + row0 * K;
            device const half* w1 = W + r1 * K;
            device const half* w2 = W + r2 * K;
            device const half* w3 = W + r3 * K;

            for (uint k = kStart + lane * 8; k < kEnd; k += 256) {
                float4 x0 = float4(*(device const half4*)(X + k));
                float4 x1 = float4(*(device const half4*)(X + k + 4));
                a0 += dot(x0, float4(*(device const half4*)(w0 + k))) + dot(x1, float4(*(device const half4*)(w0 + k + 4)));
                a1 += dot(x0, float4(*(device const half4*)(w1 + k))) + dot(x1, float4(*(device const half4*)(w1 + k + 4)));
                a2 += dot(x0, float4(*(device const half4*)(w2 + k))) + dot(x1, float4(*(device const half4*)(w2 + k + 4)));
                a3 += dot(x0, float4(*(device const half4*)(w3 + k))) + dot(x1, float4(*(device const half4*)(w3 + k + 4)));
            }
            if (kHalf == 1 && lane == 0) {
                for (uint k = kEnd; k < K; k++) {
                    float xv = float(X[k]);
                    a0 += xv * float(w0[k]); a1 += xv * float(w1[k]);
                    a2 += xv * float(w2[k]); a3 += xv * float(w3[k]);
                }
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        }
        threadgroup float red[4][4];
        if (lane == 0) {
            red[sgId][0] = a0; red[sgId][1] = a1; red[sgId][2] = a2; red[sgId][3] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0 && lane == 0) {
            float ss = 0.0f;
            #pragma unroll
            for (uint g = 0; g < 2; g++) {
                uint base = tgId * 8 + g * 4;
                #pragma unroll
                for (uint i = 0; i < 4; i++) {
                    uint r = base + i;
                    if (r < p.N) {
                        float sum = red[g][i] + red[g + 2][i];
                        half nv = half(float(Y[r]) + sum);
                        Y[r] = nv;
                        float fv = float(nv);
                        ss += fv * fv;
                    }
                }
            }
            partialSS[tgId] = ss;
        }
    }

    // Fused W1 + W3 + invRms + SwiGLU M=1 GEMV (reads bufX ONCE, 4 rows/sg, zero bufXn, zero H1/H3!)
    kernel void kv_gate_up_swiglu_gemv_f16(
        device const half* X [[buffer(0)]],
        device const half* W1 [[buffer(1)]],
        device const half* W3 [[buffer(2)]],
        device half* Y [[buffer(3)]],
        device const float* partialSS [[buffer(4)]],
        constant Dim3RMS& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 2;
        if (row0 >= p.N) return;
        float invRms = reduce_inv_rms(partialSS, 0, p.ssParts, p.ssStride, p.K, p.eps, lane);
        uint row1 = min(row0 + 1, p.N - 1);
        uint K = p.K;
        device const half* w1_0 = W1 + row0 * K;
        device const half* w1_1 = W1 + row1 * K;
        device const half* w3_0 = W3 + row0 * K;
        device const half* w3_1 = W3 + row1 * K;

        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        uint kVecEnd = K & ~7u;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            float4 x0 = float4(*(device const half4*)(X + k));
            float4 x1 = float4(*(device const half4*)(X + k + 4));
            g0 += dot(x0, float4(*(device const half4*)(w1_0 + k))) + dot(x1, float4(*(device const half4*)(w1_0 + k + 4)));
            g1 += dot(x0, float4(*(device const half4*)(w1_1 + k))) + dot(x1, float4(*(device const half4*)(w1_1 + k + 4)));
            u0 += dot(x0, float4(*(device const half4*)(w3_0 + k))) + dot(x1, float4(*(device const half4*)(w3_0 + k + 4)));
            u1 += dot(x0, float4(*(device const half4*)(w3_1 + k))) + dot(x1, float4(*(device const half4*)(w3_1 + k + 4)));
        }
        if (lane == 0) {
            for (uint k = kVecEnd; k < K; k++) {
                float xv = float(X[k]);
                g0 += xv * float(w1_0[k]); g1 += xv * float(w1_1[k]);
                u0 += xv * float(w3_0[k]); u1 += xv * float(w3_1[k]);
            }
        }
        g0 = simd_sum(g0); g1 = simd_sum(g1);
        u0 = simd_sum(u0); u1 = simd_sum(u1);
        if (lane == 0) {
            g0 *= invRms; u0 *= invRms;
            Y[row0] = half((g0 / (1.0f + exp(-g0))) * u0);
            if (row0 + 1 < p.N) {
                g1 *= invRms; u1 *= invRms;
                Y[row0 + 1] = half((g1 / (1.0f + exp(-g1))) * u1);
            }
        }
    }

    // LM Head M=1 GEMV (4 rows/sg, used when returnLogits == true)
    kernel void kv_lmhead_gemv_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        device const float* partialSS [[buffer(3)]],
        constant Dim3RMS& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 >= p.N) return;
        float invRms = reduce_inv_rms(partialSS, 0, p.ssParts, p.ssStride, p.K, p.eps, lane);
        uint r1 = min(row0 + 1, p.N - 1);
        uint r2 = min(row0 + 2, p.N - 1);
        uint r3 = min(row0 + 3, p.N - 1);
        uint K = p.K;
        device const half* w0 = W + row0 * K;
        device const half* w1 = W + r1 * K;
        device const half* w2 = W + r2 * K;
        device const half* w3 = W + r3 * K;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint kVecEnd = K & ~7u;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            float4 x0 = float4(*(device const half4*)(X + k));
            float4 x1 = float4(*(device const half4*)(X + k + 4));
            a0 += dot(x0, float4(*(device const half4*)(w0 + k))) + dot(x1, float4(*(device const half4*)(w0 + k + 4)));
            a1 += dot(x0, float4(*(device const half4*)(w1 + k))) + dot(x1, float4(*(device const half4*)(w1 + k + 4)));
            a2 += dot(x0, float4(*(device const half4*)(w2 + k))) + dot(x1, float4(*(device const half4*)(w2 + k + 4)));
            a3 += dot(x0, float4(*(device const half4*)(w3 + k))) + dot(x1, float4(*(device const half4*)(w3 + k + 4)));
        }
        if (lane == 0) {
            for (uint k = kVecEnd; k < K; k++) {
                float xv = float(X[k]);
                a0 += xv * float(w0[k]); a1 += xv * float(w1[k]);
                a2 += xv * float(w2[k]); a3 += xv * float(w3[k]);
            }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            Y[row0] = half(a0 * invRms);
            if (row0 + 1 < p.N) Y[row0 + 1] = half(a1 * invRms);
            if (row0 + 2 < p.N) Y[row0 + 2] = half(a2 * invRms);
            if (row0 + 3 < p.N) Y[row0 + 3] = half(a3 * invRms);
        }
    }

    // Fused LM Head M=1 GEMV + Block-Argmax (4 rows/sg x 4 sg = 16 rows/TG -> 2000 TGs for V=32000, reads X ONCE!)
    kernel void kv_lmhead_gemv_argmax_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device const float* partialSS [[buffer(2)]],
        device float* partVal [[buffer(3)]],
        device uint* partIdx [[buffer(4)]],
        constant Dim3RMS& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint K = p.K;
        uint kVecEnd = K & ~7u;
        float invRms = reduce_inv_rms(partialSS, 0, p.ssParts, p.ssStride, K, p.eps, lane);
        float bestV = -1e30f;
        uint bestI = 0xFFFFFFFFu;

        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 < p.N) {
            uint r1 = min(row0 + 1, p.N - 1);
            uint r2 = min(row0 + 2, p.N - 1);
            uint r3 = min(row0 + 3, p.N - 1);
            device const half* w0 = W + row0 * K;
            device const half* w1 = W + r1 * K;
            device const half* w2 = W + r2 * K;
            device const half* w3 = W + r3 * K;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint k = lane * 8; k < kVecEnd; k += 256) {
                float4 x0 = float4(*(device const half4*)(X + k));
                float4 x1 = float4(*(device const half4*)(X + k + 4));
                a0 += dot(x0, float4(*(device const half4*)(w0 + k))) + dot(x1, float4(*(device const half4*)(w0 + k + 4)));
                a1 += dot(x0, float4(*(device const half4*)(w1 + k))) + dot(x1, float4(*(device const half4*)(w1 + k + 4)));
                a2 += dot(x0, float4(*(device const half4*)(w2 + k))) + dot(x1, float4(*(device const half4*)(w2 + k + 4)));
                a3 += dot(x0, float4(*(device const half4*)(w3 + k))) + dot(x1, float4(*(device const half4*)(w3 + k + 4)));
            }
            if (lane == 0) {
                for (uint k = kVecEnd; k < K; k++) {
                    float xv = float(X[k]);
                    a0 += xv * float(w0[k]); a1 += xv * float(w1[k]);
                    a2 += xv * float(w2[k]); a3 += xv * float(w3[k]);
                }
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            if (lane == 0) {
                float vals[4] = { a0, a1, a2, a3 };
                #pragma unroll
                for (uint i = 0; i < 4; i++) {
                    uint r = row0 + i;
                    if (r < p.N) {
                        float v = float(half(vals[i] * invRms));
                        if (v > bestV || (v == bestV && r < bestI)) { bestV = v; bestI = r; }
                    }
                }
            }
        }
        threadgroup float sgV[4];
        threadgroup uint sgI[4];
        if (lane == 0) { sgV[sgId] = bestV; sgI[sgId] = bestI; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0 && lane == 0) {
            float bv = sgV[0]; uint bi = sgI[0];
            #pragma unroll
            for (uint s = 1; s < 4; s++) {
                if (sgV[s] > bv || (sgV[s] == bv && sgI[s] < bi)) { bv = sgV[s]; bi = sgI[s]; }
            }
            partVal[tgId] = bv;
            partIdx[tgId] = bi;
        }
    }

    // ==================== M=2..9 PURE-REGISTER MULTI-ROW FP16 GEMM (EXACT M4/M6/M9 + HALF4 FMA!) ====================

    template<uint MAX_M>
    inline void kv_qkv_reg_impl(
        device const half* X, device const half* WQKV,
        device half* outQ, device half* outK, device half* outV,
        device const float* partialSS,
        constant Dim3RMS& p, uint tgId, uint sgId, uint lane
    ) {
        uint D = p.N;
        uint totalN = 3 * D;
        uint row0 = (tgId * 4 + sgId) * 2;
        if (row0 >= totalN) return;
        uint row1 = min(row0 + 1, totalN - 1);
        uint K = p.K;
        device const half* w0 = WQKV + row0 * K;
        device const half* w1 = WQKV + row1 * K;
        float a0[MAX_M], a1[MAX_M];
        half4 h0[MAX_M], h1[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { a0[m] = 0.0f; a1[m] = 0.0f; h0[m] = half4(0); h1[m] = half4(0); }

        uint kVecEnd = K & ~7u;
        uint iter = 0;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            half4 w0a = *(device const half4*)(w0 + k), w0b = *(device const half4*)(w0 + k + 4);
            half4 w1a = *(device const half4*)(w1 + k), w1b = *(device const half4*)(w1 + k + 4);
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) {
                uint ms = min(m, p.M - 1);
                device const half* xm = X + ms * K + k;
                half4 xa = *(device const half4*)(xm), xb = *(device const half4*)(xm + 4);
                h0[m] = fma(xa, w0a, fma(xb, w0b, h0[m]));
                h1[m] = fma(xa, w1a, fma(xb, w1b, h1[m]));
            }
            if ((++iter & 3u) == 0u) {
                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    a0[m] += float(h0[m].x + h0[m].y) + float(h0[m].z + h0[m].w); h0[m] = half4(0);
                    a1[m] += float(h1[m].x + h1[m].y) + float(h1[m].z + h1[m].w); h1[m] = half4(0);
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            a0[m] += float(h0[m].x + h0[m].y) + float(h0[m].z + h0[m].w);
            a1[m] += float(h1[m].x + h1[m].y) + float(h1[m].z + h1[m].w);
        }
        if (lane == 0) {
            for (uint k = kVecEnd; k < K; k++) {
                float rw0 = float(w0[k]), rw1 = float(w1[k]);
                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    if (m < p.M) { float xv = float(X[m * K + k]); a0[m] += xv * rw0; a1[m] += xv * rw1; }
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            float invRms = (m < p.M) ? reduce_inv_rms(partialSS, m, p.ssParts, p.ssStride, K, p.eps, lane) : 0.0f;
            float s0 = simd_sum(a0[m]);
            float s1 = simd_sum(a1[m]);
            if (lane == 0 && m < p.M) {
                s0 *= invRms; s1 *= invRms;
                if (row0 < D) outQ[m * D + row0] = half(s0);
                else if (row0 < 2 * D) outK[m * D + (row0 - D)] = half(s0);
                else outV[m * D + (row0 - 2 * D)] = half(s0);
                if (row0 + 1 < totalN) {
                    uint r = row0 + 1;
                    if (r < D) outQ[m * D + r] = half(s1);
                    else if (r < 2 * D) outK[m * D + (r - D)] = half(s1);
                    else outV[m * D + (r - 2 * D)] = half(s1);
                }
            }
        }
    }

    template<uint MAX_M>
    inline void kv_gemm_res_reg_impl(
        device const half* X, device const half* W, device half* Y,
        device float* partialSS,
        constant Dim3SS& p, uint tgId, uint sgId, uint lane,
        threadgroup float* sgSS
    ) {
        uint row0 = (tgId * 4 + sgId) * 2;
        uint K = p.K;
        float a0[MAX_M], a1[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { a0[m] = 0.0f; a1[m] = 0.0f; }

        if (row0 < p.N) {
            uint row1 = min(row0 + 1, p.N - 1);
            device const half* w0 = W + row0 * K;
            device const half* w1 = W + row1 * K;
            half4 h0[MAX_M], h1[MAX_M];
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) { h0[m] = half4(0); h1[m] = half4(0); }
            uint kVecEnd = K & ~7u;
            uint iter = 0;
            for (uint k = lane * 8; k < kVecEnd; k += 256) {
                half4 w0a = *(device const half4*)(w0 + k), w0b = *(device const half4*)(w0 + k + 4);
                half4 w1a = *(device const half4*)(w1 + k), w1b = *(device const half4*)(w1 + k + 4);
                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    uint ms = min(m, p.M - 1);
                    device const half* xm = X + ms * K + k;
                    half4 xa = *(device const half4*)(xm), xb = *(device const half4*)(xm + 4);
                    h0[m] = fma(xa, w0a, fma(xb, w0b, h0[m]));
                    h1[m] = fma(xa, w1a, fma(xb, w1b, h1[m]));
                }
                if ((++iter & 3u) == 0u) {
                    #pragma unroll
                    for (uint m = 0; m < MAX_M; m++) {
                        a0[m] += float(h0[m].x + h0[m].y) + float(h0[m].z + h0[m].w); h0[m] = half4(0);
                        a1[m] += float(h1[m].x + h1[m].y) + float(h1[m].z + h1[m].w); h1[m] = half4(0);
                    }
                }
            }
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) {
                a0[m] += float(h0[m].x + h0[m].y) + float(h0[m].z + h0[m].w);
                a1[m] += float(h1[m].x + h1[m].y) + float(h1[m].z + h1[m].w);
            }
            if (lane == 0) {
                for (uint k = kVecEnd; k < K; k++) {
                    float rw0 = float(w0[k]), rw1 = float(w1[k]);
                    #pragma unroll
                    for (uint m = 0; m < MAX_M; m++) {
                        if (m < p.M) { float xv = float(X[m * K + k]); a0[m] += xv * rw0; a1[m] += xv * rw1; }
                    }
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            float s0 = simd_sum(a0[m]);
            float s1 = simd_sum(a1[m]);
            if (lane == 0) {
                float ss = 0.0f;
                if (m < p.M && row0 < p.N) {
                    uint i0 = m * p.N + row0;
                    half v0 = half(float(Y[i0]) + s0);
                    Y[i0] = v0;
                    ss += float(v0) * float(v0);
                    if (row0 + 1 < p.N) {
                        uint i1 = i0 + 1;
                        half v1 = half(float(Y[i1]) + s1);
                        Y[i1] = v1;
                        ss += float(v1) * float(v1);
                    }
                }
                sgSS[m * 4 + sgId] = ss;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0 && lane < p.M) {
            uint m = lane;
            partialSS[m * p.ssStride + tgId] = (sgSS[m * 4] + sgSS[m * 4 + 1]) + (sgSS[m * 4 + 2] + sgSS[m * 4 + 3]);
        }
    }

    template<uint MAX_M>
    inline void kv_lmhead_reg_impl(
        device const half* X, device const half* W, device half* Y,
        device const float* partialSS,
        constant Dim3RMS& p, uint tgId, uint sgId, uint lane
    ) {
        uint row0 = (tgId * 4 + sgId) * 2;
        if (row0 >= p.N) return;
        uint row1 = min(row0 + 1, p.N - 1);
        uint K = p.K;
        device const half* w0 = W + row0 * K;
        device const half* w1 = W + row1 * K;
        float a0[MAX_M], a1[MAX_M];
        half4 h0[MAX_M], h1[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { a0[m] = 0.0f; a1[m] = 0.0f; h0[m] = half4(0); h1[m] = half4(0); }

        uint kVecEnd = K & ~7u;
        uint iter = 0;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            half4 w0a = *(device const half4*)(w0 + k), w0b = *(device const half4*)(w0 + k + 4);
            half4 w1a = *(device const half4*)(w1 + k), w1b = *(device const half4*)(w1 + k + 4);
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) {
                uint ms = min(m, p.M - 1);
                device const half* xm = X + ms * K + k;
                half4 xa = *(device const half4*)(xm), xb = *(device const half4*)(xm + 4);
                h0[m] = fma(xa, w0a, fma(xb, w0b, h0[m]));
                h1[m] = fma(xa, w1a, fma(xb, w1b, h1[m]));
            }
            if ((++iter & 3u) == 0u) {
                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    a0[m] += float(h0[m].x + h0[m].y) + float(h0[m].z + h0[m].w); h0[m] = half4(0);
                    a1[m] += float(h1[m].x + h1[m].y) + float(h1[m].z + h1[m].w); h1[m] = half4(0);
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            a0[m] += float(h0[m].x + h0[m].y) + float(h0[m].z + h0[m].w);
            a1[m] += float(h1[m].x + h1[m].y) + float(h1[m].z + h1[m].w);
        }
        if (lane == 0) {
            for (uint k = kVecEnd; k < K; k++) {
                float rw0 = float(w0[k]), rw1 = float(w1[k]);
                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    if (m < p.M) { float xv = float(X[m * K + k]); a0[m] += xv * rw0; a1[m] += xv * rw1; }
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            float invRms = (m < p.M) ? reduce_inv_rms(partialSS, m, p.ssParts, p.ssStride, K, p.eps, lane) : 0.0f;
            float s0 = simd_sum(a0[m]);
            float s1 = simd_sum(a1[m]);
            if (lane == 0 && m < p.M) {
                uint i0 = m * p.N + row0;
                Y[i0] = half(s0 * invRms);
                if (row0 + 1 < p.N) Y[i0 + 1] = half(s1 * invRms);
            }
        }
    }

    template<uint MAX_M>
    inline void kv_lmhead_reg_argmax_impl(
        device const half* X, device const half* W, device const float* partialSS,
        device float* partVal, device uint* partIdx,
        constant Dim3RMS& p, uint tgId, uint sgId, uint lane,
        threadgroup float* sgV, threadgroup uint* sgI
    ) {
        uint numParts = (p.N + 7u) >> 3;
        uint row0 = (tgId * 4 + sgId) * 2;
        uint K = p.K;
        float a0[MAX_M], a1[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { a0[m] = 0.0f; a1[m] = 0.0f; }

        if (row0 < p.N) {
            uint row1 = min(row0 + 1, p.N - 1);
            device const half* w0 = W + row0 * K;
            device const half* w1 = W + row1 * K;
            half4 h0[MAX_M], h1[MAX_M];
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) { h0[m] = half4(0); h1[m] = half4(0); }
            uint kVecEnd = K & ~7u;
            uint iter = 0;
            for (uint k = lane * 8; k < kVecEnd; k += 256) {
                half4 w0a = *(device const half4*)(w0 + k), w0b = *(device const half4*)(w0 + k + 4);
                half4 w1a = *(device const half4*)(w1 + k), w1b = *(device const half4*)(w1 + k + 4);
                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    uint ms = min(m, p.M - 1);
                    device const half* xm = X + ms * K + k;
                    half4 xa = *(device const half4*)(xm), xb = *(device const half4*)(xm + 4);
                    h0[m] = fma(xa, w0a, fma(xb, w0b, h0[m]));
                    h1[m] = fma(xa, w1a, fma(xb, w1b, h1[m]));
                }
                if ((++iter & 3u) == 0u) {
                    #pragma unroll
                    for (uint m = 0; m < MAX_M; m++) {
                        a0[m] += float(h0[m].x + h0[m].y) + float(h0[m].z + h0[m].w); h0[m] = half4(0);
                        a1[m] += float(h1[m].x + h1[m].y) + float(h1[m].z + h1[m].w); h1[m] = half4(0);
                    }
                }
            }
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) {
                a0[m] += float(h0[m].x + h0[m].y) + float(h0[m].z + h0[m].w);
                a1[m] += float(h1[m].x + h1[m].y) + float(h1[m].z + h1[m].w);
            }
            if (lane == 0) {
                for (uint k = kVecEnd; k < K; k++) {
                    float rw0 = float(w0[k]), rw1 = float(w1[k]);
                    #pragma unroll
                    for (uint m = 0; m < MAX_M; m++) {
                        if (m < p.M) { float xv = float(X[m * K + k]); a0[m] += xv * rw0; a1[m] += xv * rw1; }
                    }
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            float invRms = (m < p.M) ? reduce_inv_rms(partialSS, m, p.ssParts, p.ssStride, K, p.eps, lane) : 0.0f;
            float s0 = simd_sum(a0[m]);
            float s1 = simd_sum(a1[m]);
            if (lane == 0) {
                float bv = -1e30f; uint bi = 0xFFFFFFFFu;
                if (m < p.M && row0 < p.N) {
                    bv = float(half(s0 * invRms)); bi = row0;
                    if (row0 + 1 < p.N) {
                        float v1 = float(half(s1 * invRms));
                        if (v1 > bv || (v1 == bv && row0 + 1 < bi)) { bv = v1; bi = row0 + 1; }
                    }
                }
                sgV[m * 4 + sgId] = bv;
                sgI[m * 4 + sgId] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0 && lane < p.M) {
            uint m = lane;
            float bv = sgV[m * 4]; uint bi = sgI[m * 4];
            #pragma unroll
            for (uint s = 1; s < 4; s++) {
                float ov = sgV[m * 4 + s]; uint oi = sgI[m * 4 + s];
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            partVal[m * numParts + tgId] = bv;
            partIdx[m * numParts + tgId] = bi;
        }
    }

    template<uint MAX_M>
    inline void kv_gate_up_swiglu_reg_impl(
        device const half* X, device const half* W1, device const half* W3, device half* Y,
        device const float* partialSS,
        constant Dim3RMS& p, uint tgId, uint sgId, uint lane
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint K = p.K;
        device const half* w1 = W1 + row * K;
        device const half* w3 = W3 + row * K;
        float g[MAX_M], u[MAX_M];
        half4 hg[MAX_M], hu[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { g[m] = 0.0f; u[m] = 0.0f; hg[m] = half4(0); hu[m] = half4(0); }

        uint kVecEnd = K & ~7u;
        uint iter = 0;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            half4 w1a = *(device const half4*)(w1 + k), w1b = *(device const half4*)(w1 + k + 4);
            half4 w3a = *(device const half4*)(w3 + k), w3b = *(device const half4*)(w3 + k + 4);
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) {
                uint ms = min(m, p.M - 1);
                device const half* xm = X + ms * K + k;
                half4 xa = *(device const half4*)(xm), xb = *(device const half4*)(xm + 4);
                hg[m] = fma(xa, w1a, fma(xb, w1b, hg[m]));
                hu[m] = fma(xa, w3a, fma(xb, w3b, hu[m]));
            }
            if ((++iter & 3u) == 0u) {
                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    g[m] += float(hg[m].x + hg[m].y) + float(hg[m].z + hg[m].w); hg[m] = half4(0);
                    u[m] += float(hu[m].x + hu[m].y) + float(hu[m].z + hu[m].w); hu[m] = half4(0);
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            g[m] += float(hg[m].x + hg[m].y) + float(hg[m].z + hg[m].w);
            u[m] += float(hu[m].x + hu[m].y) + float(hu[m].z + hu[m].w);
        }
        if (lane == 0) {
            for (uint k = kVecEnd; k < K; k++) {
                float rw1 = float(w1[k]), rw3 = float(w3[k]);
                #pragma unroll
                for (uint m = 0; m < MAX_M; m++) {
                    if (m < p.M) { float xv = float(X[m * K + k]); g[m] += xv * rw1; u[m] += xv * rw3; }
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) {
            float invRms = (m < p.M) ? reduce_inv_rms(partialSS, m, p.ssParts, p.ssStride, K, p.eps, lane) : 0.0f;
            float sg = simd_sum(g[m]);
            float su = simd_sum(u[m]);
            if (lane == 0 && m < p.M) {
                sg *= invRms; su *= invRms;
                Y[m * p.N + row] = half((sg / (1.0f + exp(-sg))) * su);
            }
        }
    }

    kernel void kv_qkv_reg_m4_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]], device const float* ss [[buffer(5)]], constant Dim3RMS& p [[buffer(6)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_qkv_reg_impl<4>(X, W, Q, K, V, ss, p, tgId, sgId, lane);
    }
    kernel void kv_qkv_reg_m6_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]], device const float* ss [[buffer(5)]], constant Dim3RMS& p [[buffer(6)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_qkv_reg_impl<6>(X, W, Q, K, V, ss, p, tgId, sgId, lane);
    }
    kernel void kv_qkv_reg_m9_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]], device const float* ss [[buffer(5)]], constant Dim3RMS& p [[buffer(6)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_qkv_reg_impl<9>(X, W, Q, K, V, ss, p, tgId, sgId, lane);
    }
    kernel void kv_gemm_res_reg_m4_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], device float* ss [[buffer(3)]], constant Dim3SS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sgSS[4 * 4];
        kv_gemm_res_reg_impl<4>(X, W, Y, ss, p, tgId, sgId, lane, sgSS);
    }
    kernel void kv_gemm_res_reg_m6_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], device float* ss [[buffer(3)]], constant Dim3SS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sgSS[6 * 4];
        kv_gemm_res_reg_impl<6>(X, W, Y, ss, p, tgId, sgId, lane, sgSS);
    }
    kernel void kv_gemm_res_reg_m9_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], device float* ss [[buffer(3)]], constant Dim3SS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sgSS[9 * 4];
        kv_gemm_res_reg_impl<9>(X, W, Y, ss, p, tgId, sgId, lane, sgSS);
    }
    kernel void kv_lmhead_reg_m4_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], device const float* ss [[buffer(3)]], constant Dim3RMS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_lmhead_reg_impl<4>(X, W, Y, ss, p, tgId, sgId, lane);
    }
    kernel void kv_lmhead_reg_m6_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], device const float* ss [[buffer(3)]], constant Dim3RMS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_lmhead_reg_impl<6>(X, W, Y, ss, p, tgId, sgId, lane);
    }
    kernel void kv_lmhead_reg_m9_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], device const float* ss [[buffer(3)]], constant Dim3RMS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_lmhead_reg_impl<9>(X, W, Y, ss, p, tgId, sgId, lane);
    }
    kernel void kv_lmhead_reg_argmax_m4_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device const float* ss [[buffer(2)]], device float* pv [[buffer(3)]], device uint* pi [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sgV[4 * 4]; threadgroup uint sgI[4 * 4];
        kv_lmhead_reg_argmax_impl<4>(X, W, ss, pv, pi, p, tgId, sgId, lane, sgV, sgI);
    }
    kernel void kv_lmhead_reg_argmax_m6_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device const float* ss [[buffer(2)]], device float* pv [[buffer(3)]], device uint* pi [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sgV[6 * 4]; threadgroup uint sgI[6 * 4];
        kv_lmhead_reg_argmax_impl<6>(X, W, ss, pv, pi, p, tgId, sgId, lane, sgV, sgI);
    }
    kernel void kv_lmhead_reg_argmax_m9_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device const float* ss [[buffer(2)]], device float* pv [[buffer(3)]], device uint* pi [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sgV[9 * 4]; threadgroup uint sgI[9 * 4];
        kv_lmhead_reg_argmax_impl<9>(X, W, ss, pv, pi, p, tgId, sgId, lane, sgV, sgI);
    }
    kernel void kv_gate_up_swiglu_reg_m4_f16(device const half* X [[buffer(0)]], device const half* W1 [[buffer(1)]], device const half* W3 [[buffer(2)]], device half* Y [[buffer(3)]], device const float* ss [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gate_up_swiglu_reg_impl<4>(X, W1, W3, Y, ss, p, tgId, sgId, lane);
    }
    kernel void kv_gate_up_swiglu_reg_m6_f16(device const half* X [[buffer(0)]], device const half* W1 [[buffer(1)]], device const half* W3 [[buffer(2)]], device half* Y [[buffer(3)]], device const float* ss [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gate_up_swiglu_reg_impl<6>(X, W1, W3, Y, ss, p, tgId, sgId, lane);
    }
    kernel void kv_gate_up_swiglu_reg_m9_f16(device const half* X [[buffer(0)]], device const half* W1 [[buffer(1)]], device const half* W3 [[buffer(2)]], device half* Y [[buffer(3)]], device const float* ss [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gate_up_swiglu_reg_impl<9>(X, W1, W3, Y, ss, p, tgId, sgId, lane);
    }

    // ==================== M=10..16 METAL 3.0 SIMDGROUP_HALF8X8 FALLBACKS ====================

    kernel void kv_qkv_gemm_m3_f16(
        device const half* X [[buffer(0)]],
        device const half* WQKV [[buffer(1)]],
        device half* outQ [[buffer(2)]],
        device half* outK [[buffer(3)]],
        device half* outV [[buffer(4)]],
        device const float* partialSS [[buffer(5)]],
        constant Dim3RMS& p [[buffer(6)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        constexpr uint BK = 32;
        constexpr uint STRIDE = 40;
        uint D = p.N;
        uint totalN = 3 * D;
        uint rowBase = tgId * 64;
        uint sgRowBase = rowBase + sgId * 16;

        threadgroup float sInvRms[16];
        for (uint m = sgId; m < p.M; m += 4) {
            float ir = reduce_inv_rms(partialSS, m, p.ssParts, p.ssStride, p.K, p.eps, lane);
            if (lane == 0) sInvRms[m] = ir;
        }

        threadgroup union {
            struct { half sX[16 * STRIDE]; half sW[64 * STRIDE]; } t;
            float outBuf[4 * 16 * 16];
        } smem;

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);

        for (uint kOff = 0; kOff < p.K; kOff += BK) {
            {
                uint mIdx = tid >> 3;
                uint k4 = (tid & 7) << 2;
                uint kg = kOff + k4;
                *(threadgroup half4*)(smem.t.sX + mIdx * STRIDE + k4) =
                    (mIdx < p.M && kg + 3 < p.K) ? *(device const half4*)(X + mIdx * p.K + kg) : half4(0);
            }
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint idx = tid + i * 128;
                uint rLoc = idx >> 3;
                uint k4 = (idx & 7) << 2;
                uint rGlob = rowBase + rLoc;
                uint kg = kOff + k4;
                *(threadgroup half4*)(smem.t.sW + rLoc * STRIDE + k4) =
                    (rGlob < totalN && kg + 3 < p.K) ? *(device const half4*)(WQKV + rGlob * p.K + kg) : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half* sWsg = smem.t.sW + sgId * (16 * STRIDE);
            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, smem.t.sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, smem.t.sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sWsg + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sWsg + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* sOut = smem.outBuf + sgId * 256;
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 256; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint r = sgRowBase + n;
            if (m < p.M && r < totalN) {
                half val = half(sOut[idx] * sInvRms[m]);
                if (r < D) outQ[m * D + r] = val;
                else if (r < 2 * D) outK[m * D + (r - D)] = val;
                else outV[m * D + (r - 2 * D)] = val;
            }
        }
    }

    kernel void kv_gemm_res_m3_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        device float* partialSS [[buffer(3)]],
        constant Dim3SS& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        constexpr uint BK = 32;
        constexpr uint STRIDE = 40;
        uint rowBase = tgId * 64;
        uint sgRowBase = rowBase + sgId * 16;

        threadgroup union {
            struct { half sX[16 * STRIDE]; half sW[64 * STRIDE]; } t;
            float outBuf[4 * 16 * 16];
        } smem;

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);

        for (uint kOff = 0; kOff < p.K; kOff += BK) {
            {
                uint mIdx = tid >> 3;
                uint k4 = (tid & 7) << 2;
                uint kg = kOff + k4;
                *(threadgroup half4*)(smem.t.sX + mIdx * STRIDE + k4) =
                    (mIdx < p.M && kg + 3 < p.K) ? *(device const half4*)(X + mIdx * p.K + kg) : half4(0);
            }
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint idx = tid + i * 128;
                uint rLoc = idx >> 3;
                uint k4 = (idx & 7) << 2;
                uint rGlob = rowBase + rLoc;
                uint kg = kOff + k4;
                *(threadgroup half4*)(smem.t.sW + rLoc * STRIDE + k4) =
                    (rGlob < p.N && kg + 3 < p.K) ? *(device const half4*)(W + rGlob * p.K + kg) : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half* sWsg = smem.t.sW + sgId * (16 * STRIDE);
            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, smem.t.sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, smem.t.sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sWsg + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sWsg + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* sOut = smem.outBuf + sgId * 256;
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float sgSS[16 * 4];
        for (uint m = 0; m < p.M; m++) {
            float sq = 0.0f;
            if (lane < 16) {
                uint rGlob = sgRowBase + lane;
                if (rGlob < p.N) {
                    uint outIdx = m * p.N + rGlob;
                    half nv = half(float(Y[outIdx]) + sOut[m * 16 + lane]);
                    Y[outIdx] = nv;
                    sq = float(nv) * float(nv);
                }
            }
            float rowSS = simd_sum(sq);
            if (lane == 0) sgSS[m * 4 + sgId] = rowSS;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0 && lane < p.M) {
            uint m = lane;
            partialSS[m * p.ssStride + tgId] = (sgSS[m * 4] + sgSS[m * 4 + 1]) + (sgSS[m * 4 + 2] + sgSS[m * 4 + 3]);
        }
    }

    kernel void kv_gate_up_swiglu_gemm_m3_f16(
        device const half* X [[buffer(0)]],
        device const half* W1 [[buffer(1)]],
        device const half* W3 [[buffer(2)]],
        device half* Y [[buffer(3)]],
        device const float* partialSS [[buffer(4)]],
        constant Dim3RMS& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        constexpr uint BK = 32;
        constexpr uint STRIDE = 40;
        uint rowBase = tgId * 64;
        uint sgRowBase = rowBase + sgId * 16;

        threadgroup float sInvRms[16];
        for (uint m = sgId; m < p.M; m += 4) {
            float ir = reduce_inv_rms(partialSS, m, p.ssParts, p.ssStride, p.K, p.eps, lane);
            if (lane == 0) sInvRms[m] = ir;
        }

        threadgroup union {
            struct { half sX[16 * STRIDE]; half sW1[64 * STRIDE]; half sW3[64 * STRIDE]; } t;
            struct { float out1[4 * 256]; float out3[4 * 256]; } o;
        } smem;

        simdgroup_float8x8 g00 = simdgroup_float8x8(0.0f), g01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 g10 = simdgroup_float8x8(0.0f), g11 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 u00 = simdgroup_float8x8(0.0f), u01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 u10 = simdgroup_float8x8(0.0f), u11 = simdgroup_float8x8(0.0f);

        for (uint kOff = 0; kOff < p.K; kOff += BK) {
            {
                uint mIdx = tid >> 3;
                uint k4 = (tid & 7) << 2;
                uint kg = kOff + k4;
                *(threadgroup half4*)(smem.t.sX + mIdx * STRIDE + k4) =
                    (mIdx < p.M && kg + 3 < p.K) ? *(device const half4*)(X + mIdx * p.K + kg) : half4(0);
            }
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint idx = tid + i * 128;
                uint rLoc = idx >> 3;
                uint k4 = (idx & 7) << 2;
                uint rGlob = rowBase + rLoc;
                uint kg = kOff + k4;
                bool ok = (rGlob < p.N && kg + 3 < p.K);
                *(threadgroup half4*)(smem.t.sW1 + rLoc * STRIDE + k4) = ok ? *(device const half4*)(W1 + rGlob * p.K + kg) : half4(0);
                *(threadgroup half4*)(smem.t.sW3 + rLoc * STRIDE + k4) = ok ? *(device const half4*)(W3 + rGlob * p.K + kg) : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half* sW1sg = smem.t.sW1 + sgId * (16 * STRIDE);
            threadgroup half* sW3sg = smem.t.sW3 + sgId * (16 * STRIDE);
            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, smem.t.sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, smem.t.sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sW1sg + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sW1sg + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g00, a0, b0, g00);
                simdgroup_multiply_accumulate(g01, a0, b1, g01);
                simdgroup_multiply_accumulate(g10, a1, b0, g10);
                simdgroup_multiply_accumulate(g11, a1, b1, g11);
                simdgroup_load(b0, sW3sg + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sW3sg + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(u00, a0, b0, u00);
                simdgroup_multiply_accumulate(u01, a0, b1, u01);
                simdgroup_multiply_accumulate(u10, a1, b0, u10);
                simdgroup_multiply_accumulate(u11, a1, b1, u11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* o1 = smem.o.out1 + sgId * 256;
        threadgroup float* o3 = smem.o.out3 + sgId * 256;
        simdgroup_store(g00, o1 + 0 * 16 + 0, 16); simdgroup_store(g01, o1 + 0 * 16 + 8, 16);
        simdgroup_store(g10, o1 + 8 * 16 + 0, 16); simdgroup_store(g11, o1 + 8 * 16 + 8, 16);
        simdgroup_store(u00, o3 + 0 * 16 + 0, 16); simdgroup_store(u01, o3 + 0 * 16 + 8, 16);
        simdgroup_store(u10, o3 + 8 * 16 + 0, 16); simdgroup_store(u11, o3 + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 256; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlob = sgRowBase + n;
            if (m < p.M && rGlob < p.N) {
                float ir = sInvRms[m];
                float v1 = o1[idx] * ir;
                float v3 = o3[idx] * ir;
                Y[m * p.N + rGlob] = half((v1 / (1.0f + exp(-v1))) * v3);
            }
        }
    }

    kernel void kv_lmhead_gemm_m3_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        device const float* partialSS [[buffer(3)]],
        constant Dim3RMS& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        constexpr uint BK = 32;
        constexpr uint STRIDE = 40;
        uint rowBase = tgId * 64;
        uint sgRowBase = rowBase + sgId * 16;

        threadgroup float sInvRms[16];
        for (uint m = sgId; m < p.M; m += 4) {
            float ir = reduce_inv_rms(partialSS, m, p.ssParts, p.ssStride, p.K, p.eps, lane);
            if (lane == 0) sInvRms[m] = ir;
        }

        threadgroup union {
            struct { half sX[16 * STRIDE]; half sW[64 * STRIDE]; } t;
            float outBuf[4 * 16 * 16];
        } smem;

        simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);

        for (uint kOff = 0; kOff < p.K; kOff += BK) {
            {
                uint mIdx = tid >> 3;
                uint k4 = (tid & 7) << 2;
                uint kg = kOff + k4;
                *(threadgroup half4*)(smem.t.sX + mIdx * STRIDE + k4) =
                    (mIdx < p.M && kg + 3 < p.K) ? *(device const half4*)(X + mIdx * p.K + kg) : half4(0);
            }
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                uint idx = tid + i * 128;
                uint rLoc = idx >> 3;
                uint k4 = (idx & 7) << 2;
                uint rGlob = rowBase + rLoc;
                uint kg = kOff + k4;
                *(threadgroup half4*)(smem.t.sW + rLoc * STRIDE + k4) =
                    (rGlob < p.N && kg + 3 < p.K) ? *(device const half4*)(W + rGlob * p.K + kg) : half4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half* sWsg = smem.t.sW + sgId * (16 * STRIDE);
            #pragma unroll
            for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, smem.t.sX + 0 * STRIDE + kk, STRIDE);
                simdgroup_load(a1, smem.t.sX + 8 * STRIDE + kk, STRIDE);
                simdgroup_load(b0, sWsg + 0 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, sWsg + 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* sOut = smem.outBuf + sgId * 256;
        simdgroup_store(c00, sOut + 0 * 16 + 0, 16);
        simdgroup_store(c01, sOut + 0 * 16 + 8, 16);
        simdgroup_store(c10, sOut + 8 * 16 + 0, 16);
        simdgroup_store(c11, sOut + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 256; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlob = sgRowBase + n;
            if (m < p.M && rGlob < p.N) Y[m * p.N + rGlob] = half(sOut[idx] * sInvRms[m]);
        }
    }

    // Parallel 256-thread vectorized half4 + simd_max argmax (1 TG per token row)
    kernel void kv_argmax_simd_f16(
        device const half* logits [[buffer(0)]],
        device uint* argmaxOut [[buffer(1)]],
        constant Dim2& p [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (row >= p.N) return;
        uint base = row * p.D;
        float bestV = -1e30f;
        uint bestI = 0xFFFFFFFFu;

        uint v4 = p.D >> 2;
        device const half4* l4 = (device const half4*)(logits + base);
        for (uint c = tid; c < v4; c += 256) {
            half4 h = l4[c];
            uint idx0 = c << 2;
            float f0 = float(h.x), f1 = float(h.y), f2 = float(h.z), f3 = float(h.w);
            if (f0 > bestV || (f0 == bestV && idx0 < bestI)) { bestV = f0; bestI = idx0; }
            if (f1 > bestV || (f1 == bestV && idx0 + 1 < bestI)) { bestV = f1; bestI = idx0 + 1; }
            if (f2 > bestV || (f2 == bestV && idx0 + 2 < bestI)) { bestV = f2; bestI = idx0 + 2; }
            if (f3 > bestV || (f3 == bestV && idx0 + 3 < bestI)) { bestV = f3; bestI = idx0 + 3; }
        }
        uint tailStart = v4 << 2;
        if (tid == 0) {
            for (uint v = tailStart; v < p.D; v++) {
                float lv = float(logits[base + v]);
                if (lv > bestV || (lv == bestV && v < bestI)) { bestV = lv; bestI = v; }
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
            if (lane == 0) argmaxOut[row] = idx;
        }
    }

    // Stage 2 reduction over block-argmax partials (1 TG per row, 256 threads)
    kernel void kv_argmax_stage2_f16(
        device const float* partVal [[buffer(0)]],
        device const uint* partIdx [[buffer(1)]],
        device uint* argmaxOut [[buffer(2)]],
        constant Dim2& p [[buffer(3)]], // (N=rows, D=numParts)
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (row >= p.N) return;
        uint base = row * p.D;
        float bestV = -1e30f;
        uint bestI = 0xFFFFFFFFu;
        for (uint c = tid; c < p.D; c += 256) {
            float v = partVal[base + c];
            uint idx = partIdx[base + c];
            if (v > bestV || (v == bestV && idx < bestI)) { bestV = v; bestI = idx; }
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
            if (lane == 0) argmaxOut[row] = idx;
        }
    }
    """

    // MARK: - Metal 4.1 Hardware NAX FP16 matmul2d Kernels (High-Occupancy TM=8 & TM=16, Zero Atomics!)

    private static let metal41NAXSource = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;

    struct Dim3SS { uint M; uint N; uint K; uint ssStride; };
    struct Dim3RMS { uint M; uint N; uint K; float eps; uint ssParts; uint ssStride; };

    inline void load_inv_rms(
        device const float* partialSS, uint M, uint ssParts, uint ssStride, uint K, float eps,
        uint lane, threadgroup float* sInvRms
    ) {
        for (uint m = 0; m < M; m++) {
            device const float* row = partialSS + m * ssStride;
            float s = 0.0f;
            for (uint i = lane; i < ssParts; i += 32) s += row[i];
            float tot = simd_sum(s);
            if (lane == 0) sInvRms[m] = rsqrt(tot / float(K) + eps);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    inline void load_inv_rms_tg(
        device const float* partialSS, uint M, uint ssParts, uint ssStride, uint K, float eps,
        uint sgId, uint sgCount, uint lane, threadgroup float* sInvRms
    ) {
        for (uint m = sgId; m < M; m += sgCount) {
            device const float* row = partialSS + m * ssStride;
            float s = 0.0f;
            for (uint i = lane; i < ssParts; i += 32) s += row[i];
            float tot = simd_sum(s);
            if (lane == 0) sInvRms[m] = rsqrt(tot / float(K) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fused QKV projection: 2 sg/TG x 32 rows = 64 rows/TG (2x L1 X reuse, shared sInvRms, relaxed=false, dynamic slice!)
    template<int TM>
    inline void kv_qkv_nax_impl(
        device half* X, device half* WQKV,
        device half* outQ, device half* outK, device half* outV,
        device const float* partialSS,
        constant Dim3RMS& p, uint tgId, uint sgId, uint lane,
        threadgroup float* sInvRms
    ) {
        int M = int(p.M), D = int(p.N), K = int(p.K);
        load_inv_rms_tg(partialSS, p.M, p.ssParts, p.ssStride, p.K, p.eps, sgId, 2, lane, sInvRms);
        int nBase = int(tgId * 2 + sgId) * 32;
        if (nBase >= 3 * D) return;

        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(WQKV, dextents<int32_t, 2>(K, 3 * D));
        device half* dstPtr = (nBase < D) ? outQ : ((nBase < 2 * D) ? outK : outV);
        int dstCol = (nBase < D) ? nBase : ((nBase < 2 * D) ? (nBase - D) : (nBase - 2 * D));

        constexpr auto desc = matmul2d_descriptor(TM, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto mA = A.slice(0, 0);
        auto mB = B.slice(0, nBase);
        auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, float>();
        op.run(mA, mB, c);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            if (c.is_valid_element(i)) {
                auto idx = c.get_multidimensional_index(i);
                int nG = dstCol + int(idx[0]);
                int mG = int(idx[1]);
                if (mG < M && nG < D) {
                    dstPtr[mG * D + nG] = half(c[i] * sInvRms[mG]);
                }
            }
        }
    }

    // Fused Wo/W2 + Residual Add + PartialSS (non-Split-K path for small K < 256, 1 sg/TG x 32 rows)
    template<int TM>
    inline void kv_gemm_res_nax_impl(
        device half* X, device half* W, device half* Y,
        device float* partialSS,
        constant Dim3SS& p, uint tgId, uint lane,
        threadgroup float* sOut
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int nBase = int(tgId) * 32;
        if (nBase >= N) return;

        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
        constexpr auto desc = matmul2d_descriptor(TM, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto mA = A.slice(0, 0);
        auto mB = B.slice(0, nBase);
        auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, float>();
        op.run(mA, mB, c);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            if (c.is_valid_element(i)) {
                auto idx = c.get_multidimensional_index(i);
                int mL = int(idx[1]), nL = int(idx[0]);
                if (mL < M && nBase + nL < N) sOut[mL * 32 + nL] = c[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int m = 0; m < M; m++) {
            float sq = 0.0f;
            int nG = nBase + int(lane);
            if (nG < N) {
                int yIdx = m * N + nG;
                half nv = half(float(Y[yIdx]) + sOut[m * 32 + int(lane)]);
                Y[yIdx] = nv;
                sq = float(nv) * float(nv);
            }
            float rowSS = simd_sum(sq);
            if (lane == 0) partialSS[uint(m) * p.ssStride + tgId] = rowSS;
        }
    }

    // High-occupancy Split-K4 Fused Wo/W2 + Residual Add + Deterministic PartialSS (32 rows/TG x 4 sg, dynamic slice, relaxed=false!)
    template<int TM>
    inline void kv_gemm_res_nax_sk4_impl(
        device half* X, device half* W, device half* Y,
        device float* partialSS,
        constant Dim3SS& p, uint tgId, uint sgId, uint lane,
        threadgroup float* red
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int nBase = int(tgId) * 32;
        if (nBase >= N) return;
        int numK64 = K >> 6;
        int gStart = (int(sgId) * numK64) >> 2;
        int gEnd   = ((int(sgId) + 1) * numK64) >> 2;

        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
        constexpr auto desc = matmul2d_descriptor(TM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        auto mA0 = A.slice(0, 0);
        auto mB0 = B.slice(0, nBase);
        auto acc = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA0)>, remove_addrspace_t<decltype(mB0)>, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        for (int g = gStart; g < gEnd; g++) {
            int kOff = g << 6;
            auto mA = A.slice(kOff, 0);
            auto mB = B.slice(kOff, nBase);
            op.run(mA, mB, acc);
        }

        constexpr int stride = TM * 32;
        int sgOff = int(sgId) * stride;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                int mL = int(idx[1]), nL = int(idx[0]);
                if (mL < M && nBase + nL < N) red[sgOff + mL * 32 + nL] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int m = int(sgId); m < M; m += 4) {
            float sq = 0.0f;
            int nG = nBase + int(lane);
            if (nG < N) {
                int idx = m * 32 + int(lane);
                float sum = (red[idx] + red[stride + idx]) + (red[2 * stride + idx] + red[3 * stride + idx]);
                int yIdx = m * N + nG;
                half nv = half(float(Y[yIdx]) + sum);
                Y[yIdx] = nv;
                sq = float(nv) * float(nv);
            }
            float rowSS = simd_sum(sq);
            if (lane == 0) partialSS[uint(m) * p.ssStride + tgId] = rowSS;
        }
    }

    // Fused W1 + W3 + invRms + SwiGLU: 2 sg/TG x 32 = 64 hidden rows/TG (2x L1 X reuse, shared sInvRms, relaxed=false!)
    template<int TM>
    inline void kv_gate_up_swiglu_nax_impl(
        device half* X, device half* W1, device half* W3, device half* Y,
        device const float* partialSS,
        constant Dim3RMS& p, uint tgId, uint sgId, uint lane,
        threadgroup float* sInvRms
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        load_inv_rms_tg(partialSS, p.M, p.ssParts, p.ssStride, p.K, p.eps, sgId, 2, lane, sInvRms);
        int nBase = int(tgId * 2 + sgId) * 32;
        if (nBase >= N) return;

        auto A  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B1 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W1, dextents<int32_t, 2>(K, N));
        auto B3 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W3, dextents<int32_t, 2>(K, N));
        constexpr auto desc = matmul2d_descriptor(TM, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto mA  = A.slice(0, 0);
        auto mB1 = B1.slice(0, nBase);
        auto mB3 = B3.slice(0, nBase);
        auto c1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB1)>, float>();
        auto c3 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB3)>, float>();
        op.run(mA, mB1, c1);
        op.run(mA, mB3, c3);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i) {
            if (c1.is_valid_element(i)) {
                auto idx = c1.get_multidimensional_index(i);
                int nG = nBase + int(idx[0]);
                int mG = int(idx[1]);
                if (mG < M && nG < N) {
                    float ir = sInvRms[mG];
                    float v1 = c1[i] * ir;
                    float v3 = c3[i] * ir;
                    Y[mG * N + nG] = half((v1 / (1.0f + exp(-v1))) * v3);
                }
            }
        }
    }

    // LM Head NAX FP16 GEMM (1 sg/TG x 32 rows, relaxed=false, dynamic slice!)
    template<int TM>
    inline void kv_lmhead_nax_impl(
        device half* X, device half* W, device half* Y,
        device const float* partialSS,
        constant Dim3RMS& p, uint tgId, uint lane,
        threadgroup float* sInvRms
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int nBase = int(tgId) * 32;
        if (nBase >= N) return;

        load_inv_rms(partialSS, p.M, p.ssParts, p.ssStride, p.K, p.eps, lane, sInvRms);

        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
        constexpr auto desc = matmul2d_descriptor(TM, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroup> op;
        auto mA = A.slice(0, 0);
        auto mB = B.slice(0, nBase);
        auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, float>();
        op.run(mA, mB, c);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c.get_capacity(); ++i) {
            if (c.is_valid_element(i)) {
                auto idx = c.get_multidimensional_index(i);
                int nG = nBase + int(idx[0]);
                int mG = int(idx[1]);
                if (mG < M && nG < N) Y[mG * N + nG] = half(c[i] * sInvRms[mG]);
            }
        }
    }

    // Fused LM Head NAX + Block-Argmax: 4 sg/TG x 32 = 128 rows/TG (4x L1 X reuse, 250 partials -> 1-pass Stage-2!)
    template<int TM>
    inline void kv_lmhead_nax_argmax_impl(
        device half* X, device half* W, device const float* partialSS,
        device float* partVal, device uint* partIdx,
        constant Dim3RMS& p, uint tgId, uint sgId, uint lane,
        threadgroup float* sInvRms, threadgroup half* sOut,
        threadgroup float* sgV, threadgroup uint* sgI
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        uint numParts = (p.N + 127u) >> 7;
        load_inv_rms_tg(partialSS, p.M, p.ssParts, p.ssStride, p.K, p.eps, sgId, 4, lane, sInvRms);

        int nBase = int(tgId * 4 + sgId) * 32;
        threadgroup half* myOut = sOut + int(sgId) * (TM * 32);
        if (nBase < N) {
            auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
            auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
            constexpr auto desc = matmul2d_descriptor(TM, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroup> op;
            auto mA = A.slice(0, 0);
            auto mB = B.slice(0, nBase);
            auto c = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(mA)>, remove_addrspace_t<decltype(mB)>, float>();
            op.run(mA, mB, c);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < c.get_capacity(); ++i) {
                if (c.is_valid_element(i)) {
                    auto idx = c.get_multidimensional_index(i);
                    int nL = int(idx[0]);
                    int mL = int(idx[1]);
                    if (mL < M) {
                        myOut[mL * 32 + nL] = half(c[i] * sInvRms[mL]);
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        int nG = nBase + int(lane);
        bool validCol = (nG < N);
        for (int m = 0; m < M; m++) {
            float v = validCol ? float(myOut[m * 32 + int(lane)]) : -1e30f;
            uint idx = validCol ? uint(nG) : 0xFFFFFFFFu;
            #pragma unroll
            for (uint off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                uint oi = simd_shuffle_down(idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                sgV[m * 4 + int(sgId)] = v;
                sgI[m * 4 + int(sgId)] = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgId == 0 && int(lane) < M) {
            int m = int(lane);
            float bv = sgV[m * 4];
            uint bi = sgI[m * 4];
            #pragma unroll
            for (int s = 1; s < 4; s++) {
                float ov = sgV[m * 4 + s];
                uint oi = sgI[m * 4 + s];
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            partVal[uint(m) * numParts + tgId] = bv;
            partIdx[uint(m) * numParts + tgId] = bi;
        }
    }

    kernel void kv_qkv_nax_m8_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]], device const float* ss [[buffer(5)]], constant Dim3RMS& p [[buffer(6)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sInvRms[8];
        kv_qkv_nax_impl<8>(X, W, Q, K, V, ss, p, tgId, sgId, lane, sInvRms);
    }
    kernel void kv_qkv_nax_m16_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]], device const float* ss [[buffer(5)]], constant Dim3RMS& p [[buffer(6)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sInvRms[16];
        kv_qkv_nax_impl<16>(X, W, Q, K, V, ss, p, tgId, sgId, lane, sInvRms);
    }
    kernel void kv_gemm_res_nax_m8_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Y [[buffer(2)]], device float* ss [[buffer(3)]], constant Dim3SS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sOut[8 * 32];
        kv_gemm_res_nax_impl<8>(X, W, Y, ss, p, tgId, lane, sOut);
    }
    kernel void kv_gemm_res_nax_m16_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Y [[buffer(2)]], device float* ss [[buffer(3)]], constant Dim3SS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sOut[16 * 32];
        kv_gemm_res_nax_impl<16>(X, W, Y, ss, p, tgId, lane, sOut);
    }
    kernel void kv_gemm_res_nax_sk4_m8_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Y [[buffer(2)]], device float* ss [[buffer(3)]], constant Dim3SS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float red[4 * 8 * 32];
        kv_gemm_res_nax_sk4_impl<8>(X, W, Y, ss, p, tgId, sgId, lane, red);
    }
    kernel void kv_gemm_res_nax_sk4_m16_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Y [[buffer(2)]], device float* ss [[buffer(3)]], constant Dim3SS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float red[4 * 16 * 32];
        kv_gemm_res_nax_sk4_impl<16>(X, W, Y, ss, p, tgId, sgId, lane, red);
    }
    kernel void kv_gate_up_swiglu_nax_m8_f16(device half* X [[buffer(0)]], device half* W1 [[buffer(1)]], device half* W3 [[buffer(2)]], device half* Y [[buffer(3)]], device const float* ss [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sInvRms[8];
        kv_gate_up_swiglu_nax_impl<8>(X, W1, W3, Y, ss, p, tgId, sgId, lane, sInvRms);
    }
    kernel void kv_gate_up_swiglu_nax_m16_f16(device half* X [[buffer(0)]], device half* W1 [[buffer(1)]], device half* W3 [[buffer(2)]], device half* Y [[buffer(3)]], device const float* ss [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sInvRms[16];
        kv_gate_up_swiglu_nax_impl<16>(X, W1, W3, Y, ss, p, tgId, sgId, lane, sInvRms);
    }
    kernel void kv_lmhead_nax_m8_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Y [[buffer(2)]], device const float* ss [[buffer(3)]], constant Dim3RMS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sInvRms[8];
        kv_lmhead_nax_impl<8>(X, W, Y, ss, p, tgId, lane, sInvRms);
    }
    kernel void kv_lmhead_nax_m16_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device half* Y [[buffer(2)]], device const float* ss [[buffer(3)]], constant Dim3RMS& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sInvRms[16];
        kv_lmhead_nax_impl<16>(X, W, Y, ss, p, tgId, lane, sInvRms);
    }
    kernel void kv_lmhead_nax_argmax_m8_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device const float* ss [[buffer(2)]], device float* pv [[buffer(3)]], device uint* pi [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sInvRms[8];
        threadgroup half sOut[4 * 8 * 32];
        threadgroup float sgV[8 * 4];
        threadgroup uint sgI[8 * 4];
        kv_lmhead_nax_argmax_impl<8>(X, W, ss, pv, pi, p, tgId, sgId, lane, sInvRms, sOut, sgV, sgI);
    }
    kernel void kv_lmhead_nax_argmax_m16_f16(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device const float* ss [[buffer(2)]], device float* pv [[buffer(3)]], device uint* pi [[buffer(4)]], constant Dim3RMS& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        threadgroup float sInvRms[16];
        threadgroup half sOut[4 * 16 * 32];
        threadgroup float sgV[16 * 4];
        threadgroup uint sgI[16 * 4];
        kv_lmhead_nax_argmax_impl<16>(X, W, ss, pv, pi, p, tgId, sgId, lane, sInvRms, sOut, sgV, sgI);
    }
    """
}
