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
/// - **Single `MTLComputeCommandEncoder`** for the entire transformer forward pass (zero MPS
///   per-step object allocations and zero inter-op encoder transitions).
/// - **Pre-fused QKV weights** writing K and V directly into `kCache`/`vCache` at `startPos`.
/// - **Fused Gate+Up+SwiGLU** (`W1 + W3 + SiLU*Mul` in registers — zero intermediate H1/H3 traffic).
/// - **Fused `Wo + ResidualAdd` and `W2 + ResidualAdd`** directly in-place on `bufX`.
/// - **Multi-row vectorized FP16 GEMV** (`M = 1`, ~135–150 GB/s on M6) and **Metal 4.1 NAX
///   `matmul2d`** (`M = 2..16`, ~115–190 GB/s) with **Metal 3.0 `simdgroup_half8x8`** fallback.
/// - **SIMD-parallel RMSNorm, Causal FlashAttention, and Vectorized Argmax**.
public final class MetalKVCacheModel: @unchecked Sendable {
    public let config: LMModelConfig
    public let maxSeq: Int
    public let maxBatchTokens: Int
    public let device: MTLDevice
    private let queue: MTLCommandQueue

    // Core Metal 3.0 compute pipelines
    private let pEmbedGather: MTLComputePipelineState
    private let pRMSFwd: MTLComputePipelineState
    private let pFlashAttn: MTLComputePipelineState
    private let pArgmax: MTLComputePipelineState

    // M=1 vectorized multi-row FP16 GEMV pipelines
    private let pQKVGemv: MTLComputePipelineState
    private let pGemvRes: MTLComputePipelineState
    private let pGateUpSwiGLUGemv: MTLComputePipelineState
    private let pLMHeadGemv: MTLComputePipelineState

    // M=2..9 pure-register multi-row FP16 GEMM pipelines (~145 GB/s, zero TG mem, zero barriers!)
    private let pQKVRegM4: MTLComputePipelineState
    private let pQKVRegM9: MTLComputePipelineState
    private let pGemmResRegM4: MTLComputePipelineState
    private let pGemmResRegM9: MTLComputePipelineState
    private let pGateUpSwiGLURegM4: MTLComputePipelineState
    private let pGateUpSwiGLURegM9: MTLComputePipelineState
    private let pLMHeadRegM4: MTLComputePipelineState
    private let pLMHeadRegM9: MTLComputePipelineState

    // M=10..16 Metal 3.0 simdgroup_half8x8 fallback pipelines
    private let pQKVGemmM3: MTLComputePipelineState
    private let pGemmResM3: MTLComputePipelineState
    private let pGateUpSwiGLUGemmM3: MTLComputePipelineState
    private let pLMHeadGemmM3: MTLComputePipelineState

    // Optional Metal 4.1 NAX matmul2d FP16 pipelines (M=2..16 on Apple M6+)
    private let pQKVNAX: MTLComputePipelineState?
    private let pGemmResNAX: MTLComputePipelineState?
    private let pGateUpSwiGLUNAX: MTLComputePipelineState?
    private let pLMHeadNAX: MTLComputePipelineState?
    private var hasMetal41NAX: Bool { pQKVNAX != nil && pGemmResNAX != nil && pGateUpSwiGLUNAX != nil && pLMHeadNAX != nil }

    private let wEmbed: MTLBuffer
    private let wFinalGamma: MTLBuffer
    private let wLMHead: MTLBuffer

    private struct LayerBufs {
        let gammaAttn: MTLBuffer
        let wQKV: MTLBuffer     // Contiguous [3*D, D] fp16 = [wq; wk; wv]
        let wo: MTLBuffer       // [D, D] fp16
        let gammaFFN: MTLBuffer
        let w1: MTLBuffer       // [H, D] fp16
        let w3: MTLBuffer       // [H, D] fp16
        let w2: MTLBuffer       // [D, H] fp16
        // KV cache: [maxSeq, D] fp16
        let kCache: MTLBuffer
        let vCache: MTLBuffer
    }
    private let layers: [LayerBufs]

    // Pre-allocated scratch buffers sized for up to `maxBatchTokens` tokens at once
    private let bufTokens: MTLBuffer
    private let bufX: MTLBuffer
    private let bufXn: MTLBuffer
    private let bufQ: MTLBuffer
    private let bufAttnOut: MTLBuffer
    private let bufGate: MTLBuffer
    private let bufLogits: MTLBuffer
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
        pEmbedGather = try pipe("kv_embed_gather_f16")
        pRMSFwd = try pipe("kv_rmsnorm_simd_f16")
        pFlashAttn = try pipe("kv_flash_attn_simd_f16")
        pArgmax = try pipe("kv_argmax_simd_f16")
        pQKVGemv = try pipe("kv_qkv_gemv_f16")
        pGemvRes = try pipe("kv_gemv_res_f16")
        pGateUpSwiGLUGemv = try pipe("kv_gate_up_swiglu_gemv_f16")
        pLMHeadGemv = try pipe("kv_lmhead_gemv_f16")
        pQKVRegM4 = try pipe("kv_qkv_reg_m4_f16")
        pQKVRegM9 = try pipe("kv_qkv_reg_m9_f16")
        pGemmResRegM4 = try pipe("kv_gemm_res_reg_m4_f16")
        pGemmResRegM9 = try pipe("kv_gemm_res_reg_m9_f16")
        pGateUpSwiGLURegM4 = try pipe("kv_gate_up_swiglu_reg_m4_f16")
        pGateUpSwiGLURegM9 = try pipe("kv_gate_up_swiglu_reg_m9_f16")
        pLMHeadRegM4 = try pipe("kv_lmhead_reg_m4_f16")
        pLMHeadRegM9 = try pipe("kv_lmhead_reg_m9_f16")
        pQKVGemmM3 = try pipe("kv_qkv_gemm_m3_f16")
        pGemmResM3 = try pipe("kv_gemm_res_m3_f16")
        pGateUpSwiGLUGemmM3 = try pipe("kv_gate_up_swiglu_gemm_m3_f16")
        pLMHeadGemmM3 = try pipe("kv_lmhead_gemm_m3_f16")

        // Dynamically compile Metal 4.1 NAX matmul2d FP16 pipelines on M6+ (graceful fallback on pre-M6)
        if let v41 = MTLLanguageVersion(rawValue: 0x40001) {
            let naxOpts = MTLCompileOptions()
            naxOpts.languageVersion = v41
            if let naxLib = try? dev.makeLibrary(source: Self.metal41NAXSource, options: naxOpts),
               let fQKV = naxLib.makeFunction(name: "kv_qkv_nax_f16"),
               let fRes = naxLib.makeFunction(name: "kv_gemm_res_nax_f16"),
               let fGU = naxLib.makeFunction(name: "kv_gate_up_swiglu_nax_f16"),
               let fHead = naxLib.makeFunction(name: "kv_lmhead_nax_f16"),
               let pq = try? dev.makeComputePipelineState(function: fQKV),
               let pr = try? dev.makeComputePipelineState(function: fRes),
               let pg = try? dev.makeComputePipelineState(function: fGU),
               let ph = try? dev.makeComputePipelineState(function: fHead)
            {
                self.pQKVNAX = pq
                self.pGemmResNAX = pr
                self.pGateUpSwiGLUNAX = pg
                self.pLMHeadNAX = ph
            } else {
                self.pQKVNAX = nil; self.pGemmResNAX = nil; self.pGateUpSwiGLUNAX = nil; self.pLMHeadNAX = nil
            }
        } else {
            self.pQKVNAX = nil; self.pGemmResNAX = nil; self.pGateUpSwiGLUNAX = nil; self.pLMHeadNAX = nil
        }

        let d = config.dim, h = config.hidden, v = config.vocabSize

        func alloc(_ bytes: Int) throws -> MTLBuffer {
            guard let b = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw EngineError.invalidInput(detail: "Metal buffer alloc failed")
            }
            return b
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
        func uploadF32(_ src: [Float]) throws -> MTLBuffer {
            let b = try alloc(src.count * 4)
            src.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: src.count * 4) }
            return b
        }

        wEmbed = try uploadF16(weights.embed)
        wFinalGamma = try uploadF32(weights.finalGamma)
        wLMHead = try uploadF16(weights.lmHead)

        var lbs: [LayerBufs] = []
        lbs.reserveCapacity(config.numLayers)
        for l in 0..<config.numLayers {
            let bw = weights.layers[l]
            lbs.append(LayerBufs(
                gammaAttn: try uploadF32(bw.gammaAttn),
                wQKV: try uploadF16Concat([bw.wq, bw.wk, bw.wv]),
                wo: try uploadF16(bw.wo),
                gammaFFN: try uploadF32(bw.gammaFFN),
                w1: try uploadF16(bw.w1),
                w3: try uploadF16(bw.w3),
                w2: try uploadF16(bw.w2),
                kCache: try alloc(maxSeq * d * 2),
                vCache: try alloc(maxSeq * d * 2)
            ))
        }
        self.layers = lbs

        bufTokens = try alloc(maxBatchTokens * 4)
        bufX = try alloc(maxBatchTokens * d * 2)
        bufXn = try alloc(maxBatchTokens * d * 2)
        bufQ = try alloc(maxBatchTokens * d * 2)
        bufAttnOut = try alloc(maxBatchTokens * d * 2)
        bufGate = try alloc(maxBatchTokens * h * 2)
        bufLogits = try alloc(maxBatchTokens * v * 2)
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
        let useNAX = hasMetal41NAX && (d % 64 == 0) && (h % 32 == 0) && (d >= 64)

        let tokPtr = bufTokens.contents().bindMemory(to: UInt32.self, capacity: n)
        for i in 0..<n { tokPtr[i] = UInt32(tokens[i]) }

        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw EngineError.invalidInput(detail: "Failed creating Metal command buffer")
        }

        // 1. Embed gather -> bufX [n, d]
        do {
            var p = (UInt32(n), UInt32(d))
            enc.setComputePipelineState(pEmbedGather)
            enc.setBuffer(bufTokens, offset: 0, index: 0)
            enc.setBuffer(wEmbed, offset: 0, index: 1)
            enc.setBuffer(bufX, offset: 0, index: 2)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
            let total = (d % 4 == 0) ? (n * (d / 4)) : (n * d)
            let tg = min(pEmbedGather.maxTotalThreadsPerThreadgroup, 256)
            enc.dispatchThreads(MTLSize(width: total, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        }

        let kvByteOff = startPos * d * 2
        let attnScale = Float(1.0 / sqrt(Float(hd)))

        // 2. All Transformer Layers in ONE single encoder!
        for l in 0..<config.numLayers {
            let lb = layers[l]

            // Pre-attn RMSNorm: bufX -> bufXn (256-thread SIMD reduction per token)
            do {
                var rp = (UInt32(n), UInt32(d), config.rmsEps)
                enc.setComputePipelineState(pRMSFwd)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(lb.gammaAttn, offset: 0, index: 1)
                enc.setBuffer(bufXn, offset: 0, index: 2)
                enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            // Fused QKV projection writing Q -> bufQ, K -> kCache[startPos..], V -> vCache[startPos..] directly!
            if n == 1 {
                var p = (UInt32(1), UInt32(d), UInt32(d))
                enc.setComputePipelineState(pQKVGemv)
                enc.setBuffer(bufXn, offset: 0, index: 0)
                enc.setBuffer(lb.wQKV, offset: 0, index: 1)
                enc.setBuffer(bufQ, offset: 0, index: 2)
                enc.setBuffer(lb.kCache, offset: kvByteOff, index: 3)
                enc.setBuffer(lb.vCache, offset: kvByteOff, index: 4)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (3 * d + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if n <= 9 {
                var p = (UInt32(n), UInt32(d), UInt32(d))
                enc.setComputePipelineState(n <= 4 ? pQKVRegM4 : pQKVRegM9)
                enc.setBuffer(bufXn, offset: 0, index: 0)
                enc.setBuffer(lb.wQKV, offset: 0, index: 1)
                enc.setBuffer(bufQ, offset: 0, index: 2)
                enc.setBuffer(lb.kCache, offset: kvByteOff, index: 3)
                enc.setBuffer(lb.vCache, offset: kvByteOff, index: 4)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (3 * d + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if useNAX, let pNAX = pQKVNAX {
                enc.setComputePipelineState(pNAX)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(d))
                    enc.setBuffer(bufXn, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.wQKV, offset: 0, index: 1)
                    enc.setBuffer(bufQ, offset: mOff * d * 2, index: 2)
                    enc.setBuffer(lb.kCache, offset: (startPos + mOff) * d * 2, index: 3)
                    enc.setBuffer(lb.vCache, offset: (startPos + mOff) * d * 2, index: 4)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                    // 64 rows/TG across 3*D rows
                    enc.dispatchThreadgroups(MTLSize(width: (3 * d) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            } else {
                enc.setComputePipelineState(pQKVGemmM3)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(d))
                    enc.setBuffer(bufXn, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.wQKV, offset: 0, index: 1)
                    enc.setBuffer(bufQ, offset: mOff * d * 2, index: 2)
                    enc.setBuffer(lb.kCache, offset: (startPos + mOff) * d * 2, index: 3)
                    enc.setBuffer(lb.vCache, offset: (startPos + mOff) * d * 2, index: 4)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (3 * d + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            }

            // SIMD-parallel Causal FlashAttention over kCache[0 .. startPos+i], vCache[0 .. startPos+i]
            do {
                var ap = (UInt32(n), UInt32(startPos), UInt32(heads), UInt32(hd), attnScale)
                enc.setComputePipelineState(pFlashAttn)
                enc.setBuffer(bufQ, offset: 0, index: 0)
                enc.setBuffer(lb.kCache, offset: 0, index: 1)
                enc.setBuffer(lb.vCache, offset: 0, index: 2)
                enc.setBuffer(bufAttnOut, offset: 0, index: 3)
                enc.setBytes(&ap, length: MemoryLayout.size(ofValue: ap), index: 4)
                // 1 simdgroup (32 lanes) per (token, head), 4 simdgroups (128 threads) per TG
                let totalHeads = n * heads
                enc.dispatchThreadgroups(MTLSize(width: (totalHeads + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }

            // Fused Wo + Residual Add: bufX += bufAttnOut @ Wo^T
            if n == 1 {
                var p = (UInt32(1), UInt32(d), UInt32(d))
                enc.setComputePipelineState(pGemvRes)
                enc.setBuffer(bufAttnOut, offset: 0, index: 0)
                enc.setBuffer(lb.wo, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if n <= 9 {
                var p = (UInt32(n), UInt32(d), UInt32(d))
                enc.setComputePipelineState(n <= 4 ? pGemmResRegM4 : pGemmResRegM9)
                enc.setBuffer(bufAttnOut, offset: 0, index: 0)
                enc.setBuffer(lb.wo, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (d + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if useNAX, let pNAX = pGemmResNAX {
                enc.setComputePipelineState(pNAX)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(d))
                    enc.setBuffer(bufAttnOut, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.wo, offset: 0, index: 1)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 2)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (d + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            } else {
                enc.setComputePipelineState(pGemmResM3)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(d))
                    enc.setBuffer(bufAttnOut, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.wo, offset: 0, index: 1)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 2)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (d + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            }

            // Pre-FFN RMSNorm: bufX -> bufXn
            do {
                var rp = (UInt32(n), UInt32(d), config.rmsEps)
                enc.setComputePipelineState(pRMSFwd)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(lb.gammaFFN, offset: 0, index: 1)
                enc.setBuffer(bufXn, offset: 0, index: 2)
                enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            // Fused SwiGLU FFN Gate+Up: bufGate = silu(bufXn @ W1^T) * (bufXn @ W3^T)
            if n == 1 {
                var p = (UInt32(1), UInt32(h), UInt32(d))
                enc.setComputePipelineState(pGateUpSwiGLUGemv)
                enc.setBuffer(bufXn, offset: 0, index: 0)
                enc.setBuffer(lb.w1, offset: 0, index: 1)
                enc.setBuffer(lb.w3, offset: 0, index: 2)
                enc.setBuffer(bufGate, offset: 0, index: 3)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                enc.dispatchThreadgroups(MTLSize(width: (h + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if n <= 9 {
                var p = (UInt32(n), UInt32(h), UInt32(d))
                enc.setComputePipelineState(n <= 4 ? pGateUpSwiGLURegM4 : pGateUpSwiGLURegM9)
                enc.setBuffer(bufXn, offset: 0, index: 0)
                enc.setBuffer(lb.w1, offset: 0, index: 1)
                enc.setBuffer(lb.w3, offset: 0, index: 2)
                enc.setBuffer(bufGate, offset: 0, index: 3)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                // 1 pair (W1 row + W3 row) per sg, 4 sg/TG = 4 hidden rows/TG
                enc.dispatchThreadgroups(MTLSize(width: (h + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if useNAX, let pNAX = pGateUpSwiGLUNAX {
                enc.setComputePipelineState(pNAX)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(h), UInt32(d))
                    enc.setBuffer(bufXn, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.w1, offset: 0, index: 1)
                    enc.setBuffer(lb.w3, offset: 0, index: 2)
                    enc.setBuffer(bufGate, offset: mOff * h * 2, index: 3)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                    // 4 independent simdgroups x 32 hidden rows = 128 rows/TG
                    enc.dispatchThreadgroups(MTLSize(width: (h + 127) / 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            } else {
                enc.setComputePipelineState(pGateUpSwiGLUGemmM3)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(h), UInt32(d))
                    enc.setBuffer(bufXn, offset: mOff * d * 2, index: 0)
                    enc.setBuffer(lb.w1, offset: 0, index: 1)
                    enc.setBuffer(lb.w3, offset: 0, index: 2)
                    enc.setBuffer(bufGate, offset: mOff * h * 2, index: 3)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: (h + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            }

            // Fused W2 + Residual Add: bufX += bufGate @ W2^T
            if n == 1 {
                var p = (UInt32(1), UInt32(d), UInt32(h))
                enc.setComputePipelineState(pGemvRes)
                enc.setBuffer(bufGate, offset: 0, index: 0)
                enc.setBuffer(lb.w2, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if n <= 9 {
                var p = (UInt32(n), UInt32(d), UInt32(h))
                enc.setComputePipelineState(n <= 4 ? pGemmResRegM4 : pGemmResRegM9)
                enc.setBuffer(bufGate, offset: 0, index: 0)
                enc.setBuffer(lb.w2, offset: 0, index: 1)
                enc.setBuffer(bufX, offset: 0, index: 2)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (d + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if useNAX, let pNAX = pGemmResNAX {
                enc.setComputePipelineState(pNAX)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(h))
                    enc.setBuffer(bufGate, offset: mOff * h * 2, index: 0)
                    enc.setBuffer(lb.w2, offset: 0, index: 1)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 2)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (d + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            } else {
                enc.setComputePipelineState(pGemmResM3)
                var mOff = 0
                while mOff < n {
                    let chunk = min(16, n - mOff)
                    var p = (UInt32(chunk), UInt32(d), UInt32(h))
                    enc.setBuffer(bufGate, offset: mOff * h * 2, index: 0)
                    enc.setBuffer(lb.w2, offset: 0, index: 1)
                    enc.setBuffer(bufX, offset: mOff * d * 2, index: 2)
                    enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (d + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    mOff += chunk
                }
            }
        }

        // 3. Final RMSNorm: bufX -> bufXn
        do {
            var rp = (UInt32(n), UInt32(d), config.rmsEps)
            enc.setComputePipelineState(pRMSFwd)
            enc.setBuffer(bufX, offset: 0, index: 0)
            enc.setBuffer(wFinalGamma, offset: 0, index: 1)
            enc.setBuffer(bufXn, offset: 0, index: 2)
            enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 3)
            enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        // 4. LM Head: bufLogits = bufXn @ wLMHead^T
        if n == 1 {
            var p = (UInt32(1), UInt32(v), UInt32(d))
            enc.setComputePipelineState(pLMHeadGemv)
            enc.setBuffer(bufXn, offset: 0, index: 0)
            enc.setBuffer(wLMHead, offset: 0, index: 1)
            enc.setBuffer(bufLogits, offset: 0, index: 2)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (v + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if n <= 9 {
            var p = (UInt32(n), UInt32(v), UInt32(d))
            enc.setComputePipelineState(n <= 4 ? pLMHeadRegM4 : pLMHeadRegM9)
            enc.setBuffer(bufXn, offset: 0, index: 0)
            enc.setBuffer(wLMHead, offset: 0, index: 1)
            enc.setBuffer(bufLogits, offset: 0, index: 2)
            enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (v + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if useNAX, let pNAX = pLMHeadNAX {
            enc.setComputePipelineState(pNAX)
            var mOff = 0
            while mOff < n {
                let chunk = min(16, n - mOff)
                var p = (UInt32(chunk), UInt32(v), UInt32(d))
                enc.setBuffer(bufXn, offset: mOff * d * 2, index: 0)
                enc.setBuffer(wLMHead, offset: 0, index: 1)
                enc.setBuffer(bufLogits, offset: mOff * v * 2, index: 2)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (v + 127) / 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                mOff += chunk
            }
        } else {
            enc.setComputePipelineState(pLMHeadGemmM3)
            var mOff = 0
            while mOff < n {
                let chunk = min(16, n - mOff)
                var p = (UInt32(chunk), UInt32(v), UInt32(d))
                enc.setBuffer(bufXn, offset: mOff * d * 2, index: 0)
                enc.setBuffer(wLMHead, offset: 0, index: 1)
                enc.setBuffer(bufLogits, offset: mOff * v * 2, index: 2)
                enc.setBytes(&p, length: MemoryLayout.size(ofValue: p), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: (v + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                mOff += chunk
            }
        }

        // 5. GPU SIMD-parallel Argmax (256 threads + half4 per token!)
        do {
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

    // MARK: - Metal 3.0 Compute Kernels (FP16 GEMV, simdgroup_half8x8 GEMM, SIMD RMSNorm/Attn/Argmax)

    private static let mslSource = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    struct Dim2 { uint N; uint D; };
    struct Dim3 { uint M; uint N; uint K; };
    struct RMSP { uint N; uint D; float eps; };
    struct AttnP { uint N; uint startPos; uint H; uint HD; float scale; };

    kernel void kv_embed_gather_f16(
        device const uint* tokens [[buffer(0)]],
        device const half* embed [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant Dim2& p [[buffer(3)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if ((p.D & 3u) == 0u) {
            uint d4 = p.D >> 2;
            uint total = p.N * d4;
            if (gid >= total) return;
            uint i = gid / d4;
            uint c4 = gid % d4;
            ((device half4*)out)[gid] = ((device const half4*)embed)[tokens[i] * d4 + c4];
        } else {
            uint total = p.N * p.D;
            if (gid >= total) return;
            uint i = gid / p.D;
            uint c = gid % p.D;
            out[gid] = embed[tokens[i] * p.D + c];
        }
    }

    // 256-thread vectorized half4 + simd_sum RMSNorm (1 threadgroup per token)
    kernel void kv_rmsnorm_simd_f16(
        device const half* x [[buffer(0)]],
        device const float* gamma [[buffer(1)]],
        device half* out [[buffer(2)]],
        constant RMSP& p [[buffer(3)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        if (row >= p.N) return;
        uint base = row * p.D;
        float ss = 0.0f;
        if ((p.D & 3u) == 0u) {
            uint d4 = p.D >> 2;
            device const half4* x4 = (device const half4*)(x + base);
            for (uint c = tid; c < d4; c += 256) {
                float4 v = float4(x4[c]);
                ss += dot(v, v);
            }
        } else {
            for (uint c = tid; c < p.D; c += 256) {
                float v = float(x[base + c]);
                ss += v * v;
            }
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

        if ((p.D & 3u) == 0u) {
            uint d4 = p.D >> 2;
            device const half4* x4 = (device const half4*)(x + base);
            device const float4* g4 = (device const float4*)gamma;
            device half4* o4 = (device half4*)(out + base);
            for (uint c = tid; c < d4; c += 256) {
                o4[c] = half4(float4(x4[c]) * r * g4[c]);
            }
        } else {
            for (uint c = tid; c < p.D; c += 256) {
                out[base + c] = half(float(x[base + c]) * r * gamma[c]);
            }
        }
    }

    // SIMD-parallel Causal FlashAttention (1 simdgroup = 32 lanes per (token, head), 4 sg/TG)
    // Reads K, V directly from kCache/vCache (already written by fused QKV projection!).
    kernel void kv_flash_attn_simd_f16(
        device const half* Q [[buffer(0)]],
        device const half* kCache [[buffer(1)]],
        device const half* vCache [[buffer(2)]],
        device half* out [[buffer(3)]],
        constant AttnP& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint idx = tgId * 4 + sgId;
        if (idx >= p.N * p.H) return;
        uint i = idx / p.H;
        uint h = idx % p.H;
        uint D = p.H * p.HD;
        uint pos = p.startPos + i;
        uint qBase = i * D + h * p.HD;
        uint hOff = h * p.HD;

        if (p.HD == 64) {
            // Fast specialized path: 32 lanes x half2 = 64 halfs = 128B full cache line coalesced!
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
            // General path for any HD <= 256 (e.g. HD=16 in unit tests, HD=32, 80, etc.)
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

    // Fused QKV M=1 GEMV writing Q -> outQ, K -> outK (kCache+startPos), V -> outV (vCache+startPos)!
    // 4 rows per simdgroup, 4 simdgroups/TG = 16 rows/TG across 3*D total rows.
    kernel void kv_qkv_gemv_f16(
        device const half* X [[buffer(0)]],
        device const half* WQKV [[buffer(1)]],
        device half* outQ [[buffer(2)]],
        device half* outK [[buffer(3)]],
        device half* outV [[buffer(4)]],
        constant Dim3& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint D = p.N;
        uint totalN = 3 * D;
        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 >= totalN) return;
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
            float vals[4] = { a0, a1, a2, a3 };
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

    // Fused GEMV + Residual Add in-place: Y[r] = half(float(Y[r]) + dot(X, W[r]))
    kernel void kv_gemv_res_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        constant Dim3& p [[buffer(3)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 4;
        if (row0 >= p.N) return;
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
            Y[row0] = half(float(Y[row0]) + a0);
            if (row0 + 1 < p.N) Y[row0 + 1] = half(float(Y[row0 + 1]) + a1);
            if (row0 + 2 < p.N) Y[row0 + 2] = half(float(Y[row0 + 2]) + a2);
            if (row0 + 3 < p.N) Y[row0 + 3] = half(float(Y[row0 + 3]) + a3);
        }
    }

    // Fused W1 + W3 + SwiGLU M=1 GEMV: reads X ONCE, computes 2 pairs of (h1, h3) per sg, writes silu(h1)*h3!
    kernel void kv_gate_up_swiglu_gemv_f16(
        device const half* X [[buffer(0)]],
        device const half* W1 [[buffer(1)]],
        device const half* W3 [[buffer(2)]],
        device half* Y [[buffer(3)]],
        constant Dim3& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 2;
        if (row0 >= p.N) return;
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
            Y[row0] = half((g0 / (1.0f + exp(-g0))) * u0);
            if (row0 + 1 < p.N) Y[row0 + 1] = half((g1 / (1.0f + exp(-g1))) * u1);
        }
    }

    // LM Head M=1 GEMV (2 rows/sg, 4 sg/TG = 8 rows/TG -> 147 GB/s on V=32000!)
    kernel void kv_lmhead_gemv_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        constant Dim3& p [[buffer(3)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]
    ) {
        uint row0 = (tgId * 4 + sgId) * 2;
        if (row0 >= p.N) return;
        uint row1 = min(row0 + 1, p.N - 1);
        uint K = p.K;
        device const half* w0 = W + row0 * K;
        device const half* w1 = W + row1 * K;
        float a0 = 0.0f, a1 = 0.0f;
        uint kVecEnd = K & ~7u;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            float4 x0 = float4(*(device const half4*)(X + k));
            float4 x1 = float4(*(device const half4*)(X + k + 4));
            a0 += dot(x0, float4(*(device const half4*)(w0 + k))) + dot(x1, float4(*(device const half4*)(w0 + k + 4)));
            a1 += dot(x0, float4(*(device const half4*)(w1 + k))) + dot(x1, float4(*(device const half4*)(w1 + k + 4)));
        }
        if (lane == 0) {
            for (uint k = kVecEnd; k < K; k++) {
                float xv = float(X[k]);
                a0 += xv * float(w0[k]); a1 += xv * float(w1[k]);
            }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (lane == 0) {
            Y[row0] = half(a0);
            if (row0 + 1 < p.N) Y[row0 + 1] = half(a1);
        }
    }

    // ==================== M=2..9 PURE-REGISTER MULTI-ROW FP16 GEMM (~145-173 GB/s!) ====================

    template<uint MAX_M>
    inline void kv_qkv_reg_impl(
        device const half* X, device const half* WQKV,
        device half* outQ, device half* outK, device half* outV,
        constant Dim3& p, uint tgId, uint sgId, uint lane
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
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { a0[m] = 0.0f; a1[m] = 0.0f; }

        uint kVecEnd = K & ~7u;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            half4 w0a = *(device const half4*)(w0 + k), w0b = *(device const half4*)(w0 + k + 4);
            half4 w1a = *(device const half4*)(w1 + k), w1b = *(device const half4*)(w1 + k + 4);
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) {
                uint ms = min(m, p.M - 1);
                device const half* xm = X + ms * K + k;
                half4 xa = *(device const half4*)(xm), xb = *(device const half4*)(xm + 4);
                half4 t0 = xa * w0a + xb * w0b;
                half4 t1 = xa * w1a + xb * w1b;
                a0[m] += float(t0.x + t0.y) + float(t0.z + t0.w);
                a1[m] += float(t1.x + t1.y) + float(t1.z + t1.w);
            }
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
            float s0 = simd_sum(a0[m]);
            float s1 = simd_sum(a1[m]);
            if (lane == 0 && m < p.M) {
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

    template<uint MAX_M, bool ADD_RES>
    inline void kv_gemm_reg_impl(
        device const half* X, device const half* W, device half* Y,
        constant Dim3& p, uint tgId, uint sgId, uint lane
    ) {
        uint row0 = (tgId * 4 + sgId) * 2;
        if (row0 >= p.N) return;
        uint row1 = min(row0 + 1, p.N - 1);
        uint K = p.K;
        device const half* w0 = W + row0 * K;
        device const half* w1 = W + row1 * K;
        float a0[MAX_M], a1[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { a0[m] = 0.0f; a1[m] = 0.0f; }

        uint kVecEnd = K & ~7u;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            half4 w0a = *(device const half4*)(w0 + k), w0b = *(device const half4*)(w0 + k + 4);
            half4 w1a = *(device const half4*)(w1 + k), w1b = *(device const half4*)(w1 + k + 4);
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) {
                uint ms = min(m, p.M - 1);
                device const half* xm = X + ms * K + k;
                half4 xa = *(device const half4*)(xm), xb = *(device const half4*)(xm + 4);
                half4 t0 = xa * w0a + xb * w0b;
                half4 t1 = xa * w1a + xb * w1b;
                a0[m] += float(t0.x + t0.y) + float(t0.z + t0.w);
                a1[m] += float(t1.x + t1.y) + float(t1.z + t1.w);
            }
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
            float s0 = simd_sum(a0[m]);
            float s1 = simd_sum(a1[m]);
            if (lane == 0 && m < p.M) {
                uint i0 = m * p.N + row0;
                Y[i0] = ADD_RES ? half(float(Y[i0]) + s0) : half(s0);
                if (row0 + 1 < p.N) {
                    uint i1 = i0 + 1;
                    Y[i1] = ADD_RES ? half(float(Y[i1]) + s1) : half(s1);
                }
            }
        }
    }

    template<uint MAX_M>
    inline void kv_gate_up_swiglu_reg_impl(
        device const half* X, device const half* W1, device const half* W3, device half* Y,
        constant Dim3& p, uint tgId, uint sgId, uint lane
    ) {
        uint row = tgId * 4 + sgId;
        if (row >= p.N) return;
        uint K = p.K;
        device const half* w1 = W1 + row * K;
        device const half* w3 = W3 + row * K;
        float g[MAX_M], u[MAX_M];
        #pragma unroll
        for (uint m = 0; m < MAX_M; m++) { g[m] = 0.0f; u[m] = 0.0f; }

        uint kVecEnd = K & ~7u;
        for (uint k = lane * 8; k < kVecEnd; k += 256) {
            half4 w1a = *(device const half4*)(w1 + k), w1b = *(device const half4*)(w1 + k + 4);
            half4 w3a = *(device const half4*)(w3 + k), w3b = *(device const half4*)(w3 + k + 4);
            #pragma unroll
            for (uint m = 0; m < MAX_M; m++) {
                uint ms = min(m, p.M - 1);
                device const half* xm = X + ms * K + k;
                half4 xa = *(device const half4*)(xm), xb = *(device const half4*)(xm + 4);
                half4 tg = xa * w1a + xb * w1b;
                half4 tu = xa * w3a + xb * w3b;
                g[m] += float(tg.x + tg.y) + float(tg.z + tg.w);
                u[m] += float(tu.x + tu.y) + float(tu.z + tu.w);
            }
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
            float sg = simd_sum(g[m]);
            float su = simd_sum(u[m]);
            if (lane == 0 && m < p.M) {
                Y[m * p.N + row] = half((sg / (1.0f + exp(-sg))) * su);
            }
        }
    }

    kernel void kv_qkv_reg_m4_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]], constant Dim3& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_qkv_reg_impl<4>(X, W, Q, K, V, p, tgId, sgId, lane);
    }
    kernel void kv_qkv_reg_m9_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]], constant Dim3& p [[buffer(5)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_qkv_reg_impl<9>(X, W, Q, K, V, p, tgId, sgId, lane);
    }
    kernel void kv_gemm_res_reg_m4_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], constant Dim3& p [[buffer(3)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gemm_reg_impl<4, true>(X, W, Y, p, tgId, sgId, lane);
    }
    kernel void kv_gemm_res_reg_m9_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], constant Dim3& p [[buffer(3)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gemm_reg_impl<9, true>(X, W, Y, p, tgId, sgId, lane);
    }
    kernel void kv_lmhead_reg_m4_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], constant Dim3& p [[buffer(3)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gemm_reg_impl<4, false>(X, W, Y, p, tgId, sgId, lane);
    }
    kernel void kv_lmhead_reg_m9_f16(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device half* Y [[buffer(2)]], constant Dim3& p [[buffer(3)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gemm_reg_impl<9, false>(X, W, Y, p, tgId, sgId, lane);
    }
    kernel void kv_gate_up_swiglu_reg_m4_f16(device const half* X [[buffer(0)]], device const half* W1 [[buffer(1)]], device const half* W3 [[buffer(2)]], device half* Y [[buffer(3)]], constant Dim3& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gate_up_swiglu_reg_impl<4>(X, W1, W3, Y, p, tgId, sgId, lane);
    }
    kernel void kv_gate_up_swiglu_reg_m9_f16(device const half* X [[buffer(0)]], device const half* W1 [[buffer(1)]], device const half* W3 [[buffer(2)]], device half* Y [[buffer(3)]], constant Dim3& p [[buffer(4)]], uint tgId [[threadgroup_position_in_grid]], uint sgId [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
        kv_gate_up_swiglu_reg_impl<9>(X, W1, W3, Y, p, tgId, sgId, lane);
    }

    // ==================== M=10..16 METAL 3.0 SIMDGROUP_HALF8X8 FALLBACKS ====================

    kernel void kv_qkv_gemm_m3_f16(
        device const half* X [[buffer(0)]],
        device const half* WQKV [[buffer(1)]],
        device half* outQ [[buffer(2)]],
        device half* outK [[buffer(3)]],
        device half* outV [[buffer(4)]],
        constant Dim3& p [[buffer(5)]],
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
                half val = half(sOut[idx]);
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
        constant Dim3& p [[buffer(3)]],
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
        for (uint idx = lane; idx < 256; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlob = sgRowBase + n;
            if (m < p.M && rGlob < p.N) {
                uint outIdx = m * p.N + rGlob;
                Y[outIdx] = half(float(Y[outIdx]) + sOut[idx]);
            }
        }
    }

    kernel void kv_gate_up_swiglu_gemm_m3_f16(
        device const half* X [[buffer(0)]],
        device const half* W1 [[buffer(1)]],
        device const half* W3 [[buffer(2)]],
        device half* Y [[buffer(3)]],
        constant Dim3& p [[buffer(4)]],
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
                float v1 = o1[idx];
                Y[m * p.N + rGlob] = half((v1 / (1.0f + exp(-v1))) * o3[idx]);
            }
        }
    }

    kernel void kv_lmhead_gemm_m3_f16(
        device const half* X [[buffer(0)]],
        device const half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        constant Dim3& p [[buffer(3)]],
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
        for (uint idx = lane; idx < 256; idx += 32) {
            uint m = idx >> 4;
            uint n = idx & 15;
            uint rGlob = sgRowBase + n;
            if (m < p.M && rGlob < p.N) Y[m * p.N + rGlob] = half(sOut[idx]);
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
        uint bestI = 0;

        uint v4 = p.D >> 2;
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
        uint tailStart = v4 << 2;
        if (tid == 0) {
            for (uint v = tailStart; v < p.D; v++) {
                float lv = float(logits[base + v]);
                if (lv > bestV) { bestV = lv; bestI = v; }
            }
        }

        // Simdgroup reduction (deterministic tie-break: smallest index wins on equal value)
        #pragma unroll
        for (uint off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bestV, off);
            uint oi = simd_shuffle_down(bestI, off);
            if (ov > bestV || (ov == bestV && oi < bestI)) {
                bestV = ov; bestI = oi;
            }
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
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov; idx = oi;
                }
            }
            if (lane == 0) argmaxOut[row] = idx;
        }
    }
    """

    // MARK: - Metal 4.1 Hardware NAX FP16 matmul2d Kernels (Apple M6+)

    private static let metal41NAXSource = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;

    struct Dim3 { uint M; uint N; uint K; };

    // Fused QKV projection writing Q -> outQ, K -> kCache+startPos, V -> vCache+startPos directly!
    // Precondition: D % 64 == 0 so every 64-row TG lies cleanly inside Q, K, or V!
    kernel void kv_qkv_nax_f16(
        device half* X [[buffer(0)]],
        device half* WQKV [[buffer(1)]],
        device half* outQ [[buffer(2)]],
        device half* outK [[buffer(3)]],
        device half* outV [[buffer(4)]],
        constant Dim3& p [[buffer(5)]],
        uint tgId [[threadgroup_position_in_grid]]
    ) {
        int M = int(p.M), D = int(p.N), K = int(p.K);
        int nBase = int(tgId) * 64;
        if (nBase >= 3 * D) return;
        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(WQKV, dextents<int32_t, 2>(K, 3 * D));
        device half* dstPtr = (nBase < D) ? outQ : ((nBase < 2 * D) ? outK : outV);
        int dstCol = (nBase < D) ? nBase : ((nBase < 2 * D) ? (nBase - D) : (nBase - 2 * D));
        auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(dstPtr, dextents<int32_t, 2>(D, M));

        constexpr auto desc = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, true);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = A.template slice<dynamic_extent, 16>(0, 0);
        auto mB = B.template slice<dynamic_extent, 64>(0, nBase);
        auto mC = C.template slice<64, 16>(dstCol, 0);
        op.run(mA, mB, mC);
    }

    // Fused Wo/W2 + Residual Add in-place via NAX hardware multiply_accumulate: Y += X @ W^T!
    kernel void kv_gemm_res_nax_f16(
        device half* X [[buffer(0)]],
        device half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        constant Dim3& p [[buffer(3)]],
        uint tgId [[threadgroup_position_in_grid]]
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int nBase = int(tgId) * 64;
        if (nBase >= N) return;
        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
        auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(N, M));
        constexpr auto desc = matmul2d_descriptor(
            16, 64, static_cast<int>(dynamic_extent), false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = A.template slice<dynamic_extent, 16>(0, 0);
        auto mB = B.template slice<dynamic_extent, 64>(0, nBase);
        auto mC = C.template slice<64, 16>(nBase, 0);
        op.run(mA, mB, mC);
    }

    // Fused W1 + W3 + SwiGLU in registers via NAX cooperative_tensor (zero bufH1/bufH3 DRAM traffic!)
    kernel void kv_gate_up_swiglu_nax_f16(
        device half* X [[buffer(0)]],
        device half* W1 [[buffer(1)]],
        device half* W3 [[buffer(2)]],
        device half* Y [[buffer(3)]],
        constant Dim3& p [[buffer(4)]],
        uint tgId [[threadgroup_position_in_grid]],
        uint sgId [[simdgroup_index_in_threadgroup]]
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int nBase = int(tgId * 4 + sgId) * 32;
        if (nBase >= N) return;
        auto A  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B1 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W1, dextents<int32_t, 2>(K, N));
        auto B3 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W3, dextents<int32_t, 2>(K, N));
        constexpr auto desc = matmul2d_descriptor(
            16, 32, static_cast<int>(dynamic_extent), false, true, true,
            matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc, execution_simdgroup> op;
        auto mA  = A.template slice<dynamic_extent, 16>(0, 0);
        auto mB1 = B1.template slice<dynamic_extent, 32>(0, nBase);
        auto mB3 = B3.template slice<dynamic_extent, 32>(0, nBase);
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
                    float v1 = c1[i];
                    Y[mG * N + nG] = half((v1 / (1.0f + exp(-v1))) * c3[i]);
                }
            }
        }
    }

    // LM Head NAX FP16 GEMM (16x128 tile, 4 simdgroups)
    kernel void kv_lmhead_nax_f16(
        device half* X [[buffer(0)]],
        device half* W [[buffer(1)]],
        device half* Y [[buffer(2)]],
        constant Dim3& p [[buffer(3)]],
        uint tgId [[threadgroup_position_in_grid]]
    ) {
        int M = int(p.M), N = int(p.N), K = int(p.K);
        int nBase = int(tgId) * 128;
        if (nBase >= N) return;
        auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
        auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
        auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(N, M));
        constexpr auto desc = matmul2d_descriptor(16, 128, static_cast<int>(dynamic_extent), false, true, true);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = A.template slice<dynamic_extent, 16>(0, 0);
        auto mB = B.template slice<dynamic_extent, 128>(0, nBase);
        auto mC = C.template slice<128, 16>(nBase, 0);
        op.run(mA, mB, mC);
    }
    """
}
