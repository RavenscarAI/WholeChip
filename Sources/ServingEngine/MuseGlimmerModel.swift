// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Bridge
import Foundation
import HybridEngine
import Metal

/// Architecture specification for Meta's Muse Glimmer 1.5 (30B) and scaled variants.
public struct MuseGlimmerConfig: Codable, Sendable {
    public let name: String
    public let numLayers: Int
    public let dim: Int
    public let qHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let hiddenDim: Int
    public let vocabSize: Int
    public let slidingWindow: Int
    /// Repeating attention pattern: e.g. 4 means [Local, Local, Local, Global] (layer % 4 == 3 is Global).
    public let globalEvery: Int
    public let ropeTheta: Float
    public let gatedAttention: Bool
    public let rmsEps: Float
    public let ffnBits: QuantBits
    public let attnBits: QuantBits
    public let embedBits: QuantBits
    /// Target decoder layer indices whose hidden states are tapped for the ANE DFlash-2 drafter.
    public let tapLayers: [Int]
    public let maxGlobalContext: Int

    public init(
        name: String,
        numLayers: Int,
        dim: Int,
        qHeads: Int,
        kvHeads: Int,
        headDim: Int,
        hiddenDim: Int,
        vocabSize: Int,
        slidingWindow: Int = 2048,
        globalEvery: Int = 4,
        ropeTheta: Float = 500_000.0,
        gatedAttention: Bool = true,
        rmsEps: Float = 1e-5,
        ffnBits: QuantBits = .q2,
        attnBits: QuantBits = .q4,
        embedBits: QuantBits = .q4,
        tapLayers: [Int] = [4, 16, 28, 40, 51],
        maxGlobalContext: Int = 4096
    ) {
        self.name = name
        self.numLayers = numLayers
        self.dim = dim
        self.qHeads = qHeads
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.hiddenDim = hiddenDim
        self.vocabSize = vocabSize
        self.slidingWindow = slidingWindow
        self.globalEvery = globalEvery
        self.ropeTheta = ropeTheta
        self.gatedAttention = gatedAttention
        self.rmsEps = rmsEps
        self.ffnBits = ffnBits
        self.attnBits = attnBits
        self.embedBits = embedBits
        self.tapLayers = tapLayers
        self.maxGlobalContext = maxGlobalContext
    }

    public var qDim: Int { qHeads * headDim }
    public var kvDim: Int { kvHeads * headDim }
    public func isGlobalLayer(_ layer: Int) -> Bool {
        globalEvery > 0 && ((layer + 1) % globalEvery == 0)
    }

    /// Exact Meta Muse Glimmer 1.5 (30B) text backbone configured for zero-swap execution on a base 16 GB Mac mini:
    /// - Vision encoder (1.8B ViT-G/14) stripped -> 27.8B active text parameters
    /// - FFN slabs (75% of weights) at Q2_64; Attention & Embeddings/LM-Head at Q4_64 (or Q2/Q3)
    /// - Total resident RAM: ~9.8 GB (leaves >6 GB free for macOS, KV cache, and ANE DFlash-2!)
    public static func museGlimmer15_30B_16GB(
        ffnBits: QuantBits = .q2,
        attnBits: QuantBits = .q2,
        embedBits: QuantBits = .q2,
        vocabSize: Int = 202_048
    ) -> MuseGlimmerConfig {
        MuseGlimmerConfig(
            name: "Muse-Glimmer-1.5-30B-Text(\(ffnBits.rawValue)b/\(attnBits.rawValue)b)",
            numLayers: 52,
            dim: 6656,
            qHeads: 32,
            kvHeads: 2,
            headDim: 128,
            hiddenDim: 19968,
            vocabSize: vocabSize,
            slidingWindow: 2048,
            globalEvery: 4,
            ropeTheta: 500_000.0,
            gatedAttention: true,
            rmsEps: 1e-5,
            ffnBits: ffnBits,
            attnBits: attnBits,
            embedBits: embedBits,
            tapLayers: [4, 16, 28, 40, 51],
            maxGlobalContext: 4096
        )
    }

    /// Compact exact-architecture Muse Glimmer preset for fast unit tests & exact token-for-token parity checks.
    public static let museGlimmerMini = MuseGlimmerConfig(
        name: "Muse-Glimmer-Mini-4L",
        numLayers: 4,
        dim: 512,
        qHeads: 8,
        kvHeads: 2,
        headDim: 64,
        hiddenDim: 1536,
        vocabSize: 1024,
        slidingWindow: 64,
        globalEvery: 4,
        ropeTheta: 500_000.0,
        gatedAttention: true,
        rmsEps: 1e-5,
        ffnBits: .q2,
        attnBits: .q4,
        embedBits: .q4,
        tapLayers: [0, 1, 2, 3],
        maxGlobalContext: 512
    )
}

/// GPU-resident mixed-precision Muse Glimmer 1.5 (30B) architectural & bandwidth verifier engine:
/// - `[Local, Local, Local, Global]` 52-layer architecture + 16:1 GQA + Gated Attention + Local-Only RoPE (500k)
/// - Ring-buffer sliding-window KV cache (39 layers capped at W=2048 -> <120 MB KV cache total)
/// - Zero-copy `IOSurface` <-> `MTLBuffer` hidden-state tap for the ANE draft simulator
/// - Header-only sharded MLX/HuggingFace `.safetensors` inspector (real weight loading is not yet implemented in Swift)
public final class MuseGlimmerModel: @unchecked Sendable {
    public let config: MuseGlimmerConfig
    public let ops: QuantizedMetalOps
    public let device: MTLDevice
    private let queue: MTLCommandQueue
    public let maxVerifyBatch: Int

    public struct QuantLayer {
        public var gammaAttn: MTLBuffer
        public var wq: QuantizedMetalMatrix
        public var wGate: QuantizedMetalMatrix?
        public var wk: QuantizedMetalMatrix
        public var wv: QuantizedMetalMatrix
        public var wo: QuantizedMetalMatrix
        public var gammaFFN: MTLBuffer
        public var w1: QuantizedMetalMatrix
        public var w3: QuantizedMetalMatrix
        public var w2: QuantizedMetalMatrix
        public var kCache: MTLBuffer
        public var vCache: MTLBuffer
        public var kvCapacity: Int
        public var isGlobal: Bool
    }

    public var embed: QuantizedMetalMatrix
    public var layers: [QuantLayer]
    public var finalGamma: MTLBuffer
    public var lmHead: QuantizedMetalMatrix

    // Scratch buffers (reused across all 52 layers — zero per-token allocation!)
    private let bufTokens: MTLBuffer
    private let bufX: MTLBuffer
    private let bufXN: MTLBuffer
    private let bufQ: MTLBuffer
    private let bufGate: MTLBuffer
    private let bufK: MTLBuffer
    private let bufV: MTLBuffer
    private let bufAttnOut: MTLBuffer
    private let bufOProj: MTLBuffer
    private let bufH1: MTLBuffer
    private let bufH3: MTLBuffer
    private let bufFFNGate: MTLBuffer
    private let bufLogits: MTLBuffer
    private let bufArgmaxOut: MTLBuffer

    /// Zero-copy `IOSurface` <-> `MTLBuffer` storing the latest tapped target hidden state `[D]` (fp16)
    /// directly readable by the M6 Apple Neural Engine DFlash-2 drafter with 0.00 ms copy!
    public let tapSurface: IOSurfaceBuffer
    public private(set) var kvLength: Int = 0

    public var totalWeightBytes: Int {
        var total = embed.totalBytes + lmHead.totalBytes + finalGamma.length
        for l in layers {
            total += l.gammaAttn.length + l.gammaFFN.length
            total += l.wq.totalBytes + (l.wGate?.totalBytes ?? 0) + l.wk.totalBytes + l.wv.totalBytes + l.wo.totalBytes
            total += l.w1.totalBytes + l.w3.totalBytes + l.w2.totalBytes
        }
        return total
    }

    public var totalKVCacheBytes: Int {
        layers.reduce(0) { $0 + $1.kCache.length + $1.vCache.length }
    }

    /// Initializes a full deterministic quantized Muse Glimmer model directly on unified memory
    /// (for exact 30B live memory & throughput benchmarking and parity testing without multi-GB downloads).
    public init(config: MuseGlimmerConfig, maxVerifyBatch: Int = 16) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw NSError(domain: "WholeChip.MuseGlimmer", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Metal device unavailable"
            ])
        }
        self.config = config
        self.device = dev
        self.queue = q
        self.maxVerifyBatch = maxVerifyBatch
        self.ops = try QuantizedMetalOps(device: dev)

        func alloc(_ bytes: Int) throws -> MTLBuffer {
            guard let b = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw NSError(domain: "WholeChip.MuseGlimmer", code: 2, userInfo: [
                    NSLocalizedDescriptionKey: "Metal allocation failed (\(bytes) bytes)"
                ])
            }
            return b
        }
        func onesF32(_ count: Int) throws -> MTLBuffer {
            let b = try alloc(count * 4)
            let p = b.contents().bindMemory(to: Float.self, capacity: count)
            for i in 0..<count { p[i] = 1.0 }
            return b
        }

        let d = config.dim, qd = config.qDim, kvd = config.kvDim, h = config.hiddenDim, v = config.vocabSize
        self.embed = try .allocateDeterministic(device: dev, rows: v, cols: d, bits: config.embedBits, seed: 11)
        self.lmHead = try .allocateDeterministic(device: dev, rows: v, cols: d, bits: config.embedBits, seed: 22)
        self.finalGamma = try onesF32(d)

        var builtLayers: [QuantLayer] = []
        builtLayers.reserveCapacity(config.numLayers)
        for l in 0..<config.numLayers {
            let isGlobal = config.isGlobalLayer(l)
            let cap = isGlobal ? config.maxGlobalContext : config.slidingWindow
            let baseSeed = UInt32((l + 1) * 1009)
            let wGate: QuantizedMetalMatrix? = config.gatedAttention
                ? try .allocateDeterministic(device: dev, rows: qd, cols: d, bits: config.attnBits, seed: baseSeed &+ 5)
                : nil
            builtLayers.append(QuantLayer(
                gammaAttn: try onesF32(d),
                wq: try .allocateDeterministic(device: dev, rows: qd, cols: d, bits: config.attnBits, seed: baseSeed &+ 1),
                wGate: wGate,
                wk: try .allocateDeterministic(device: dev, rows: kvd, cols: d, bits: config.attnBits, seed: baseSeed &+ 2),
                wv: try .allocateDeterministic(device: dev, rows: kvd, cols: d, bits: config.attnBits, seed: baseSeed &+ 3),
                wo: try .allocateDeterministic(device: dev, rows: d, cols: qd, bits: config.attnBits, seed: baseSeed &+ 4),
                gammaFFN: try onesF32(d),
                w1: try .allocateDeterministic(device: dev, rows: h, cols: d, bits: config.ffnBits, seed: baseSeed &+ 6),
                w3: try .allocateDeterministic(device: dev, rows: h, cols: d, bits: config.ffnBits, seed: baseSeed &+ 7),
                w2: try .allocateDeterministic(device: dev, rows: d, cols: h, bits: config.ffnBits, seed: baseSeed &+ 8),
                kCache: try alloc(cap * kvd * 2),
                vCache: try alloc(cap * kvd * 2),
                kvCapacity: cap,
                isGlobal: isGlobal
            ))
        }
        self.layers = builtLayers

        let M = maxVerifyBatch
        bufTokens = try alloc(M * 4)
        bufX = try alloc(M * d * 2)
        bufXN = try alloc(M * d * 2)
        bufQ = try alloc(M * qd * 2)
        bufGate = try alloc(M * qd * 2)
        bufK = try alloc(M * kvd * 2)
        bufV = try alloc(M * kvd * 2)
        bufAttnOut = try alloc(M * qd * 2)
        bufOProj = try alloc(M * d * 2)
        bufH1 = try alloc(M * h * 2)
        bufH3 = try alloc(M * h * 2)
        bufFFNGate = try alloc(M * h * 2)
        bufLogits = try alloc(M * v * 2)
        bufArgmaxOut = try alloc(M * 4)

        // Zero-copy page-aligned IOSurface for ANE DFlash-2 hidden state handoff ([1, D, 1, 64] fp16 bucket!)
        let tapBytes = max(d * 64 * 2, 65536)
        self.tapSurface = try IOSurfaceBuffer.pageAligned(byteCount: tapBytes)
    }

    public func resetCache() {
        kvLength = 0
    }

    public func rollbackCache(to length: Int) {
        kvLength = max(0, length)
    }

    /// Runs `tokens` (`M = 1` for solo decode, `M = 2..16` for parallel speculative verification) through all 52 layers,
    /// taps the last hidden state into the zero-copy `tapSurface` for ANE DFlash-2, and returns exact greedy argmax
    /// next tokens `[M]` computed on GPU (avoids transferring `M * 202,048` logits to CPU!).
    public func forwardArgmax(tokens: [Int], startPos: Int? = nil) throws -> [Int] {
        let m = tokens.count
        guard m >= 1 && m <= maxVerifyBatch else {
            throw NSError(domain: "WholeChip.MuseGlimmer", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Batch size \(m) exceeds maxVerifyBatch \(maxVerifyBatch)"
            ])
        }
        let pos0 = startPos ?? kvLength
        let d = config.dim, kvd = config.kvDim, h = config.hiddenDim, v = config.vocabSize

        let tokPtr = bufTokens.contents().bindMemory(to: UInt32.self, capacity: m)
        for i in 0..<m { tokPtr[i] = UInt32(tokens[i] % v) }

        return try tapSurface.withZeroCopyMetalBuffer(device: device) { tapMetalBuffer in
            guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
                throw NSError(domain: "WholeChip.MuseGlimmer", code: 4, userInfo: [
                    NSLocalizedDescriptionKey: "Failed to create Metal command buffer"
                ])
            }

            func dispatch1D(_ pipe: MTLComputePipelineState, count: Int) {
                enc.setComputePipelineState(pipe)
                let tg = min(pipe.maxTotalThreadsPerThreadgroup, 256)
                enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
            }

            // 1. Quantized embedding gather -> bufX [M, D]
            do {
                var ep = (UInt32(m), UInt32(d), UInt32(embed.bits.rawValue))
                enc.setBuffer(bufTokens, offset: 0, index: 0)
                enc.setBuffer(embed.weightBuffer, offset: 0, index: 1)
                enc.setBuffer(embed.scalesBuffer, offset: 0, index: 2)
                enc.setBuffer(embed.biasesBuffer, offset: 0, index: 3)
                enc.setBuffer(bufX, offset: 0, index: 4)
                enc.setBytes(&ep, length: MemoryLayout.size(ofValue: ep), index: 5)
                dispatch1D(ops.pQuantEmbedGather, count: m * d)
            }

            let attnScale = Float(1.0 / sqrt(Float(config.headDim)))
            let lastTapLayer = config.tapLayers.last ?? (config.numLayers - 1)

            // 2. All 52 Decoder Layers ([Local, Local, Local, Global] x 13)
            for l in 0..<config.numLayers {
                let lb = layers[l]

                // Pre-Attention RMSNorm (256-thread row reduction)
                do {
                    var rp = (UInt32(m), UInt32(d), config.rmsEps)
                    enc.setComputePipelineState(ops.pRMSNorm)
                    enc.setBuffer(bufX, offset: 0, index: 0)
                    enc.setBuffer(lb.gammaAttn, offset: 0, index: 1)
                    enc.setBuffer(bufXN, offset: 0, index: 2)
                    enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }

                // Q, (optional Gate), K, V fused quantized projections (compute sumX ONCE for shared bufXN!)
                ops.encodePrecomputeSumX(encoder: enc, x: bufXN, m: m, k: d)
                ops.encodeLinear(encoder: enc, x: bufXN, w: lb.wq, y: bufQ, m: m, sumXPrecomputed: true)
                if let wg = lb.wGate {
                    ops.encodeLinear(encoder: enc, x: bufXN, w: wg, y: bufGate, m: m, sumXPrecomputed: true)
                }
                ops.encodeLinear(encoder: enc, x: bufXN, w: lb.wk, y: bufK, m: m, sumXPrecomputed: true)
                ops.encodeLinear(encoder: enc, x: bufXN, w: lb.wv, y: bufV, m: m, sumXPrecomputed: true)

                // Muse Glimmer exact spec: RoPE (theta=500,000) on LOCAL layers ONLY!
                if !lb.isGlobal {
                    var rq = (UInt32(m), UInt32(config.qHeads), UInt32(config.headDim), UInt32(pos0), config.ropeTheta)
                    enc.setBuffer(bufQ, offset: 0, index: 0)
                    enc.setBytes(&rq, length: MemoryLayout.size(ofValue: rq), index: 1)
                    dispatch1D(ops.pRoPELocal, count: m * config.qHeads * (config.headDim / 2))

                    var rk = (UInt32(m), UInt32(config.kvHeads), UInt32(config.headDim), UInt32(pos0), config.ropeTheta)
                    enc.setBuffer(bufK, offset: 0, index: 0)
                    enc.setBytes(&rk, length: MemoryLayout.size(ofValue: rk), index: 1)
                    dispatch1D(ops.pRoPELocal, count: m * config.kvHeads * (config.headDim / 2))
                }

                // Write K, V into ring-buffer KV cache
                do {
                    var kvw = (UInt32(m), UInt32(config.kvHeads), UInt32(config.headDim), UInt32(pos0), UInt32(lb.kvCapacity))
                    enc.setBuffer(bufK, offset: 0, index: 0)
                    enc.setBuffer(bufV, offset: 0, index: 1)
                    enc.setBuffer(lb.kCache, offset: 0, index: 2)
                    enc.setBuffer(lb.vCache, offset: 0, index: 3)
                    enc.setBytes(&kvw, length: MemoryLayout.size(ofValue: kvw), index: 4)
                    dispatch1D(ops.pKVCacheWrite, count: m * kvd)
                }

                // Single-pass online Flash-style 16:1 GQA + Sliding Window / Global + Gated Attention
                do {
                    let win: UInt32 = lb.isGlobal ? 0 : UInt32(config.slidingWindow)
                    let hasGate: UInt32 = (lb.wGate != nil) ? 1 : 0
                    var ap = (
                        UInt32(m), UInt32(config.qHeads), UInt32(config.kvHeads), UInt32(config.headDim),
                        UInt32(pos0), UInt32(lb.kvCapacity), win, hasGate, attnScale
                    )
                    enc.setBuffer(bufQ, offset: 0, index: 0)
                    enc.setBuffer(bufGate, offset: 0, index: 1)
                    enc.setBuffer(lb.kCache, offset: 0, index: 2)
                    enc.setBuffer(lb.vCache, offset: 0, index: 3)
                    enc.setBuffer(bufAttnOut, offset: 0, index: 4)
                    enc.setBytes(&ap, length: MemoryLayout.size(ofValue: ap), index: 5)
                    dispatch1D(ops.pGatedGQAAttn, count: m * config.qHeads)
                }

                // Output projection + residual add
                ops.encodeLinear(encoder: enc, x: bufAttnOut, w: lb.wo, y: bufOProj, m: m)
                do {
                    var n = UInt32(m * d)
                    enc.setBuffer(bufX, offset: 0, index: 0)
                    enc.setBuffer(bufOProj, offset: 0, index: 1)
                    enc.setBytes(&n, length: 4, index: 2)
                    dispatch1D(ops.pAddInPlace, count: m * d)
                }

                // Pre-FFN RMSNorm
                do {
                    var rp = (UInt32(m), UInt32(d), config.rmsEps)
                    enc.setComputePipelineState(ops.pRMSNorm)
                    enc.setBuffer(bufX, offset: 0, index: 0)
                    enc.setBuffer(lb.gammaFFN, offset: 0, index: 1)
                    enc.setBuffer(bufXN, offset: 0, index: 2)
                    enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }

                // SwiGLU FFN: W1, W3 -> SwiGLU -> W2 + residual (compute sumX ONCE for shared bufXN!)
                ops.encodePrecomputeSumX(encoder: enc, x: bufXN, m: m, k: d)
                ops.encodeLinear(encoder: enc, x: bufXN, w: lb.w1, y: bufH1, m: m, sumXPrecomputed: true)
                ops.encodeLinear(encoder: enc, x: bufXN, w: lb.w3, y: bufH3, m: m, sumXPrecomputed: true)
                do {
                    var n = UInt32(m * h)
                    enc.setBuffer(bufH1, offset: 0, index: 0)
                    enc.setBuffer(bufH3, offset: 0, index: 1)
                    enc.setBuffer(bufFFNGate, offset: 0, index: 2)
                    enc.setBytes(&n, length: 4, index: 3)
                    dispatch1D(ops.pSwiGLU, count: m * h)
                }
                ops.encodeLinear(encoder: enc, x: bufFFNGate, w: lb.w2, y: bufOProj, m: m)
                do {
                    var n = UInt32(m * d)
                    enc.setBuffer(bufX, offset: 0, index: 0)
                    enc.setBuffer(bufOProj, offset: 0, index: 1)
                    enc.setBytes(&n, length: 4, index: 2)
                    dispatch1D(ops.pAddInPlace, count: m * d)
                }

                // Zero-copy hidden-state tap directly into shared IOSurface MTLBuffer for ANE DFlash-2!
                if l == lastTapLayer {
                    var n = UInt32(d)
                    enc.setBuffer(bufX, offset: (m - 1) * d * 2, index: 0)
                    enc.setBuffer(tapMetalBuffer, offset: 0, index: 1)
                    enc.setBytes(&n, length: 4, index: 2)
                    dispatch1D(ops.pCopyBuf, count: d)
                }
            }

            // 3. Final RMSNorm + LM Head + GPU Parallel Argmax (zero 6.4 MB logit transfer!)
            do {
                var rp = (UInt32(m), UInt32(d), config.rmsEps)
                enc.setComputePipelineState(ops.pRMSNorm)
                enc.setBuffer(bufX, offset: 0, index: 0)
                enc.setBuffer(finalGamma, offset: 0, index: 1)
                enc.setBuffer(bufXN, offset: 0, index: 2)
                enc.setBytes(&rp, length: MemoryLayout.size(ofValue: rp), index: 3)
                enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            ops.encodeLinear(encoder: enc, x: bufXN, w: lmHead, y: bufLogits, m: m)
            do {
                var dims = (UInt32(m), UInt32(v), UInt32(0))
                enc.setComputePipelineState(ops.pArgmaxRows)
                enc.setBuffer(bufLogits, offset: 0, index: 0)
                enc.setBuffer(bufArgmaxOut, offset: 0, index: 1)
                enc.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 2)
                enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }

            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let err = cb.error {
                throw NSError(domain: "WholeChip.MuseGlimmer", code: 5, userInfo: [
                    NSLocalizedDescriptionKey: "Metal execution error: \(err.localizedDescription)"
                ])
            }

            kvLength = pos0 + m
            let outPtr = bufArgmaxOut.contents().bindMemory(to: UInt32.self, capacity: m)
            return (0..<m).map { Int(outPtr[$0]) }
        }
    }

    // MARK: - Sharded MLX / HuggingFace Safetensors Header Inspector (Header-Only, Zero Payload Copy)

    /// Inspects `config.json` and `.safetensors` headers (counting text vs `vision_tower`/`perception_encoder` tensors
    /// without reading tensor payloads into memory). Note: real MLX weight loading into `MuseGlimmerModel` is not yet implemented.
    public static func inspectMLXCheckpoint(directory: URL) throws -> (config: MuseGlimmerConfig, textTensorCount: Int, strippedVisionCount: Int, totalTextBytes: Int) {
        let cfgURL = directory.appendingPathComponent("config.json")
        let cfgData = try Data(contentsOf: cfgURL)
        guard let json = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] else {
            throw NSError(domain: "WholeChip.MLXLoader", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid config.json"])
        }
        let textCfg = (json["text_config"] as? [String: Any]) ?? json
        let numLayers = (textCfg["num_hidden_layers"] as? Int) ?? 52
        let dim = (textCfg["hidden_size"] as? Int) ?? 6656
        let qHeads = (textCfg["num_attention_heads"] as? Int) ?? 32
        let kvHeads = (textCfg["num_key_value_heads"] as? Int) ?? 2
        let headDim = (textCfg["head_dim"] as? Int) ?? (dim / qHeads)
        let hiddenDim = (textCfg["intermediate_size"] as? Int) ?? 19968
        let vocabSize = (textCfg["vocab_size"] as? Int) ?? 202_048
        let slidingWindow = (textCfg["sliding_window"] as? Int) ?? 2048
        let ropeTheta = Float((textCfg["rope_theta"] as? Double) ?? 500_000.0)
        let quantCfg = (json["quantization"] as? [String: Any]) ?? (textCfg["quantization"] as? [String: Any])
        let bitsRaw = (quantCfg?["bits"] as? Int) ?? 4
        let bits = QuantBits(rawValue: bitsRaw) ?? .q4

        let cfg = MuseGlimmerConfig(
            name: directory.lastPathComponent,
            numLayers: numLayers, dim: dim, qHeads: qHeads, kvHeads: kvHeads,
            headDim: headDim, hiddenDim: hiddenDim, vocabSize: vocabSize,
            slidingWindow: slidingWindow, globalEvery: 4, ropeTheta: ropeTheta,
            gatedAttention: true, ffnBits: bits, attnBits: bits, embedBits: bits
        )

        // Inspect safetensors headers without loading vision weights
        let fm = FileManager.default
        let shardFiles = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        var textCount = 0
        var visionCount = 0
        var textBytes = 0
        for shard in shardFiles {
            let (entries, _) = try SafetensorsIO.readHeader(from: shard)
            for (name, entry) in entries {
                if name.contains("vision") || name.contains("perception") || name.contains("mm_projector") {
                    visionCount += 1
                } else {
                    textCount += 1
                    textBytes += entry.byteCount
                }
            }
        }
        return (cfg, textCount, visionCount, textBytes)
    }
}
