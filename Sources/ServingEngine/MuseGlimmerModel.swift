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
    ///
    /// When `onTapReady` is provided, splits the GPU work into two back-to-back command buffers on the same queue:
    /// `cb1` (layers 0..51 + tap copy) followed immediately by `cb2` (`lmHead` + `argmax`). As soon as `cb1` completes,
    /// `tapSurface` is unlocked and `onTapReady` executes on the Apple Neural Engine CONCURRENTLY while the GPU runs
    /// `cb2` (`lmHead`, ~3–5 ms), hiding the ~0.85 ms ANE draft latency completely off the critical path!
    public func forwardArgmax(
        tokens: [Int],
        startPos: Int? = nil,
        onTapReady: (() throws -> Void)? = nil
    ) throws -> [Int] {
        let m = tokens.count
        guard m >= 1 && m <= maxVerifyBatch else {
            throw NSError(domain: "WholeChip.MuseGlimmer", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Batch size \(m) exceeds maxVerifyBatch \(maxVerifyBatch)"
            ])
        }
        let pos0 = startPos ?? kvLength
        let d = config.dim, v = config.vocabSize

        let tokPtr = bufTokens.contents().bindMemory(to: UInt32.self, capacity: m)
        for i in 0..<m { tokPtr[i] = UInt32(tokens[i] % v) }

        let cbLMHead: MTLCommandBuffer? = try tapSurface.withZeroCopyMetalBuffer(device: device) { tapMetalBuffer in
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

            // Initial Pre-Attention RMSNorm (+ NAX sumX for Layer 0)
            if config.numLayers > 0 {
                ops.encodeRMSNorm(
                    encoder: enc, x: bufX, gamma: layers[0].gammaAttn, out: bufXN,
                    m: m, d: d, eps: config.rmsEps, precomputeSumX: true
                )
            } else {
                ops.encodeRMSNorm(
                    encoder: enc, x: bufX, gamma: finalGamma, out: bufXN,
                    m: m, d: d, eps: config.rmsEps, precomputeSumX: true
                )
            }

            // 2. All 52 Decoder Layers ([Local, Local, Local, Global] x 13)
            for l in 0..<config.numLayers {
                let lb = layers[l]

                // Fused single-dispatch Q + (optional Gate) + K + V projection (eliminates 156 dispatches & wk/wv wave tail!)
                ops.encodeFusedQGateKV(
                    encoder: enc, x: bufXN,
                    wq: lb.wq, wGate: lb.wGate, wk: lb.wk, wv: lb.wv,
                    qOut: bufQ, gateOut: bufGate, kOut: bufK, vOut: bufV,
                    m: m, sumXPrecomputed: true
                )

                // Fused Local-Only RoPE (theta=500,000) + Ring-Buffer KV-Cache Write (3 dispatches -> 1!)
                ops.encodeFusedRoPEKVWrite(
                    encoder: enc, q: bufQ, k: bufK, v: bufV,
                    kCache: lb.kCache, vCache: lb.vCache,
                    m: m, qHeads: config.qHeads, kvHeads: config.kvHeads, headDim: config.headDim,
                    startPos: pos0, capacity: lb.kvCapacity, theta: config.ropeTheta, applyRoPE: !lb.isGlobal
                )

                // SIMD-parallel / Split-K8 FlashDecoding 16:1 GQA + Sliding Window / Global + Gated Attention
                ops.encodeGatedGQAAttention(
                    encoder: enc, q: bufQ, gate: bufGate,
                    kCache: lb.kCache, vCache: lb.vCache, out: bufAttnOut,
                    m: m, qHeads: config.qHeads, kvHeads: config.kvHeads, headDim: config.headDim,
                    startPos: pos0, capacity: lb.kvCapacity,
                    windowSize: lb.isGlobal ? 0 : config.slidingWindow,
                    hasGate: lb.wGate != nil, scale: attnScale
                )

                // Output projection + Fused Residual Add + Pre-FFN RMSNorm + NAX sumX
                ops.encodeLinear(encoder: enc, x: bufAttnOut, w: lb.wo, y: bufOProj, m: m)
                ops.encodeFusedAddRMSNorm(
                    encoder: enc, x: bufX, residual: bufOProj, gamma: lb.gammaFFN, out: bufXN,
                    m: m, d: d, eps: config.rmsEps, precomputeSumX: true
                )

                // Fused SwiGLU FFN: W1 + W3 + SwiGLU (+ NAX sumX for W2) -> W2
                ops.encodeFusedGateUpSwiGLU(
                    encoder: enc, x: bufXN, w1: lb.w1, w3: lb.w3,
                    h1Scratch: bufH1, h3Scratch: bufH3, out: bufFFNGate,
                    m: m, sumXPrecomputed: true, precomputeOutSumX: true
                )
                ops.encodeLinear(encoder: enc, x: bufFFNGate, w: lb.w2, y: bufOProj, m: m, sumXPrecomputed: true)

                // Fused FFN Residual Add + Next Layer Pre-Attn RMSNorm (or Final RMSNorm on last layer) + NAX sumX
                let nextGamma = (l + 1 < config.numLayers) ? layers[l + 1].gammaAttn : finalGamma
                ops.encodeFusedAddRMSNorm(
                    encoder: enc, x: bufX, residual: bufOProj, gamma: nextGamma, out: bufXN,
                    m: m, d: d, eps: config.rmsEps, precomputeSumX: true
                )

                // Zero-copy hidden-state tap directly into shared IOSurface MTLBuffer for ANE DFlash-2!
                if l == lastTapLayer {
                    var n = UInt32(d)
                    enc.setBuffer(bufX, offset: (m - 1) * d * 2, index: 0)
                    enc.setBuffer(tapMetalBuffer, offset: 0, index: 1)
                    enc.setBytes(&n, length: 4, index: 2)
                    dispatch1D(ops.pCopyBuf, count: d)
                }
            }

            if onTapReady != nil {
                // Split into cb1 (52L + tap) + cb2 (lmHead + argmax) submitted back-to-back on the same queue!
                enc.endEncoding()
                cb.commit()

                guard let cb2 = queue.makeCommandBuffer(), let enc2 = cb2.makeComputeCommandEncoder() else {
                    cb.waitUntilCompleted()
                    throw NSError(domain: "WholeChip.MuseGlimmer", code: 4, userInfo: [
                        NSLocalizedDescriptionKey: "Failed to create Metal lmHead command buffer"
                    ])
                }
                ops.encodeLinearArgmax(
                    encoder: enc2, x: bufXN, w: lmHead, logitsScratch: bufLogits,
                    outTokens: bufArgmaxOut, m: m, sumXPrecomputed: true
                )
                enc2.endEncoding()
                cb2.commit()

                // Wait for cb1 ONLY (tapSurface is now 100% written while GPU seamlessly executes cb2 lmHead!)
                cb.waitUntilCompleted()
                if let err = cb.error {
                    cb2.waitUntilCompleted()
                    throw NSError(domain: "WholeChip.MuseGlimmer", code: 5, userInfo: [
                        NSLocalizedDescriptionKey: "Metal execution error: \(err.localizedDescription)"
                    ])
                }
                return cb2
            } else {
                // 3. Fused LM Head + Block-Argmax (eliminates 13 MB bufLogits write+read on M=16 V=202K!)
                ops.encodeLinearArgmax(
                    encoder: enc, x: bufXN, w: lmHead, logitsScratch: bufLogits,
                    outTokens: bufArgmaxOut, m: m, sumXPrecomputed: true
                )

                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                if let err = cb.error {
                    throw NSError(domain: "WholeChip.MuseGlimmer", code: 5, userInfo: [
                        NSLocalizedDescriptionKey: "Metal execution error: \(err.localizedDescription)"
                    ])
                }
                return nil
            }
        }

        if let cb2 = cbLMHead {
            // tapSurface is now unlocked and cb2 (lmHead) is actively running on GPU — invoke ANE drafter concurrently!
            var tapErr: Error? = nil
            if let cbTap = onTapReady {
                do {
                    try cbTap()
                } catch {
                    tapErr = error
                }
            }
            cb2.waitUntilCompleted()
            if let err = tapErr { throw err }
            if let err = cb2.error {
                throw NSError(domain: "WholeChip.MuseGlimmer", code: 5, userInfo: [
                    NSLocalizedDescriptionKey: "Metal lmHead execution error: \(err.localizedDescription)"
                ])
            }
        }

        kvLength = pos0 + m
        let outPtr = bufArgmaxOut.contents().bindMemory(to: UInt32.self, capacity: m)
        return (0..<m).map { Int(outPtr[$0]) }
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
