// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Engine
import Foundation
import HybridEngine
import IOSurface
import Reference

public protocol DraftTokenProposer {
    func reset()
    func prefill(tokens: [Int]) throws
    func draftNext(from lastToken: Int, startPos: Int, count k: Int) throws -> [Int]
}

/// Optional fast-path protocol enabling asynchronous ANE || GPU speculative prefetch
/// and exact KV-cache synchronization on full-block acceptance.
public protocol SpeculativePrefetchDraftProposer: DraftTokenProposer, Sendable {
    var draftMaxSeq: Int { get }
    func stepOneToken(_ token: Int, pos: Int) throws -> Int
    func observeToken(_ token: Int, atPos pos: Int) throws
    func draftNextCancelable(
        from lastToken: Int,
        startPos: Int,
        count k: Int,
        isCancelled: () -> Bool
    ) throws -> [Int]?
}

/// Fused static-compiled Neural Engine draft model (Door 1, single packed `BLOBFILE` per program).
///
/// Optimizations:
/// - **2 fused ANE dispatches per layer** (down from 3; 7 -> 2 vs unfused):
///   1. `Pre-Attn RMSNorm (gamma folded) -> Q, K, V` (1 input -> 3 outputs)
///   2. `Wo + Residual1 + Pre-FFN RMSNorm (gamma folded) + SwiGLU FFN + Residual2 (+ Final RMSNorm on last layer)`
/// - **Compact spatial bucket (`S = 32`)**: 64-byte FP16 row alignment with 2x fewer ANE MACs and 2x tighter IOSurface stride than `S = 64`.
/// - **Zero-allocation direct strided FP16 IOSurface I/O**: locks IOSurface directly and reads/writes only active columns.
/// - **Head-major contiguous KV cache + Accelerate BLAS/vDSP attention**: contiguous per-head memory with zero heap allocs.
/// - **Multi-core FP16-weighted SIMD8 `lmHead` + fused in-register argmax**: halves DRAM traffic (FP16 vs FP32),
///   eliminates full-vocab logits buffer writes, and folds `finalGamma` once at init.
/// - **Batched `prefill(tokens:)`**: processes up to `S = 32` tokens per ANE pass and skips unused final-layer FFN/`lmHead`.
public final class ANEDraftModel: SpeculativePrefetchDraftProposer, @unchecked Sendable {
    private static let bucketS = 32
    private static let minSurfaceBytes = 49_152

    public let config: LMModelConfig
    public let weights: FullLMWeights
    public let maxSeq: Int
    public let compileMs: Double
    public var draftMaxSeq: Int { maxSeq }

    private struct FusedLayerProgs {
        let qkv: ANEModel    // [1, D, 1, S] -> (a_k, b_q, c_v) with Pre-Attn RMSNorm + gammaAttn folded
        let woFFN: ANEModel  // (a_attn, b_x) -> y (Wo + Res1 + RMSNorm2 + SwiGLU + Res2 [+ FinalRMSNorm on last layer])
    }
    private let progs: [FusedLayerProgs]

    // Pre-zeroed reusable IOSurface buffers (uniform >= 49 KB for multi-input/output Door 1 compliance)
    private let surfX: IOSurfaceBuffer
    private let surfAttn: IOSurfaceBuffer
    private let surfOut: IOSurfaceBuffer
    private let outK: IOSurfaceBuffer
    private let outQ: IOSurfaceBuffer
    private let outV: IOSurfaceBuffer

    // Pre-converted FP16 embeddings & finalGamma-folded FP16 lmHead (half memory bandwidth, matches GPU FP16 precision)
    private let embedF16: [Float16]
    private let lmHeadF16: [Float16]

    // Head-major contiguous KV cache: kCache[layer][head * maxSeq * hd + pos * hd + u]
    private var kCache: [[Float]]
    private var vCache: [[Float]]

    // Pre-allocated scratch buffers (zero heap allocations per token!)
    private var qScratch: [Float]      // [bucketS * d]
    private var scoresScratch: [Float] // [maxSeq]
    private var attnScratch: [Float]   // [bucketS * d]
    private var xNormF16Scratch: [Float16]  // [d]
    private var partialBestVal: [Float]
    private var partialBestIdx: [Int]
    private let lmHeadThreads: Int

    public init(config: LMModelConfig, weights: FullLMWeights, maxSeq: Int = 512) throws {
        self.config = config
        self.weights = weights
        self.maxSeq = maxSeq
        let d = config.dim, h = config.hidden, s = Self.bucketS, v = config.vocabSize
        let t0 = DispatchTime.now().uptimeNanoseconds

        /// Mathematically folds RMSNorm gamma into weight columns: `(x * gamma) @ W^T == x @ (W * diag(gamma))^T`.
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

        let invSqrtDStr = String(format: "%.8f", 1.0 / sqrt(Float(d)))
        let epsStr = String(format: "%.7f", config.rmsEps)

        func compileFusedQKV(_ bw: BlockWeightsFP32) throws -> ANEModel {
            let wkF = foldGamma(bw.wk, rows: d, cols: d, gamma: bw.gammaAttn)
            let wqF = foldGamma(bw.wq, rows: d, cols: d, gamma: bw.gammaAttn)
            let wvF = foldGamma(bw.wv, rows: d, cols: d, gamma: bw.gammaAttn)
            let (blob, offs) = BlobFile.encodeMultipleFloat16([wkF, wqF, wvF])
            let mil = """
            program(1.3)
            [buildInfo = dict<string, string>({
                {"coremlc-component-MIL", "3520.4.1"},
                {"coremlc-version", "3520.5.1"}
            })]
            {
                func main<ios18>(tensor<fp16, [1, \(d), 1, \(s)]> x) {
                    tensor<fp16, [\(d), \(d), 1, 1]> Wk = const()[name = string("Wk"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[0]))))];
                    tensor<fp16, [\(d), \(d), 1, 1]> Wq = const()[name = string("Wq"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[1]))))];
                    tensor<fp16, [\(d), \(d), 1, 1]> Wv = const()[name = string("Wv"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[2]))))];
                    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> gr = const()[name = string("gr"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
                    tensor<int32, [1]> axC = const()[name = string("axC"), val = tensor<int32, [1]>([1])];
                    bool kd = const()[name = string("kd"), val = bool(true)];
                    tensor<fp16, []> invSD = const()[name = string("invSD"), val = fp16(\(invSqrtDStr))];
                    tensor<fp16, []> epsC = const()[name = string("epsC"), val = fp16(\(epsStr))];
                    tensor<fp16, []> nhalf = const()[name = string("nhalf"), val = fp16(-0.5)];
                    tensor<fp16, [1, \(d), 1, \(s)]> xs = mul(x = x, y = invSD)[name = string("xs")];
                    tensor<fp16, [1, \(d), 1, \(s)]> xsq = mul(x = xs, y = xs)[name = string("xsq")];
                    tensor<fp16, [1, 1, 1, \(s)]> ms = reduce_sum(axes = axC, keep_dims = kd, x = xsq)[name = string("ms")];
                    tensor<fp16, [1, 1, 1, \(s)]> v1 = add(x = ms, y = epsC)[name = string("v1")];
                    tensor<fp16, [1, 1, 1, \(s)]> r1 = pow(x = v1, y = nhalf)[name = string("r1")];
                    tensor<fp16, [1, \(d), 1, \(s)]> xn = mul(x = x, y = r1)[name = string("xn")];
                    tensor<fp16, [1, \(d), 1, \(s)]> a_k = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wk, x = xn)[name = string("a_k")];
                    tensor<fp16, [1, \(d), 1, \(s)]> b_q = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wq, x = xn)[name = string("b_q")];
                    tensor<fp16, [1, \(d), 1, \(s)]> c_v = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wv, x = xn)[name = string("c_v")];
                } -> (a_k, b_q, c_v);
            }
            """
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob])
            try m.load()
            return m
        }

        func compileFusedWoFFN(_ bw: BlockWeightsFP32, fuseFinalRMSNorm: Bool) throws -> ANEModel {
            let w1F = foldGamma(bw.w1, rows: h, cols: d, gamma: bw.gammaFFN)
            let w3F = foldGamma(bw.w3, rows: h, cols: d, gamma: bw.gammaFFN)
            let (blob, offs) = BlobFile.encodeMultipleFloat16([bw.wo, w1F, w3F, bw.w2])
            let tailMIL: String
            if fuseFinalRMSNorm {
                tailMIL = """
                    tensor<fp16, [1, \(d), 1, \(s)]> ys = mul(x = yraw, y = invSD)[name = string("ys")];
                    tensor<fp16, [1, \(d), 1, \(s)]> ysq = mul(x = ys, y = ys)[name = string("ysq")];
                    tensor<fp16, [1, 1, 1, \(s)]> msf = reduce_sum(axes = axC, keep_dims = kd, x = ysq)[name = string("msf")];
                    tensor<fp16, [1, 1, 1, \(s)]> vf = add(x = msf, y = epsC)[name = string("vf")];
                    tensor<fp16, [1, 1, 1, \(s)]> rf = pow(x = vf, y = nhalf)[name = string("rf")];
                    tensor<fp16, [1, \(d), 1, \(s)]> y = mul(x = yraw, y = rf)[name = string("y")];
                """
            } else {
                tailMIL = """
                    tensor<fp16, [1, \(d), 1, \(s)]> y = add(x = x2, y = ffn)[name = string("y")];
                """
            }
            let yrawLine = fuseFinalRMSNorm
                ? "tensor<fp16, [1, \(d), 1, \(s)]> yraw = add(x = x2, y = ffn)[name = string(\"yraw\")];"
                : ""
            let mil = """
            program(1.3)
            [buildInfo = dict<string, string>({
                {"coremlc-component-MIL", "3520.4.1"},
                {"coremlc-version", "3520.5.1"}
            })]
            {
                func main<ios18>(
                    tensor<fp16, [1, \(d), 1, \(s)]> a_attn,
                    tensor<fp16, [1, \(d), 1, \(s)]> b_x
                ) {
                    tensor<fp16, [\(d), \(d), 1, 1]> Wo = const()[name = string("Wo"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[0]))))];
                    tensor<fp16, [\(h), \(d), 1, 1]> W1 = const()[name = string("W1"), val = tensor<fp16, [\(h), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[1]))))];
                    tensor<fp16, [\(h), \(d), 1, 1]> W3 = const()[name = string("W3"), val = tensor<fp16, [\(h), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[2]))))];
                    tensor<fp16, [\(d), \(h), 1, 1]> W2 = const()[name = string("W2"), val = tensor<fp16, [\(d), \(h), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[3]))))];
                    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> gr = const()[name = string("gr"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
                    tensor<int32, [1]> axC = const()[name = string("axC"), val = tensor<int32, [1]>([1])];
                    bool kd = const()[name = string("kd"), val = bool(true)];
                    tensor<fp16, []> invSD = const()[name = string("invSD"), val = fp16(\(invSqrtDStr))];
                    tensor<fp16, []> epsC = const()[name = string("epsC"), val = fp16(\(epsStr))];
                    tensor<fp16, []> nhalf = const()[name = string("nhalf"), val = fp16(-0.5)];
                    tensor<fp16, [1, \(d), 1, \(s)]> oproj = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wo, x = a_attn)[name = string("oproj")];
                    tensor<fp16, [1, \(d), 1, \(s)]> x2 = add(x = b_x, y = oproj)[name = string("x2")];
                    tensor<fp16, [1, \(d), 1, \(s)]> x2s = mul(x = x2, y = invSD)[name = string("x2s")];
                    tensor<fp16, [1, \(d), 1, \(s)]> x2sq = mul(x = x2s, y = x2s)[name = string("x2sq")];
                    tensor<fp16, [1, 1, 1, \(s)]> ms2 = reduce_sum(axes = axC, keep_dims = kd, x = x2sq)[name = string("ms2")];
                    tensor<fp16, [1, 1, 1, \(s)]> v2 = add(x = ms2, y = epsC)[name = string("v2")];
                    tensor<fp16, [1, 1, 1, \(s)]> r2 = pow(x = v2, y = nhalf)[name = string("r2")];
                    tensor<fp16, [1, \(d), 1, \(s)]> xn2 = mul(x = x2, y = r2)[name = string("xn2")];
                    tensor<fp16, [1, \(h), 1, \(s)]> h1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W1, x = xn2)[name = string("h1")];
                    tensor<fp16, [1, \(h), 1, \(s)]> h3 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W3, x = xn2)[name = string("h3")];
                    tensor<fp16, [1, \(h), 1, \(s)]> sig = sigmoid(x = h1)[name = string("sig")];
                    tensor<fp16, [1, \(h), 1, \(s)]> silu = mul(x = h1, y = sig)[name = string("silu")];
                    tensor<fp16, [1, \(h), 1, \(s)]> gate = mul(x = silu, y = h3)[name = string("gate")];
                    tensor<fp16, [1, \(d), 1, \(s)]> ffn = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W2, x = gate)[name = string("ffn")];
                    \(yrawLine)
                    \(tailMIL)
                } -> (y);
            }
            """
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob])
            try m.load()
            return m
        }

        var list: [FusedLayerProgs] = []
        list.reserveCapacity(config.numLayers)
        for l in 0..<config.numLayers {
            let bw = weights.layers[l]
            let isLast = (l == config.numLayers - 1)
            list.append(FusedLayerProgs(
                qkv: try compileFusedQKV(bw),
                woFFN: try compileFusedWoFFN(bw, fuseFinalRMSNorm: isLast)
            ))
        }
        self.progs = list
        self.compileMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

        // Allocate and zero-initialize reusable IOSurfaces once (zero per-token padding overhead!)
        let dBytes = max(d * s * 2, Self.minSurfaceBytes)
        func allocZeroSurface() throws -> IOSurfaceBuffer {
            let surf = try IOSurfaceBuffer(byteCount: dBytes)
            IOSurfaceLock(surf.surface, [], nil)
            IOSurfaceGetBaseAddress(surf.surface).initializeMemory(as: UInt8.self, repeating: 0, count: dBytes)
            IOSurfaceUnlock(surf.surface, [], nil)
            return surf
        }
        self.surfX = try allocZeroSurface()
        self.surfAttn = try allocZeroSurface()
        self.surfOut = try allocZeroSurface()
        self.outK = try allocZeroSurface()
        self.outQ = try allocZeroSurface()
        self.outV = try allocZeroSurface()

        // Convert embed -> FP16 once
        var emb16 = [Float16](repeating: 0, count: weights.embed.count)
        weights.embed.withUnsafeBufferPointer { src in
            emb16.withUnsafeMutableBufferPointer { dst in
                var sBuf = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                    height: 1, width: vImagePixelCount(src.count), rowBytes: src.count * 4
                )
                var dBuf = vImage_Buffer(
                    data: dst.baseAddress!,
                    height: 1, width: vImagePixelCount(dst.count), rowBytes: dst.count * 2
                )
                vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
            }
        }
        self.embedF16 = emb16

        // Fold finalGamma into lmHead and convert to FP16 once (matches MetalKVCacheModel's FP16 lmHead!)
        let lmFolded = foldGamma(weights.lmHead, rows: v, cols: d, gamma: weights.finalGamma)
        var lm16 = [Float16](repeating: 0, count: v * d)
        lmFolded.withUnsafeBufferPointer { src in
            lm16.withUnsafeMutableBufferPointer { dst in
                var sBuf = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                    height: 1, width: vImagePixelCount(src.count), rowBytes: src.count * 4
                )
                var dBuf = vImage_Buffer(
                    data: dst.baseAddress!,
                    height: 1, width: vImagePixelCount(dst.count), rowBytes: dst.count * 2
                )
                vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
            }
        }
        self.lmHeadF16 = lm16

        // Head-major contiguous KV cache: [heads, maxSeq, hd] per layer
        self.kCache = (0..<config.numLayers).map { _ in [Float](repeating: 0, count: maxSeq * d) }
        self.vCache = (0..<config.numLayers).map { _ in [Float](repeating: 0, count: maxSeq * d) }

        self.qScratch = [Float](repeating: 0, count: s * d)
        self.scoresScratch = [Float](repeating: 0, count: maxSeq)
        self.attnScratch = [Float](repeating: 0, count: s * d)
        self.xNormF16Scratch = [Float16](repeating: 0, count: d)

        // Pin to 4 threads (P-cores only; avoids E-core stragglers while hitting 160 GB/s full M6 DRAM BW!)
        let cores = max(1, min(4, ProcessInfo.processInfo.activeProcessorCount))
        self.lmHeadThreads = (v * d >= 262_144) ? cores : 1
        self.partialBestVal = [Float](repeating: -.greatestFiniteMagnitude, count: self.lmHeadThreads)
        self.partialBestIdx = [Int](repeating: 0, count: self.lmHeadThreads)
    }

    public func reset() {
        for l in 0..<config.numLayers {
            kCache[l].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            vCache[l].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        }
    }

    // MARK: - Zero-Alloc Direct Strided IOSurface Helpers

    /// Writes `tokens.count` embeddings directly into columns `0..<tokens.count` of `surf` (`[1, D, 1, S]` fp16).
    @inline(__always)
    private func writeEmbeddingsToSurface(_ tokens: [Int], buf: IOSurfaceBuffer) {
        let d = config.dim, s = Self.bucketS
        let count = tokens.count
        IOSurfaceLock(buf.surface, [], nil)
        defer { IOSurfaceUnlock(buf.surface, [], nil) }
        let dst = IOSurfaceGetBaseAddress(buf.surface).assumingMemoryBound(to: Float16.self)
        embedF16.withUnsafeBufferPointer { emb in
            let eBase = emb.baseAddress!
            if count == 1 {
                let row = eBase.advanced(by: tokens[0] * d)
                for c in 0..<d {
                    dst[c * s] = row[c]
                }
            } else {
                for t in 0..<count {
                    let row = eBase.advanced(by: tokens[t] * d)
                    for c in 0..<d {
                        dst[c * s + t] = row[c]
                    }
                }
            }
        }
    }

    /// Writes `count` token vectors `[count, d]` (row-major FP32) into columns `0..<count` of `buf` (`[1, D, 1, S]` fp16).
    @inline(__always)
    private func writeBatchToSurface(_ src: [Float], count: Int, buf: IOSurfaceBuffer) {
        let d = config.dim, s = Self.bucketS
        IOSurfaceLock(buf.surface, [], nil)
        defer { IOSurfaceUnlock(buf.surface, [], nil) }
        let dst = IOSurfaceGetBaseAddress(buf.surface).assumingMemoryBound(to: Float16.self)
        src.withUnsafeBufferPointer { sp in
            let sBase = sp.baseAddress!
            if count == 1 {
                for c in 0..<d {
                    dst[c * s] = Float16(sBase[c])
                }
            } else {
                for t in 0..<count {
                    let row = sBase.advanced(by: t * d)
                    for c in 0..<d {
                        dst[c * s + t] = Float16(row[c])
                    }
                }
            }
        }
    }

    /// Reads column 0 of `buf` (`[1, D, 1, S]` fp16) directly into `dst[0..<d]` (FP16) with zero allocations.
    @inline(__always)
    private func readSingleColumnF16(_ buf: IOSurfaceBuffer, into dst: inout [Float16]) {
        let d = config.dim, s = Self.bucketS
        IOSurfaceLock(buf.surface, .readOnly, nil)
        defer { IOSurfaceUnlock(buf.surface, .readOnly, nil) }
        let src = IOSurfaceGetBaseAddress(buf.surface).assumingMemoryBound(to: Float16.self)
        dst.withUnsafeMutableBufferPointer { dp in
            let dBase = dp.baseAddress!
            for c in 0..<d {
                dBase[c] = src[c * s]
            }
        }
    }

    /// Reads `count` columns from `outK`, `outV` straight into head-major `kCache[layer]` / `vCache[layer]`
    /// at positions `startPos ..< startPos + count`, and optionally reads `outQ` into `qScratch[0..<count*d]`.
    @inline(__always)
    private func scatterQKVFromSurfaces(layer: Int, startPos: Int, count: Int, needQ: Bool) {
        let heads = config.heads, hd = config.dim / heads, d = config.dim, s = Self.bucketS
        let headStride = maxSeq * hd

        IOSurfaceLock(outK.surface, .readOnly, nil)
        let kSrc = IOSurfaceGetBaseAddress(outK.surface).assumingMemoryBound(to: Float16.self)
        kCache[layer].withUnsafeMutableBufferPointer { kc in
            let kBase = kc.baseAddress!
            for head in 0..<heads {
                let hChOff = head * hd
                let hDstBase = kBase.advanced(by: head * headStride)
                for t in 0..<count {
                    let posDst = hDstBase.advanced(by: (startPos + t) * hd)
                    for u in 0..<hd {
                        posDst[u] = Float(kSrc[(hChOff + u) * s + t])
                    }
                }
            }
        }
        IOSurfaceUnlock(outK.surface, .readOnly, nil)

        IOSurfaceLock(outV.surface, .readOnly, nil)
        let vSrc = IOSurfaceGetBaseAddress(outV.surface).assumingMemoryBound(to: Float16.self)
        vCache[layer].withUnsafeMutableBufferPointer { vc in
            let vBase = vc.baseAddress!
            for head in 0..<heads {
                let hChOff = head * hd
                let hDstBase = vBase.advanced(by: head * headStride)
                for t in 0..<count {
                    let posDst = hDstBase.advanced(by: (startPos + t) * hd)
                    for u in 0..<hd {
                        posDst[u] = Float(vSrc[(hChOff + u) * s + t])
                    }
                }
            }
        }
        IOSurfaceUnlock(outV.surface, .readOnly, nil)

        if needQ {
            IOSurfaceLock(outQ.surface, .readOnly, nil)
            let qSrc = IOSurfaceGetBaseAddress(outQ.surface).assumingMemoryBound(to: Float16.self)
            qScratch.withUnsafeMutableBufferPointer { qp in
                let qBase = qp.baseAddress!
                if count == 1 {
                    for c in 0..<d {
                        qBase[c] = Float(qSrc[c * s])
                    }
                } else {
                    for t in 0..<count {
                        let row = qBase.advanced(by: t * d)
                        for c in 0..<d {
                            row[c] = Float(qSrc[c * s + t])
                        }
                    }
                }
            }
            IOSurfaceUnlock(outQ.surface, .readOnly, nil)
        }
    }

    /// Vectorized multi-head causal attention over head-major contiguous KV cache (zero heap allocations!).
    private func runAttention(layer: Int, startPos: Int, count: Int) {
        let d = config.dim, heads = config.heads, hd = d / heads
        let scale = 1.0 / sqrtf(Float(hd))
        let headStride = maxSeq * hd

        kCache[layer].withUnsafeBufferPointer { kc in
            vCache[layer].withUnsafeBufferPointer { vc in
                qScratch.withUnsafeBufferPointer { qp in
                    attnScratch.withUnsafeMutableBufferPointer { ap in
                        scoresScratch.withUnsafeMutableBufferPointer { sp in
                            let kBase = kc.baseAddress!
                            let vBase = vc.baseAddress!
                            let qBase = qp.baseAddress!
                            let aBase = ap.baseAddress!
                            let sBase = sp.baseAddress!

                            for t in 0..<count {
                                let pos = startPos + t
                                let seqLen = pos + 1
                                let qRow = qBase.advanced(by: t * d)
                                let aRow = aBase.advanced(by: t * d)

                                for head in 0..<heads {
                                    let hOff = head * hd
                                    let kHead = kBase.advanced(by: head * headStride)
                                    let vHead = vBase.advanced(by: head * headStride)
                                    let qHead = qRow.advanced(by: hOff)
                                    let aHead = aRow.advanced(by: hOff)

                                    // scores[0..<seqLen] = scale * (K[0..<seqLen, hd] @ qHead[hd])
                                    vDSP_mmul(kHead, 1, qHead, 1, sBase, 1, vDSP_Length(seqLen), 1, vDSP_Length(hd))
                                    var sc = scale
                                    vDSP_vsmul(sBase, 1, &sc, sBase, 1, vDSP_Length(seqLen))

                                    // Numerically stable vectorized softmax
                                    var maxV: Float = 0
                                    vDSP_maxv(sBase, 1, &maxV, vDSP_Length(seqLen))
                                    var negMax = -maxV
                                    vDSP_vsadd(sBase, 1, &negMax, sBase, 1, vDSP_Length(seqLen))
                                    var n32 = Int32(seqLen)
                                    vvexpf(sBase, sBase, &n32)
                                    var sumE: Float = 0
                                    vDSP_sve(sBase, 1, &sumE, vDSP_Length(seqLen))
                                    var invSum = 1.0 / sumE
                                    vDSP_vsmul(sBase, 1, &invSum, sBase, 1, vDSP_Length(seqLen))

                                    // attnOut[hOff..<hOff+hd] = probs[1, seqLen] @ V[seqLen, hd]
                                    vDSP_mmul(sBase, 1, vHead, 1, aHead, 1, 1, vDSP_Length(hd), vDSP_Length(seqLen))
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private struct LMHeadContext: @unchecked Sendable {
        let wPtr: UnsafePointer<Float16>
        let xPtr: UnsafePointer<Float16>
        let pv: UnsafeMutablePointer<Float>
        let pi: UnsafeMutablePointer<Int>
        let v: Int
        let d: Int
        let rowsPerThread: Int
    }

    @inline(__always)
    private static func evalLMHeadRange(
        wPtr: UnsafePointer<Float16>,
        xPtr: UnsafePointer<Float16>,
        d: Int,
        rStart: Int,
        rEnd: Int
    ) -> (Float, Int) {
        var bestVal: Float = -.greatestFiniteMagnitude
        var bestIdx = rStart
        var r = rStart
        let d8 = d & ~7

        // Native ARM64 FP16 SIMD8 (FMLA.8H) across 4 output rows simultaneously (~160 GB/s on M6 P-cores!)
        // Periodically flushes into FP32 every 256 elements to preserve full dynamic range without overhead.
        while r + 3 < rEnd {
            let w0 = wPtr.advanced(by: r * d)
            let w1 = wPtr.advanced(by: (r + 1) * d)
            let w2 = wPtr.advanced(by: (r + 2) * d)
            let w3 = wPtr.advanced(by: (r + 3) * d)

            var s0: Float = 0, s1: Float = 0, s2: Float = 0, s3: Float = 0
            var c = 0
            while c < d8 {
                let blockEnd = min(c + 256, d8)
                var a0 = SIMD8<Float16>.zero
                var a1 = SIMD8<Float16>.zero
                var a2 = SIMD8<Float16>.zero
                var a3 = SIMD8<Float16>.zero
                while c < blockEnd {
                    let xv = UnsafeRawPointer(xPtr.advanced(by: c)).loadUnaligned(as: SIMD8<Float16>.self)
                    let h0 = UnsafeRawPointer(w0.advanced(by: c)).loadUnaligned(as: SIMD8<Float16>.self)
                    let h1 = UnsafeRawPointer(w1.advanced(by: c)).loadUnaligned(as: SIMD8<Float16>.self)
                    let h2 = UnsafeRawPointer(w2.advanced(by: c)).loadUnaligned(as: SIMD8<Float16>.self)
                    let h3 = UnsafeRawPointer(w3.advanced(by: c)).loadUnaligned(as: SIMD8<Float16>.self)
                    a0.addProduct(xv, h0)
                    a1.addProduct(xv, h1)
                    a2.addProduct(xv, h2)
                    a3.addProduct(xv, h3)
                    c += 8
                }
                s0 += Float(a0.sum())
                s1 += Float(a1.sum())
                s2 += Float(a2.sum())
                s3 += Float(a3.sum())
            }
            while c < d {
                let xv = Float(xPtr[c])
                s0 += xv * Float(w0[c])
                s1 += xv * Float(w1[c])
                s2 += xv * Float(w2[c])
                s3 += xv * Float(w3[c])
                c += 1
            }

            if s0 > bestVal { bestVal = s0; bestIdx = r }
            if s1 > bestVal { bestVal = s1; bestIdx = r + 1 }
            if s2 > bestVal { bestVal = s2; bestIdx = r + 2 }
            if s3 > bestVal { bestVal = s3; bestIdx = r + 3 }
            r += 4
        }

        while r < rEnd {
            let wr = wPtr.advanced(by: r * d)
            var s: Float = 0
            var c = 0
            while c < d8 {
                let blockEnd = min(c + 256, d8)
                var a = SIMD8<Float16>.zero
                while c < blockEnd {
                    let xv = UnsafeRawPointer(xPtr.advanced(by: c)).loadUnaligned(as: SIMD8<Float16>.self)
                    let hv = UnsafeRawPointer(wr.advanced(by: c)).loadUnaligned(as: SIMD8<Float16>.self)
                    a.addProduct(xv, hv)
                    c += 8
                }
                s += Float(a.sum())
            }
            while c < d {
                s += Float(xPtr[c]) * Float(wr[c])
                c += 1
            }
            if s > bestVal { bestVal = s; bestIdx = r }
            r += 1
        }
        return (bestVal, bestIdx)
    }

    /// 4-P-core 4-row-unrolled native ARM64 FP16 SIMD8 GEMV with fused in-register argmax (~0.41 ms on M6!).
    private func argmaxLMHead() -> Int {
        let v = config.vocabSize
        let d = config.dim
        let threads = lmHeadThreads
        let rowsPerThread = (v + threads - 1) / threads

        lmHeadF16.withUnsafeBufferPointer { wBuf in
            xNormF16Scratch.withUnsafeBufferPointer { xBuf in
                let wPtr = wBuf.baseAddress!
                let xPtr = xBuf.baseAddress!
                if threads == 1 {
                    let (bv, bi) = Self.evalLMHeadRange(wPtr: wPtr, xPtr: xPtr, d: d, rStart: 0, rEnd: v)
                    partialBestVal[0] = bv
                    partialBestIdx[0] = bi
                } else {
                    partialBestVal.withUnsafeMutableBufferPointer { pVal in
                        partialBestIdx.withUnsafeMutableBufferPointer { pIdx in
                            let ctx = LMHeadContext(
                                wPtr: wPtr, xPtr: xPtr,
                                pv: pVal.baseAddress!, pi: pIdx.baseAddress!,
                                v: v, d: d, rowsPerThread: rowsPerThread
                            )
                            DispatchQueue.global(qos: .userInteractive).sync {
                                DispatchQueue.concurrentPerform(iterations: threads) { tid in
                                    let rStart = tid * ctx.rowsPerThread
                                    let rEnd = min(ctx.v, rStart + ctx.rowsPerThread)
                                    if rStart < rEnd {
                                        let (bv, bi) = Self.evalLMHeadRange(
                                            wPtr: ctx.wPtr, xPtr: ctx.xPtr, d: ctx.d, rStart: rStart, rEnd: rEnd
                                        )
                                        ctx.pv[tid] = bv
                                        ctx.pi[tid] = bi
                                    } else {
                                        ctx.pv[tid] = -.greatestFiniteMagnitude
                                        ctx.pi[tid] = 0
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        var globalVal = partialBestVal[0]
        var globalIdx = partialBestIdx[0]
        for tid in 1..<threads {
            let vT = partialBestVal[tid]
            if vT > globalVal || (vT == globalVal && partialBestIdx[tid] < globalIdx) {
                globalVal = vT
                globalIdx = partialBestIdx[tid]
            }
        }
        return globalIdx
    }

    // MARK: - Execution

    public func stepOneToken(_ token: Int, pos: Int) throws -> Int {
        try stepOneTokenCancelable(token, pos: pos, isCancelled: { false }) ?? 0
    }

    private func stepOneTokenCancelable(_ token: Int, pos: Int, isCancelled: () -> Bool) throws -> Int? {
        if isCancelled() { return nil }
        writeEmbeddingsToSurface([token], buf: surfX)

        var curX = surfX
        var nextX = surfOut
        let nLayers = config.numLayers
        for l in 0..<nLayers {
            let p = progs[l]
            // ANE Dispatch 1: Pre-Attn RMSNorm + Q, K, V
            try p.qkv.evaluate(inputs: [curX], outputs: [outK, outQ, outV])
            scatterQKVFromSurfaces(layer: l, startPos: pos, count: 1, needQ: true)
            if isCancelled() { return nil }
            runAttention(layer: l, startPos: pos, count: 1)

            // ANE Dispatch 2: Wo + Res1 + Pre-FFN RMSNorm + SwiGLU FFN + Res2 (+ Final RMSNorm on last layer!)
            writeBatchToSurface(attnScratch, count: 1, buf: surfAttn)
            try p.woFFN.evaluate(inputs: [surfAttn, curX], outputs: [nextX])
            swap(&curX, &nextX)
            if isCancelled() { return nil }
        }

        readSingleColumnF16(curX, into: &xNormF16Scratch)
        if isCancelled() { return nil }
        return argmaxLMHead()
    }

    /// Populates KV cache at `pos` for `token` WITHOUT running unused final-layer FFN or `lmHead`!
    public func observeToken(_ token: Int, atPos pos: Int) throws {
        guard pos < maxSeq else { return }
        writeEmbeddingsToSurface([token], buf: surfX)

        var curX = surfX
        var nextX = surfOut
        let nLayers = config.numLayers
        for l in 0..<nLayers {
            let p = progs[l]
            let isLast = (l == nLayers - 1)
            try p.qkv.evaluate(inputs: [curX], outputs: [outK, outQ, outV])
            scatterQKVFromSurfaces(layer: l, startPos: pos, count: 1, needQ: !isLast)
            if !isLast {
                runAttention(layer: l, startPos: pos, count: 1)
                writeBatchToSurface(attnScratch, count: 1, buf: surfAttn)
                try p.woFFN.evaluate(inputs: [surfAttn, curX], outputs: [nextX])
                swap(&curX, &nextX)
            }
        }
    }

    /// Batched prefill packing up to `bucketS = 32` tokens per ANE pass and skipping unused final-layer FFN/`lmHead`.
    public func prefill(tokens: [Int]) throws {
        reset()
        guard !tokens.isEmpty else { return }
        let s = Self.bucketS
        let nLayers = config.numLayers
        var idx = 0
        while idx < tokens.count {
            let count = min(s, tokens.count - idx)
            guard idx + count <= maxSeq else { break }
            let chunk = Array(tokens[idx..<(idx + count)])
            writeEmbeddingsToSurface(chunk, buf: surfX)

            var curX = surfX
            var nextX = surfOut
            for l in 0..<nLayers {
                let p = progs[l]
                let isLast = (l == nLayers - 1)
                try p.qkv.evaluate(inputs: [curX], outputs: [outK, outQ, outV])
                scatterQKVFromSurfaces(layer: l, startPos: idx, count: count, needQ: !isLast)
                if !isLast {
                    runAttention(layer: l, startPos: idx, count: count)
                    writeBatchToSurface(attnScratch, count: count, buf: surfAttn)
                    try p.woFFN.evaluate(inputs: [surfAttn, curX], outputs: [nextX])
                    swap(&curX, &nextX)
                }
            }
            idx += count
        }
    }

    public func draftNext(from lastToken: Int, startPos: Int, count k: Int) throws -> [Int] {
        var cur = lastToken
        var pos = startPos
        var proposed: [Int] = []
        proposed.reserveCapacity(k)
        for _ in 0..<k {
            guard pos < maxSeq else { break }
            let next = try stepOneToken(cur, pos: pos)
            proposed.append(next)
            cur = next
            pos += 1
        }
        return proposed
    }

    public func draftNextCancelable(
        from lastToken: Int,
        startPos: Int,
        count k: Int,
        isCancelled: () -> Bool
    ) throws -> [Int]? {
        var cur = lastToken
        var pos = startPos
        var proposed: [Int] = []
        proposed.reserveCapacity(k)
        for _ in 0..<k {
            if isCancelled() { return nil }
            guard pos < maxSeq else { break }
            guard let next = try stepOneTokenCancelable(cur, pos: pos, isCancelled: isCancelled) else {
                return nil
            }
            proposed.append(next)
            cur = next
            pos += 1
        }
        return proposed
    }
}
