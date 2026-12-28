// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Darwin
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
/// - **1 fused ANE dispatch per layer during decode** (down from 2; 7 -> 1 vs unfused!):
///   Fuses `Pre-Attn RMSNorm -> QKV -> Multi-Head Causal Attention over IOSurface KV Cache ->
///   Wo + Residual1 + Pre-FFN RMSNorm + SwiGLU FFN + Residual2 (+ Final RMSNorm on last layer)`
///   into ONE single-BLOBFILE MIL program on `S = 1` (eliminating a full ANE Mach/XPC round-trip
///   every draft token!), with automatic fallback to the 2-dispatch path on non-32-aligned shapes.
/// - **UserInteractive ANE QoS (`qos = 33`, queueIndex=3 on M6)** instead of default Utility (`qos = 21`),
///   eliminating Utility-queue scheduling latency and jitter.
/// - **Contiguous `[1, 1, 3, D]` packed output & `[1, 1, 1, D]` input** (zero strided copy overhead!).
/// - **Super+Performance-core FP16 SIMD8 `lmHead` + fused in-register argmax** (uses all fast
///   cores — 6 Super+Perf cores on M6, 4 P-cores on M1–M4 — avoiding E-core stragglers).
/// - **Batched `prefill(tokens:)`**: processes up to `S = 32` tokens per ANE pass and skips unused final-layer FFN/`lmHead`.
public final class ANEDraftModel: SpeculativePrefetchDraftProposer, @unchecked Sendable {
    private static let bucketS = 32
    private static let minSurfaceBytes = 49_152
    /// UserInteractive ANE QoS (routes to high-priority ANE queue on Apple Silicon).
    private static let aneQoS: UInt32 = 33

    public let config: LMModelConfig
    public let weights: FullLMWeights
    public let maxSeq: Int
    public let compileMs: Double
    public let usesSingleDispatchDecode: Bool
    public let singleStepCompileError: String?
    public var draftMaxSeq: Int { maxSeq }

    private struct FusedLayerProgs {
        let qkv: ANEModel          // Batched prefill / observeToken / 2-dispatch fallback
        let woFFN: ANEModel?       // Only compiled when single-dispatch decode is unavailable or multi-layer prefill needs it
        let fusedStep: ANEModel?   // 1-dispatch full-layer decode: (a_kcache, b_mask, c_vcache, d_x) -> out[1, 1, 3, D]
    }
    private let progs: [FusedLayerProgs]

    // Pre-zeroed reusable IOSurface buffers (uniform >= 49 KB for multi-input/output Door 1 compliance)
    private let surfX: IOSurfaceBuffer
    private let surfAttn: IOSurfaceBuffer
    private let surfOut: IOSurfaceBuffer
    private let outK: IOSurfaceBuffer
    private let outQ: IOSurfaceBuffer
    private let outV: IOSurfaceBuffer

    // Single-dispatch decode IOSurfaces (contiguous [1, 1, 1, D] in, [1, 1, 3, D] out, [1, H, HD, maxSeq] KV, [1, 1, 1, maxSeq] mask)
    private let surfStepX: IOSurfaceBuffer
    private let surfStepOut: IOSurfaceBuffer
    private let surfMask: IOSurfaceBuffer
    private let surfKCache: [IOSurfaceBuffer]
    private let surfVCache: [IOSurfaceBuffer]
    private var lastMaskPos: Int = -1

    // Pre-converted FP16 embeddings & finalGamma-folded FP16 lmHead (half memory bandwidth, matches GPU FP16 precision)
    private let embedF16: [Float16]
    private let lmHeadF16: [Float16]

    // Head-major contiguous CPU KV cache (used only on 2-dispatch fallback or multi-layer prefill)
    private var kCache: [[Float]]
    private var vCache: [[Float]]

    // Pre-allocated scratch buffers (zero heap allocations per token!)
    private var qScratch: [Float]          // [bucketS * d]
    private var scoresScratch: [Float]     // [maxSeq]
    private var attnScratch: [Float]       // [bucketS * d]
    private var xNormF16Scratch: [Float16] // [d]
    private var partialBestVal: [Float]
    private var partialBestIdx: [Int]
    private let lmHeadThreads: Int

    public init(config: LMModelConfig, weights: FullLMWeights, maxSeq: Int = 512) throws {
        self.config = config
        self.weights = weights
        self.maxSeq = maxSeq
        let d = config.dim, h = config.hidden, s = Self.bucketS, v = config.vocabSize
        let heads = config.heads, hd = d / heads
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
        let invSqrtHDStr = String(format: "%.8f", 1.0 / sqrt(Float(hd)))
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
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob], qos: Self.aneQoS)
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
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob], qos: Self.aneQoS)
            try m.load()
            return m
        }

        /// Compiles an ENTIRE transformer decode layer (Pre-Attn RMSNorm + QKV + Causal Attention over IOSurface KV +
        /// Wo + Res1 + Pre-FFN RMSNorm + SwiGLU FFN + Res2 [+ Final RMSNorm]) into ONE single-BLOBFILE ANE program!
        func compileFusedSingleStep(_ bw: BlockWeightsFP32, fuseFinalRMSNorm: Bool) throws -> ANEModel {
            let wkF = foldGamma(bw.wk, rows: d, cols: d, gamma: bw.gammaAttn)
            let wqF = foldGamma(bw.wq, rows: d, cols: d, gamma: bw.gammaAttn)
            let wvF = foldGamma(bw.wv, rows: d, cols: d, gamma: bw.gammaAttn)
            let w1F = foldGamma(bw.w1, rows: h, cols: d, gamma: bw.gammaFFN)
            let w3F = foldGamma(bw.w3, rows: h, cols: d, gamma: bw.gammaFFN)
            let (blob, offs) = BlobFile.encodeMultipleFloat16([wkF, wqF, wvF, bw.wo, w1F, w3F, bw.w2])

            let tailMIL: String
            if fuseFinalRMSNorm {
                tailMIL = """
                    tensor<fp16, [1, \(d), 1, 1]> yraw = add(x = x2, y = ffn)[name = string("yraw")];
                    tensor<fp16, [1, \(d), 1, 1]> ys = mul(x = yraw, y = invSD)[name = string("ys")];
                    tensor<fp16, [1, \(d), 1, 1]> ysq = mul(x = ys, y = ys)[name = string("ysq")];
                    tensor<fp16, [1, 1, 1, 1]> msf = reduce_sum(axes = axC, keep_dims = kd, x = ysq)[name = string("msf")];
                    tensor<fp16, [1, 1, 1, 1]> vf = add(x = msf, y = epsC)[name = string("vf")];
                    tensor<fp16, [1, 1, 1, 1]> rf = pow(x = vf, y = nhalf)[name = string("rf")];
                    tensor<fp16, [1, \(d), 1, 1]> y1 = mul(x = yraw, y = rf)[name = string("y1")];
                """
            } else {
                tailMIL = """
                    tensor<fp16, [1, \(d), 1, 1]> y1 = add(x = x2, y = ffn)[name = string("y1")];
                """
            }

            let mil = """
            program(1.3)
            [buildInfo = dict<string, string>({
                {"coremlc-component-MIL", "3520.4.1"},
                {"coremlc-version", "3520.5.1"}
            })]
            {
                func main<ios18>(
                    tensor<fp16, [1, \(heads), \(hd), \(maxSeq)]> a_kcache,
                    tensor<fp16, [1, 1, 1, \(maxSeq)]> b_mask,
                    tensor<fp16, [1, \(heads), \(hd), \(maxSeq)]> c_vcache,
                    tensor<fp16, [1, 1, 1, \(d)]> d_x
                ) {
                    tensor<fp16, [\(d), \(d), 1, 1]> Wk = const()[name = string("Wk"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[0]))))];
                    tensor<fp16, [\(d), \(d), 1, 1]> Wq = const()[name = string("Wq"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[1]))))];
                    tensor<fp16, [\(d), \(d), 1, 1]> Wv = const()[name = string("Wv"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[2]))))];
                    tensor<fp16, [\(d), \(d), 1, 1]> Wo = const()[name = string("Wo"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[3]))))];
                    tensor<fp16, [\(h), \(d), 1, 1]> W1 = const()[name = string("W1"), val = tensor<fp16, [\(h), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[4]))))];
                    tensor<fp16, [\(h), \(d), 1, 1]> W3 = const()[name = string("W3"), val = tensor<fp16, [\(h), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[5]))))];
                    tensor<fp16, [\(d), \(h), 1, 1]> W2 = const()[name = string("W2"), val = tensor<fp16, [\(d), \(h), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[6]))))];
                    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> gr = const()[name = string("gr"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
                    tensor<int32, [1]> axC = const()[name = string("axC"), val = tensor<int32, [1]>([1])];
                    tensor<int32, [1]> axW = const()[name = string("axW"), val = tensor<int32, [1]>([3])];
                    bool kd = const()[name = string("kd"), val = bool(true)];
                    bool bf = const()[name = string("bf"), val = bool(false)];
                    bool bt = const()[name = string("bt"), val = bool(true)];
                    tensor<int32, []> ax3 = const()[name = string("ax3"), val = int32(3)];
                    tensor<int32, []> ax2 = const()[name = string("ax2"), val = int32(2)];
                    tensor<fp16, []> invSD = const()[name = string("invSD"), val = fp16(\(invSqrtDStr))];
                    tensor<fp16, []> invSHD = const()[name = string("invSHD"), val = fp16(\(invSqrtHDStr))];
                    tensor<fp16, []> epsC = const()[name = string("epsC"), val = fp16(\(epsStr))];
                    tensor<fp16, []> nhalf = const()[name = string("nhalf"), val = fp16(-0.5)];
                    tensor<int32, [4]> shD11 = const()[name = string("shD11"), val = tensor<int32, [4]>([1, \(d), 1, 1])];
                    tensor<int32, [4]> shH1HD = const()[name = string("shH1HD"), val = tensor<int32, [4]>([1, \(heads), 1, \(hd)])];
                    tensor<int32, [4]> shRow = const()[name = string("shRow"), val = tensor<int32, [4]>([1, 1, 1, \(d)])];
                    tensor<int32, [4]> bZero = const()[name = string("bZero"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, [4]> szPast = const()[name = string("szPast"), val = tensor<int32, [4]>([1, \(heads), 1, \(maxSeq)])];
                    tensor<int32, [4]> bSelf = const()[name = string("bSelf"), val = tensor<int32, [4]>([0, 0, 0, \(maxSeq)])];
                    tensor<int32, [4]> szSelf = const()[name = string("szSelf"), val = tensor<int32, [4]>([1, \(heads), 1, 1])];

                    // Reshape contiguous [1, 1, 1, D] -> [1, D, 1, 1] + Pre-Attn RMSNorm
                    tensor<fp16, [1, \(d), 1, 1]> x1 = reshape(shape = shD11, x = d_x)[name = string("x1")];
                    tensor<fp16, [1, \(d), 1, 1]> xs = mul(x = x1, y = invSD)[name = string("xs")];
                    tensor<fp16, [1, \(d), 1, 1]> xsq = mul(x = xs, y = xs)[name = string("xsq")];
                    tensor<fp16, [1, 1, 1, 1]> ms = reduce_sum(axes = axC, keep_dims = kd, x = xsq)[name = string("ms")];
                    tensor<fp16, [1, 1, 1, 1]> v1n = add(x = ms, y = epsC)[name = string("v1n")];
                    tensor<fp16, [1, 1, 1, 1]> r1 = pow(x = v1n, y = nhalf)[name = string("r1")];
                    tensor<fp16, [1, \(d), 1, 1]> xn = mul(x = x1, y = r1)[name = string("xn")];

                    // Q, K, V projections on S = 1
                    tensor<fp16, [1, \(d), 1, 1]> k1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wk, x = xn)[name = string("k1")];
                    tensor<fp16, [1, \(d), 1, 1]> q1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wq, x = xn)[name = string("q1")];
                    tensor<fp16, [1, \(d), 1, 1]> v1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wv, x = xn)[name = string("v1")];

                    // Multi-Head Causal Attention over a_kcache/c_vcache + current (k1, v1)
                    tensor<fp16, [1, \(heads), 1, \(hd)]> qh = reshape(shape = shH1HD, x = q1)[name = string("qh")];
                    tensor<fp16, [1, \(heads), 1, \(hd)]> kh = reshape(shape = shH1HD, x = k1)[name = string("kh")];
                    tensor<fp16, [1, \(heads), 1, \(hd)]> vh = reshape(shape = shH1HD, x = v1)[name = string("vh")];
                    tensor<fp16, [1, \(heads), 1, \(hd)]> qsc = mul(x = qh, y = invSHD)[name = string("qsc")];
                    tensor<fp16, [1, \(heads), 1, \(maxSeq)]> sc_raw = matmul(transpose_x = bf, transpose_y = bf, x = qsc, y = a_kcache)[name = string("sc_raw")];
                    tensor<fp16, [1, \(heads), 1, \(maxSeq)]> sc_past = add(x = sc_raw, y = b_mask)[name = string("sc_past")];
                    tensor<fp16, [1, \(heads), 1, \(hd)]> qk_self = mul(x = qsc, y = kh)[name = string("qk_self")];
                    tensor<fp16, [1, \(heads), 1, 1]> sc_self = reduce_sum(axes = axW, keep_dims = kd, x = qk_self)[name = string("sc_self")];
                    tensor<fp16, [1, \(heads), 1, \(maxSeq + 1)]> sc_all = concat(axis = ax3, interleave = bf, values = (sc_past, sc_self))[name = string("sc_all")];
                    tensor<fp16, [1, \(heads), 1, \(maxSeq + 1)]> probs_all = softmax(axis = ax3, x = sc_all)[name = string("probs_all")];
                    tensor<fp16, [1, \(heads), 1, \(maxSeq)]> probs_past = slice_by_size(begin = bZero, size = szPast, x = probs_all)[name = string("probs_past")];
                    tensor<fp16, [1, \(heads), 1, 1]> prob_self = slice_by_size(begin = bSelf, size = szSelf, x = probs_all)[name = string("prob_self")];
                    tensor<fp16, [1, \(heads), 1, \(hd)]> attn_past = matmul(transpose_x = bf, transpose_y = bt, x = probs_past, y = c_vcache)[name = string("attn_past")];
                    tensor<fp16, [1, \(heads), 1, \(hd)]> attn_self = mul(x = prob_self, y = vh)[name = string("attn_self")];
                    tensor<fp16, [1, \(heads), 1, \(hd)]> attn_h = add(x = attn_past, y = attn_self)[name = string("attn_h")];
                    tensor<fp16, [1, \(d), 1, 1]> attn1 = reshape(shape = shD11, x = attn_h)[name = string("attn1")];

                    // Wo + Res1 + Pre-FFN RMSNorm + SwiGLU FFN + Res2 (+ Final RMSNorm)
                    tensor<fp16, [1, \(d), 1, 1]> oproj = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wo, x = attn1)[name = string("oproj")];
                    tensor<fp16, [1, \(d), 1, 1]> x2 = add(x = x1, y = oproj)[name = string("x2")];
                    tensor<fp16, [1, \(d), 1, 1]> x2s = mul(x = x2, y = invSD)[name = string("x2s")];
                    tensor<fp16, [1, \(d), 1, 1]> x2sq = mul(x = x2s, y = x2s)[name = string("x2sq")];
                    tensor<fp16, [1, 1, 1, 1]> ms2 = reduce_sum(axes = axC, keep_dims = kd, x = x2sq)[name = string("ms2")];
                    tensor<fp16, [1, 1, 1, 1]> v2n = add(x = ms2, y = epsC)[name = string("v2n")];
                    tensor<fp16, [1, 1, 1, 1]> r2 = pow(x = v2n, y = nhalf)[name = string("r2")];
                    tensor<fp16, [1, \(d), 1, 1]> xn2 = mul(x = x2, y = r2)[name = string("xn2")];
                    tensor<fp16, [1, \(h), 1, 1]> h1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W1, x = xn2)[name = string("h1")];
                    tensor<fp16, [1, \(h), 1, 1]> h3 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W3, x = xn2)[name = string("h3")];
                    tensor<fp16, [1, \(h), 1, 1]> sig = sigmoid(x = h1)[name = string("sig")];
                    tensor<fp16, [1, \(h), 1, 1]> silu = mul(x = h1, y = sig)[name = string("silu")];
                    tensor<fp16, [1, \(h), 1, 1]> gate = mul(x = silu, y = h3)[name = string("gate")];
                    tensor<fp16, [1, \(d), 1, 1]> ffn = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W2, x = gate)[name = string("ffn")];
                    \(tailMIL)

                    // Pack contiguous (k1, v1, y1) -> [1, 1, 3, D] (64-byte aligned, 1 single output IOSurface!)
                    tensor<fp16, [1, 1, 1, \(d)]> k_row = reshape(shape = shRow, x = k1)[name = string("k_row")];
                    tensor<fp16, [1, 1, 1, \(d)]> v_row = reshape(shape = shRow, x = v1)[name = string("v_row")];
                    tensor<fp16, [1, 1, 1, \(d)]> y_row = reshape(shape = shRow, x = y1)[name = string("y_row")];
                    tensor<fp16, [1, 1, 3, \(d)]> out = concat(axis = ax2, interleave = bf, values = (k_row, v_row, y_row))[name = string("out")];
                } -> (out);
            }
            """
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob], qos: Self.aneQoS)
            try m.load()
            return m
        }

        let canTrySingleStep = (d % 32 == 0) && (maxSeq % 32 == 0) && (maxSeq >= 32) && (maxSeq <= 1024) && (d % heads == 0)
        var list: [FusedLayerProgs] = []
        list.reserveCapacity(config.numLayers)
        var allSingleStep = canTrySingleStep
        var firstStepError: String? = canTrySingleStep ? nil : "shape incompatible (d=\(d), heads=\(heads), maxSeq=\(maxSeq))"
        for l in 0..<config.numLayers {
            let bw = weights.layers[l]
            let isLast = (l == config.numLayers - 1)
            let qkvProg = try compileFusedQKV(bw)
            var stepProg: ANEModel? = nil
            if allSingleStep {
                do {
                    stepProg = try compileFusedSingleStep(bw, fuseFinalRMSNorm: isLast)
                } catch {
                    firstStepError = String(describing: error)
                    allSingleStep = false
                }
            }
            // Only compile separate woFFN when single-step failed OR when multi-layer prefill needs it on non-last layers
            let needWoFFN = (stepProg == nil) || !isLast
            let woFFNProg: ANEModel? = needWoFFN ? try compileFusedWoFFN(bw, fuseFinalRMSNorm: isLast) : nil
            list.append(FusedLayerProgs(qkv: qkvProg, woFFN: woFFNProg, fusedStep: stepProg))
        }
        self.progs = list
        self.usesSingleDispatchDecode = allSingleStep && !list.isEmpty && list.allSatisfy { $0.fusedStep != nil }
        self.singleStepCompileError = firstStepError
        self.compileMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

        // Allocate and zero-initialize reusable IOSurfaces once (zero per-token padding overhead!)
        let dBytes = max(d * s * 2, Self.minSurfaceBytes)
        func allocZeroSurface(_ byteCount: Int) throws -> IOSurfaceBuffer {
            let surf = try IOSurfaceBuffer(byteCount: max(byteCount, Self.minSurfaceBytes))
            IOSurfaceLock(surf.surface, [], nil)
            IOSurfaceGetBaseAddress(surf.surface).initializeMemory(as: UInt8.self, repeating: 0, count: surf.byteCount)
            IOSurfaceUnlock(surf.surface, [], nil)
            return surf
        }
        self.surfX = try allocZeroSurface(dBytes)
        self.surfAttn = try allocZeroSurface(dBytes)
        self.surfOut = try allocZeroSurface(dBytes)
        self.outK = try allocZeroSurface(dBytes)
        self.outQ = try allocZeroSurface(dBytes)
        self.outV = try allocZeroSurface(dBytes)

        self.surfStepX = try allocZeroSurface(d * 2)
        self.surfStepOut = try allocZeroSurface(3 * d * 2)
        self.surfMask = try allocZeroSurface(maxSeq * 2)
        let kvSurfBytes = d * maxSeq * 2
        self.surfKCache = try (0..<config.numLayers).map { _ in try allocZeroSurface(kvSurfBytes) }
        self.surfVCache = try (0..<config.numLayers).map { _ in try allocZeroSurface(kvSurfBytes) }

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

        // Head-major contiguous CPU KV cache (needed only when 2-dispatch fallback or multi-layer prefill runs)
        let needCPUKV = !self.usesSingleDispatchDecode || config.numLayers > 1
        self.kCache = (0..<config.numLayers).map { _ in [Float](repeating: 0, count: needCPUKV ? (maxSeq * d) : 0) }
        self.vCache = (0..<config.numLayers).map { _ in [Float](repeating: 0, count: needCPUKV ? (maxSeq * d) : 0) }

        self.qScratch = [Float](repeating: 0, count: s * d)
        self.scoresScratch = [Float](repeating: 0, count: maxSeq)
        self.attnScratch = [Float](repeating: 0, count: s * d)
        self.xNormF16Scratch = [Float16](repeating: 0, count: d)

        // Use ALL Super+Performance cores (e.g. 2 Super + 4 Perf = 6 on M6, 4 P-cores on M1-M4), avoiding E-core stragglers!
        let fastCores = Self.detectFastCoreCount()
        self.lmHeadThreads = (v * d >= 262_144) ? fastCores : 1
        self.partialBestVal = [Float](repeating: -.greatestFiniteMagnitude, count: self.lmHeadThreads)
        self.partialBestIdx = [Int](repeating: 0, count: self.lmHeadThreads)
    }

    private static func detectFastCoreCount() -> Int {
        func sysctlInt(_ name: String) -> Int {
            var val: Int32 = 0
            var size = MemoryLayout<Int32>.size
            return sysctlbyname(name, &val, &size, nil, 0) == 0 ? Int(val) : 0
        }
        let nLevels = sysctlInt("hw.nperflevels")
        if nLevels >= 3 {
            // Apple M6+ (Super + Performance + Efficiency): use Super + Performance
            let fast = sysctlInt("hw.perflevel0.physicalcpu") + sysctlInt("hw.perflevel1.physicalcpu")
            if fast > 0 { return min(8, fast) }
        } else if nLevels == 2 {
            let p = sysctlInt("hw.perflevel0.physicalcpu")
            if p > 0 { return min(8, p) }
        }
        return max(1, min(6, ProcessInfo.processInfo.activeProcessorCount))
    }

    public func reset() {
        lastMaskPos = -1
        for l in 0..<config.numLayers {
            if !kCache[l].isEmpty {
                kCache[l].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
                vCache[l].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            }
            if usesSingleDispatchDecode {
                IOSurfaceLock(surfKCache[l].surface, [], nil)
                IOSurfaceGetBaseAddress(surfKCache[l].surface).initializeMemory(as: UInt8.self, repeating: 0, count: config.dim * maxSeq * 2)
                IOSurfaceUnlock(surfKCache[l].surface, [], nil)
                IOSurfaceLock(surfVCache[l].surface, [], nil)
                IOSurfaceGetBaseAddress(surfVCache[l].surface).initializeMemory(as: UInt8.self, repeating: 0, count: config.dim * maxSeq * 2)
                IOSurfaceUnlock(surfVCache[l].surface, [], nil)
            }
        }
    }

    // MARK: - Zero-Alloc Direct Strided IOSurface Helpers

    /// Updates `surfMask` (`[1, 1, 1, maxSeq]` fp16) so positions `0..<pos` are `0.0` and `pos..<maxSeq` are `-1e4`.
    @inline(__always)
    private func prepareMaskSurface(pos: Int) {
        if pos == lastMaskPos { return }
        IOSurfaceLock(surfMask.surface, [], nil)
        let dst = IOSurfaceGetBaseAddress(surfMask.surface).assumingMemoryBound(to: Float16.self)
        let negInf = Float16(-10000.0)
        if lastMaskPos >= 0 && pos == lastMaskPos + 1 && lastMaskPos < maxSeq {
            // Fast O(1) incremental advance (2-byte write!)
            dst[lastMaskPos] = Float16(0.0)
        } else {
            let limit = min(pos, maxSeq)
            for i in 0..<limit { dst[i] = Float16(0.0) }
            for i in limit..<maxSeq { dst[i] = negInf }
        }
        IOSurfaceUnlock(surfMask.surface, [], nil)
        lastMaskPos = pos
    }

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

    /// Copies `count` columns from `outK`/`outV` (`[1, D, 1, S]` fp16) straight into ANE KV IOSurfaces
    /// (`[1, H, HD, maxSeq]` fp16 == `[D, maxSeq]` fp16!) at positions `startPos ..< startPos + count`.
    @inline(__always)
    private func scatterQKVToANESurfaces(layer: Int, startPos: Int, count: Int) {
        let d = config.dim, s = Self.bucketS, ms = maxSeq
        IOSurfaceLock(outK.surface, .readOnly, nil)
        IOSurfaceLock(surfKCache[layer].surface, [], nil)
        let kSrc = IOSurfaceGetBaseAddress(outK.surface).assumingMemoryBound(to: Float16.self)
        let kDst = IOSurfaceGetBaseAddress(surfKCache[layer].surface).assumingMemoryBound(to: Float16.self)
        if count == 1 {
            for c in 0..<d { kDst[c * ms + startPos] = kSrc[c * s] }
        } else {
            for c in 0..<d {
                let sRow = kSrc.advanced(by: c * s)
                let dRow = kDst.advanced(by: c * ms + startPos)
                for t in 0..<count { dRow[t] = sRow[t] }
            }
        }
        IOSurfaceUnlock(surfKCache[layer].surface, [], nil)
        IOSurfaceUnlock(outK.surface, .readOnly, nil)

        IOSurfaceLock(outV.surface, .readOnly, nil)
        IOSurfaceLock(surfVCache[layer].surface, [], nil)
        let vSrc = IOSurfaceGetBaseAddress(outV.surface).assumingMemoryBound(to: Float16.self)
        let vDst = IOSurfaceGetBaseAddress(surfVCache[layer].surface).assumingMemoryBound(to: Float16.self)
        if count == 1 {
            for c in 0..<d { vDst[c * ms + startPos] = vSrc[c * s] }
        } else {
            for c in 0..<d {
                let sRow = vSrc.advanced(by: c * s)
                let dRow = vDst.advanced(by: c * ms + startPos)
                for t in 0..<count { dRow[t] = sRow[t] }
            }
        }
        IOSurfaceUnlock(surfVCache[layer].surface, [], nil)
        IOSurfaceUnlock(outV.surface, .readOnly, nil)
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

                                    vDSP_mmul(kHead, 1, qHead, 1, sBase, 1, vDSP_Length(seqLen), 1, vDSP_Length(hd))
                                    var sc = scale
                                    vDSP_vsmul(sBase, 1, &sc, sBase, 1, vDSP_Length(seqLen))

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

        // Native ARM64 FP16 SIMD8 (FMLA.8H) across 4 output rows simultaneously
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

    /// Multi-fast-core 4-row-unrolled native ARM64 FP16 SIMD8 GEMV with fused in-register argmax.
    private func argmaxLMHead(xPtr: UnsafePointer<Float16>) -> Int {
        let v = config.vocabSize
        let d = config.dim
        let threads = lmHeadThreads
        let rowsPerThread = (v + threads - 1) / threads

        lmHeadF16.withUnsafeBufferPointer { wBuf in
            let wPtr = wBuf.baseAddress!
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

        if usesSingleDispatchDecode {
            let d = config.dim, ms = maxSeq
            let nLayers = config.numLayers
            prepareMaskSurface(pos: pos)

            // Contiguous 2 KB memcpy of embedF16[token] into surfStepX ([1, 1, 1, D] fp16)
            IOSurfaceLock(surfStepX.surface, [], nil)
            let dstX = IOSurfaceGetBaseAddress(surfStepX.surface)
            embedF16.withUnsafeBufferPointer { emb in
                dstX.copyMemory(from: emb.baseAddress!.advanced(by: token * d), byteCount: d * 2)
            }
            IOSurfaceUnlock(surfStepX.surface, [], nil)

            for l in 0..<nLayers {
                guard let stepProg = progs[l].fusedStep else { break }
                // SINGLE ANE DISPATCH: Pre-Attn RMSNorm + QKV + Causal Attention + Wo + Res1 + SwiGLU FFN + Res2 (+ Final RMSNorm)
                try stepProg.evaluate(
                    inputs: [surfKCache[l], surfMask, surfVCache[l], surfStepX],
                    outputs: [surfStepOut]
                )
                if isCancelled() { return nil }

                // Read packed [1, 1, 3, D] output in ONE lock: [0..<D]=K, [D..<2D]=V, [2D..<3D]=Y
                IOSurfaceLock(surfStepOut.surface, .readOnly, nil)
                let outPtr = IOSurfaceGetBaseAddress(surfStepOut.surface).assumingMemoryBound(to: Float16.self)

                IOSurfaceLock(surfKCache[l].surface, [], nil)
                let kDst = IOSurfaceGetBaseAddress(surfKCache[l].surface).assumingMemoryBound(to: Float16.self)
                for c in 0..<d { kDst[c * ms + pos] = outPtr[c] }
                IOSurfaceUnlock(surfKCache[l].surface, [], nil)

                IOSurfaceLock(surfVCache[l].surface, [], nil)
                let vDst = IOSurfaceGetBaseAddress(surfVCache[l].surface).assumingMemoryBound(to: Float16.self)
                let vSrc = outPtr.advanced(by: d)
                for c in 0..<d { vDst[c * ms + pos] = vSrc[c] }
                IOSurfaceUnlock(surfVCache[l].surface, [], nil)

                let ySrc = outPtr.advanced(by: 2 * d)
                if l + 1 < nLayers {
                    IOSurfaceLock(surfStepX.surface, [], nil)
                    IOSurfaceGetBaseAddress(surfStepX.surface).copyMemory(from: ySrc, byteCount: d * 2)
                    IOSurfaceUnlock(surfStepX.surface, [], nil)
                    IOSurfaceUnlock(surfStepOut.surface, .readOnly, nil)
                } else {
                    // Run argmaxLMHead directly from the locked IOSurface pointer (zero copy!)
                    let bestTok = argmaxLMHead(xPtr: ySrc)
                    IOSurfaceUnlock(surfStepOut.surface, .readOnly, nil)
                    return bestTok
                }
            }
        }

        // 2-dispatch fallback path
        writeEmbeddingsToSurface([token], buf: surfX)
        var curX = surfX
        var nextX = surfOut
        let nLayers = config.numLayers
        for l in 0..<nLayers {
            let p = progs[l]
            try p.qkv.evaluate(inputs: [curX], outputs: [outK, outQ, outV])
            scatterQKVFromSurfaces(layer: l, startPos: pos, count: 1, needQ: true)
            if isCancelled() { return nil }
            runAttention(layer: l, startPos: pos, count: 1)

            writeBatchToSurface(attnScratch, count: 1, buf: surfAttn)
            try p.woFFN!.evaluate(inputs: [surfAttn, curX], outputs: [nextX])
            swap(&curX, &nextX)
            if isCancelled() { return nil }
        }

        readSingleColumnF16(curX, into: &xNormF16Scratch)
        if isCancelled() { return nil }
        return xNormF16Scratch.withUnsafeBufferPointer { argmaxLMHead(xPtr: $0.baseAddress!) }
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
            if usesSingleDispatchDecode {
                scatterQKVToANESurfaces(layer: l, startPos: pos, count: 1)
            }
            if !usesSingleDispatchDecode || !isLast {
                scatterQKVFromSurfaces(layer: l, startPos: pos, count: 1, needQ: !isLast)
            }
            if !isLast {
                runAttention(layer: l, startPos: pos, count: 1)
                writeBatchToSurface(attnScratch, count: 1, buf: surfAttn)
                try p.woFFN!.evaluate(inputs: [surfAttn, curX], outputs: [nextX])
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
                if usesSingleDispatchDecode {
                    scatterQKVToANESurfaces(layer: l, startPos: idx, count: count)
                }
                if !usesSingleDispatchDecode || !isLast {
                    scatterQKVFromSurfaces(layer: l, startPos: idx, count: count, needQ: !isLast)
                }
                if !isLast {
                    runAttention(layer: l, startPos: idx, count: count)
                    writeBatchToSurface(attnScratch, count: count, buf: surfAttn)
                    try p.woFFN!.evaluate(inputs: [surfAttn, curX], outputs: [nextX])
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
