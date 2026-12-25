// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Foundation
import Reference

/// Ultra-fast frozen Transformer teacher compiled directly to Apple Neural Engine Door 1 (`BLOBFILE` `conv`).
///
/// Each transformer layer fuses **ALL operations** into **ONE single static-compiled ANE program**:
/// `RMSNorm1 -> Q/K/V conv (gamma folded!) -> Multi-Head Causal Attention -> Wo conv -> Res1 -> RMSNorm2 -> W1/W3 SwiGLU (gamma folded!) -> W2 conv -> Res2`
/// ping-ponging two `IOSurfaceBuffer`s with **ZERO CPU reads/writes between layers**, and packs `aneBatch`
/// sequences into the spatial `H` dimension `[1, D, B, S]` so `1x1` convolutions read the 85M+ weights from DRAM
/// **`B` times fewer times** — cutting memory contention with the concurrent Metal 4.1 FP8 GPU student!
public final class FrozenANETeacher: @unchecked Sendable {
    private static let minSurfaceBytes = 49_152

    public let numLayers: Int
    public let shape: TransformerBlockShape
    public let aneBatch: Int
    public let compileMs: Double

    private let layerModels: [ANEModel]
    private let surfMask: IOSurfaceBuffer
    private let surfA: IOSurfaceBuffer
    private let surfB: IOSurfaceBuffer
    private let embedWeights: [Float]
    private let finalGamma: [Float]

    public init(numLayers: Int, shape: TransformerBlockShape, weights: FullLMWeights, aneBatch: Int = 1) throws {
        self.numLayers = numLayers
        self.shape = shape
        self.aneBatch = max(1, aneBatch)
        self.embedWeights = weights.embed
        self.finalGamma = weights.finalGamma

        let d = shape.dim, h = shape.hidden, s = shape.seq
        let heads = shape.heads, hd = shape.headDim
        let b = self.aneBatch
        let t0 = DispatchTime.now().uptimeNanoseconds

        /// Mathematically folds RMSNorm gamma into weight columns: `(x * gamma) @ W^T == x @ (W * diag(gamma))^T`!
        func foldGamma(_ w: [Float], rows: Int, cols: Int, gamma: [Float]) -> [Float] {
            var out = [Float](repeating: 0, count: rows * cols)
            for r in 0..<rows {
                let base = r * cols
                for c in 0..<cols {
                    out[base + c] = w[base + c] * gamma[c]
                }
            }
            return out
        }

        var models: [ANEModel] = []
        models.reserveCapacity(numLayers)
        for l in 0..<numLayers {
            let bw = weights.layers[l]
            let wqF = foldGamma(bw.wq, rows: d, cols: d, gamma: bw.gammaAttn)
            let wkF = foldGamma(bw.wk, rows: d, cols: d, gamma: bw.gammaAttn)
            let wvF = foldGamma(bw.wv, rows: d, cols: d, gamma: bw.gammaAttn)
            let w1F = foldGamma(bw.w1, rows: h, cols: d, gamma: bw.gammaFFN)
            let w3F = foldGamma(bw.w3, rows: h, cols: d, gamma: bw.gammaFFN)

            // Pack all 7 layer weights into ONE single 64-byte-aligned BLOBFILE (macOS 27.2 compliant!)
            let (blob, offs) = BlobFile.encodeMultipleFloat16([
                wqF, wkF, wvF, bw.wo, w1F, w3F, bw.w2,
            ])
            let mil = Self.fusedLayerMIL(
                dim: d, hidden: h, heads: heads, headDim: hd, batch: b, seq: s, eps: shape.rmsEps,
                offs: offs
            )
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob])
            try m.load()
            models.append(m)
        }
        self.layerModels = models
        self.compileMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

        // Multi-input programs require uniform-size input IOSurfaces >= 49 KB
        let dbsBytes = d * b * s * 2
        let maskBytes = s * s * 2
        let surfBytes = max(dbsBytes, maskBytes, Self.minSurfaceBytes)
        self.surfMask = try IOSurfaceBuffer(byteCount: surfBytes)
        self.surfA = try IOSurfaceBuffer(byteCount: surfBytes)
        self.surfB = try IOSurfaceBuffer(byteCount: surfBytes)

        var mask = [Float](repeating: 0, count: s * s)
        for i in 0..<s {
            for j in (i + 1)..<s {
                mask[i * s + j] = -1e4
            }
        }
        try surfMask.writeFloat16(from: mask)
    }

    deinit {
        for m in layerModels { try? m.unload() }
    }

    /// Runs `aneBatch` sequences simultaneously through ALL `numLayers` of the frozen teacher purely on
    /// the Apple Neural Engine and returns row-major `[aneBatch * seq, dim]` normalized hidden states!
    public func forwardHiddenStatesSV(inputs: [Int]) throws -> [Float] {
        let d = shape.dim, s = shape.seq, b = aneBatch
        let bs = b * s
        guard inputs.count == bs else {
            throw EngineError.invalidInput(detail: "FrozenANETeacher expected \(bs) tokens, got \(inputs.count)")
        }
        // Gather [D, B*S] channel-first embeddings into surfA (identical layout to [1, D, B, S]!)
        var x = [Float](repeating: 0, count: d * bs)
        embedWeights.withUnsafeBufferPointer { emb in
            x.withUnsafeMutableBufferPointer { dst in
                let eBase = emb.baseAddress!
                let dBase = dst.baseAddress!
                for t in 0..<bs {
                    let row = eBase.advanced(by: inputs[t] * d)
                    for c in 0..<d {
                        dBase[c * bs + t] = row[c]
                    }
                }
            }
        }
        try surfA.writeFloat16(from: x)

        var curIn = surfA
        var curOut = surfB
        for m in layerModels {
            // Alphabetical input order: a_mask, b_x
            try m.evaluate(inputs: [surfMask, curIn], outputs: [curOut])
            swap(&curIn, &curOut)
        }

        let finalDBS = try curIn.readFloat16AsFloat32(count: d * bs)
        let (xNormDBS, _) = TransformerBlockRef.rmsNormForward(
            x: finalDBS, gamma: finalGamma, dim: d, seq: bs, eps: shape.rmsEps
        )
        var xNormBSD = [Float](repeating: 0, count: bs * d)
        vDSP_mtrans(xNormDBS, 1, &xNormBSD, 1, vDSP_Length(bs), vDSP_Length(d))
        return xNormBSD
    }

    // MARK: - Spatial-Batched Fused Full-Layer Door 1 Single-BLOBFILE MIL Generator

    private static func fusedLayerMIL(
        dim d: Int, hidden h: Int, heads: Int, headDim hd: Int, batch b: Int, seq s: Int, eps: Float,
        offs: [UInt64]
    ) -> String {
        let scaleStr = String(format: "%.6f", 1.0 / sqrt(Float(hd)))
        let invDStr = String(format: "%.8f", 1.0 / Float(d))
        let epsStr = String(format: "%.7f", eps)
        let bh = b * heads

        let qkvToHeadsMIL: String
        let headsToOutMIL: String
        if b == 1 {
            qkvToHeadsMIL = """
                tensor<int32, [4]> shH = const()[name = string("shH"), val = tensor<int32, [4]>([1, \(heads), \(hd), \(s)])];
                tensor<int32, [4]> shD = const()[name = string("shD"), val = tensor<int32, [4]>([1, \(d), 1, \(s)])];
                tensor<fp16, [1, \(heads), \(hd), \(s)]> qh = reshape(shape = shH, x = q4)[name = string("qh")];
                tensor<fp16, [1, \(heads), \(hd), \(s)]> kh = reshape(shape = shH, x = k4)[name = string("kh")];
                tensor<fp16, [1, \(heads), \(hd), \(s)]> vh = reshape(shape = shH, x = v4)[name = string("vh")];
            """
            headsToOutMIL = """
                tensor<fp16, [1, \(d), 1, \(s)]> attn = reshape(shape = shD, x = oh)[name = string("attn")];
            """
        } else {
            // [1, D, B, S] -> transpose(0,2,1,3) -> [1, B, D, S] -> reshape -> [1, B*heads, hd, S]
            qkvToHeadsMIL = """
                tensor<int32, [4]> permBD = const()[name = string("permBD"), val = tensor<int32, [4]>([0, 2, 1, 3])];
                tensor<int32, [4]> shH = const()[name = string("shH"), val = tensor<int32, [4]>([1, \(bh), \(hd), \(s)])];
                tensor<int32, [4]> shBD = const()[name = string("shBD"), val = tensor<int32, [4]>([1, \(b), \(d), \(s)])];
                tensor<fp16, [1, \(b), \(d), \(s)]> qb = transpose(perm = permBD, x = q4)[name = string("qb")];
                tensor<fp16, [1, \(b), \(d), \(s)]> kb = transpose(perm = permBD, x = k4)[name = string("kb")];
                tensor<fp16, [1, \(b), \(d), \(s)]> vb = transpose(perm = permBD, x = v4)[name = string("vb")];
                tensor<fp16, [1, \(bh), \(hd), \(s)]> qh = reshape(shape = shH, x = qb)[name = string("qh")];
                tensor<fp16, [1, \(bh), \(hd), \(s)]> kh = reshape(shape = shH, x = kb)[name = string("kh")];
                tensor<fp16, [1, \(bh), \(hd), \(s)]> vh = reshape(shape = shH, x = vb)[name = string("vh")];
            """
            headsToOutMIL = """
                tensor<fp16, [1, \(b), \(d), \(s)]> ob = reshape(shape = shBD, x = oh)[name = string("ob")];
                tensor<fp16, [1, \(d), \(b), \(s)]> attn = transpose(perm = permBD, x = ob)[name = string("attn")];
            """
        }

        return """
        program(1.3)
        [buildInfo = dict<string, string>({
            {"coremlc-component-MIL", "3520.4.1"},
            {"coremlc-version", "3520.5.1"}
        })]
        {
            func main<ios18>(
                tensor<fp16, [1, 1, \(s), \(s)]> a_mask,
                tensor<fp16, [1, \(d), \(b), \(s)]> b_x
            ) {
                tensor<fp16, [\(d), \(d), 1, 1]> Wq = const()[name = string("Wq"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[0]))))];
                tensor<fp16, [\(d), \(d), 1, 1]> Wk = const()[name = string("Wk"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[1]))))];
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
                bool kd = const()[name = string("kd"), val = bool(true)];
                tensor<fp16, []> invD = const()[name = string("invD"), val = fp16(\(invDStr))];
                tensor<fp16, []> epsC = const()[name = string("epsC"), val = fp16(\(epsStr))];
                tensor<fp16, []> nhalf = const()[name = string("nhalf"), val = fp16(-0.5)];

                // Pre-Attention RMSNorm (gamma folded into Wq/Wk/Wv)
                tensor<fp16, [1, \(d), \(b), \(s)]> x_sq1 = mul(x = b_x, y = b_x)[name = string("x_sq1")];
                tensor<fp16, [1, 1, \(b), \(s)]> sum1 = reduce_sum(axes = axC, keep_dims = kd, x = x_sq1)[name = string("sum1")];
                tensor<fp16, [1, 1, \(b), \(s)]> ms1 = mul(x = sum1, y = invD)[name = string("ms1")];
                tensor<fp16, [1, 1, \(b), \(s)]> v1 = add(x = ms1, y = epsC)[name = string("v1")];
                tensor<fp16, [1, 1, \(b), \(s)]> r1 = pow(x = v1, y = nhalf)[name = string("r1")];
                tensor<fp16, [1, \(d), \(b), \(s)]> xn1 = mul(x = b_x, y = r1)[name = string("xn1")];

                // Q, K, V 1x1 baked BLOBFILE convolutions (weights read ONCE for all B sequences!)
                tensor<fp16, [1, \(d), \(b), \(s)]> q4 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wq, x = xn1)[name = string("q4")];
                tensor<fp16, [1, \(d), \(b), \(s)]> k4 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wk, x = xn1)[name = string("k4")];
                tensor<fp16, [1, \(d), \(b), \(s)]> v4 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wv, x = xn1)[name = string("v4")];

                // Multi-Head Causal Attention across B*heads
                tensor<int32, [4]> perm = const()[name = string("perm"), val = tensor<int32, [4]>([0, 1, 3, 2])];
                bool tx = const()[name = string("tx"), val = bool(false)];
                bool ty = const()[name = string("ty"), val = bool(false)];
                tensor<fp16, []> sc = const()[name = string("sc"), val = fp16(\(scaleStr))];
                tensor<int32, []> axSm = const()[name = string("axSm"), val = int32(-1)];

        \(qkvToHeadsMIL)
                tensor<fp16, [1, \(bh), \(s), \(hd)]> qt = transpose(perm = perm, x = qh)[name = string("qt")];
                tensor<fp16, [1, \(bh), \(s), \(s)]> raw = matmul(transpose_x = tx, transpose_y = ty, x = qt, y = kh)[name = string("raw")];
                tensor<fp16, [1, \(bh), \(s), \(s)]> scaled = mul(x = raw, y = sc)[name = string("scaled")];
                tensor<fp16, [1, \(bh), \(s), \(s)]> masked = add(x = scaled, y = a_mask)[name = string("masked")];
                tensor<fp16, [1, \(bh), \(s), \(s)]> probs = softmax(axis = axSm, x = masked)[name = string("probs")];
                tensor<fp16, [1, \(bh), \(s), \(hd)]> vt = transpose(perm = perm, x = vh)[name = string("vt")];
                tensor<fp16, [1, \(bh), \(s), \(hd)]> ot = matmul(transpose_x = tx, transpose_y = ty, x = probs, y = vt)[name = string("ot")];
                tensor<fp16, [1, \(bh), \(hd), \(s)]> oh = transpose(perm = perm, x = ot)[name = string("oh")];
        \(headsToOutMIL)

                // Wo + Residual 1
                tensor<fp16, [1, \(d), \(b), \(s)]> oproj = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wo, x = attn)[name = string("oproj")];
                tensor<fp16, [1, \(d), \(b), \(s)]> x2 = add(x = b_x, y = oproj)[name = string("x2")];

                // Pre-FFN RMSNorm (gamma folded into W1/W3)
                tensor<fp16, [1, \(d), \(b), \(s)]> x_sq2 = mul(x = x2, y = x2)[name = string("x_sq2")];
                tensor<fp16, [1, 1, \(b), \(s)]> sum2 = reduce_sum(axes = axC, keep_dims = kd, x = x_sq2)[name = string("sum2")];
                tensor<fp16, [1, 1, \(b), \(s)]> ms2 = mul(x = sum2, y = invD)[name = string("ms2")];
                tensor<fp16, [1, 1, \(b), \(s)]> v2 = add(x = ms2, y = epsC)[name = string("v2")];
                tensor<fp16, [1, 1, \(b), \(s)]> r2 = pow(x = v2, y = nhalf)[name = string("r2")];
                tensor<fp16, [1, \(d), \(b), \(s)]> xn2 = mul(x = x2, y = r2)[name = string("xn2")];

                // Fused SwiGLU FFN + Residual 2
                tensor<fp16, [1, \(h), \(b), \(s)]> h1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W1, x = xn2)[name = string("h1")];
                tensor<fp16, [1, \(h), \(b), \(s)]> h3 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W3, x = xn2)[name = string("h3")];
                tensor<fp16, [1, \(h), \(b), \(s)]> sig = sigmoid(x = h1)[name = string("sig")];
                tensor<fp16, [1, \(h), \(b), \(s)]> silu = mul(x = h1, y = sig)[name = string("silu")];
                tensor<fp16, [1, \(h), \(b), \(s)]> gate = mul(x = silu, y = h3)[name = string("gate")];
                tensor<fp16, [1, \(d), \(b), \(s)]> ffn = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W2, x = gate)[name = string("ffn")];
                tensor<fp16, [1, \(d), \(b), \(s)]> y = add(x = x2, y = ffn)[name = string("y")];
            } -> (y);
        }
        """
    }
}
