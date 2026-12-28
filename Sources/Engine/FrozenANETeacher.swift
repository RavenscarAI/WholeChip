// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Foundation
import Reference

/// Ultra-fast frozen Transformer teacher compiled directly to Apple Neural Engine Door 1 (`BLOBFILE` `conv`).
///
/// Optimizations:
/// - **Multi-layer MIL fusion (2 layers per ANE program)**: halves ANE dispatches and keeps inter-layer
///   activations resident in ANE on-chip SRAM with zero DRAM round-trips.
/// - **1-input baked causal mask**: packs the static `[1, 1, S, S]` causal mask into the single `BLOBFILE`,
///   eliminating the second input IOSurface and uniform-size padding.
/// - **Compile-time `1/sqrt(headDim)` folding into `Wq`**: eliminates the `[1, B*heads, S, S]` attention
///   scaling `mul` op (~300 MB of intermediate tensor traffic saved per 12-layer pass!).
/// - **Fused Final RMSNorm + `[1, D, B, S] -> [1, B, S, D]` transpose on ANE**: eliminates CPU final
///   RMSNorm and `vDSP_mtrans` completely.
/// - **Pre-converted FP16 embedding table + parallel tiled direct IOSurface gather**: zero intermediate
///   FP32 buffers and zero `vImage` conversion on input.
public final class FrozenANETeacher: @unchecked Sendable {
    private static let minSurfaceBytes = 49_152

    public let numLayers: Int
    public let shape: TransformerBlockShape
    public let aneBatch: Int
    public let compileMs: Double

    private let groupModels: [ANEModel]
    private let surfA: IOSurfaceBuffer
    private let surfB: IOSurfaceBuffer
    private let embedWeightsF16: [Float16]

    public init(numLayers: Int, shape: TransformerBlockShape, weights: FullLMWeights, aneBatch: Int = 1) throws {
        self.numLayers = numLayers
        self.shape = shape
        self.aneBatch = max(1, aneBatch)

        // Pre-convert embedding table once to FP16 for direct zero-alloc gather into IOSurface
        var emb16 = [Float16](repeating: 0, count: weights.embed.count)
        if !weights.embed.isEmpty {
            weights.embed.withUnsafeBufferPointer { src in
                emb16.withUnsafeMutableBytes { dst in
                    var sBuf = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                        height: 1, width: vImagePixelCount(weights.embed.count),
                        rowBytes: weights.embed.count * 4
                    )
                    var dBuf = vImage_Buffer(
                        data: dst.baseAddress!,
                        height: 1, width: vImagePixelCount(weights.embed.count),
                        rowBytes: weights.embed.count * 2
                    )
                    vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
                }
            }
        }
        self.embedWeightsF16 = emb16

        let d = shape.dim, h = shape.hidden, s = shape.seq
        let heads = shape.heads, hd = shape.headDim
        let b = self.aneBatch
        let attnScale = 1.0 / sqrt(Float(hd))
        let t0 = DispatchTime.now().uptimeNanoseconds

        /// Mathematically folds RMSNorm gamma (and optional scalar multiplier) into weight columns:
        /// `(x * gamma) @ (W * s)^T == x @ (W * diag(gamma * s))^T`.
        func foldGamma(_ w: [Float], rows: Int, cols: Int, gamma: [Float], extraScale: Float = 1.0) -> [Float] {
            var effGamma = gamma
            if extraScale != 1.0 {
                var sc = extraScale
                vDSP_vsmul(gamma, 1, &sc, &effGamma, 1, vDSP_Length(cols))
            }
            var out = [Float](repeating: 0, count: rows * cols)
            w.withUnsafeBufferPointer { wPtr in
                effGamma.withUnsafeBufferPointer { gPtr in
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

        // Static causal mask [1, 1, S, S] baked directly into each program's single BLOBFILE
        var causalMask = [Float](repeating: 0, count: s * s)
        for i in 0..<s {
            for j in (i + 1)..<s {
                causalMask[i * s + j] = -1e4
            }
        }

        // Fuse 2 layers per ANE program (halves dispatches, keeps intermediate activations in ANE SRAM)
        let layersPerGroup = (numLayers >= 2) ? 2 : 1
        var models: [ANEModel] = []
        models.reserveCapacity((numLayers + layersPerGroup - 1) / layersPerGroup)

        var layerStart = 0
        while layerStart < numLayers {
            let groupLen = min(layersPerGroup, numLayers - layerStart)
            let isLastGroup = (layerStart + groupLen == numLayers)

            var tensors: [[Float]] = [causalMask]
            tensors.reserveCapacity(1 + groupLen * 7 + (isLastGroup ? 1 : 0))
            for k in 0..<groupLen {
                let bw = weights.layers[layerStart + k]
                // Fold both gammaAttn AND 1/sqrt(headDim) into Wq!
                tensors.append(foldGamma(bw.wq, rows: d, cols: d, gamma: bw.gammaAttn, extraScale: attnScale))
                tensors.append(foldGamma(bw.wk, rows: d, cols: d, gamma: bw.gammaAttn))
                tensors.append(foldGamma(bw.wv, rows: d, cols: d, gamma: bw.gammaAttn))
                tensors.append(bw.wo)
                tensors.append(foldGamma(bw.w1, rows: h, cols: d, gamma: bw.gammaFFN))
                tensors.append(foldGamma(bw.w3, rows: h, cols: d, gamma: bw.gammaFFN))
                tensors.append(bw.w2)
            }
            if isLastGroup {
                tensors.append(weights.finalGamma)
            }

            let (blob, offs) = BlobFile.encodeMultipleFloat16(tensors)
            let mil = Self.fusedGroupMIL(
                dim: d, hidden: h, heads: heads, headDim: hd, batch: b, seq: s, eps: shape.rmsEps,
                groupLayers: groupLen, fuseFinalNormAndTranspose: isLastGroup, offs: offs
            )
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob])
            try m.load()
            models.append(m)
            layerStart += groupLen
        }
        self.groupModels = models
        self.compileMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

        let dbsBytes = max(d * b * s * 2, Self.minSurfaceBytes)
        self.surfA = try IOSurfaceBuffer.pageAligned(byteCount: dbsBytes)
        self.surfB = try IOSurfaceBuffer.pageAligned(byteCount: dbsBytes)
    }

    deinit {
        for m in groupModels { try? m.unload() }
    }

    /// Runs `aneBatch` sequences simultaneously through ALL `numLayers` of the frozen teacher purely on
    /// the Apple Neural Engine and leaves the normalized row-major `[aneBatch * seq, dim]` FP16 hidden states
    /// directly in the returned page-aligned `IOSurfaceBuffer` (for zero-copy Metal consumption).
    public func forwardHiddenStatesSurface(inputs: [Int]) throws -> IOSurfaceBuffer {
        let d = shape.dim, s = shape.seq, b = aneBatch
        let bs = b * s
        guard inputs.count == bs else {
            throw EngineError.invalidInput(detail: "FrozenANETeacher expected \(bs) tokens, got \(inputs.count)")
        }

        // Parallel cache-tiled direct FP16 gather: embedWeightsF16 [V, D] -> surfA [D, BS]
        surfA.withUnsafeMutableFloat16Pointer { dstBase, _ in
            embedWeightsF16.withUnsafeBufferPointer { embBuf in
                let eBase = embBuf.baseAddress!
                final class GatherCtx: @unchecked Sendable {
                    let emb: UnsafePointer<Float16>
                    let dst: UnsafeMutablePointer<Float16>
                    let toks: [Int]
                    init(emb: UnsafePointer<Float16>, dst: UnsafeMutablePointer<Float16>, toks: [Int]) {
                        self.emb = emb; self.dst = dst; self.toks = toks
                    }
                }
                let ctx = GatherCtx(emb: eBase, dst: dstBase, toks: inputs)
                let cTile = 32
                let nCTiles = (d + cTile - 1) / cTile
                if bs * d >= 65_536 && nCTiles >= 4 {
                    DispatchQueue.concurrentPerform(iterations: nCTiles) { ct in
                        let cStart = ct * cTile
                        let cEnd = min(cStart + cTile, d)
                        for t in 0..<bs {
                            let row = ctx.emb.advanced(by: ctx.toks[t] * d)
                            for c in cStart..<cEnd {
                                ctx.dst[c * bs + t] = row[c]
                            }
                        }
                    }
                } else {
                    for t in 0..<bs {
                        let row = eBase.advanced(by: inputs[t] * d)
                        for c in 0..<d {
                            dstBase[c * bs + t] = row[c]
                        }
                    }
                }
            }
        }

        var curIn = surfA
        var curOut = surfB
        for m in groupModels {
            try m.evaluate(input: curIn, output: curOut)
            swap(&curIn, &curOut)
        }
        return curIn
    }

    /// Runs `aneBatch` sequences simultaneously through ALL `numLayers` of the frozen teacher purely on
    /// the Apple Neural Engine and returns row-major `[aneBatch * seq, dim]` normalized hidden states!
    public func forwardHiddenStatesSV(inputs: [Int]) throws -> [Float] {
        let outSurf = try forwardHiddenStatesSurface(inputs: inputs)
        return try outSurf.readFloat16AsFloat32(count: aneBatch * shape.seq * shape.dim)
    }

    // MARK: - Multi-Layer Spatial-Batched Fused Door 1 Single-BLOBFILE MIL Generator

    private static func fusedGroupMIL(
        dim d: Int, hidden h: Int, heads: Int, headDim hd: Int, batch b: Int, seq s: Int, eps: Float,
        groupLayers: Int, fuseFinalNormAndTranspose: Bool, offs: [UInt64]
    ) -> String {
        let invDStr = String(format: "%.8f", 1.0 / Float(d))
        let epsStr = String(format: "%.7f", eps)
        let bh = b * heads

        var body: [String] = []
        body.reserveCapacity(32 + groupLayers * 36)

        body.append("""
                tensor<fp16, [1, 1, \(s), \(s)]> a_mask = const()[name = string("a_mask"), val = tensor<fp16, [1, 1, \(s), \(s)]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[0]))))];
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
                tensor<int32, [4]> perm = const()[name = string("perm"), val = tensor<int32, [4]>([0, 1, 3, 2])];
                bool tx = const()[name = string("tx"), val = bool(false)];
                bool ty = const()[name = string("ty"), val = bool(false)];
                tensor<int32, []> axSm = const()[name = string("axSm"), val = int32(-1)];
        """)
        if b == 1 {
            body.append("""
                tensor<int32, [4]> shH = const()[name = string("shH"), val = tensor<int32, [4]>([1, \(heads), \(hd), \(s)])];
                tensor<int32, [4]> shD = const()[name = string("shD"), val = tensor<int32, [4]>([1, \(d), 1, \(s)])];
            """)
        } else {
            body.append("""
                tensor<int32, [4]> permBD = const()[name = string("permBD"), val = tensor<int32, [4]>([0, 2, 1, 3])];
                tensor<int32, [4]> shH = const()[name = string("shH"), val = tensor<int32, [4]>([1, \(bh), \(hd), \(s)])];
                tensor<int32, [4]> shBD = const()[name = string("shBD"), val = tensor<int32, [4]>([1, \(b), \(d), \(s)])];
            """)
        }

        for k in 0..<groupLayers {
            let base = 1 + k * 7
            let xin = (k == 0) ? "x0" : "y\(k - 1)"
            let xout = "y\(k)"
            let p = "l\(k)_"

            body.append("""
                tensor<fp16, [\(d), \(d), 1, 1]> \(p)Wq = const()[name = string("\(p)Wq"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[base + 0]))))];
                tensor<fp16, [\(d), \(d), 1, 1]> \(p)Wk = const()[name = string("\(p)Wk"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[base + 1]))))];
                tensor<fp16, [\(d), \(d), 1, 1]> \(p)Wv = const()[name = string("\(p)Wv"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[base + 2]))))];
                tensor<fp16, [\(d), \(d), 1, 1]> \(p)Wo = const()[name = string("\(p)Wo"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[base + 3]))))];
                tensor<fp16, [\(h), \(d), 1, 1]> \(p)W1 = const()[name = string("\(p)W1"), val = tensor<fp16, [\(h), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[base + 4]))))];
                tensor<fp16, [\(h), \(d), 1, 1]> \(p)W3 = const()[name = string("\(p)W3"), val = tensor<fp16, [\(h), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[base + 5]))))];
                tensor<fp16, [\(d), \(h), 1, 1]> \(p)W2 = const()[name = string("\(p)W2"), val = tensor<fp16, [\(d), \(h), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[base + 6]))))];

                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)xsq1 = mul(x = \(xin), y = \(xin))[name = string("\(p)xsq1")];
                tensor<fp16, [1, 1, \(b), \(s)]> \(p)sum1 = reduce_sum(axes = axC, keep_dims = kd, x = \(p)xsq1)[name = string("\(p)sum1")];
                tensor<fp16, [1, 1, \(b), \(s)]> \(p)ms1 = mul(x = \(p)sum1, y = invD)[name = string("\(p)ms1")];
                tensor<fp16, [1, 1, \(b), \(s)]> \(p)v1 = add(x = \(p)ms1, y = epsC)[name = string("\(p)v1")];
                tensor<fp16, [1, 1, \(b), \(s)]> \(p)r1 = pow(x = \(p)v1, y = nhalf)[name = string("\(p)r1")];
                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)xn1 = mul(x = \(xin), y = \(p)r1)[name = string("\(p)xn1")];

                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)q4 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = \(p)Wq, x = \(p)xn1)[name = string("\(p)q4")];
                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)k4 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = \(p)Wk, x = \(p)xn1)[name = string("\(p)k4")];
                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)v4 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = \(p)Wv, x = \(p)xn1)[name = string("\(p)v4")];
            """)

            if b == 1 {
                body.append("""
                tensor<fp16, [1, \(heads), \(hd), \(s)]> \(p)qh = reshape(shape = shH, x = \(p)q4)[name = string("\(p)qh")];
                tensor<fp16, [1, \(heads), \(hd), \(s)]> \(p)kh = reshape(shape = shH, x = \(p)k4)[name = string("\(p)kh")];
                tensor<fp16, [1, \(heads), \(hd), \(s)]> \(p)vh = reshape(shape = shH, x = \(p)v4)[name = string("\(p)vh")];
                """)
            } else {
                body.append("""
                tensor<fp16, [1, \(b), \(d), \(s)]> \(p)qb = transpose(perm = permBD, x = \(p)q4)[name = string("\(p)qb")];
                tensor<fp16, [1, \(b), \(d), \(s)]> \(p)kb = transpose(perm = permBD, x = \(p)k4)[name = string("\(p)kb")];
                tensor<fp16, [1, \(b), \(d), \(s)]> \(p)vb = transpose(perm = permBD, x = \(p)v4)[name = string("\(p)vb")];
                tensor<fp16, [1, \(bh), \(hd), \(s)]> \(p)qh = reshape(shape = shH, x = \(p)qb)[name = string("\(p)qh")];
                tensor<fp16, [1, \(bh), \(hd), \(s)]> \(p)kh = reshape(shape = shH, x = \(p)kb)[name = string("\(p)kh")];
                tensor<fp16, [1, \(bh), \(hd), \(s)]> \(p)vh = reshape(shape = shH, x = \(p)vb)[name = string("\(p)vh")];
                """)
            }

            // Explicit causal attention with 1/sqrt(hd) already folded into Wq (zero scale-mul op!)
            body.append("""
                tensor<fp16, [1, \(bh), \(s), \(hd)]> \(p)qt = transpose(perm = perm, x = \(p)qh)[name = string("\(p)qt")];
                tensor<fp16, [1, \(bh), \(s), \(s)]> \(p)raw = matmul(transpose_x = tx, transpose_y = ty, x = \(p)qt, y = \(p)kh)[name = string("\(p)raw")];
                tensor<fp16, [1, \(bh), \(s), \(s)]> \(p)masked = add(x = \(p)raw, y = a_mask)[name = string("\(p)masked")];
                tensor<fp16, [1, \(bh), \(s), \(s)]> \(p)probs = softmax(axis = axSm, x = \(p)masked)[name = string("\(p)probs")];
                tensor<fp16, [1, \(bh), \(s), \(hd)]> \(p)vt = transpose(perm = perm, x = \(p)vh)[name = string("\(p)vt")];
                tensor<fp16, [1, \(bh), \(s), \(hd)]> \(p)ot = matmul(transpose_x = tx, transpose_y = ty, x = \(p)probs, y = \(p)vt)[name = string("\(p)ot")];
                tensor<fp16, [1, \(bh), \(hd), \(s)]> \(p)oh = transpose(perm = perm, x = \(p)ot)[name = string("\(p)oh")];
            """)

            if b == 1 {
                body.append("""
                tensor<fp16, [1, \(d), 1, \(s)]> \(p)attn = reshape(shape = shD, x = \(p)oh)[name = string("\(p)attn")];
                """)
            } else {
                body.append("""
                tensor<fp16, [1, \(b), \(d), \(s)]> \(p)ob = reshape(shape = shBD, x = \(p)oh)[name = string("\(p)ob")];
                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)attn = transpose(perm = permBD, x = \(p)ob)[name = string("\(p)attn")];
                """)
            }

            body.append("""
                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)oproj = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = \(p)Wo, x = \(p)attn)[name = string("\(p)oproj")];
                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)x2 = add(x = \(xin), y = \(p)oproj)[name = string("\(p)x2")];

                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)xsq2 = mul(x = \(p)x2, y = \(p)x2)[name = string("\(p)xsq2")];
                tensor<fp16, [1, 1, \(b), \(s)]> \(p)sum2 = reduce_sum(axes = axC, keep_dims = kd, x = \(p)xsq2)[name = string("\(p)sum2")];
                tensor<fp16, [1, 1, \(b), \(s)]> \(p)ms2 = mul(x = \(p)sum2, y = invD)[name = string("\(p)ms2")];
                tensor<fp16, [1, 1, \(b), \(s)]> \(p)v2 = add(x = \(p)ms2, y = epsC)[name = string("\(p)v2")];
                tensor<fp16, [1, 1, \(b), \(s)]> \(p)r2 = pow(x = \(p)v2, y = nhalf)[name = string("\(p)r2")];
                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)xn2 = mul(x = \(p)x2, y = \(p)r2)[name = string("\(p)xn2")];

                tensor<fp16, [1, \(h), \(b), \(s)]> \(p)h1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = \(p)W1, x = \(p)xn2)[name = string("\(p)h1")];
                tensor<fp16, [1, \(h), \(b), \(s)]> \(p)h3 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = \(p)W3, x = \(p)xn2)[name = string("\(p)h3")];
                tensor<fp16, [1, \(h), \(b), \(s)]> \(p)sig = sigmoid(x = \(p)h1)[name = string("\(p)sig")];
                tensor<fp16, [1, \(h), \(b), \(s)]> \(p)silu = mul(x = \(p)h1, y = \(p)sig)[name = string("\(p)silu")];
                tensor<fp16, [1, \(h), \(b), \(s)]> \(p)gate = mul(x = \(p)silu, y = \(p)h3)[name = string("\(p)gate")];
                tensor<fp16, [1, \(d), \(b), \(s)]> \(p)ffn = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = \(p)W2, x = \(p)gate)[name = string("\(p)ffn")];
                tensor<fp16, [1, \(d), \(b), \(s)]> \(xout) = add(x = \(p)x2, y = \(p)ffn)[name = string("\(xout)")];
            """)
        }

        let lastLayerOut = "y\(groupLayers - 1)"
        let retVar: String
        if fuseFinalNormAndTranspose {
            let gammaOff = offs[1 + groupLayers * 7]
            body.append("""
                tensor<fp16, [1, \(d), 1, 1]> fGamma = const()[name = string("fGamma"), val = tensor<fp16, [1, \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(gammaOff))))];
                tensor<fp16, [1, \(d), \(b), \(s)]> f_sq = mul(x = \(lastLayerOut), y = \(lastLayerOut))[name = string("f_sq")];
                tensor<fp16, [1, 1, \(b), \(s)]> f_sum = reduce_sum(axes = axC, keep_dims = kd, x = f_sq)[name = string("f_sum")];
                tensor<fp16, [1, 1, \(b), \(s)]> f_ms = mul(x = f_sum, y = invD)[name = string("f_ms")];
                tensor<fp16, [1, 1, \(b), \(s)]> f_v = add(x = f_ms, y = epsC)[name = string("f_v")];
                tensor<fp16, [1, 1, \(b), \(s)]> f_r = pow(x = f_v, y = nhalf)[name = string("f_r")];
                tensor<fp16, [1, \(d), \(b), \(s)]> f_xn = mul(x = \(lastLayerOut), y = f_r)[name = string("f_xn")];
                tensor<fp16, [1, \(d), \(b), \(s)]> f_y = mul(x = f_xn, y = fGamma)[name = string("f_y")];
                tensor<int32, [4]> permOut = const()[name = string("permOut"), val = tensor<int32, [4]>([0, 2, 3, 1])];
                tensor<fp16, [1, \(b), \(s), \(d)]> y_out = transpose(perm = permOut, x = f_y)[name = string("y_out")];
            """)
            retVar = "y_out"
        } else {
            retVar = lastLayerOut
        }

        return """
        program(1.3)
        [buildInfo = dict<string, string>({
            {"coremlc-component-MIL", "3520.4.1"},
            {"coremlc-version", "3520.5.1"}
        })]
        {
            func main<ios18>(tensor<fp16, [1, \(d), \(b), \(s)]> x0) {
        \(body.joined(separator: "\n"))
            } -> (\(retVar));
        }
        """
    }
}
