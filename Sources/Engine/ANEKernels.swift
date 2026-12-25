// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Bridge
import Foundation
import Reference

/// Compiled, reusable Door 1 dynamic MIL kernels for a given `TransformerBlockShape`.
/// All weights are passed dynamically via fp16 IOSurfaces — zero recompilation across layers or steps.
public final class ANEBlockKernels {
    private static let minSurfaceBytes = 49_152

    private static let milHeader = """
        program(1.3)
        [buildInfo = dict<string, string>({
            {"coremlc-component-MIL", "3520.4.1"},
            {"coremlc-version", "3520.5.1"}
        })]
        {
        """

    public let shape: TransformerBlockShape
    public let compileMs: Double

    // Shared dynamic linear kernels (fp16 I/O)
    private let linDDFwd: ANEModel     // [D, D] @ [D, S] -> [D, S]
    private let linDDBwd: ANEModel     // [D, D]^T @ [D, S] -> [D, S]
    private let linHDFwd: ANEModel     // [H, D] @ [D, S] -> [H, S]
    private let linHDBwd: ANEModel     // [H, D]^T @ [H, S] -> [D, S]
    private let linDHFwd: ANEModel     // [D, H] @ [H, S] -> [D, S]
    private let linDHBwd: ANEModel     // [D, H]^T @ [D, S] -> [H, S]

    // Multi-head causal attention kernels (fp16 I/O)
    private let attnFwd: ANEModel
    private let attnBwd: ANEModel

    // Reusable IOSurface scratch buffers (uniform max size per multi-input/output kernel)
    private let ddInA: IOSurfaceBuffer
    private let ddInB: IOSurfaceBuffer
    private let ddOut: IOSurfaceBuffer

    private let hdInA: IOSurfaceBuffer
    private let hdInB: IOSurfaceBuffer
    private let hdFwdOut: IOSurfaceBuffer
    private let hdBwdOut: IOSurfaceBuffer

    private let dhInA: IOSurfaceBuffer
    private let dhInB: IOSurfaceBuffer
    private let dhFwdOut: IOSurfaceBuffer
    private let dhBwdOut: IOSurfaceBuffer

    private let attnInK: IOSurfaceBuffer
    private let attnInMask: IOSurfaceBuffer
    private let attnInQ: IOSurfaceBuffer
    private let attnInV: IOSurfaceBuffer
    private let attnOutO: IOSurfaceBuffer
    private let attnOutP: IOSurfaceBuffer

    private let bwdInDO: IOSurfaceBuffer
    private let bwdInK: IOSurfaceBuffer
    private let bwdInP: IOSurfaceBuffer
    private let bwdInQ: IOSurfaceBuffer
    private let bwdInV: IOSurfaceBuffer
    private let bwdOutDK: IOSurfaceBuffer
    private let bwdOutDQ: IOSurfaceBuffer
    private let bwdOutDV: IOSurfaceBuffer

    public init(shape: TransformerBlockShape) throws {
        self.shape = shape
        let d = shape.dim, h = shape.hidden, s = shape.seq
        let heads = shape.heads, hd = shape.headDim
        let t0 = DispatchTime.now().uptimeNanoseconds

        linDDFwd = try ANEModel(milText: Self.linearMIL(outDim: d, inDim: d, seq: s, transposeW: false))
        linDDBwd = try ANEModel(milText: Self.linearMIL(outDim: d, inDim: d, seq: s, transposeW: true))
        linHDFwd = try ANEModel(milText: Self.linearMIL(outDim: h, inDim: d, seq: s, transposeW: false))
        linHDBwd = try ANEModel(milText: Self.linearMIL(outDim: h, inDim: d, seq: s, transposeW: true))
        linDHFwd = try ANEModel(milText: Self.linearMIL(outDim: d, inDim: h, seq: s, transposeW: false))
        linDHBwd = try ANEModel(milText: Self.linearMIL(outDim: d, inDim: h, seq: s, transposeW: true))
        attnFwd = try ANEModel(milText: Self.attentionForwardMIL(heads: heads, hd: hd, seq: s))
        attnBwd = try ANEModel(milText: Self.attentionBackwardMIL(heads: heads, hd: hd, seq: s))

        for m in [linDDFwd, linDDBwd, linHDFwd, linHDBwd, linDHFwd, linDHBwd, attnFwd, attnBwd] {
            try m.load()
        }
        compileMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

        // Allocate uniform-size fp16 surfaces for multi-input/output kernels (>= 49 KB)
        let ddInBytes = max(d * d * 2, d * s * 2, Self.minSurfaceBytes)
        ddInA = try IOSurfaceBuffer(byteCount: ddInBytes)
        ddInB = try IOSurfaceBuffer(byteCount: ddInBytes)
        ddOut = try IOSurfaceBuffer(byteCount: max(d * s * 2, Self.minSurfaceBytes))

        let hdInBytes = max(h * d * 2, max(d * s * 2, h * s * 2), Self.minSurfaceBytes)
        hdInA = try IOSurfaceBuffer(byteCount: hdInBytes)
        hdInB = try IOSurfaceBuffer(byteCount: hdInBytes)
        hdFwdOut = try IOSurfaceBuffer(byteCount: max(h * s * 2, Self.minSurfaceBytes))
        hdBwdOut = try IOSurfaceBuffer(byteCount: max(d * s * 2, Self.minSurfaceBytes))

        let dhInBytes = max(d * h * 2, max(h * s * 2, d * s * 2), Self.minSurfaceBytes)
        dhInA = try IOSurfaceBuffer(byteCount: dhInBytes)
        dhInB = try IOSurfaceBuffer(byteCount: dhInBytes)
        dhFwdOut = try IOSurfaceBuffer(byteCount: max(d * s * 2, Self.minSurfaceBytes))
        dhBwdOut = try IOSurfaceBuffer(byteCount: max(h * s * 2, Self.minSurfaceBytes))

        let qkvBytes = heads * hd * s * 2
        let maskBytes = s * s * 2
        let probBytes = heads * s * s * 2
        let attnFwdInMax = max(qkvBytes, maskBytes, Self.minSurfaceBytes)
        let attnFwdOutMax = max(qkvBytes, probBytes, Self.minSurfaceBytes)
        attnInK = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        attnInMask = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        attnInQ = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        attnInV = try IOSurfaceBuffer(byteCount: attnFwdInMax)
        attnOutO = try IOSurfaceBuffer(byteCount: attnFwdOutMax)
        attnOutP = try IOSurfaceBuffer(byteCount: attnFwdOutMax)

        // Pre-populate causal mask once (0 for j <= i, -1e4 for j > i)
        var mask = [Float](repeating: 0, count: s * s)
        for i in 0..<s {
            for j in (i + 1)..<s {
                mask[i * s + j] = -1e4
            }
        }
        try attnInMask.writeFloat16(from: mask)

        let attnBwdInMax = max(qkvBytes, probBytes, Self.minSurfaceBytes)
        let attnBwdOutMax = max(qkvBytes, Self.minSurfaceBytes)
        bwdInDO = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdInK = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdInP = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdInQ = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdInV = try IOSurfaceBuffer(byteCount: attnBwdInMax)
        bwdOutDK = try IOSurfaceBuffer(byteCount: attnBwdOutMax)
        bwdOutDQ = try IOSurfaceBuffer(byteCount: attnBwdOutMax)
        bwdOutDV = try IOSurfaceBuffer(byteCount: attnBwdOutMax)
    }

    // MARK: - Linear dispatch

    public var ddSurfaceByteCount: Int { ddInA.byteCount }
    public var hdSurfaceByteCount: Int { hdInA.byteCount }
    public var dhSurfaceByteCount: Int { dhInA.byteCount }

    /// Evaluates `W @ X` or `W^T @ dY` using a caller-owned persistent fp16 weight IOSurface (zero weight upload).
    public func linearDD(weightSurface: IOSurfaceBuffer, input: [Float], transposeWeight: Bool) throws -> [Float] {
        try ddInB.writeFloat16(from: input)
        let model = transposeWeight ? linDDBwd : linDDFwd
        try model.evaluate(inputs: [weightSurface, ddInB], outputs: [ddOut])
        return try ddOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
    }

    public func linearHD(weightSurface: IOSurfaceBuffer, input: [Float], transposeWeight: Bool) throws -> [Float] {
        try hdInB.writeFloat16(from: input)
        if transposeWeight {
            try linHDBwd.evaluate(inputs: [weightSurface, hdInB], outputs: [hdBwdOut])
            return try hdBwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        } else {
            try linHDFwd.evaluate(inputs: [weightSurface, hdInB], outputs: [hdFwdOut])
            return try hdFwdOut.readFloat16AsFloat32(count: shape.hidden * shape.seq)
        }
    }

    public func linearDH(weightSurface: IOSurfaceBuffer, input: [Float], transposeWeight: Bool) throws -> [Float] {
        try dhInB.writeFloat16(from: input)
        if transposeWeight {
            try linDHBwd.evaluate(inputs: [weightSurface, dhInB], outputs: [dhBwdOut])
            return try dhBwdOut.readFloat16AsFloat32(count: shape.hidden * shape.seq)
        } else {
            try linDHFwd.evaluate(inputs: [weightSurface, dhInB], outputs: [dhFwdOut])
            return try dhFwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        }
    }

    public func linearDD(weight: [Float], input: [Float], transposeWeight: Bool) throws -> [Float] {
        try ddInA.writeFloat16(from: weight)
        try ddInB.writeFloat16(from: input)
        let model = transposeWeight ? linDDBwd : linDDFwd
        try model.evaluate(inputs: [ddInA, ddInB], outputs: [ddOut])
        return try ddOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
    }

    /// `transposeWeight == false`: `W[H, D] @ X[D, S] -> [H, S]`.
    /// `transposeWeight == true`: `W^T[D, H] @ dY[H, S] -> [D, S]`.
    public func linearHD(weight: [Float], input: [Float], transposeWeight: Bool) throws -> [Float] {
        try hdInA.writeFloat16(from: weight)
        try hdInB.writeFloat16(from: input)
        if transposeWeight {
            try linHDBwd.evaluate(inputs: [hdInA, hdInB], outputs: [hdBwdOut])
            return try hdBwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        } else {
            try linHDFwd.evaluate(inputs: [hdInA, hdInB], outputs: [hdFwdOut])
            return try hdFwdOut.readFloat16AsFloat32(count: shape.hidden * shape.seq)
        }
    }

    /// `transposeWeight == false`: `W[D, H] @ X[H, S] -> [D, S]`.
    /// `transposeWeight == true`: `W^T[H, D] @ dY[D, S] -> [H, S]`.
    public func linearDH(weight: [Float], input: [Float], transposeWeight: Bool) throws -> [Float] {
        try dhInA.writeFloat16(from: weight)
        try dhInB.writeFloat16(from: input)
        if transposeWeight {
            try linDHBwd.evaluate(inputs: [dhInA, dhInB], outputs: [dhBwdOut])
            return try dhBwdOut.readFloat16AsFloat32(count: shape.hidden * shape.seq)
        } else {
            try linDHFwd.evaluate(inputs: [dhInA, dhInB], outputs: [dhFwdOut])
            return try dhFwdOut.readFloat16AsFloat32(count: shape.dim * shape.seq)
        }
    }

    // MARK: - Attention dispatch

    public func attentionForward(q: [Float], k: [Float], v: [Float]) throws -> (out: [Float], probs: [Float]) {
        try attnInK.writeFloat16(from: k)
        try attnInQ.writeFloat16(from: q)
        try attnInV.writeFloat16(from: v)
        // Alphabetical input order: a_k, b_mask, c_q, d_v
        // Alphabetical output order: o_out, p_probs
        try attnFwd.evaluate(
            inputs: [attnInK, attnInMask, attnInQ, attnInV],
            outputs: [attnOutO, attnOutP]
        )
        let out = try attnOutO.readFloat16AsFloat32(count: shape.dim * shape.seq)
        let probs = try attnOutP.readFloat16AsFloat32(count: shape.heads * shape.seq * shape.seq)
        return (out, probs)
    }

    public func attentionBackward(
        dOut: [Float], q: [Float], k: [Float], v: [Float], probs: [Float]
    ) throws -> (dq: [Float], dk: [Float], dv: [Float]) {
        try bwdInDO.writeFloat16(from: dOut)
        try bwdInK.writeFloat16(from: k)
        try bwdInP.writeFloat16(from: probs)
        try bwdInQ.writeFloat16(from: q)
        try bwdInV.writeFloat16(from: v)
        // Alphabetical input order: a_do, b_k, c_p, d_q, e_v
        // Alphabetical output order: dk_out, dq_out, dv_out
        try attnBwd.evaluate(
            inputs: [bwdInDO, bwdInK, bwdInP, bwdInQ, bwdInV],
            outputs: [bwdOutDK, bwdOutDQ, bwdOutDV]
        )
        let count = shape.dim * shape.seq
        let dk = try bwdOutDK.readFloat16AsFloat32(count: count)
        let dq = try bwdOutDQ.readFloat16AsFloat32(count: count)
        let dv = try bwdOutDV.readFloat16AsFloat32(count: count)
        return (dq, dk, dv)
    }

    // MARK: - MIL Program Generators (written from scratch)

    /// Dynamic linear kernel: `a` = weight `[1, 1, outDim, inDim]`, `b` = input.
    /// When `transposeW == false`: `b` is `[1, 1, inDim, seq]`, `y = a @ b` -> `[1, 1, outDim, seq]`.
    /// When `transposeW == true`: `b` is `[1, 1, outDim, seq]`, `y = a^T @ b` -> `[1, 1, inDim, seq]`.
    private static func linearMIL(outDim: Int, inDim: Int, seq: Int, transposeW: Bool) -> String {
        let bRows = transposeW ? outDim : inDim
        let yRows = transposeW ? inDim : outDim
        let tx = transposeW ? "true" : "false"
        return """
        \(milHeader)
            func main<ios18>(tensor<fp16, [1, 1, \(outDim), \(inDim)]> a, tensor<fp16, [1, 1, \(bRows), \(seq)]> b) {
                bool tx = const()[name = string("tx"), val = bool(\(tx))];
                bool ty = const()[name = string("ty"), val = bool(false)];
                tensor<fp16, [1, 1, \(yRows), \(seq)]> y = matmul(transpose_x = tx, transpose_y = ty, x = a, y = b)[name = string("y")];
            } -> (y);
        }
        """
    }

    /// Multi-head causal attention forward with explicit additive mask (never relies on fused SDPA mask).
    /// Inputs (alphabetical): `a_k`, `b_mask`, `c_q`, `d_v`.
    /// Outputs (alphabetical): `o_out`, `p_probs`.
    private static func attentionForwardMIL(heads: Int, hd: Int, seq: Int) -> String {
        let scale = 1.0 / sqrt(Float(hd))
        return """
        \(milHeader)
            func main<ios18>(
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> a_k,
                tensor<fp16, [1, 1, \(seq), \(seq)]> b_mask,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> c_q,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> d_v
            ) {
                tensor<int32, [4]> perm = const()[name = string("perm"), val = tensor<int32, [4]>([0, 1, 3, 2])];
                bool tx = const()[name = string("tx"), val = bool(false)];
                bool ty = const()[name = string("ty"), val = bool(false)];
                tensor<fp16, [1, \(heads), \(seq), \(hd)]> qt = transpose(perm = perm, x = c_q)[name = string("qt")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> raw = matmul(transpose_x = tx, transpose_y = ty, x = qt, y = a_k)[name = string("raw")];
                tensor<fp16, []> sc = const()[name = string("sc"), val = fp16(\(scale))];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> scaled = mul(x = raw, y = sc)[name = string("scaled")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> masked = add(x = scaled, y = b_mask)[name = string("masked")];
                tensor<int32, []> ax = const()[name = string("ax"), val = int32(-1)];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> p_probs = softmax(axis = ax, x = masked)[name = string("p_probs")];
                tensor<fp16, [1, \(heads), \(seq), \(hd)]> vt = transpose(perm = perm, x = d_v)[name = string("vt")];
                tensor<fp16, [1, \(heads), \(seq), \(hd)]> ot = matmul(transpose_x = tx, transpose_y = ty, x = p_probs, y = vt)[name = string("ot")];
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> o_out = transpose(perm = perm, x = ot)[name = string("o_out")];
            } -> (o_out, p_probs);
        }
        """
    }

    /// Multi-head causal attention backward.
    /// Inputs (alphabetical): `a_do`, `b_k`, `c_p`, `d_q`, `e_v`.
    /// Outputs (alphabetical): `dk_out`, `dq_out`, `dv_out`.
    private static func attentionBackwardMIL(heads: Int, hd: Int, seq: Int) -> String {
        let scale = 1.0 / sqrt(Float(hd))
        return """
        \(milHeader)
            func main<ios18>(
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> a_do,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> b_k,
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> c_p,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> d_q,
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> e_v
            ) {
                bool f = const()[name = string("f"), val = bool(false)];
                bool t = const()[name = string("t"), val = bool(true)];
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> dv_out = matmul(transpose_x = f, transpose_y = f, x = a_do, y = c_p)[name = string("dv_out")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> dp = matmul(transpose_x = t, transpose_y = f, x = a_do, y = e_v)[name = string("dp")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> dp_p = mul(x = dp, y = c_p)[name = string("dp_p")];
                tensor<int32, [1]> ax = const()[name = string("ax"), val = tensor<int32, [1]>([-1])];
                bool kd = const()[name = string("kd"), val = bool(true)];
                tensor<fp16, [1, \(heads), \(seq), 1]> dot = reduce_sum(axes = ax, keep_dims = kd, x = dp_p)[name = string("dot")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> centered = sub(x = dp, y = dot)[name = string("centered")];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> ds_raw = mul(x = c_p, y = centered)[name = string("ds_raw")];
                tensor<fp16, []> sc = const()[name = string("sc"), val = fp16(\(scale))];
                tensor<fp16, [1, \(heads), \(seq), \(seq)]> ds = mul(x = ds_raw, y = sc)[name = string("ds")];
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> dq_out = matmul(transpose_x = f, transpose_y = t, x = b_k, y = ds)[name = string("dq_out")];
                tensor<fp16, [1, \(heads), \(hd), \(seq)]> dk_out = matmul(transpose_x = f, transpose_y = f, x = d_q, y = ds)[name = string("dk_out")];
            } -> (dk_out, dq_out, dv_out);
        }
        """
    }
}
