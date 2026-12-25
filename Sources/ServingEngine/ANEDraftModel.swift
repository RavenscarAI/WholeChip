// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Bridge
import Engine
import Foundation
import HybridEngine
import Reference

public protocol DraftTokenProposer {
    func reset()
    func prefill(tokens: [Int]) throws
    func draftNext(from lastToken: Int, startPos: Int, count k: Int) throws -> [Int]
}

/// Fused static-compiled Neural Engine draft model (Door 1, single packed `BLOBFILE` per program).
/// Reduces a full layer from 7 separate ANE dispatches down to 3 fused dispatches (`QKV`, `Wo`, `SwiGLU FFN`)
/// while respecting macOS 27.2's single-weight-file constraint.
public final class ANEDraftModel: DraftTokenProposer {
    private static let bucketS = 64

    public let config: LMModelConfig
    public let weights: FullLMWeights
    public let maxSeq: Int
    public let compileMs: Double

    private struct FusedLayerProgs {
        let qkv: ANEModel  // 1 input -> 3 outputs (a_k, b_q, c_v) alphabetical
        let wo: ANEModel   // 1 input -> 1 output
        let ffn: ANEModel  // 1 input -> W1/W3/SiLU/W2 fused -> 1 output
    }
    private let progs: [FusedLayerProgs]
    private let inD: IOSurfaceBuffer
    private let outK: IOSurfaceBuffer
    private let outQ: IOSurfaceBuffer
    private let outV: IOSurfaceBuffer
    private let outD: IOSurfaceBuffer

    private var kCache: [[Float]]
    private var vCache: [[Float]]

    public init(config: LMModelConfig, weights: FullLMWeights, maxSeq: Int = 512) throws {
        self.config = config
        self.weights = weights
        self.maxSeq = maxSeq
        let d = config.dim, h = config.hidden, s = Self.bucketS
        let t0 = DispatchTime.now().uptimeNanoseconds

        func compileFusedQKV(_ bw: BlockWeightsFP32) throws -> ANEModel {
            let (blob, offs) = BlobFile.encodeMultipleFloat16([bw.wk, bw.wq, bw.wv])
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
                    tensor<fp16, [1, \(d), 1, \(s)]> a_k = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wk, x = x)[name = string("a_k")];
                    tensor<fp16, [1, \(d), 1, \(s)]> b_q = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wq, x = x)[name = string("b_q")];
                    tensor<fp16, [1, \(d), 1, \(s)]> c_v = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wv, x = x)[name = string("c_v")];
                } -> (a_k, b_q, c_v);
            }
            """
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob])
            try m.load()
            return m
        }

        func compileWo(_ w: [Float]) throws -> ANEModel {
            let blob = BlobFile.encodeFloat16(from: w)
            let mil = """
            program(1.3)
            [buildInfo = dict<string, string>({
                {"coremlc-component-MIL", "3520.4.1"},
                {"coremlc-version", "3520.5.1"}
            })]
            {
                func main<ios18>(tensor<fp16, [1, \(d), 1, \(s)]> x) {
                    tensor<fp16, [\(d), \(d), 1, 1]> Wo = const()[name = string("Wo"), val = tensor<fp16, [\(d), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(64)))];
                    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> gr = const()[name = string("gr"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
                    tensor<fp16, [1, \(d), 1, \(s)]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wo, x = x)[name = string("y")];
                } -> (y);
            }
            """
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob])
            try m.load()
            return m
        }

        func compileFusedFFN(_ bw: BlockWeightsFP32) throws -> ANEModel {
            let (blob, offs) = BlobFile.encodeMultipleFloat16([bw.w1, bw.w3, bw.w2])
            let mil = """
            program(1.3)
            [buildInfo = dict<string, string>({
                {"coremlc-component-MIL", "3520.4.1"},
                {"coremlc-version", "3520.5.1"}
            })]
            {
                func main<ios18>(tensor<fp16, [1, \(d), 1, \(s)]> x) {
                    tensor<fp16, [\(h), \(d), 1, 1]> W1 = const()[name = string("W1"), val = tensor<fp16, [\(h), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[0]))))];
                    tensor<fp16, [\(h), \(d), 1, 1]> W3 = const()[name = string("W3"), val = tensor<fp16, [\(h), \(d), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[1]))))];
                    tensor<fp16, [\(d), \(h), 1, 1]> W2 = const()[name = string("W2"), val = tensor<fp16, [\(d), \(h), 1, 1]>(BLOBFILE(path = string("@model_path/weights/w.bin"), offset = uint64(\(offs[2]))))];
                    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> gr = const()[name = string("gr"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
                    tensor<fp16, [1, \(h), 1, \(s)]> h1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W1, x = x)[name = string("h1")];
                    tensor<fp16, [1, \(h), 1, \(s)]> h3 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W3, x = x)[name = string("h3")];
                    tensor<fp16, [1, \(h), 1, \(s)]> sig = sigmoid(x = h1)[name = string("sig")];
                    tensor<fp16, [1, \(h), 1, \(s)]> silu = mul(x = h1, y = sig)[name = string("silu")];
                    tensor<fp16, [1, \(h), 1, \(s)]> gate = mul(x = silu, y = h3)[name = string("gate")];
                    tensor<fp16, [1, \(d), 1, \(s)]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W2, x = gate)[name = string("y")];
                } -> (y);
            }
            """
            let m = try ANEModel(milText: mil, weights: ["weights/w.bin": blob])
            try m.load()
            return m
        }

        var list: [FusedLayerProgs] = []
        for l in 0..<config.numLayers {
            let bw = weights.layers[l]
            list.append(FusedLayerProgs(
                qkv: try compileFusedQKV(bw),
                wo: try compileWo(bw.wo),
                ffn: try compileFusedFFN(bw)
            ))
        }
        self.progs = list
        self.compileMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

        let dBytes = max(d * s * 2, 49_152)
        self.inD = try IOSurfaceBuffer(byteCount: dBytes)
        self.outK = try IOSurfaceBuffer(byteCount: dBytes)
        self.outQ = try IOSurfaceBuffer(byteCount: dBytes)
        self.outV = try IOSurfaceBuffer(byteCount: dBytes)
        self.outD = try IOSurfaceBuffer(byteCount: dBytes)

        self.kCache = (0..<config.numLayers).map { _ in [Float](repeating: 0, count: maxSeq * d) }
        self.vCache = (0..<config.numLayers).map { _ in [Float](repeating: 0, count: maxSeq * d) }
    }

    public func reset() {
        for l in 0..<config.numLayers {
            kCache[l].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
            vCache[l].withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        }
    }

    private func writeTokenToSurface(_ vec: [Float], buf: IOSurfaceBuffer) throws {
        var padded = [Float](repeating: 0, count: vec.count * Self.bucketS)
        for c in 0..<vec.count { padded[c * Self.bucketS] = vec[c] }
        try buf.writeFloat16(from: padded)
    }

    private func readTokenFromSurface(_ buf: IOSurfaceBuffer, channels: Int) throws -> [Float] {
        let raw = try buf.readFloat16AsFloat32(count: channels * Self.bucketS)
        var out = [Float](repeating: 0, count: channels)
        for c in 0..<channels { out[c] = raw[c * Self.bucketS] }
        return out
    }

    private func rmsNorm(_ x: [Float], gamma: [Float]) -> [Float] {
        var ss: Float = 0
        vDSP_dotpr(x, 1, x, 1, &ss, vDSP_Length(x.count))
        let r = 1.0 / sqrtf(ss / Float(x.count) + config.rmsEps)
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count { out[i] = x[i] * r * gamma[i] }
        return out
    }

    private func stepOne(token: Int, pos: Int) throws -> Int {
        let d = config.dim, heads = config.heads, hd = d / heads
        let scale = 1.0 / sqrtf(Float(hd))
        var x = Array(weights.embed[(token * d)..<(token * d + d)])

        for l in 0..<config.numLayers {
            let bw = weights.layers[l]
            let p = progs[l]
            let xn1 = rmsNorm(x, gamma: bw.gammaAttn)
            try writeTokenToSurface(xn1, buf: inD)
            // 1 fused ANE dispatch for Q, K, V (alphabetical output order: a_k, b_q, c_v)
            try p.qkv.evaluate(inputs: [inD], outputs: [outK, outQ, outV])
            let k = try readTokenFromSurface(outK, channels: d)
            let q = try readTokenFromSurface(outQ, channels: d)
            let v = try readTokenFromSurface(outV, channels: d)

            let off = pos * d
            for c in 0..<d {
                kCache[l][off + c] = k[c]
                vCache[l][off + c] = v[c]
            }

            var attnOut = [Float](repeating: 0, count: d)
            var scores = [Float](repeating: 0, count: pos + 1)
            for head in 0..<heads {
                let hOff = head * hd
                var maxV: Float = -.greatestFiniteMagnitude
                for j in 0...pos {
                    let jOff = j * d + hOff
                    var dot: Float = 0
                    for u in 0..<hd { dot += q[hOff + u] * kCache[l][jOff + u] }
                    let sc = dot * scale
                    scores[j] = sc
                    if sc > maxV { maxV = sc }
                }
                var sumE: Float = 0
                for j in 0...pos {
                    let e = expf(scores[j] - maxV)
                    scores[j] = e
                    sumE += e
                }
                let inv = 1.0 / sumE
                for j in 0...pos {
                    let pr = scores[j] * inv
                    let jOff = j * d + hOff
                    for u in 0..<hd { attnOut[hOff + u] += pr * vCache[l][jOff + u] }
                }
            }

            // 2nd ANE dispatch: Wo
            try writeTokenToSurface(attnOut, buf: inD)
            try p.wo.evaluate(inputs: [inD], outputs: [outD])
            let oProj = try readTokenFromSurface(outD, channels: d)
            x = ReferenceOps.add(x, oProj)

            // 3rd ANE dispatch: Fused SwiGLU FFN (W1 + W3 + SiLU + W2 in ONE ANE program!)
            let xn2 = rmsNorm(x, gamma: bw.gammaFFN)
            try writeTokenToSurface(xn2, buf: inD)
            try p.ffn.evaluate(inputs: [inD], outputs: [outD])
            let ffnOut = try readTokenFromSurface(outD, channels: d)
            x = ReferenceOps.add(x, ffnOut)
        }

        let xNorm = rmsNorm(x, gamma: weights.finalGamma)
        let logits = TransformerBlockRef.sgemmNN(weights.lmHead, xNorm, m: config.vocabSize, k: d, n: 1)
        var bestTok = 0, bestVal: Float = -.greatestFiniteMagnitude
        for vi in 0..<config.vocabSize {
            if logits[vi] > bestVal { bestVal = logits[vi]; bestTok = vi }
        }
        return bestTok
    }

    public func prefill(tokens: [Int]) throws {
        reset()
        for (idx, tok) in tokens.enumerated() {
            _ = try stepOne(token: tok, pos: idx)
        }
    }

    public func draftNext(from lastToken: Int, startPos: Int, count k: Int) throws -> [Int] {
        var cur = lastToken
        var pos = startPos
        var proposed: [Int] = []
        proposed.reserveCapacity(k)
        for _ in 0..<k {
            guard pos < maxSeq else { break }
            let next = try stepOne(token: cur, pos: pos)
            proposed.append(next)
            cur = next
            pos += 1
        }
        return proposed
    }
}
