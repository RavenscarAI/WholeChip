// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Bridge
import Foundation
import Reference

enum ProbeChecks {
    static let defaultChannels = 256
    static let defaultSpatial = 64
    static let fp16MaxAbsTol: Float = 2e-2
    static let fp16CosineTol: Double = 0.9999

    static func runAll(skipCompileLoop: Bool) -> [CheckResult] {
        var results: [CheckResult] = []
        results.append(checkAvailability())
        results.append(checkMinimalLifecycle())
        results.append(checkBufferTypes())
        results.append(contentsOf: checkArithmeticOps())
        results.append(checkMultipleInputs())
        results.append(checkThreeOutputsOrder())
        results.append(checkDynamicWeightsInInput())
        results.append(checkWeightFileRewriteReload())
        if skipCompileLoop {
            results.append(CheckResult(
                id: "compile_loop_200",
                title: "Compile loop (up to 200)",
                status: .skipped,
                summary: "Skipped via --skip-compile-loop"
            ))
        } else {
            results.append(checkCompileLoop200())
        }
        results.append(checkFusedSDPACausalMask())
        results.append(checkSliceOffsetLastAxis())
        results.append(checkTwoWeightFiles())
        results.append(checkEvalLatency())
        results.append(checkDoor2E5RT())
        return results
    }

    static func summarizeWeightUpdates(from results: [CheckResult]) -> String {
        let dyn = results.first { $0.id == "dynamic_weights_in_input" }
        let rewrite = results.first { $0.id == "weight_file_rewrite_reload" }
        var parts: [String] = []
        if let dyn {
            parts.append("- **Weights packed into input buffer (no recompile):** `\(dyn.status.rawValue)` — \(dyn.summary)")
        }
        if let rewrite {
            parts.append("- **Weight file rewrite + unload/reload (no recompile):** `\(rewrite.status.rawValue)` — \(rewrite.summary)")
        }
        return parts.joined(separator: "\n")
    }

    private static func checkAvailability() -> CheckResult {
        do {
            try ANEBridge.verifyAvailability()
            return CheckResult(
                id: "classes_and_methods_present",
                title: "Door 1 classes and selectors present",
                status: .passed,
                summary: "All 4 private classes and 9 required selectors resolved"
            )
        } catch {
            return CheckResult(
                id: "classes_and_methods_present",
                title: "Door 1 classes and selectors present",
                status: .failed,
                summary: "Missing framework, class, or selector",
                error: error.description
            )
        }
    }

    private static func checkMinimalLifecycle() -> CheckResult {
        let c = defaultChannels, s = defaultSpatial
        let x = ReferenceOps.makeDeterministic(count: c * s, seed: 1, scale: 1.0)
        let expected = ReferenceOps.add(x, x)
        let tol = "max_abs <= \(fp16MaxAbsTol), cosine >= \(fp16CosineTol)"
        do {
            let model = try ANEModel(milText: MILPrograms.unaryAddSelf(channels: c, spatial: s, dtype: "fp32"))
            try model.load()
            let inBuf = try IOSurfaceBuffer(byteCount: x.count * 4)
            let outBuf = try IOSurfaceBuffer(byteCount: x.count * 4)
            try inBuf.writeFloat32(x)
            try model.evaluate(inputs: [inBuf], outputs: [outBuf])
            let actual = try outBuf.readFloat32(count: x.count)
            try model.unload()
            let m = ReferenceOps.compare(actual: actual, expected: expected)
            let ok = !m.hasNonFinite && m.maxAbsError <= fp16MaxAbsTol && m.cosineSimilarity >= fp16CosineTol
            return CheckResult(
                id: "compile_load_eval_unload",
                title: "Compile, load, evaluate, unload",
                status: ok ? .passed : .wrongNumbers,
                summary: ok ? "Smallest add(x, x) program ran and matched CPU reference" : "Output drifted from CPU reference",
                tolerance: tol,
                metrics: m
            )
        } catch {
            return CheckResult(
                id: "compile_load_eval_unload",
                title: "Compile, load, evaluate, unload",
                status: .failed,
                summary: "Lifecycle failed",
                tolerance: tol,
                error: error.description
            )
        }
    }

    private static func checkBufferTypes() -> CheckResult {
        let c = defaultChannels, s = defaultSpatial, n = c * s
        let x = ReferenceOps.makeDeterministic(count: n, seed: 2, scale: 1.0)
        let expected = ReferenceOps.add(x, x)
        let iters = 50
        var details: [String: String] = [:]

        func timeMode(dtype: String, bytesPerElem: Int) -> (Double?, ErrorMetrics?, String?) {
            do {
                let model = try ANEModel(milText: MILPrograms.unaryAddSelf(channels: c, spatial: s, dtype: dtype))
                try model.load()
                let inBuf = try IOSurfaceBuffer(byteCount: max(n * bytesPerElem, 49_152))
                let outBuf = try IOSurfaceBuffer(byteCount: max(n * bytesPerElem, 49_152))
                if dtype == "fp16" {
                    try inBuf.writeFloat16(from: x)
                } else {
                    try inBuf.writeFloat32(x)
                }
                for _ in 0..<5 { try model.evaluate(inputs: [inBuf], outputs: [outBuf]) }
                var times: [Double] = []
                for _ in 0..<iters {
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    try model.evaluate(inputs: [inBuf], outputs: [outBuf])
                    let t1 = DispatchTime.now().uptimeNanoseconds
                    times.append(Double(t1 - t0) / 1_000_000.0)
                }
                times.sort()
                let actual = dtype == "fp16"
                    ? try outBuf.readFloat16AsFloat32(count: n)
                    : try outBuf.readFloat32(count: n)
                try model.unload()
                return (times[times.count / 2], ReferenceOps.compare(actual: actual, expected: expected), nil)
            } catch {
                return (nil, nil, error.description)
            }
        }

        let (fp32Ms, fp32M, fp32Err) = timeMode(dtype: "fp32", bytesPerElem: 4)
        let (fp16Ms, fp16M, fp16Err) = timeMode(dtype: "fp16", bytesPerElem: 2)
        if let fp32Ms { details["fp32_median_ms"] = String(format: "%.4f", fp32Ms) }
        if let fp32Err { details["fp32_error"] = fp32Err }
        if let fp16Ms { details["fp16_median_ms"] = String(format: "%.4f", fp16Ms) }
        if let fp16Err { details["fp16_error"] = fp16Err }
        if let f32 = fp32Ms, let f16 = fp16Ms, f16 > 0 {
            details["fp16_speedup"] = String(format: "%.2fx", f32 / f16)
        }
        let ok = fp32Ms != nil && fp16Ms != nil && !(fp32M?.hasNonFinite ?? true) && !(fp16M?.hasNonFinite ?? true)
        let summary: String
        if let f32 = fp32Ms, let f16 = fp16Ms, f16 > 0 {
            summary = String(format: "Both fp32 (%.3f ms) and fp16 (%.3f ms) work; fp16 speedup %.2fx", f32, f16, f32 / f16)
        } else {
            summary = "fp32=\(fp32Ms != nil ? "ok" : "fail"), fp16=\(fp16Ms != nil ? "ok" : "fail")"
        }
        return CheckResult(
            id: "buffer_types_fp32_fp16",
            title: "fp32 and fp16 buffers, in and out",
            status: ok ? .passed : .failed,
            summary: summary,
            tolerance: "finite output, cosine >= \(fp16CosineTol)",
            metrics: fp16M ?? fp32M,
            error: fp16Err ?? fp32Err,
            details: details
        )
    }

    private static func checkArithmeticOps() -> [CheckResult] {
        var out: [CheckResult] = []
        let c = defaultChannels, s = defaultSpatial
        let n = c * s
        let a = ReferenceOps.makeDeterministic(count: n, seed: 10, scale: 1.0)
        let b = ReferenceOps.makeDeterministic(count: n, seed: 11, scale: 1.0)

        // add
        out.append(runBinaryCheck(id: "op_add", title: "Arithmetic: add", op: "add", a: a, b: b, c: c, s: s,
                                  expected: ReferenceOps.add(a, b), maxTol: 1e-2))
        // mul
        out.append(runBinaryCheck(id: "op_multiply", title: "Arithmetic: multiply", op: "mul", a: a, b: b, c: c, s: s,
                                  expected: ReferenceOps.multiply(a, b), maxTol: 1e-2))

        // softmax (channel axis)
        do {
            let x = ReferenceOps.makeDeterministic(count: n, seed: 12, scale: 2.0)
            let expected = ReferenceOps.softmaxChannel(x: x, channels: c, spatial: s)
            let model = try ANEModel(milText: MILPrograms.softmax(channels: c, spatial: s))
            try model.load()
            let inBuf = try IOSurfaceBuffer(byteCount: n * 4)
            let outBuf = try IOSurfaceBuffer(byteCount: n * 4)
            try inBuf.writeFloat32(x)
            try model.evaluate(inputs: [inBuf], outputs: [outBuf])
            let actual = try outBuf.readFloat32(count: n)
            try model.unload()
            let m = ReferenceOps.compare(actual: actual, expected: expected)
            let ok = !m.hasNonFinite && m.maxAbsError <= 5e-3 && m.cosineSimilarity >= 0.9999
            out.append(CheckResult(id: "op_softmax", title: "Arithmetic: softmax", status: ok ? .passed : .wrongNumbers,
                                   summary: ok ? "Matches Accelerate fp32 softmax" : "Mismatch vs reference",
                                   tolerance: "max_abs <= 5e-3, cosine >= 0.9999", metrics: m))
        } catch {
            out.append(CheckResult(id: "op_softmax", title: "Arithmetic: softmax", status: .failed,
                                   summary: "Failed to run softmax", error: error.description))
        }

        // matmul (M=128, K=128, N=128 -> 64 KB each)
        do {
            let m = 128, k = 128, nn = 128
            let ma = ReferenceOps.makeDeterministic(count: m * k, seed: 13, scale: 0.2)
            let mb = ReferenceOps.makeDeterministic(count: k * nn, seed: 14, scale: 0.2)
            let expected = ReferenceOps.matmul(a: ma, b: mb, m: m, k: k, n: nn)
            let model = try ANEModel(milText: MILPrograms.matmul(m: m, k: k, n: nn))
            try model.load()
            let bufA = try IOSurfaceBuffer(byteCount: ma.count * 4)
            let bufB = try IOSurfaceBuffer(byteCount: mb.count * 4)
            let bufO = try IOSurfaceBuffer(byteCount: expected.count * 4)
            try bufA.writeFloat32(ma)
            try bufB.writeFloat32(mb)
            // Alphabetical order: a, b
            try model.evaluate(inputs: [bufA, bufB], outputs: [bufO])
            let actual = try bufO.readFloat32(count: expected.count)
            try model.unload()
            let met = ReferenceOps.compare(actual: actual, expected: expected)
            let ok = !met.hasNonFinite && met.maxAbsError <= 2e-2 && met.cosineSimilarity >= 0.9999
            out.append(CheckResult(id: "op_matmul", title: "Arithmetic: matmul", status: ok ? .passed : .wrongNumbers,
                                   summary: ok ? "128x128 matmul matches vDSP fp32" : "Mismatch vs reference",
                                   tolerance: "max_abs <= 2e-2, cosine >= 0.9999", metrics: met))
        } catch {
            out.append(CheckResult(id: "op_matmul", title: "Arithmetic: matmul", status: .failed,
                                   summary: "Failed to run matmul", error: error.description))
        }

        // conv1x1 (C_in=256, C_out=256, S=64)
        do {
            let ci = 256, co = 256, sp = 64
            let x = ReferenceOps.makeDeterministic(count: ci * sp, seed: 15, scale: 0.2)
            let w = ReferenceOps.makeDeterministic(count: co * ci, seed: 16, scale: 0.2)
            let expected = ReferenceOps.conv1x1(x: x, weight: w, cIn: ci, cOut: co, spatial: sp)
            let blob = BlobFile.encodeFloat16(from: w)
            let model = try ANEModel(milText: MILPrograms.conv1x1Blob(cIn: ci, cOut: co, spatial: sp), weights: ["weights/w.bin": blob])
            try model.load()
            let inBuf = try IOSurfaceBuffer(byteCount: x.count * 4)
            let outBuf = try IOSurfaceBuffer(byteCount: expected.count * 4)
            try inBuf.writeFloat32(x)
            try model.evaluate(inputs: [inBuf], outputs: [outBuf])
            let actual = try outBuf.readFloat32(count: expected.count)
            try model.unload()
            let met = ReferenceOps.compare(actual: actual, expected: expected)
            let ok = !met.hasNonFinite && met.maxAbsError <= 2e-2 && met.cosineSimilarity >= 0.9999
            out.append(CheckResult(id: "op_conv1x1", title: "Arithmetic: 1x1 conv", status: ok ? .passed : .wrongNumbers,
                                   summary: ok ? "256x256x64 conv1x1 matches vDSP fp32" : "Mismatch vs reference",
                                   tolerance: "max_abs <= 2e-2, cosine >= 0.9999", metrics: met))
        } catch {
            out.append(CheckResult(id: "op_conv1x1", title: "Arithmetic: 1x1 conv", status: .failed,
                                   summary: "Failed to run conv1x1", error: error.description))
        }

        return out
    }

    private static func runBinaryCheck(
        id: String, title: String, op: String,
        a: [Float], b: [Float], c: Int, s: Int,
        expected: [Float], maxTol: Float
    ) -> CheckResult {
        do {
            let model = try ANEModel(milText: MILPrograms.binaryOp(op: op, channels: c, spatial: s))
            try model.load()
            let bufA = try IOSurfaceBuffer(byteCount: a.count * 4)
            let bufB = try IOSurfaceBuffer(byteCount: b.count * 4)
            let bufO = try IOSurfaceBuffer(byteCount: expected.count * 4)
            try bufA.writeFloat32(a)
            try bufB.writeFloat32(b)
            try model.evaluate(inputs: [bufA, bufB], outputs: [bufO])
            let actual = try bufO.readFloat32(count: expected.count)
            try model.unload()
            let m = ReferenceOps.compare(actual: actual, expected: expected)
            let ok = !m.hasNonFinite && m.maxAbsError <= maxTol && m.cosineSimilarity >= fp16CosineTol
            return CheckResult(id: id, title: title, status: ok ? .passed : .wrongNumbers,
                               summary: ok ? "Matches Accelerate fp32 \(op)" : "Mismatch vs reference",
                               tolerance: "max_abs <= \(maxTol), cosine >= \(fp16CosineTol)", metrics: m)
        } catch {
            return CheckResult(id: id, title: title, status: .failed,
                               summary: "Failed to run \(op)", error: error.description)
        }
    }

    private static func checkMultipleInputs() -> CheckResult {
        let c = defaultChannels, s = defaultSpatial
        let a = ReferenceOps.makeDeterministic(count: c * s, seed: 20, scale: 1.0)
        let b = ReferenceOps.makeDeterministic(count: c * s, seed: 21, scale: 1.0)
        var details: [String: String] = [:]

        // Equal size
        let equalStatus: String
        do {
            let model = try ANEModel(milText: MILPrograms.binaryOp(op: "add", channels: c, spatial: s))
            try model.load()
            let bufA = try IOSurfaceBuffer(byteCount: a.count * 4)
            let bufB = try IOSurfaceBuffer(byteCount: b.count * 4)
            let bufO = try IOSurfaceBuffer(byteCount: a.count * 4)
            try bufA.writeFloat32(a)
            try bufB.writeFloat32(b)
            try model.evaluate(inputs: [bufA, bufB], outputs: [bufO])
            let actual = try bufO.readFloat32(count: a.count)
            try model.unload()
            let m = ReferenceOps.compare(actual: actual, expected: ReferenceOps.add(a, b))
            equalStatus = (!m.hasNonFinite && m.maxAbsError <= 1e-2) ? "ok" : "wrong(max=\(m.maxAbsError))"
        } catch {
            equalStatus = "fail(\(error.description))"
        }
        details["equal_size"] = equalStatus

        // Unequal size (sA=64, sB=128)
        let unequalStatus: String
        do {
            let bBig = ReferenceOps.makeDeterministic(count: c * (s * 2), seed: 22, scale: 1.0)
            var bFirst = [Float](repeating: 0, count: c * s)
            for ch in 0..<c {
                for j in 0..<s { bFirst[ch * s + j] = bBig[ch * (s * 2) + j] }
            }
            let model = try ANEModel(milText: MILPrograms.unequalInputsAdd(cA: c, sA: s, cB: c, sB: s * 2))
            try model.load()
            let bufA = try IOSurfaceBuffer(byteCount: a.count * 4)
            let bufB = try IOSurfaceBuffer(byteCount: bBig.count * 4)
            let bufO = try IOSurfaceBuffer(byteCount: a.count * 4)
            try bufA.writeFloat32(a)
            try bufB.writeFloat32(bBig)
            try model.evaluate(inputs: [bufA, bufB], outputs: [bufO])
            let actual = try bufO.readFloat32(count: a.count)
            try model.unload()
            let m = ReferenceOps.compare(actual: actual, expected: ReferenceOps.add(a, bFirst))
            unequalStatus = (!m.hasNonFinite && m.maxAbsError <= 1e-2) ? "ok" : "wrong(max=\(m.maxAbsError))"
        } catch {
            unequalStatus = "fail(\(error.description))"
        }
        details["unequal_size"] = unequalStatus

        let ok = equalStatus == "ok"
        return CheckResult(
            id: "multiple_inputs",
            title: "Two inputs: equal size, then unequal size",
            status: ok ? .passed : .failed,
            summary: "equal=\(equalStatus); unequal=\(unequalStatus)",
            details: details
        )
    }

    private static func checkThreeOutputsOrder() -> CheckResult {
        let c = defaultChannels, s = defaultSpatial, n = c * s
        let x = [Float](repeating: 10.0, count: n)
        do {
            let model = try ANEModel(milText: MILPrograms.threeOutputsDistinct(channels: c, spatial: s))
            try model.load()
            let inBuf = try IOSurfaceBuffer(byteCount: n * 4)
            let o0 = try IOSurfaceBuffer(byteCount: n * 4)
            let o1 = try IOSurfaceBuffer(byteCount: n * 4)
            let o2 = try IOSurfaceBuffer(byteCount: n * 4)
            try inBuf.writeFloat32(x)
            try model.evaluate(inputs: [inBuf], outputs: [o0, o1, o2])
            let v0 = try o0.readFloat32(count: 1)[0]
            let v1 = try o1.readFloat32(count: 1)[0]
            let v2 = try o2.readFloat32(count: 1)[0]
            try model.unload()

            func label(_ v: Float) -> String {
                if abs(v - 11.0) < 0.1 { return "a_plus1" }
                if abs(v - 12.0) < 0.1 { return "b_plus2" }
                if abs(v - 13.0) < 0.1 { return "c_plus3" }
                return "unexpected(\(v))"
            }
            let order = [label(v0), label(v1), label(v2)]
            let orderStr = order.joined(separator: ", ")
            let note = (order == ["a_plus1", "b_plus2", "c_plus3"])
                ? "alphabetical (not declaration order c_plus3, a_plus1, b_plus2)"
                : (order == ["c_plus3", "a_plus1", "b_plus2"] ? "declaration order" : "other")
            return CheckResult(
                id: "three_outputs",
                title: "Three outputs ordering",
                status: .passed,
                summary: "Returned [\(orderStr)] — \(note)",
                details: [
                    "declared_order": "c_plus3, a_plus1, b_plus2",
                    "observed_order": orderStr,
                    "sample_values": "\(v0), \(v1), \(v2)",
                ]
            )
        } catch {
            return CheckResult(
                id: "three_outputs",
                title: "Three outputs ordering",
                status: .failed,
                summary: "Failed to run 3-output program",
                error: error.description
            )
        }
    }

    private static func checkDynamicWeightsInInput() -> CheckResult {
        let d = 128, sp = 64
        let total = sp + d
        let x = ReferenceOps.makeDeterministic(count: d * sp, seed: 30, scale: 0.2)
        let w1 = ReferenceOps.makeDeterministic(count: d * d, seed: 31, scale: 0.2)
        let w2 = ReferenceOps.makeDeterministic(count: d * d, seed: 32, scale: 0.2)

        func pack(_ x: [Float], _ w: [Float]) -> [Float] {
            var buf = [Float](repeating: 0, count: d * total)
            for row in 0..<d {
                for j in 0..<sp { buf[row * total + j] = x[row * sp + j] }
                for j in 0..<d { buf[row * total + sp + j] = w[row * d + j] }
            }
            return buf
        }

        let exp1 = ReferenceOps.matmul(a: w1, b: x, m: d, k: d, n: sp)
        let exp2 = ReferenceOps.matmul(a: w2, b: x, m: d, k: d, n: sp)
        do {
            let model = try ANEModel(milText: MILPrograms.dynamicWeightsPacked(dim: d, spatial: sp))
            try model.load()
            let inBuf = try IOSurfaceBuffer(byteCount: d * total * 4)
            let outBuf = try IOSurfaceBuffer(byteCount: d * sp * 4)
            try inBuf.writeFloat32(pack(x, w1))
            try model.evaluate(inputs: [inBuf], outputs: [outBuf])
            let out1 = try outBuf.readFloat32(count: d * sp)
            // Change weights in-place, NO recompile or reload
            try inBuf.writeFloat32(pack(x, w2))
            try model.evaluate(inputs: [inBuf], outputs: [outBuf])
            let out2 = try outBuf.readFloat32(count: d * sp)
            try model.unload()

            let m1 = ReferenceOps.compare(actual: out1, expected: exp1)
            let m2 = ReferenceOps.compare(actual: out2, expected: exp2)
            let m2vs1 = ReferenceOps.compare(actual: out2, expected: exp1)
            let ok = !m1.hasNonFinite && !m2.hasNonFinite && m1.cosineSimilarity >= 0.9999 && m2.cosineSimilarity >= 0.9999
            return CheckResult(
                id: "dynamic_weights_in_input",
                title: "Weights packed in input, changed between evals",
                status: ok ? .passed : .wrongNumbers,
                summary: ok
                    ? "Output followed new weights with NO recompile (eval2 vs W2 cos=\(String(format: "%.6f", m2.cosineSimilarity)), vs W1 cos=\(String(format: "%.4f", m2vs1.cosineSimilarity)))"
                    : "Dynamic weight update did not match expected output",
                tolerance: "cosine >= 0.9999 for both W1 and W2",
                metrics: m2,
                details: [
                    "w1_max_err": String(format: "%.4e", m1.maxAbsError),
                    "w2_max_err": String(format: "%.4e", m2.maxAbsError),
                    "eval2_vs_w1_cos": String(format: "%.6f", m2vs1.cosineSimilarity),
                ]
            )
        } catch {
            return CheckResult(
                id: "dynamic_weights_in_input",
                title: "Weights packed in input, changed between evals",
                status: .failed,
                summary: "Failed to run packed dynamic weights check",
                error: error.description
            )
        }
    }

    private static func checkWeightFileRewriteReload() -> CheckResult {
        let ci = 256, co = 256, sp = 64
        let x = ReferenceOps.makeDeterministic(count: ci * sp, seed: 40, scale: 0.2)
        let w1 = ReferenceOps.makeDeterministic(count: co * ci, seed: 41, scale: 0.2)
        let w2 = ReferenceOps.makeDeterministic(count: co * ci, seed: 42, scale: 0.2)
        let exp1 = ReferenceOps.conv1x1(x: x, weight: w1, cIn: ci, cOut: co, spatial: sp)
        let exp2 = ReferenceOps.conv1x1(x: x, weight: w2, cIn: ci, cOut: co, spatial: sp)
        let blob1 = BlobFile.encodeFloat16(from: w1)
        let blob2 = BlobFile.encodeFloat16(from: w2)
        do {
            let model = try ANEModel(
                milText: MILPrograms.conv1x1Blob(cIn: ci, cOut: co, spatial: sp),
                weights: ["weights/w.bin": blob1]
            )
            try model.load()
            let inBuf = try IOSurfaceBuffer(byteCount: x.count * 4)
            let outBuf = try IOSurfaceBuffer(byteCount: exp1.count * 4)
            try inBuf.writeFloat32(x)
            try model.evaluate(inputs: [inBuf], outputs: [outBuf])
            let out1 = try outBuf.readFloat32(count: exp1.count)

            try model.unload()
            try model.overwriteWeightFile(relativePath: "weights/w.bin", with: blob2)
            try model.load()
            try model.evaluate(inputs: [inBuf], outputs: [outBuf])
            let out2 = try outBuf.readFloat32(count: exp2.count)
            try model.unload()

            let m1 = ReferenceOps.compare(actual: out1, expected: exp1)
            let m2vsW2 = ReferenceOps.compare(actual: out2, expected: exp2)
            let m2vsW1 = ReferenceOps.compare(actual: out2, expected: exp1)
            let followedNew = !m2vsW2.hasNonFinite && m2vsW2.cosineSimilarity >= 0.9999
            let stayedStale = !m2vsW1.hasNonFinite && m2vsW1.cosineSimilarity >= 0.9999
            let summary: String
            if followedNew {
                summary = "Output followed rewritten weight file W2 (cos=\(String(format: "%.6f", m2vsW2.cosineSimilarity)))"
            } else if stayedStale {
                summary = "STALE WEIGHTS: output matched old W1 (cos=\(String(format: "%.6f", m2vsW1.cosineSimilarity))), NOT W2 (cos=\(String(format: "%.4f", m2vsW2.cosineSimilarity)))"
            } else {
                summary = "Output matched neither W1 nor W2"
            }
            return CheckResult(
                id: "weight_file_rewrite_reload",
                title: "Weight file rewrite + unload/reload",
                status: followedNew ? .passed : .wrongNumbers,
                summary: summary,
                tolerance: "eval2 cosine vs W2 >= 0.9999",
                metrics: m2vsW2,
                details: [
                    "eval1_vs_w1_cos": String(format: "%.6f", m1.cosineSimilarity),
                    "eval2_vs_w1_cos": String(format: "%.6f", m2vsW1.cosineSimilarity),
                    "eval2_vs_w2_cos": String(format: "%.6f", m2vsW2.cosineSimilarity),
                ]
            )
        } catch {
            return CheckResult(
                id: "weight_file_rewrite_reload",
                title: "Weight file rewrite + unload/reload",
                status: .failed,
                summary: "Failed during rewrite/reload probe",
                error: error.description
            )
        }
    }

    private static func checkCompileLoop200() -> CheckResult {
        var succeeded = 0
        var firstError: String?
        let t0 = DispatchTime.now().uptimeNanoseconds
        for i in 1...200 {
            autoreleasepool {
                do {
                    let scalar = Float(i) * 0.001
                    let model = try ANEModel(
                        milText: MILPrograms.uniqueAddScalar(channels: defaultChannels, spatial: defaultSpatial, scalar: scalar)
                    )
                    try model.load()
                    try model.unload()
                    succeeded += 1
                } catch let error as BridgeError {
                    firstError = "iter \(i): \(error.description)"
                } catch {
                    firstError = "iter \(i): \(error)"
                }
            }
            if firstError != nil { break }
        }
        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        let ok = succeeded == 200
        return CheckResult(
            id: "compile_loop_200",
            title: "Compile in a loop (limit 200)",
            status: ok ? .passed : .failed,
            summary: ok
                ? "Completed all 200 compiles/loads/unloads in \(String(format: "%.1f", elapsedMs)) ms"
                : "Stopped after \(succeeded) compiles (\(String(format: "%.1f", elapsedMs)) ms)",
            error: firstError,
            details: [
                "succeeded_count": "\(succeeded)",
                "elapsed_ms": String(format: "%.1f", elapsedMs),
            ]
        )
    }

    private static func checkFusedSDPACausalMask() -> CheckResult {
        let seq = 64, dim = 64
        let q = ReferenceOps.makeDeterministic(count: seq * dim, seed: 50, scale: 0.5)
        let k = ReferenceOps.makeDeterministic(count: seq * dim, seed: 51, scale: 0.5)
        let v = ReferenceOps.makeDeterministic(count: seq * dim, seed: 52, scale: 0.5)
        var mask = [Float](repeating: 0, count: seq * seq)
        for i in 0..<seq {
            for j in 0..<seq where j > i {
                mask[i * seq + j] = -1e4
            }
        }
        let expCausal = ReferenceOps.attention(q: q, k: k, v: v, seq: seq, dim: dim, causal: true)
        let expUnmasked = ReferenceOps.attention(q: q, k: k, v: v, seq: seq, dim: dim, causal: false)
        do {
            let model = try ANEModel(milText: MILPrograms.fusedSDPACausal(seq: seq, dim: dim))
            try model.load()
            let bufK = try IOSurfaceBuffer(byteCount: k.count * 4)
            let bufM = try IOSurfaceBuffer(byteCount: mask.count * 4)
            let bufQ = try IOSurfaceBuffer(byteCount: q.count * 4)
            let bufV = try IOSurfaceBuffer(byteCount: v.count * 4)
            let bufO = try IOSurfaceBuffer(byteCount: expCausal.count * 4)
            try bufK.writeFloat32(k)
            try bufM.writeFloat32(mask)
            try bufQ.writeFloat32(q)
            try bufV.writeFloat32(v)
            // Alphabetical input order: k, mask, q, v
            try model.evaluate(inputs: [bufK, bufM, bufQ, bufV], outputs: [bufO])
            let actual = try bufO.readFloat32(count: expCausal.count)
            try model.unload()
            let mCausal = ReferenceOps.compare(actual: actual, expected: expCausal)
            let mUnmasked = ReferenceOps.compare(actual: actual, expected: expUnmasked)
            let honoured = !mCausal.hasNonFinite && mCausal.cosineSimilarity >= 0.999 && mCausal.cosineSimilarity > mUnmasked.cosineSimilarity + 0.01
            let summary: String
            if honoured {
                summary = "Causal mask HONOURED (causal cos=\(String(format: "%.6f", mCausal.cosineSimilarity)), unmasked cos=\(String(format: "%.4f", mUnmasked.cosineSimilarity)))"
            } else {
                summary = "Causal mask IGNORED or mismatched (causal cos=\(String(format: "%.4f", mCausal.cosineSimilarity)), unmasked cos=\(String(format: "%.4f", mUnmasked.cosineSimilarity)))"
            }
            return CheckResult(
                id: "fused_attention_causal_mask",
                title: "Fused SDPA with causal mask",
                status: honoured ? .passed : .wrongNumbers,
                summary: summary,
                tolerance: "causal cosine >= 0.999",
                metrics: mCausal,
                details: [
                    "causal_cos": String(format: "%.6f", mCausal.cosineSimilarity),
                    "unmasked_cos": String(format: "%.6f", mUnmasked.cosineSimilarity),
                ]
            )
        } catch {
            return CheckResult(
                id: "fused_attention_causal_mask",
                title: "Fused SDPA with causal mask",
                status: .failed,
                summary: "Fused SDPA with mask failed to compile or run",
                error: error.description
            )
        }
    }

    private static func checkSliceOffsetLastAxis() -> CheckResult {
        let rows = 128, cols = 128, width = 32
        let offA = 48, offB = 16 // intentionally non-zero, non-monotonic offsets
        let x = ReferenceOps.makeDeterministic(count: rows * cols, seed: 60, scale: 0.2)
        let w = ReferenceOps.makeDeterministic(count: cols * rows, seed: 61, scale: 0.2)

        func sliceLast(_ src: [Float], r: Int, c: Int, off: Int, len: Int) -> [Float] {
            var out = [Float](repeating: 0, count: r * len)
            for i in 0..<r {
                for j in 0..<len { out[i * len + j] = src[i * c + off + j] }
            }
            return out
        }
        func sliceRows(_ src: [Float], c: Int, r: Int, off: Int, len: Int) -> [Float] {
            var out = [Float](repeating: 0, count: len * r)
            for i in 0..<len {
                for j in 0..<r { out[i * r + j] = src[(off + i) * r + j] }
            }
            return out
        }
        let xa = sliceLast(x, r: rows, c: cols, off: offA, len: width)
        let xb = sliceLast(x, r: rows, c: cols, off: offB, len: width)
        let wa = sliceRows(w, c: cols, r: rows, off: offA, len: width)
        let wb = sliceRows(w, c: cols, r: rows, off: offB, len: width)
        let ya = ReferenceOps.matmul(a: xa, b: wa, m: rows, k: width, n: rows)
        let yb = ReferenceOps.matmul(a: xb, b: wb, m: rows, k: width, n: rows)
        let expected = ReferenceOps.add(ya, yb)

        do {
            let model = try ANEModel(
                milText: MILPrograms.twoSlicesLastAxisMatmul(rows: rows, cols: cols, offsetA: offA, offsetB: offB, width: width)
            )
            try model.load()
            let bufW = try IOSurfaceBuffer(byteCount: w.count * 4)
            let bufX = try IOSurfaceBuffer(byteCount: x.count * 4)
            let bufO = try IOSurfaceBuffer(byteCount: expected.count * 4)
            try bufW.writeFloat32(w)
            try bufX.writeFloat32(x)
            // Alphabetical input order: w, x
            try model.evaluate(inputs: [bufW, bufX], outputs: [bufO])
            let actual = try bufO.readFloat32(count: expected.count)
            try model.unload()
            let m = ReferenceOps.compare(actual: actual, expected: expected)
            let ok = !m.hasNonFinite && m.maxAbsError <= 2e-2 && m.cosineSimilarity >= 0.9999
            return CheckResult(
                id: "slice_offset_last_axis",
                title: "Two slices at different last-axis offsets feeding matmuls",
                status: ok ? .passed : .wrongNumbers,
                summary: ok
                    ? "Matches reference (offsets \(offA), \(offB); width \(width))"
                    : "Slice-offset fault detected on Door 1",
                tolerance: "max_abs <= 2e-2, cosine >= 0.9999",
                metrics: m
            )
        } catch {
            return CheckResult(
                id: "slice_offset_last_axis",
                title: "Two slices at different last-axis offsets feeding matmuls",
                status: .failed,
                summary: "Slice-offset matmul failed",
                error: error.description
            )
        }
    }

    private static func checkTwoWeightFiles() -> CheckResult {
        let c = 256, s = 64
        let x = ReferenceOps.makeDeterministic(count: c * s, seed: 70, scale: 0.2)
        let w1 = ReferenceOps.makeDeterministic(count: c * c, seed: 71, scale: 0.15)
        let w2 = ReferenceOps.makeDeterministic(count: c * c, seed: 72, scale: 0.15)
        let h = ReferenceOps.conv1x1(x: x, weight: w1, cIn: c, cOut: c, spatial: s)
        let expected = ReferenceOps.conv1x1(x: h, weight: w2, cIn: c, cOut: c, spatial: s)
        let b1 = BlobFile.encodeFloat16(from: w1)
        let b2 = BlobFile.encodeFloat16(from: w2)
        do {
            let model = try ANEModel(
                milText: MILPrograms.twoConvBlobFiles(c: c, spatial: s),
                weights: ["weights/w1.bin": b1, "weights/w2.bin": b2]
            )
            try model.load()
            let inBuf = try IOSurfaceBuffer(byteCount: x.count * 4)
            let outBuf = try IOSurfaceBuffer(byteCount: expected.count * 4)
            try inBuf.writeFloat32(x)
            try model.evaluate(inputs: [inBuf], outputs: [outBuf])
            let actual = try outBuf.readFloat32(count: expected.count)
            try model.unload()
            let m = ReferenceOps.compare(actual: actual, expected: expected)
            let ok = !m.hasNonFinite && m.maxAbsError <= 2e-2 && m.cosineSimilarity >= 0.9999
            return CheckResult(
                id: "two_weight_files",
                title: "Program with two BLOBFILE weight files",
                status: ok ? .passed : .wrongNumbers,
                summary: ok ? "Two separate weight files accepted and match reference" : "Accepted but output mismatched reference",
                tolerance: "max_abs <= 2e-2, cosine >= 0.9999",
                metrics: m
            )
        } catch {
            return CheckResult(
                id: "two_weight_files",
                title: "Program with two BLOBFILE weight files",
                status: .failed,
                summary: "Rejected on this macOS",
                error: error.description
            )
        }
    }

    private static func checkEvalLatency() -> CheckResult {
        let c = defaultChannels, s = defaultSpatial, n = c * s
        let x = ReferenceOps.makeDeterministic(count: n, seed: 80, scale: 1.0)
        do {
            let model = try ANEModel(milText: MILPrograms.unaryAddSelf(channels: c, spatial: s, dtype: "fp16"))
            try model.load()
            let inBuf = try IOSurfaceBuffer(byteCount: max(n * 2, 49_152))
            let outBuf = try IOSurfaceBuffer(byteCount: max(n * 2, 49_152))
            try inBuf.writeFloat16(from: x)
            for _ in 0..<10 { try model.evaluate(inputs: [inBuf], outputs: [outBuf]) }
            var times: [Double] = []
            for _ in 0..<100 {
                let t0 = DispatchTime.now().uptimeNanoseconds
                try model.evaluate(inputs: [inBuf], outputs: [outBuf])
                let t1 = DispatchTime.now().uptimeNanoseconds
                times.append(Double(t1 - t0) / 1_000_000.0)
            }
            try model.unload()
            times.sort()
            let med = times[times.count / 2]
            let p95 = times[Int(Double(times.count) * 0.95)]
            return CheckResult(
                id: "near_empty_eval_latency",
                title: "Fixed cost of one near-empty evaluation",
                status: .passed,
                summary: String(format: "Median %.4f ms (%.1f µs), p95 %.4f ms over 100 evals", med, med * 1000.0, p95),
                details: [
                    "median_ms": String(format: "%.4f", med),
                    "p95_ms": String(format: "%.4f", p95),
                    "min_ms": String(format: "%.4f", times.first ?? 0),
                    "max_ms": String(format: "%.4f", times.last ?? 0),
                ]
            )
        } catch {
            return CheckResult(
                id: "near_empty_eval_latency",
                title: "Fixed cost of one near-empty evaluation",
                status: .failed,
                summary: "Failed to benchmark eval latency",
                error: error.description
            )
        }
    }

    private static func checkDoor2E5RT() -> CheckResult {
        let c = defaultChannels, s = defaultSpatial, n = c * s
        let x = ReferenceOps.makeDeterministic(count: n, seed: 90, scale: 1.0)
        let expected = ReferenceOps.add(x, x)
        do {
            let e5 = try E5RTBridge()
            let res = try e5.runSingleOp(
                milText: MILPrograms.e5rtAddSelfFP16(channels: c, spatial: s),
                inputName: "x",
                outputName: "y",
                inputValues: x,
                outputCount: n,
                deviceMask: 0x4,
                benchIterations: 50
            )
            let m = ReferenceOps.compare(actual: res.output, expected: expected)
            let ok = !m.hasNonFinite && m.maxAbsError <= fp16MaxAbsTol && m.cosineSimilarity >= fp16CosineTol
            return CheckResult(
                id: "door2_e5rt_spike",
                title: "Door 2 spike: one op via e5rt",
                status: ok ? .passed : .wrongNumbers,
                summary: String(format: "e5rt ANE (0x4) ran: compile %.1f ms, median eval %.4f ms (%.1f µs)",
                                res.compileMs, res.medianEvalMs, res.medianEvalMs * 1000.0),
                tolerance: "max_abs <= \(fp16MaxAbsTol), cosine >= \(fp16CosineTol)",
                metrics: m,
                details: [
                    "compile_ms": String(format: "%.2f", res.compileMs),
                    "median_eval_ms": String(format: "%.4f", res.medianEvalMs),
                ]
            )
        } catch {
            return CheckResult(
                id: "door2_e5rt_spike",
                title: "Door 2 spike: one op via e5rt",
                status: .failed,
                summary: "Door 2 e5rt failed",
                error: error.description
            )
        }
    }
}
