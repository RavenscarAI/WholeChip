// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation

enum MILPrograms {
    private static let header = """
        program(1.3)
        [buildInfo = dict<string, string>({
            {"coremlc-component-MIL", "3520.4.1"},
            {"coremlc-version", "3520.5.1"}
        })]
        {
        """

    private static let footer = "\n}\n"

    static func wrap(_ funcBody: String) -> String {
        header + "\n" + funcBody + footer
    }

    static func unaryAddSelf(channels: Int, spatial: Int, dtype: String) -> String {
        let shape = "[1, \(channels), 1, \(spatial)]"
        if dtype == "fp16" {
            return wrap("""
                    func main<ios18>(tensor<fp16, \(shape)> x) {
                        tensor<fp16, \(shape)> y = add(x = x, y = x)[name = string("y")];
                    } -> (y);
                """)
        }
        return wrap("""
                func main<ios18>(tensor<fp32, \(shape)> x) {
                    tensor<fp16, \(shape)> xh = cast(dtype = string("fp16"), x = x)[name = string("xh")];
                    tensor<fp16, \(shape)> yh = add(x = xh, y = xh)[name = string("yh")];
                    tensor<fp32, \(shape)> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    static func binaryOp(op: String, channels: Int, spatial: Int, dtype: String = "fp32") -> String {
        let shape = "[1, \(channels), 1, \(spatial)]"
        if dtype == "fp16" {
            return wrap("""
                    func main<ios18>(tensor<fp16, \(shape)> a, tensor<fp16, \(shape)> b) {
                        tensor<fp16, \(shape)> y = \(op)(x = a, y = b)[name = string("y")];
                    } -> (y);
                """)
        }
        return wrap("""
                func main<ios18>(tensor<fp32, \(shape)> a, tensor<fp32, \(shape)> b) {
                    tensor<fp16, \(shape)> ah = cast(dtype = string("fp16"), x = a)[name = string("ah")];
                    tensor<fp16, \(shape)> bh = cast(dtype = string("fp16"), x = b)[name = string("bh")];
                    tensor<fp16, \(shape)> yh = \(op)(x = ah, y = bh)[name = string("yh")];
                    tensor<fp32, \(shape)> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    static func unequalInputsAdd(cA: Int, sA: Int, cB: Int, sB: Int) -> String {
        // B is sliced/reduced to match A? Easier: add a [1, cA, 1, sA] tensor with the first sA slice of b [1, cA, 1, sB].
        return wrap("""
                func main<ios18>(tensor<fp32, [1, \(cA), 1, \(sA)]> a, tensor<fp32, [1, \(cB), 1, \(sB)]> b) {
                    tensor<fp16, [1, \(cA), 1, \(sA)]> ah = cast(dtype = string("fp16"), x = a)[name = string("ah")];
                    tensor<fp16, [1, \(cB), 1, \(sB)]> bh = cast(dtype = string("fp16"), x = b)[name = string("bh")];
                    tensor<int32, [4]> begin = const()[name = string("begin"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, [4]> size = const()[name = string("size"), val = tensor<int32, [4]>([1, \(cA), 1, \(sA)])];
                    tensor<fp16, [1, \(cA), 1, \(sA)]> bs = slice_by_size(x = bh, begin = begin, size = size)[name = string("bs")];
                    tensor<fp16, [1, \(cA), 1, \(sA)]> yh = add(x = ah, y = bs)[name = string("yh")];
                    tensor<fp32, [1, \(cA), 1, \(sA)]> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    static func threeOutputsDistinct(channels: Int, spatial: Int) -> String {
        let shape = "[1, \(channels), 1, \(spatial)]"
        // Declared return order intentionally non-alphabetical: (c_plus3, a_plus1, b_plus2)
        return wrap("""
                func main<ios18>(tensor<fp32, \(shape)> x) {
                    tensor<fp16, \(shape)> xh = cast(dtype = string("fp16"), x = x)[name = string("xh")];
                    tensor<fp16, []> k1 = const()[name = string("k1"), val = fp16(1.0)];
                    tensor<fp16, []> k2 = const()[name = string("k2"), val = fp16(2.0)];
                    tensor<fp16, []> k3 = const()[name = string("k3"), val = fp16(3.0)];
                    tensor<fp16, \(shape)> ah = add(x = xh, y = k1)[name = string("ah")];
                    tensor<fp16, \(shape)> bh = add(x = xh, y = k2)[name = string("bh")];
                    tensor<fp16, \(shape)> ch = add(x = xh, y = k3)[name = string("ch")];
                    tensor<fp32, \(shape)> a_plus1 = cast(dtype = string("fp32"), x = ah)[name = string("a_plus1")];
                    tensor<fp32, \(shape)> b_plus2 = cast(dtype = string("fp32"), x = bh)[name = string("b_plus2")];
                    tensor<fp32, \(shape)> c_plus3 = cast(dtype = string("fp32"), x = ch)[name = string("c_plus3")];
                } -> (c_plus3, a_plus1, b_plus2);
            """)
    }

    static func conv1x1Blob(cIn: Int, cOut: Int, spatial: Int, weightPath: String = "@model_path/weights/w.bin", blobOffset: UInt64 = 64) -> String {
        let inShape = "[1, \(cIn), 1, \(spatial)]"
        let outShape = "[1, \(cOut), 1, \(spatial)]"
        let wShape = "[\(cOut), \(cIn), 1, 1]"
        return wrap("""
                func main<ios18>(tensor<fp32, \(inShape)> x) {
                    tensor<fp16, \(inShape)> xh = cast(dtype = string("fp16"), x = x)[name = string("xh")];
                    tensor<fp16, \(wShape)> W = const()[name = string("W"), val = tensor<fp16, \(wShape)>(BLOBFILE(path = string("\(weightPath)"), offset = uint64(\(blobOffset))))];
                    tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> groups = const()[name = string("groups"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
                    tensor<fp16, \(outShape)> yh = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pt, strides = strides, weight = W, x = xh)[name = string("yh")];
                    tensor<fp32, \(outShape)> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    static func twoConvBlobFiles(c: Int, spatial: Int) -> String {
        let shape = "[1, \(c), 1, \(spatial)]"
        let wShape = "[\(c), \(c), 1, 1]"
        return wrap("""
                func main<ios18>(tensor<fp32, \(shape)> x) {
                    tensor<fp16, \(shape)> xh = cast(dtype = string("fp16"), x = x)[name = string("xh")];
                    tensor<fp16, \(wShape)> W1 = const()[name = string("W1"), val = tensor<fp16, \(wShape)>(BLOBFILE(path = string("@model_path/weights/w1.bin"), offset = uint64(64)))];
                    tensor<fp16, \(wShape)> W2 = const()[name = string("W2"), val = tensor<fp16, \(wShape)>(BLOBFILE(path = string("@model_path/weights/w2.bin"), offset = uint64(64)))];
                    tensor<int32, [2]> strides = const()[name = string("strides"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [2]> dilations = const()[name = string("dilations"), val = tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pad = const()[name = string("pad"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, []> groups = const()[name = string("groups"), val = int32(1)];
                    string pt = const()[name = string("pt"), val = string("valid")];
                    tensor<fp16, \(shape)> h = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pt, strides = strides, weight = W1, x = xh)[name = string("h")];
                    tensor<fp16, \(shape)> yh = conv(dilations = dilations, groups = groups, pad = pad, pad_type = pt, strides = strides, weight = W2, x = h)[name = string("yh")];
                    tensor<fp32, \(shape)> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    static func matmul(m: Int, k: Int, n: Int) -> String {
        return wrap("""
                func main<ios18>(tensor<fp32, [1, 1, \(m), \(k)]> a, tensor<fp32, [1, 1, \(k), \(n)]> b) {
                    tensor<fp16, [1, 1, \(m), \(k)]> ah = cast(dtype = string("fp16"), x = a)[name = string("ah")];
                    tensor<fp16, [1, 1, \(k), \(n)]> bh = cast(dtype = string("fp16"), x = b)[name = string("bh")];
                    bool tx = const()[name = string("tx"), val = bool(false)];
                    bool ty = const()[name = string("ty"), val = bool(false)];
                    tensor<fp16, [1, 1, \(m), \(n)]> yh = matmul(transpose_x = tx, transpose_y = ty, x = ah, y = bh)[name = string("yh")];
                    tensor<fp32, [1, 1, \(m), \(n)]> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    static func softmax(channels: Int, spatial: Int) -> String {
        let shape = "[1, \(channels), 1, \(spatial)]"
        return wrap("""
                func main<ios18>(tensor<fp32, \(shape)> x) {
                    tensor<fp16, \(shape)> xh = cast(dtype = string("fp16"), x = x)[name = string("xh")];
                    tensor<int32, []> ax = const()[name = string("ax"), val = int32(1)];
                    tensor<fp16, \(shape)> yh = softmax(axis = ax, x = xh)[name = string("yh")];
                    tensor<fp32, \(shape)> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    /// Packs activation X [1, D, 1, S] and weight W [1, D, 1, D] along the spatial axis into [1, D, 1, S + D].
    /// Slices them apart inside the MIL program and computes W @ X via matmul.
    static func dynamicWeightsPacked(dim: Int, spatial: Int) -> String {
        let total = spatial + dim
        return wrap("""
                func main<ios18>(tensor<fp32, [1, \(dim), 1, \(total)]> packed) {
                    tensor<fp16, [1, \(dim), 1, \(total)]> ph = cast(dtype = string("fp16"), x = packed)[name = string("ph")];
                    tensor<int32, [4]> bx = const()[name = string("bx"), val = tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, [4]> sx = const()[name = string("sx"), val = tensor<int32, [4]>([1, \(dim), 1, \(spatial)])];
                    tensor<fp16, [1, \(dim), 1, \(spatial)]> x4 = slice_by_size(x = ph, begin = bx, size = sx)[name = string("x4")];
                    tensor<int32, [4]> bw = const()[name = string("bw"), val = tensor<int32, [4]>([0, 0, 0, \(spatial)])];
                    tensor<int32, [4]> sw = const()[name = string("sw"), val = tensor<int32, [4]>([1, \(dim), 1, \(dim)])];
                    tensor<fp16, [1, \(dim), 1, \(dim)]> w4 = slice_by_size(x = ph, begin = bw, size = sw)[name = string("w4")];
                    tensor<int32, [4]> sx2 = const()[name = string("sx2"), val = tensor<int32, [4]>([1, 1, \(dim), \(spatial)])];
                    tensor<int32, [4]> sw2 = const()[name = string("sw2"), val = tensor<int32, [4]>([1, 1, \(dim), \(dim)])];
                    tensor<int32, [4]> sy = const()[name = string("sy"), val = tensor<int32, [4]>([1, \(dim), 1, \(spatial)])];
                    tensor<fp16, [1, 1, \(dim), \(spatial)]> x = reshape(shape = sx2, x = x4)[name = string("x")];
                    tensor<fp16, [1, 1, \(dim), \(dim)]> w = reshape(shape = sw2, x = w4)[name = string("w")];
                    bool tx = const()[name = string("tx"), val = bool(false)];
                    bool ty = const()[name = string("ty"), val = bool(false)];
                    tensor<fp16, [1, 1, \(dim), \(spatial)]> y0 = matmul(transpose_x = tx, transpose_y = ty, x = w, y = x)[name = string("y0")];
                    tensor<fp16, [1, \(dim), 1, \(spatial)]> yh = reshape(shape = sy, x = y0)[name = string("yh")];
                    tensor<fp32, [1, \(dim), 1, \(spatial)]> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    static func fusedSDPACausal(seq: Int, dim: Int) -> String {
        let qkvShape = "[1, 1, \(seq), \(dim)]"
        let maskShape = "[1, 1, \(seq), \(seq)]"
        return wrap("""
                func main<ios18>(tensor<fp32, \(qkvShape)> q, tensor<fp32, \(qkvShape)> k, tensor<fp32, \(qkvShape)> v, tensor<fp32, \(maskShape)> mask) {
                    tensor<fp16, \(qkvShape)> qh = cast(dtype = string("fp16"), x = q)[name = string("qh")];
                    tensor<fp16, \(qkvShape)> kh = cast(dtype = string("fp16"), x = k)[name = string("kh")];
                    tensor<fp16, \(qkvShape)> vh = cast(dtype = string("fp16"), x = v)[name = string("vh")];
                    tensor<fp16, \(maskShape)> mh = cast(dtype = string("fp16"), x = mask)[name = string("mh")];
                    tensor<fp16, \(qkvShape)> yh = scaled_dot_product_attention(query = qh, key = kh, value = vh, attn_mask = mh)[name = string("yh")];
                    tensor<fp32, \(qkvShape)> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    /// Tests two slices at different last-axis offsets feeding matrix multiplies (macOS 27.2 slice-offset check).
    static func twoSlicesLastAxisMatmul(rows: Int, cols: Int, offsetA: Int, offsetB: Int, width: Int) -> String {
        return wrap("""
                func main<ios18>(tensor<fp32, [1, 1, \(rows), \(cols)]> x, tensor<fp32, [1, 1, \(cols), \(rows)]> w) {
                    tensor<fp16, [1, 1, \(rows), \(cols)]> xh = cast(dtype = string("fp16"), x = x)[name = string("xh")];
                    tensor<fp16, [1, 1, \(cols), \(rows)]> wh = cast(dtype = string("fp16"), x = w)[name = string("wh")];
                    tensor<int32, [4]> b1 = const()[name = string("b1"), val = tensor<int32, [4]>([0, 0, 0, \(offsetA)])];
                    tensor<int32, [4]> s1 = const()[name = string("s1"), val = tensor<int32, [4]>([1, 1, \(rows), \(width)])];
                    tensor<int32, [4]> b2 = const()[name = string("b2"), val = tensor<int32, [4]>([0, 0, 0, \(offsetB)])];
                    tensor<int32, [4]> s2 = const()[name = string("s2"), val = tensor<int32, [4]>([1, 1, \(rows), \(width)])];
                    tensor<int32, [4]> bw1 = const()[name = string("bw1"), val = tensor<int32, [4]>([0, 0, \(offsetA), 0])];
                    tensor<int32, [4]> sw1 = const()[name = string("sw1"), val = tensor<int32, [4]>([1, 1, \(width), \(rows)])];
                    tensor<int32, [4]> bw2 = const()[name = string("bw2"), val = tensor<int32, [4]>([0, 0, \(offsetB), 0])];
                    tensor<int32, [4]> sw2 = const()[name = string("sw2"), val = tensor<int32, [4]>([1, 1, \(width), \(rows)])];
                    tensor<fp16, [1, 1, \(rows), \(width)]> xa = slice_by_size(x = xh, begin = b1, size = s1)[name = string("xa")];
                    tensor<fp16, [1, 1, \(rows), \(width)]> xb = slice_by_size(x = xh, begin = b2, size = s2)[name = string("xb")];
                    tensor<fp16, [1, 1, \(width), \(rows)]> wa = slice_by_size(x = wh, begin = bw1, size = sw1)[name = string("wa")];
                    tensor<fp16, [1, 1, \(width), \(rows)]> wb = slice_by_size(x = wh, begin = bw2, size = sw2)[name = string("wb")];
                    bool tx = const()[name = string("tx"), val = bool(false)];
                    bool ty = const()[name = string("ty"), val = bool(false)];
                    tensor<fp16, [1, 1, \(rows), \(rows)]> ya = matmul(transpose_x = tx, transpose_y = ty, x = xa, y = wa)[name = string("ya")];
                    tensor<fp16, [1, 1, \(rows), \(rows)]> yb = matmul(transpose_x = tx, transpose_y = ty, x = xb, y = wb)[name = string("yb")];
                    tensor<fp16, [1, 1, \(rows), \(rows)]> yh = add(x = ya, y = yb)[name = string("yh")];
                    tensor<fp32, [1, 1, \(rows), \(rows)]> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    static func uniqueAddScalar(channels: Int, spatial: Int, scalar: Float) -> String {
        let shape = "[1, \(channels), 1, \(spatial)]"
        return wrap("""
                func main<ios18>(tensor<fp32, \(shape)> x) {
                    tensor<fp16, \(shape)> xh = cast(dtype = string("fp16"), x = x)[name = string("xh")];
                    tensor<fp16, []> c = const()[name = string("c"), val = fp16(\(scalar))];
                    tensor<fp16, \(shape)> yh = add(x = xh, y = c)[name = string("yh")];
                    tensor<fp32, \(shape)> y = cast(dtype = string("fp32"), x = yh)[name = string("y")];
                } -> (y);
            """)
    }

    /// Minimal pure-fp16 unary program for Door 2 (`e5rt`) spike.
    static func e5rtAddSelfFP16(channels: Int, spatial: Int) -> String {
        let shape = "[1, \(channels), 1, \(spatial)]"
        return wrap("""
                func main<ios18>(tensor<fp16, \(shape)> x) {
                    tensor<fp16, \(shape)> y = add(x = x, y = x)[name = string("y")];
                } -> (y);
            """)
    }
}
