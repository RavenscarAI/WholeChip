// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import Darwin
import Foundation

/// Door 2 spike: minimal `e5rt` runtime wrapper using `dlopen` + `dlsym` on `Espresso.framework`.
/// Written purely in Swift from documented `e5rt_*` calling conventions.
public final class E5RTBridge {
    private typealias CreateOut1 = @convention(c) (UnsafeMutablePointer<OpaquePointer?>) -> Int64
    private typealias CreateOut1Arg = @convention(c) (UnsafeMutablePointer<OpaquePointer?>, OpaquePointer) -> Int64
    private typealias SetCStr = @convention(c) (OpaquePointer, UnsafePointer<CChar>) -> Int64
    private typealias SetU64 = @convention(c) (OpaquePointer, UInt64) -> Int64
    private typealias SetInt = @convention(c) (OpaquePointer, Int32) -> Int64
    private typealias CompileFn = @convention(c) (OpaquePointer, UnsafePointer<CChar>, OpaquePointer, UnsafeMutablePointer<OpaquePointer?>) -> Int64
    private typealias RetainNamed = @convention(c) (OpaquePointer, UnsafePointer<CChar>, UnsafeMutablePointer<OpaquePointer?>) -> Int64
    private typealias AllocBuf = @convention(c) (UnsafeMutablePointer<OpaquePointer?>, UInt64, UInt32) -> Int64
    private typealias GetPtr = @convention(c) (OpaquePointer, UnsafeMutablePointer<UnsafeMutableRawPointer?>) -> Int64
    private typealias BindBuf = @convention(c) (OpaquePointer, OpaquePointer) -> Int64
    private typealias StreamOp = @convention(c) (OpaquePointer, OpaquePointer) -> Int64
    private typealias ExecSync = @convention(c) (OpaquePointer) -> Int64
    private typealias ReleaseFn = @convention(c) (UnsafeMutablePointer<OpaquePointer?>) -> Int64
    private typealias LastErrFn = @convention(c) () -> UnsafePointer<CChar>?

    private let handle: UnsafeMutableRawPointer

    private let cfgCreate: CreateOut1
    private let cfgSetCache: SetCStr
    private let cfgRelease: ReleaseFn
    private let compilerCreateWithCfg: CreateOut1Arg
    private let compilerRelease: ReleaseFn
    private let optsCreate: CreateOut1
    private let optsSetMask: SetU64
    private let optsSetForceRecompile: SetInt
    private let optsSetSegmenter: SetCStr
    private let optsRelease: ReleaseFn
    private let compile: CompileFn
    private let libRetainFn: RetainNamed
    private let libRelease: ReleaseFn
    private let fnRelease: ReleaseFn
    private let opOptsCreate: CreateOut1Arg
    private let opOptsSetName: SetCStr
    private let opOptsSetAllocInterm: SetInt
    private let opOptsRelease: ReleaseFn
    private let opCreate: CreateOut1Arg
    private let opRetainIn: RetainNamed
    private let opRetainOut: RetainNamed
    private let opRelease: ReleaseFn
    private let portBind: BindBuf
    private let portRelease: ReleaseFn
    private let bufAlloc: AllocBuf
    private let bufGetPtr: GetPtr
    private let bufRelease: ReleaseFn
    private let streamCreate: CreateOut1
    private let streamEncode: StreamOp
    private let streamExecSync: ExecSync
    private let streamRelease: ReleaseFn
    private let lastError: LastErrFn?

    public init(frameworkPath: String = PrivateFrameworkPath.espresso) throws(BridgeError) {
        guard let lib = dlopen(frameworkPath, RTLD_NOW | RTLD_GLOBAL) else {
            let msg = dlerror().map { String(cString: $0) } ?? "dlopen returned NULL"
            throw .frameworkLoadFailed(path: frameworkPath, detail: msg)
        }
        self.handle = lib

        func sym<T>(_ name: String) throws(BridgeError) -> T {
            guard let ptr = dlsym(lib, name) else {
                throw .symbolMissing(name: name, detail: "dlsym returned NULL")
            }
            return unsafeBitCast(ptr, to: T.self)
        }

        cfgCreate = try sym("e5rt_e5_compiler_config_options_create")
        cfgSetCache = try sym("e5rt_e5_compiler_config_options_set_cache_bundle_location")
        cfgRelease = try sym("e5rt_e5_compiler_config_options_release")
        compilerCreateWithCfg = try sym("e5rt_e5_compiler_create_with_config")
        compilerRelease = try sym("e5rt_e5_compiler_release")
        optsCreate = try sym("e5rt_e5_compiler_options_create")
        optsSetMask = try sym("e5rt_e5_compiler_options_set_compute_device_types_mask")
        optsSetForceRecompile = try sym("e5rt_e5_compiler_options_set_force_recompilation")
        optsSetSegmenter = try sym("e5rt_e5_compiler_options_set_segmenter")
        optsRelease = try sym("e5rt_e5_compiler_options_release")
        compile = try sym("e5rt_e5_compiler_compile")
        libRetainFn = try sym("e5rt_program_library_retain_program_function")
        libRelease = try sym("e5rt_program_library_release")
        fnRelease = try sym("e5rt_program_function_release")
        opOptsCreate = try sym("e5rt_precompiled_compute_op_create_options_create_with_program_function")
        opOptsSetName = try sym("e5rt_precompiled_compute_op_create_options_set_operation_name")
        opOptsSetAllocInterm = try sym("e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers")
        opOptsRelease = try sym("e5rt_precompiled_compute_op_create_options_release")
        opCreate = try sym("e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options")
        opRetainIn = try sym("e5rt_execution_stream_operation_retain_input_port")
        opRetainOut = try sym("e5rt_execution_stream_operation_retain_output_port")
        opRelease = try sym("e5rt_execution_stream_operation_release")
        portBind = try sym("e5rt_io_port_bind_buffer_object")
        portRelease = try sym("e5rt_io_port_release")
        bufAlloc = try sym("e5rt_buffer_object_alloc")
        bufGetPtr = try sym("e5rt_buffer_object_get_data_ptr")
        bufRelease = try sym("e5rt_buffer_object_release")
        streamCreate = try sym("e5rt_execution_stream_create")
        streamEncode = try sym("e5rt_execution_stream_encode_operation")
        streamExecSync = try sym("e5rt_execution_stream_execute_sync")
        streamRelease = try sym("e5rt_execution_stream_release")
        lastError = dlsym(lib, "e5rt_get_last_error_message").map {
            unsafeBitCast($0, to: LastErrFn.self)
        }
    }

    private func check(_ code: Int64, step: String) throws(BridgeError) {
        if code != 0 {
            let detail = lastError?().map { String(cString: $0) } ?? "nonzero e5rt status"
            throw .e5rtFailed(step: step, code: Int(code), detail: detail)
        }
    }

    /// Compiles a single-input, single-output fp16 MIL program on the ANE (`deviceMask = 0x4`),
    /// runs it once with `inputValues`, and returns the fp16 output converted to fp32 plus median eval time (ms).
    public func runSingleOp(
        milText: String,
        inputName: String,
        outputName: String,
        inputValues: [Float],
        outputCount: Int,
        deviceMask: UInt64 = 0x4,
        benchIterations: Int = 20
    ) throws(BridgeError) -> (output: [Float], compileMs: Double, medianEvalMs: Double) {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("rnb-e5rt-\(UUID().uuidString)")
        let cacheDir = tmpDir.appendingPathComponent("cache")
        let milPath = tmpDir.appendingPathComponent("model.mil")
        do {
            try fm.createDirectory(at: cacheDir, withIntermediateDirectories: true)
            try milText.write(to: milPath, atomically: true, encoding: .utf8)
        } catch {
            throw .tempDirFailed(detail: error.localizedDescription)
        }
        defer { try? fm.removeItem(at: tmpDir) }

        var cfg: OpaquePointer?
        var compiler: OpaquePointer?
        var opts: OpaquePointer?
        var library: OpaquePointer?
        var fn: OpaquePointer?
        var opOpts: OpaquePointer?
        var op: OpaquePointer?
        var inPort: OpaquePointer?
        var outPort: OpaquePointer?
        var inBuf: OpaquePointer?
        var outBuf: OpaquePointer?
        var stream: OpaquePointer?

        defer {
            if stream != nil { _ = streamRelease(&stream) }
            if outBuf != nil { _ = bufRelease(&outBuf) }
            if inBuf != nil { _ = bufRelease(&inBuf) }
            if outPort != nil { _ = portRelease(&outPort) }
            if inPort != nil { _ = portRelease(&inPort) }
            if op != nil { _ = opRelease(&op) }
            if opOpts != nil { _ = opOptsRelease(&opOpts) }
            if fn != nil { _ = fnRelease(&fn) }
            if library != nil { _ = libRelease(&library) }
            if opts != nil { _ = optsRelease(&opts) }
            if compiler != nil { _ = compilerRelease(&compiler) }
            if cfg != nil { _ = cfgRelease(&cfg) }
        }

        let t0 = DispatchTime.now().uptimeNanoseconds
        try check(cfgCreate(&cfg), step: "config_options_create")
        guard let cfg else { throw .invalidState(detail: "cfg nil") }
        try check(cacheDir.path.withCString { cfgSetCache(cfg, $0) }, step: "set_cache_bundle_location")
        try check(compilerCreateWithCfg(&compiler, cfg), step: "compiler_create_with_config")
        guard let compiler else { throw .invalidState(detail: "compiler nil") }
        try check(optsCreate(&opts), step: "compiler_options_create")
        guard let opts else { throw .invalidState(detail: "opts nil") }
        try check(optsSetMask(opts, deviceMask), step: "set_compute_device_types_mask")
        try check(optsSetForceRecompile(opts, 1), step: "set_force_recompilation")
        try check("graph".withCString { optsSetSegmenter(opts, $0) }, step: "set_segmenter")
        try check(milPath.path.withCString { compile(compiler, $0, opts, &library) }, step: "compiler_compile")
        let t1 = DispatchTime.now().uptimeNanoseconds
        let compileMs = Double(t1 - t0) / 1_000_000.0

        guard let library else { throw .invalidState(detail: "library nil") }
        try check("main".withCString { libRetainFn(library, $0, &fn) }, step: "retain_program_function")
        guard let fn else { throw .invalidState(detail: "function nil") }
        try check(opOptsCreate(&opOpts, fn), step: "op_create_options_create")
        guard let opOpts else { throw .invalidState(detail: "opOpts nil") }
        try check("main".withCString { opOptsSetName(opOpts, $0) }, step: "op_create_options_set_name")
        try check(opOptsSetAllocInterm(opOpts, 1), step: "set_allocate_intermediate_buffers")
        try check(opCreate(&op, opOpts), step: "create_precompiled_compute_op")
        guard let op else { throw .invalidState(detail: "op nil") }

        try check(inputName.withCString { opRetainIn(op, $0, &inPort) }, step: "retain_input_port")
        try check(outputName.withCString { opRetainOut(op, $0, &outPort) }, step: "retain_output_port")
        guard let inPort, let outPort else { throw .invalidState(detail: "ports nil") }

        let inBytes = inputValues.count * MemoryLayout<Float16>.stride
        let outBytes = outputCount * MemoryLayout<Float16>.stride
        try check(bufAlloc(&inBuf, UInt64(inBytes), 0), step: "buffer_alloc_in")
        try check(bufAlloc(&outBuf, UInt64(outBytes), 0), step: "buffer_alloc_out")
        guard let inBuf, let outBuf else { throw .invalidState(detail: "buffers nil") }

        var inPtr: UnsafeMutableRawPointer?
        var outPtr: UnsafeMutableRawPointer?
        try check(bufGetPtr(inBuf, &inPtr), step: "get_data_ptr_in")
        try check(bufGetPtr(outBuf, &outPtr), step: "get_data_ptr_out")
        guard let inPtr, let outPtr else { throw .invalidState(detail: "data ptr nil") }

        if !inputValues.isEmpty {
            inputValues.withUnsafeBufferPointer { src in
                guard let srcPtr = src.baseAddress else { return }
                var sBuf = vImage_Buffer(
                    data: UnsafeMutableRawPointer(mutating: srcPtr),
                    height: 1, width: vImagePixelCount(inputValues.count),
                    rowBytes: inputValues.count * MemoryLayout<Float>.stride
                )
                var dBuf = vImage_Buffer(
                    data: inPtr,
                    height: 1, width: vImagePixelCount(inputValues.count),
                    rowBytes: inBytes
                )
                vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
            }
        }

        try check(portBind(inPort, inBuf), step: "bind_input_buffer")
        try check(portBind(outPort, outBuf), step: "bind_output_buffer")
        try check(streamCreate(&stream), step: "stream_create")
        guard let stream else { throw .invalidState(detail: "stream nil") }
        try check(streamEncode(stream, op), step: "stream_encode_operation")

        // Warmup execute
        try check(streamExecSync(stream), step: "stream_execute_sync_warmup")

        // Read output right after warmup (vectorized fp16 -> fp32)
        var outFP32 = [Float](repeating: 0, count: outputCount)
        if outputCount > 0 {
            outFP32.withUnsafeMutableBufferPointer { dst in
                guard let dstPtr = dst.baseAddress else { return }
                var sBuf = vImage_Buffer(
                    data: outPtr,
                    height: 1, width: vImagePixelCount(outputCount),
                    rowBytes: outBytes
                )
                var dBuf = vImage_Buffer(
                    data: dstPtr,
                    height: 1, width: vImagePixelCount(outputCount),
                    rowBytes: outputCount * MemoryLayout<Float>.stride
                )
                vImageConvert_Planar16FtoPlanarF(&sBuf, &dBuf, 0)
            }
        }

        // Timed loop
        var times: [Double] = []
        times.reserveCapacity(benchIterations)
        for _ in 0..<benchIterations {
            let s0 = DispatchTime.now().uptimeNanoseconds
            try check(streamExecSync(stream), step: "stream_execute_sync_bench")
            let s1 = DispatchTime.now().uptimeNanoseconds
            times.append(Double(s1 - s0) / 1_000_000.0)
        }
        times.sort()
        let median = times.isEmpty ? 0 : times[times.count / 2]

        return (outFP32, compileMs, median)
    }
}
