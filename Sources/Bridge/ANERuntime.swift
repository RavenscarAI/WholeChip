// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Accelerate
import BridgeObjC
import Foundation
import IOSurface

/// Default paths for Apple's private frameworks (resolved dynamically at runtime).
public enum PrivateFrameworkPath {
    public static let appleNeuralEngine =
        "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine"
    public static let espresso =
        "/System/Library/PrivateFrameworks/Espresso.framework/Espresso"
}

/// Silicon-level ANE metadata queried from `_ANEDeviceInfo`.
public struct ANEDeviceInfo: Equatable, Sendable {
    public let hasANE: Bool
    public let numANEs: Int
    public let numANECores: Int
    public let boardType: Int64
    public let architecture: String
    public let subType: String
}

/// Helper for encoding MIL `BLOBFILE` payloads with the 128-byte header layout.
public enum BlobFile {
    public static let headerSize = 128
    public static let milOffset: UInt64 = 64

    /// Builds a 128-byte header + IEEE 754 binary16 payload from fp32 values.
    public static func encodeFloat16(from values: [Float]) -> Data {
        encodeMultipleFloat16([values]).data
    }

    /// Packs multiple fp16 weight tensors into a SINGLE `BLOBFILE` (avoiding macOS 27.2's
    /// single-weight-file limit) and returns the file data plus each tensor's `BLOBFILE` chunk offset.
    public static func encodeMultipleFloat16(_ tensors: [[Float]]) -> (data: Data, offsets: [UInt64]) {
        // 64-byte file header, followed by 64-byte-aligned chunks (64-byte chunk header + fp16 payload)
        let fileHeaderSize = 64
        let chunkHeaderSize = 64
        func align64(_ n: Int) -> Int { (n + 63) & ~63 }

        var offsets: [UInt64] = []
        offsets.reserveCapacity(tensors.count)
        var totalBytes = fileHeaderSize
        for (idx, t) in tensors.enumerated() {
            offsets.append(UInt64(totalBytes))
            let rawBytes = t.count * MemoryLayout<Float16>.stride
            let advance = (idx + 1 < tensors.count) ? align64(rawBytes) : rawBytes
            totalBytes += chunkHeaderSize + advance
        }

        var data = Data(count: totalBytes)
        data.withUnsafeMutableBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            bytes[0] = 0x01
            bytes[4] = 0x02
            guard let dstBase = raw.baseAddress else { return }

            for (idx, values) in tensors.enumerated() {
                let chunkOff = Int(offsets[idx])
                let payloadOff = chunkOff + chunkHeaderSize
                let payloadBytes = values.count * MemoryLayout<Float16>.stride
                raw.storeBytes(of: UInt32(0xDEADBEEF).littleEndian, toByteOffset: chunkOff + 0, as: UInt32.self)
                bytes[chunkOff + 4] = 0x01
                raw.storeBytes(of: UInt32(payloadBytes).littleEndian, toByteOffset: chunkOff + 8, as: UInt32.self)
                raw.storeBytes(of: UInt32(payloadOff).littleEndian, toByteOffset: chunkOff + 16, as: UInt32.self)

                if !values.isEmpty {
                    values.withUnsafeBufferPointer { src in
                        guard let srcPtr = src.baseAddress else { return }
                        var sBuf = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: srcPtr),
                            height: 1, width: vImagePixelCount(values.count),
                            rowBytes: values.count * 4
                        )
                        var dBuf = vImage_Buffer(
                            data: dstBase.advanced(by: payloadOff),
                            height: 1, width: vImagePixelCount(values.count),
                            rowBytes: payloadBytes
                        )
                        vImageConvert_PlanarFtoPlanar16F(&sBuf, &dBuf, 0)
                    }
                }
            }
        }
        return (data, offsets)
    }

    /// Packs arbitrary pre-encoded binary chunks (e.g. fp16 + uint4 LUT indices) into a single `BLOBFILE`.
    public static func encodeMultipleRaw(_ chunks: [Data]) -> (data: Data, offsets: [UInt64]) {
        let fileHeaderSize = 64
        let chunkHeaderSize = 64
        func align64(_ n: Int) -> Int { (n + 63) & ~63 }

        var offsets: [UInt64] = []
        offsets.reserveCapacity(chunks.count)
        var totalBytes = fileHeaderSize
        for (idx, c) in chunks.enumerated() {
            offsets.append(UInt64(totalBytes))
            let advance = (idx + 1 < chunks.count) ? align64(c.count) : c.count
            totalBytes += chunkHeaderSize + advance
        }

        var data = Data(count: totalBytes)
        data.withUnsafeMutableBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            bytes[0] = 0x01
            bytes[4] = 0x02
            guard let dstBase = raw.baseAddress else { return }
            for (idx, c) in chunks.enumerated() {
                let chunkOff = Int(offsets[idx])
                let payloadOff = chunkOff + chunkHeaderSize
                raw.storeBytes(of: UInt32(0xDEADBEEF).littleEndian, toByteOffset: chunkOff + 0, as: UInt32.self)
                bytes[chunkOff + 4] = 0x01
                raw.storeBytes(of: UInt32(c.count).littleEndian, toByteOffset: chunkOff + 8, as: UInt32.self)
                raw.storeBytes(of: UInt32(payloadOff).littleEndian, toByteOffset: chunkOff + 16, as: UInt32.self)
                if !c.isEmpty {
                    c.withUnsafeBytes { src in
                        guard let srcBase = src.baseAddress else { return }
                        dstBase.advanced(by: payloadOff).copyMemory(from: srcBase, byteCount: c.count)
                    }
                }
            }
        }
        return (data, offsets)
    }
}

/// Safe owning wrapper around a 1D byte-addressed `IOSurfaceRef`.
public final class IOSurfaceBuffer: @unchecked Sendable {
    public let surface: IOSurfaceRef
    public let byteCount: Int

    public init(byteCount: Int) throws(BridgeError) {
        guard byteCount > 0 else {
            throw .surfaceAllocationFailed(byteCount: byteCount)
        }
        let props: [String: Any] = [
            kIOSurfaceWidth as String: byteCount,
            kIOSurfaceHeight as String: 1,
            kIOSurfaceBytesPerElement as String: 1,
            kIOSurfaceBytesPerRow as String: byteCount,
            kIOSurfaceAllocSize as String: byteCount,
            kIOSurfacePixelFormat as String: 0,
        ]
        guard let surf = IOSurfaceCreate(props as CFDictionary) else {
            throw .surfaceAllocationFailed(byteCount: byteCount)
        }
        self.surface = surf
        self.byteCount = byteCount
    }

    public func writeFloat32(_ values: [Float]) throws(BridgeError) {
        let needed = values.count * MemoryLayout<Float>.stride
        guard needed <= byteCount else {
            throw .bufferSizeMismatch(expected: byteCount, actual: needed)
        }
        IOSurfaceLock(surface, [], nil)
        defer { IOSurfaceUnlock(surface, [], nil) }
        let base = IOSurfaceGetBaseAddress(surface)
        if needed > 0 {
            values.withUnsafeBytes { src in
                guard let srcBase = src.baseAddress else { return }
                base.copyMemory(from: srcBase, byteCount: needed)
            }
        }
        if needed < byteCount {
            base.advanced(by: needed).initializeMemory(as: UInt8.self, repeating: 0, count: byteCount - needed)
        }
    }

    public func readFloat32(count: Int) throws(BridgeError) -> [Float] {
        let needed = count * MemoryLayout<Float>.stride
        guard needed <= byteCount else {
            throw .bufferSizeMismatch(expected: byteCount, actual: needed)
        }
        IOSurfaceLock(surface, .readOnly, nil)
        defer { IOSurfaceUnlock(surface, .readOnly, nil) }
        let base = IOSurfaceGetBaseAddress(surface)
        var out = [Float](repeating: 0, count: count)
        if needed > 0 {
            out.withUnsafeMutableBytes { dst in
                guard let dstBase = dst.baseAddress else { return }
                dstBase.copyMemory(from: base, byteCount: needed)
            }
        }
        return out
    }

    public func writeRawBytes(from src: UnsafeRawPointer, count needed: Int) throws(BridgeError) {
        guard needed <= byteCount else {
            throw .bufferSizeMismatch(expected: byteCount, actual: needed)
        }
        IOSurfaceLock(surface, [], nil)
        defer { IOSurfaceUnlock(surface, [], nil) }
        let base = IOSurfaceGetBaseAddress(surface)
        if needed > 0 {
            base.copyMemory(from: src, byteCount: needed)
        }
        if needed < byteCount {
            base.advanced(by: needed).initializeMemory(as: UInt8.self, repeating: 0, count: byteCount - needed)
        }
    }

    public func writeFloat16(from values: [Float]) throws(BridgeError) {
        let needed = values.count * MemoryLayout<UInt16>.stride
        guard needed <= byteCount else {
            throw .bufferSizeMismatch(expected: byteCount, actual: needed)
        }
        if values.isEmpty { return }
        IOSurfaceLock(surface, [], nil)
        defer { IOSurfaceUnlock(surface, [], nil) }
        let base = IOSurfaceGetBaseAddress(surface)
        values.withUnsafeBufferPointer { src in
            guard let srcPtr = src.baseAddress else { return }
            var srcBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: srcPtr),
                height: 1,
                width: vImagePixelCount(values.count),
                rowBytes: values.count * MemoryLayout<Float>.stride
            )
            var dstBuf = vImage_Buffer(
                data: base,
                height: 1,
                width: vImagePixelCount(values.count),
                rowBytes: needed
            )
            vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0)
        }
    }

    /// Zero-allocation write of `count` FP32 elements into FP16 IOSurface memory.
    public func writeFloat16(from srcPtr: UnsafePointer<Float>, count: Int) throws(BridgeError) {
        let needed = count * MemoryLayout<UInt16>.stride
        guard needed <= byteCount else {
            throw .bufferSizeMismatch(expected: byteCount, actual: needed)
        }
        if count == 0 { return }
        IOSurfaceLock(surface, [], nil)
        defer { IOSurfaceUnlock(surface, [], nil) }
        let base = IOSurfaceGetBaseAddress(surface)
        var srcBuf = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: srcPtr),
            height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride
        )
        var dstBuf = vImage_Buffer(
            data: base,
            height: 1,
            width: vImagePixelCount(count),
            rowBytes: needed
        )
        vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0)
    }

    /// Zero-allocation read of `count` FP16 elements directly into a caller-provided FP32 buffer.
    public func readFloat16AsFloat32(into dstPtr: UnsafeMutablePointer<Float>, count: Int) throws(BridgeError) {
        let needed = count * MemoryLayout<UInt16>.stride
        guard needed <= byteCount else {
            throw .bufferSizeMismatch(expected: byteCount, actual: needed)
        }
        if count == 0 { return }
        IOSurfaceLock(surface, .readOnly, nil)
        defer { IOSurfaceUnlock(surface, .readOnly, nil) }
        let base = IOSurfaceGetBaseAddress(surface)
        var srcBuf = vImage_Buffer(
            data: base,
            height: 1,
            width: vImagePixelCount(count),
            rowBytes: needed
        )
        var dstBuf = vImage_Buffer(
            data: dstPtr,
            height: 1,
            width: vImagePixelCount(count),
            rowBytes: count * MemoryLayout<Float>.stride
        )
        vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0)
    }

    public func readFloat16AsFloat32(count: Int) throws(BridgeError) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        if count == 0 { return out }
        var readErr: BridgeError?
        out.withUnsafeMutableBufferPointer { dst in
            guard let dstPtr = dst.baseAddress else { return }
            do throws(BridgeError) {
                try readFloat16AsFloat32(into: dstPtr, count: count)
            } catch {
                readErr = error
            }
        }
        if let readErr { throw readErr }
        return out
    }

    /// Provides direct zero-copy mutable access to the locked FP16 backing store.
    public func withUnsafeMutableFloat16Pointer<R>(_ body: (UnsafeMutablePointer<Float16>, Int) throws -> R) rethrows -> R {
        IOSurfaceLock(surface, [], nil)
        defer { IOSurfaceUnlock(surface, [], nil) }
        let ptr = IOSurfaceGetBaseAddress(surface).assumingMemoryBound(to: Float16.self)
        return try body(ptr, byteCount / MemoryLayout<Float16>.stride)
    }

    /// Provides direct zero-copy read-only access to the locked FP16 backing store.
    public func withUnsafeFloat16Pointer<R>(_ body: (UnsafePointer<Float16>, Int) throws -> R) rethrows -> R {
        IOSurfaceLock(surface, .readOnly, nil)
        defer { IOSurfaceUnlock(surface, .readOnly, nil) }
        let ptr = UnsafePointer(IOSurfaceGetBaseAddress(surface).assumingMemoryBound(to: Float16.self))
        return try body(ptr, byteCount / MemoryLayout<Float16>.stride)
    }
}

/// Door 1 (`AppleNeuralEngine.framework`) runtime probe and compiled program handle.
public enum ANEBridge {
    /// `QOS_CLASS_USER_INTERACTIVE` (33 -> ANE hardware queueIndex=3, priority=3; vs legacy 21 -> queueIndex=5 Utility).
    public static let defaultQoS: UInt32 = 33

    /// Queries ANE silicon metadata (`numANEs`, `numANECores`, `architecture`, `subType`) via `_ANEDeviceInfo`.
    public static func deviceInfo(
        frameworkPath: String = PrivateFrameworkPath.appleNeuralEngine
    ) -> ANEDeviceInfo? {
        var raw = RNBDeviceInfo()
        guard rnb_query_device_info(frameworkPath, &raw) == .OK else { return nil }
        let arch = withUnsafePointer(to: raw.architecture) {
            $0.withMemoryRebound(to: CChar.self, capacity: 32) { String(cString: $0) }
        }
        let sub = withUnsafePointer(to: raw.subType) {
            $0.withMemoryRebound(to: CChar.self, capacity: 32) { String(cString: $0) }
        }
        return ANEDeviceInfo(
            hasANE: raw.hasANE.boolValue,
            numANEs: Int(raw.numANEs),
            numANECores: Int(raw.numANECores),
            boardType: raw.boardType,
            architecture: arch,
            subType: sub
        )
    }

    /// Dynamically loads the framework and verifies required classes and selectors exist.
    public static func verifyAvailability(
        frameworkPath: String = PrivateFrameworkPath.appleNeuralEngine
    ) throws(BridgeError) {
        var missing: NSString?
        var detail: NSString?
        let status = rnb_probe_framework(frameworkPath, &missing, &detail)
        if status != .OK {
            throw mapStatus(status, frameworkPath: frameworkPath, missing: missing as String?, detail: detail as String?)
        }
    }

    fileprivate static func mapStatus(
        _ status: RNBStatus,
        frameworkPath: String,
        missing: String?,
        detail: String?
    ) -> BridgeError {
        let msg = detail ?? "no detail"
        let item = missing ?? "unknown"
        switch status {
        case .frameworkLoadFailed:
            return .frameworkLoadFailed(path: frameworkPath, detail: msg)
        case .classMissing:
            return .classMissing(name: item, detail: msg)
        case .selectorMissing:
            return .selectorMissing(name: item, detail: msg)
        case .descriptorFailed:
            return .descriptorFailed(detail: msg)
        case .modelCreateFailed:
            return .modelCreateFailed(detail: msg)
        case .tempDirFailed:
            return .tempDirFailed(detail: msg)
        case .compileFailed:
            return .compileFailed(detail: msg)
        case .loadFailed:
            return .loadFailed(detail: msg)
        case .requestFailed:
            return .requestFailed(detail: msg)
        case .evaluateFailed:
            return .evaluateFailed(detail: msg)
        case .unloadFailed:
            return .unloadFailed(detail: msg)
        default:
            return .invalidState(detail: msg)
        }
    }
}

/// Compiled Door 1 in-memory model. Always unloads and cleans up its temp directory on deinit.
public final class ANEModel: @unchecked Sendable {
    private var handle: OpaquePointer?
    private let qos: UInt32
    private var isLoaded = false
    public let tempDirectory: URL?

    public init(
        milText: String,
        weights: [String: Data] = [:],
        frameworkPath: String = PrivateFrameworkPath.appleNeuralEngine,
        qos: UInt32 = ANEBridge.defaultQoS
    ) throws(BridgeError) {
        self.qos = qos
        guard let milData = milText.data(using: .utf8) else {
            throw .descriptorFailed(detail: "Could not UTF-8 encode MIL text")
        }
        var status: RNBStatus = .OK
        var err: NSString?
        guard let compiled = rnb_model_compile(frameworkPath, milData, weights, qos, &status, &err) else {
            throw ANEBridge.mapStatus(status, frameworkPath: frameworkPath, missing: nil, detail: err as String?)
        }
        self.handle = compiled
        if let dir = rnb_model_temp_dir(compiled) {
            self.tempDirectory = URL(fileURLWithPath: dir)
        } else {
            self.tempDirectory = nil
        }
    }

    public func load() throws(BridgeError) {
        guard let handle else { throw .invalidState(detail: "Model handle released") }
        var err: NSString?
        let status = rnb_model_load(handle, qos, &err)
        guard status == .OK else {
            throw ANEBridge.mapStatus(status, frameworkPath: "", missing: nil, detail: err as String?)
        }
        isLoaded = true
    }

    public func evaluate(inputs: [IOSurfaceBuffer], outputs: [IOSurfaceBuffer]) throws(BridgeError) {
        guard let handle else { throw .invalidState(detail: "Model handle released") }
        guard isLoaded else { throw .invalidState(detail: "Model must be loaded before evaluate") }
        let nIn = inputs.count
        let nOut = outputs.count
        var err: NSString?
        let status: RNBStatus = withUnsafeTemporaryAllocation(of: Unmanaged<IOSurfaceRef>.self, capacity: max(1, nIn)) { inBuf in
            for i in 0..<nIn { inBuf.initializeElement(at: i, to: Unmanaged.passUnretained(inputs[i].surface)) }
            defer { inBuf.deinitialize() }
            return withUnsafeTemporaryAllocation(of: Unmanaged<IOSurfaceRef>.self, capacity: max(1, nOut)) { outBuf in
                for i in 0..<nOut { outBuf.initializeElement(at: i, to: Unmanaged.passUnretained(outputs[i].surface)) }
                defer { outBuf.deinitialize() }
                let inPtr: UnsafePointer<Unmanaged<IOSurfaceRef>>? = nIn > 0 ? UnsafePointer(inBuf.baseAddress) : nil
                let outPtr: UnsafePointer<Unmanaged<IOSurfaceRef>>? = nOut > 0 ? UnsafePointer(outBuf.baseAddress) : nil
                return rnb_model_evaluate_surfaces(
                    handle,
                    inPtr, UInt(nIn),
                    outPtr, UInt(nOut),
                    qos,
                    &err
                )
            }
        }
        guard status == .OK else {
            throw ANEBridge.mapStatus(status, frameworkPath: "", missing: nil, detail: err as String?)
        }
    }

    /// Ultra-fast 1-input, 1-output convenience overload (zero array allocation on caller side).
    public func evaluate(input: IOSurfaceBuffer, output: IOSurfaceBuffer) throws(BridgeError) {
        guard let handle else { throw .invalidState(detail: "Model handle released") }
        guard isLoaded else { throw .invalidState(detail: "Model must be loaded before evaluate") }
        var inSurf = Unmanaged.passUnretained(input.surface)
        var outSurf = Unmanaged.passUnretained(output.surface)
        var err: NSString?
        let status = rnb_model_evaluate_surfaces(handle, &inSurf, 1, &outSurf, 1, qos, &err)
        guard status == .OK else {
            throw ANEBridge.mapStatus(status, frameworkPath: "", missing: nil, detail: err as String?)
        }
    }

    public func unload() throws(BridgeError) {
        guard let handle else { return }
        if !isLoaded { return }
        var err: NSString?
        let status = rnb_model_unload(handle, qos, &err)
        isLoaded = false
        guard status == .OK else {
            throw ANEBridge.mapStatus(status, frameworkPath: "", missing: nil, detail: err as String?)
        }
    }

    /// Overwrites a weight file inside the compiler temp directory (for stale-weight probing).
    public func overwriteWeightFile(relativePath: String, with data: Data) throws(BridgeError) {
        guard let tempDirectory else {
            throw .invalidState(detail: "No temp directory recorded for model")
        }
        let target = tempDirectory.appendingPathComponent(relativePath)
        do {
            try FileManager.default.createDirectory(
                at: target.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try data.write(to: target, options: .atomic)
        } catch {
            throw .tempDirFailed(detail: error.localizedDescription)
        }
    }

    deinit {
        if let handle {
            if isLoaded {
                _ = rnb_model_unload(handle, qos, nil)
            }
            rnb_model_destroy(handle, true)
            self.handle = nil
        }
    }
}
