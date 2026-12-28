// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import BridgeObjC
import Foundation
import IOSurface
import Metal

/// Zero-copy view of an `IOSurfaceBuffer` exposed to Metal (`MTLBuffer` / `MTLTexture`) on Apple Silicon unified memory.
/// Uses page-aligned memory backed by the IOSurface base address while locked, or a persistent lock-free
/// Metal texture bound directly to the `IOSurfaceRef` for zero-copy GPU ↔ ANE hand-off.
public extension IOSurfaceBuffer {
    private static let vmPageSize: Int = Int(getpagesize())

    /// Creates a Metal buffer sharing the exact physical pages of this IOSurface while locked.
    /// `body` receives an `MTLBuffer` whose `.contents()` points directly at the IOSurface base address.
    func withZeroCopyMetalBuffer<R>(
        device: MTLDevice,
        readOnly: Bool = false,
        _ body: (MTLBuffer) throws -> R
    ) throws -> R {
        let lockOpts: IOSurfaceLockOptions = readOnly ? .readOnly : []
        IOSurfaceLock(surface, lockOpts, nil)
        defer { IOSurfaceUnlock(surface, lockOpts, nil) }

        let base = IOSurfaceGetBaseAddress(surface)
        let pageSize = Self.vmPageSize
        let alignedLength = ((byteCount + pageSize - 1) / pageSize) * pageSize
        let actualAlloc = IOSurfaceGetAllocSize(surface)
        let lengthToMap = min(alignedLength, max(actualAlloc, byteCount))

        // On Apple Silicon, IOSurface base addresses are page-aligned; makeBuffer(bytesNoCopy:)
        // wraps the physical pages with zero copy when both base and length are page-aligned.
        let addr = Int(bitPattern: base)
        if addr % pageSize == 0, lengthToMap % pageSize == 0,
           let buf = device.makeBuffer(bytesNoCopy: base, length: lengthToMap, options: .storageModeShared, deallocator: nil)
        {
            return try body(buf)
        }
        throw BridgeError.invalidState(
            detail: "IOSurface base (0x\(String(addr, radix: 16))) or alloc (\(actualAlloc)) is not page-aligned (\(pageSize))"
        )
    }

    /// Creates a lock-free persistent `MTLTexture` backed directly by this `IOSurfaceRef`'s physical pages.
    /// Ideal for zero-copy GPU ↔ ANE sharing without per-dispatch `IOSurfaceLock` / `makeBuffer` overhead.
    func makeZeroCopyMetalTexture(
        device: MTLDevice,
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat = .r16Float,
        usage: MTLTextureUsage = [.shaderRead, .shaderWrite]
    ) throws(BridgeError) -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = usage
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc, iosurface: surface, plane: 0) else {
            throw .invalidState(detail: "MTLDevice.makeTexture(descriptor:iosurface:plane:) failed for \(width)x\(height)")
        }
        return tex
    }

    /// Creates an `IOSurfaceBuffer` whose allocation size is rounded up to a VM page boundary
    /// so it is guaranteed compatible with zero-copy `MTLDevice.makeBuffer(bytesNoCopy:)`.
    static func pageAligned(byteCount: Int) throws(BridgeError) -> IOSurfaceBuffer {
        let pageSize = Self.vmPageSize
        let aligned = max(pageSize, ((byteCount + pageSize - 1) / pageSize) * pageSize)
        return try IOSurfaceBuffer(byteCount: aligned)
    }
}

/// Bridges a Metal `MTLSharedEvent` to its underlying Mach-port-backed `IOSurfaceSharedEvent`
/// so GPU command buffers and ANE/IOSurface pipelines can share a single hardware event primitive.
public final class MetalANESharedEvent: @unchecked Sendable {
    public let metalEvent: MTLSharedEvent
    public let machPort: UInt32
    /// Underlying `IOSurfaceSharedEvent` object (retained `AnyObject`) sharing the exact Mach port.
    public let ioSurfaceSharedEvent: AnyObject

    public init(device: MTLDevice) throws(BridgeError) {
        guard let mtlEvt = device.makeSharedEvent() else {
            throw .invalidState(detail: "MTLDevice.makeSharedEvent() returned nil")
        }
        let handle = mtlEvt.makeSharedEventHandle()
        let port = rnb_mach_port_from_mtl_shared_event_handle(handle)
        guard port != 0, let raw = rnb_shared_event_from_mach_port(port) else {
            throw .invalidState(detail: "Could not bridge MTLSharedEvent Mach port (\(port)) to IOSurfaceSharedEvent")
        }
        self.metalEvent = mtlEvt
        self.machPort = port
        self.ioSurfaceSharedEvent = raw as AnyObject
    }
}
