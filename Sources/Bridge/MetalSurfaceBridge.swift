// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation
import IOSurface
import Metal

/// Zero-copy view of an `IOSurfaceBuffer` exposed to Metal (`MTLBuffer`) on Apple Silicon unified memory.
/// Uses page-aligned memory backed by the IOSurface base address while locked, or a shared Metal texture
/// bound directly to the `IOSurfaceRef` for zero-copy GPU ↔ ANE hand-off.
public extension IOSurfaceBuffer {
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
        let pageSize = Int(getpagesize())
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

    /// Creates an `IOSurfaceBuffer` whose allocation size is rounded up to a VM page boundary
    /// so it is guaranteed compatible with zero-copy `MTLDevice.makeBuffer(bytesNoCopy:)`.
    static func pageAligned(byteCount: Int) throws(BridgeError) -> IOSurfaceBuffer {
        let pageSize = Int(getpagesize())
        let aligned = max(pageSize, ((byteCount + pageSize - 1) / pageSize) * pageSize)
        return try IOSurfaceBuffer(byteCount: aligned)
    }
}
