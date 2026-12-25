// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Bridge
import XCTest

final class BridgeTests: XCTestCase {
    func testMissingFrameworkReturnsTypedErrorWithoutCrashing() {
        let bogus = "/System/Library/PrivateFrameworks/DefinitelyDoesNotExist.framework/DefinitelyDoesNotExist"
        do {
            try ANEBridge.verifyAvailability(frameworkPath: bogus)
            XCTFail("Expected frameworkLoadFailed error")
        } catch let error {
            switch error {
            case let .frameworkLoadFailed(path, detail):
                XCTAssertEqual(path, bogus)
                XCTAssertFalse(detail.isEmpty)
            default:
                XCTFail("Expected frameworkLoadFailed, got \(error)")
            }
        }
    }

    func testCompileWithWrongFrameworkReturnsTypedError() {
        let bogus = "/System/Library/PrivateFrameworks/DefinitelyDoesNotExist.framework/DefinitelyDoesNotExist"
        do {
            _ = try ANEModel(milText: "program(1.3) {}", frameworkPath: bogus)
            XCTFail("Expected frameworkLoadFailed error")
        } catch let error {
            if case .frameworkLoadFailed = error {
                return
            }
            XCTFail("Expected frameworkLoadFailed, got \(error)")
        }
    }

    func testE5RTMissingFrameworkReturnsTypedError() {
        let bogus = "/System/Library/PrivateFrameworks/DefinitelyDoesNotExist.framework/DefinitelyDoesNotExist"
        do {
            _ = try E5RTBridge(frameworkPath: bogus)
            XCTFail("Expected frameworkLoadFailed error")
        } catch let error {
            if case .frameworkLoadFailed = error {
                return
            }
            XCTFail("Expected frameworkLoadFailed, got \(error)")
        }
    }

    func testBlobFileHeaderLayout() {
        let values: [Float] = [1.0, -2.0, 0.5, 4.0]
        let blob = BlobFile.encodeFloat16(from: values)
        XCTAssertEqual(blob.count, BlobFile.headerSize + values.count * 2)
        blob.withUnsafeBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            XCTAssertEqual(bytes[0], 0x01)
            XCTAssertEqual(bytes[4], 0x02)
            XCTAssertEqual(bytes[68], 0x01)
            XCTAssertEqual(UInt32(littleEndian: raw.load(fromByteOffset: 64, as: UInt32.self)), 0xDEADBEEF)
            XCTAssertEqual(UInt32(littleEndian: raw.load(fromByteOffset: 72, as: UInt32.self)), UInt32(values.count * 2))
            XCTAssertEqual(UInt32(littleEndian: raw.load(fromByteOffset: 80, as: UInt32.self)), UInt32(BlobFile.headerSize))
            let first = raw.load(fromByteOffset: BlobFile.headerSize, as: Float16.self)
            let second = raw.load(fromByteOffset: BlobFile.headerSize + 2, as: Float16.self)
            XCTAssertEqual(Float(first), 1.0)
            XCTAssertEqual(Float(second), -2.0)
        }
    }

    func testIOSurfaceRoundTripFloat32AndFloat16() throws {
        let surf = try IOSurfaceBuffer(byteCount: 64)
        let input: [Float] = [1.5, -3.25, 0.0, 7.0]
        try surf.writeFloat32(input)
        XCTAssertEqual(try surf.readFloat32(count: 4), input)

        try surf.writeFloat16(from: input)
        XCTAssertEqual(try surf.readFloat16AsFloat32(count: 4), input)
    }

    func testIOSurfaceRejectsOversizedWrite() throws {
        let surf = try IOSurfaceBuffer(byteCount: 8)
        XCTAssertThrowsError(try surf.writeFloat32([1, 2, 3, 4])) { err in
            guard case BridgeError.bufferSizeMismatch = err else {
                XCTFail("Expected bufferSizeMismatch, got \(err)")
                return
            }
        }
    }
}
