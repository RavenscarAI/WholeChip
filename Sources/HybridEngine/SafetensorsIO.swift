// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation

public enum SafetensorsError: Error, CustomStringConvertible, Sendable {
    case invalidHeader(String)
    case unsupportedDType(String)
    case tensorNotFound(String)
    case corruptedPayload(String)

    public var description: String {
        switch self {
        case let .invalidHeader(s): return "Invalid safetensors header: \(s)"
        case let .unsupportedDType(s): return "Unsupported safetensors dtype: \(s)"
        case let .tensorNotFound(s): return "Tensor not found in safetensors: \(s)"
        case let .corruptedPayload(s): return "Corrupted safetensors payload: \(s)"
        }
    }
}

public enum SafetensorsDType: String, Codable, Sendable {
    case f64 = "F64"
    case f32 = "F32"
    case f16 = "F16"
    case bf16 = "BF16"
    case i64 = "I64"
    case u64 = "U64"
    case i32 = "I32"
    case u32 = "U32"
    case i16 = "I16"
    case u16 = "U16"
    case i8 = "I8"
    case u8 = "U8"

    public var byteWidth: Int {
        switch self {
        case .f64, .i64, .u64: return 8
        case .f32, .i32, .u32: return 4
        case .f16, .bf16, .i16, .u16: return 2
        case .i8, .u8: return 1
        }
    }
}

public struct SafetensorsHeaderEntry: Sendable {
    public let name: String
    public let dtype: SafetensorsDType
    public let shape: [Int]
    public let byteCount: Int
    public let dataStartOffset: Int
    public let dataEndOffset: Int
}

public struct SafetensorsTensor: Sendable {
    public let name: String
    public let dtype: SafetensorsDType
    public let shape: [Int]
    public let data: Data

    public init(name: String, dtype: SafetensorsDType, shape: [Int], data: Data) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.data = data
    }

    public static func fromFloat32(name: String, shape: [Int], values: [Float]) -> SafetensorsTensor {
        let d = values.withUnsafeBytes { Data($0) }
        return SafetensorsTensor(name: name, dtype: .f32, shape: shape, data: d)
    }

    public static func fromFloat16(name: String, shape: [Int], values: [Float]) -> SafetensorsTensor {
        let f16 = values.map { Float16($0) }
        let d = f16.withUnsafeBytes { Data($0) }
        return SafetensorsTensor(name: name, dtype: .f16, shape: shape, data: d)
    }

    public func asFloat32() throws -> [Float] {
        let count = shape.reduce(1, *)
        switch dtype {
        case .f32:
            guard data.count == count * 4 else {
                throw SafetensorsError.corruptedPayload("\(name): expected \(count * 4) bytes, got \(data.count)")
            }
            return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        case .f16:
            guard data.count == count * 2 else {
                throw SafetensorsError.corruptedPayload("\(name): expected \(count * 2) bytes, got \(data.count)")
            }
            return data.withUnsafeBytes { raw in
                raw.bindMemory(to: Float16.self).map { Float($0) }
            }
        case .bf16:
            guard data.count == count * 2 else {
                throw SafetensorsError.corruptedPayload("\(name): expected \(count * 2) bytes, got \(data.count)")
            }
            return data.withUnsafeBytes { raw in
                raw.bindMemory(to: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
            }
        default:
            throw SafetensorsError.unsupportedDType(dtype.rawValue)
        }
    }
}

/// Pure-Swift binary reader & writer for HuggingFace `.safetensors` files.
public enum SafetensorsIO {
    public static func write(
        tensors: [SafetensorsTensor],
        metadata: [String: String] = [:],
        to url: URL
    ) throws {
        let sorted = tensors.sorted { $0.name < $1.name }
        var headerDict: [String: Any] = [:]
        if !metadata.isEmpty {
            headerDict["__metadata__"] = metadata
        }
        var offset = 0
        for t in sorted {
            let end = offset + t.data.count
            headerDict[t.name] = [
                "dtype": t.dtype.rawValue,
                "shape": t.shape,
                "data_offsets": [offset, end],
            ] as [String: Any]
            offset = end
        }
        let headerJSON = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
        var out = Data()
        var headerLen = UInt64(headerJSON.count).littleEndian
        withUnsafeBytes(of: &headerLen) { out.append(contentsOf: $0) }
        out.append(headerJSON)
        for t in sorted {
            out.append(t.data)
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try out.write(to: url, options: .atomic)
    }

    /// Reads ONLY the safetensors JSON header via `FileHandle` without copying tensor payloads.
    public static func readHeader(from url: URL) throws -> (entries: [String: SafetensorsHeaderEntry], metadata: [String: String]) {
        let fh = try FileHandle(forReadingFrom: url)
        defer { try? fh.close() }
        guard let lenData = try fh.read(upToCount: 8), lenData.count == 8 else {
            throw SafetensorsError.invalidHeader("File shorter than 8 bytes")
        }
        let headerLen = Int(lenData.withUnsafeBytes { UInt64(littleEndian: $0.load(as: UInt64.self)) })
        guard headerLen > 0, let headerData = try fh.read(upToCount: headerLen), headerData.count == headerLen else {
            throw SafetensorsError.invalidHeader("Invalid header length \(headerLen)")
        }
        guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw SafetensorsError.invalidHeader("Header is not a JSON object")
        }
        var metadata: [String: String] = [:]
        if let meta = json["__metadata__"] as? [String: String] {
            metadata = meta
        }
        var result: [String: SafetensorsHeaderEntry] = [:]
        for (name, val) in json where name != "__metadata__" {
            guard
                let entry = val as? [String: Any],
                let dtypeStr = entry["dtype"] as? String,
                let dtype = SafetensorsDType(rawValue: dtypeStr),
                let shape = entry["shape"] as? [Int],
                let offsets = entry["data_offsets"] as? [Int],
                offsets.count == 2,
                offsets[1] >= offsets[0]
            else {
                throw SafetensorsError.invalidHeader("Malformed tensor descriptor for \(name)")
            }
            result[name] = SafetensorsHeaderEntry(
                name: name,
                dtype: dtype,
                shape: shape,
                byteCount: offsets[1] - offsets[0],
                dataStartOffset: offsets[0],
                dataEndOffset: offsets[1]
            )
        }
        return (result, metadata)
    }

    public static func read(from url: URL) throws -> (tensors: [String: SafetensorsTensor], metadata: [String: String]) {
        let blob = try Data(contentsOf: url, options: .mappedIfSafe)
        guard blob.count >= 8 else {
            throw SafetensorsError.invalidHeader("File shorter than 8 bytes")
        }
        let headerLen = Int(blob.withUnsafeBytes { UInt64(littleEndian: $0.load(as: UInt64.self)) })
        let dataStart = 8 + headerLen
        guard headerLen > 0 && dataStart <= blob.count else {
            throw SafetensorsError.invalidHeader("Invalid header length \(headerLen)")
        }
        let headerData = blob.subdata(in: 8..<dataStart)
        guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw SafetensorsError.invalidHeader("Header is not a JSON object")
        }
        var metadata: [String: String] = [:]
        if let meta = json["__metadata__"] as? [String: String] {
            metadata = meta
        }
        var result: [String: SafetensorsTensor] = [:]
        for (name, val) in json where name != "__metadata__" {
            guard
                let entry = val as? [String: Any],
                let dtypeStr = entry["dtype"] as? String,
                let dtype = SafetensorsDType(rawValue: dtypeStr),
                let shape = entry["shape"] as? [Int],
                let offsets = entry["data_offsets"] as? [Int],
                offsets.count == 2
            else {
                throw SafetensorsError.invalidHeader("Malformed tensor descriptor for \(name)")
            }
            let start = dataStart + offsets[0]
            let end = dataStart + offsets[1]
            guard start >= dataStart && end <= blob.count && end >= start else {
                throw SafetensorsError.corruptedPayload("\(name): out of bounds offsets \(offsets)")
            }
            let payload = blob.subdata(in: start..<end)
            result[name] = SafetensorsTensor(name: name, dtype: dtype, shape: shape, data: payload)
        }
        return (result, metadata)
    }
}
