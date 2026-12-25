// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation

/// Typed errors returned by `Bridge` for both Door 1 (`AppleNeuralEngine`) and Door 2 (`e5rt`).
public enum BridgeError: Error, Equatable, CustomStringConvertible, Sendable {
    case frameworkLoadFailed(path: String, detail: String)
    case classMissing(name: String, detail: String)
    case selectorMissing(name: String, detail: String)
    case symbolMissing(name: String, detail: String)
    case descriptorFailed(detail: String)
    case modelCreateFailed(detail: String)
    case tempDirFailed(detail: String)
    case compileFailed(detail: String)
    case loadFailed(detail: String)
    case requestFailed(detail: String)
    case evaluateFailed(detail: String)
    case unloadFailed(detail: String)
    case surfaceAllocationFailed(byteCount: Int)
    case bufferSizeMismatch(expected: Int, actual: Int)
    case invalidState(detail: String)
    case e5rtFailed(step: String, code: Int, detail: String)

    public var description: String {
        switch self {
        case let .frameworkLoadFailed(path, detail):
            return "Failed to load framework '\(path)': \(detail)"
        case let .classMissing(name, detail):
            return "Missing private class '\(name)': \(detail)"
        case let .selectorMissing(name, detail):
            return "Missing selector '\(name)': \(detail)"
        case let .symbolMissing(name, detail):
            return "Missing symbol '\(name)': \(detail)"
        case let .descriptorFailed(detail):
            return "Model descriptor creation failed: \(detail)"
        case let .modelCreateFailed(detail):
            return "In-memory model creation failed: \(detail)"
        case let .tempDirFailed(detail):
            return "Temporary compilation directory error: \(detail)"
        case let .compileFailed(detail):
            return "Compile failed: \(detail)"
        case let .loadFailed(detail):
            return "Load failed: \(detail)"
        case let .requestFailed(detail):
            return "Request creation failed: \(detail)"
        case let .evaluateFailed(detail):
            return "Evaluate failed: \(detail)"
        case let .unloadFailed(detail):
            return "Unload failed: \(detail)"
        case let .surfaceAllocationFailed(byteCount):
            return "IOSurface allocation failed for \(byteCount) bytes"
        case let .bufferSizeMismatch(expected, actual):
            return "Buffer size mismatch: expected \(expected) bytes, got \(actual)"
        case let .invalidState(detail):
            return "Invalid bridge state: \(detail)"
        case let .e5rtFailed(step, code, detail):
            return "e5rt failed at \(step) (code=\(code)): \(detail)"
        }
    }
}
