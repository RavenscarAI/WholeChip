// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import Foundation

/// Zero-dependency native Swift Byte-Level BPE tokenizer loader for Hugging Face `tokenizer.json`
/// (compatible with Meta Muse Glimmer 202,048-vocab BPE, Llama-3, and Qwen tokenizers).
public final class BPETokenizer: Sendable {
    public let vocab: [String: Int]
    public let idToToken: [Int: String]
    public let mergeRanks: [String: Int]
    public let bosTokenId: Int
    public let eosTokenId: Int
    private let byteToChar: [UInt8: Character]
    private let charToByte: [Character: UInt8]

    // Fast integer-ID BPE encode & flat-byte decode tables (zero String allocations on hot path)
    private struct MergeEntry: Sendable {
        let rank: Int32
        let mergedSym: UInt32
    }
    private let byteToSymId: [UInt32]              // 256-entry direct lookup
    private let symToVocabId: [Int32]              // -1 if not in vocab
    private let symFallbackVocabIds: [UInt32: [Int]]
    private let mergeTable: [UInt64: MergeEntry]   // (leftSym << 32) | rightSym -> (rank, mergedSym)
    private let decodeBytesFlat: [UInt8]
    private let decodeRange: [(offset: Int32, length: Int32)] // indexed by id when 0 <= id < decodeRange.count
    private let decodeExtra: [Int: [UInt8]]

    public init(vocab: [String: Int], merges: [String], bosTokenId: Int = 1, eosTokenId: Int = 2) {
        self.vocab = vocab
        var inv: [Int: String] = [:]
        inv.reserveCapacity(vocab.count)
        var maxId = -1
        for (k, v) in vocab {
            inv[v] = k
            if v > maxId { maxId = v }
        }
        self.idToToken = inv
        var ranks: [String: Int] = [:]
        ranks.reserveCapacity(merges.count)
        for (i, m) in merges.enumerated() { ranks[m] = i }
        self.mergeRanks = ranks
        self.bosTokenId = bosTokenId
        self.eosTokenId = eosTokenId

        let (b2c, c2b) = Self.buildGPT2ByteMaps()
        self.byteToChar = b2c
        self.charToByte = c2b

        // Assign dense UInt32 IDs to every byte char, vocab symbol, and merge symbol
        var strToSym: [String: UInt32] = [:]
        strToSym.reserveCapacity(vocab.count + 512)
        var symStrs: [String] = []
        symStrs.reserveCapacity(vocab.count + 512)

        @inline(__always)
        func intern(_ s: String) -> UInt32 {
            if let existing = strToSym[s] { return existing }
            let id = UInt32(symStrs.count)
            strToSym[s] = id
            symStrs.append(s)
            return id
        }

        var b2s = [UInt32](repeating: 0, count: 256)
        for b in 0..<256 {
            let s = String(b2c[UInt8(b)] ?? " ")
            b2s[b] = intern(s)
        }
        self.byteToSymId = b2s

        for k in vocab.keys {
            _ = intern(k)
        }

        var mTable: [UInt64: MergeEntry] = [:]
        mTable.reserveCapacity(merges.count)
        for (i, m) in merges.enumerated() {
            guard let sp = m.firstIndex(of: " ") else { continue }
            let leftStr = String(m[..<sp])
            let rightStr = String(m[m.index(after: sp)...])
            let lId = intern(leftStr)
            let rId = intern(rightStr)
            let mergedId = intern(leftStr + rightStr)
            let key = (UInt64(lId) << 32) | UInt64(rId)
            mTable[key] = MergeEntry(rank: Int32(i), mergedSym: mergedId)
        }
        self.mergeTable = mTable

        var s2v = [Int32](repeating: -1, count: symStrs.count)
        var fallbacks: [UInt32: [Int]] = [:]
        for (idx, s) in symStrs.enumerated() {
            if let vid = vocab[s] {
                s2v[idx] = Int32(vid)
            } else {
                var fb: [Int] = []
                for b in s.utf8 {
                    let cStr = String(b2c[b] ?? " ")
                    if let vid = vocab[cStr] { fb.append(vid) }
                }
                if !fb.isEmpty { fallbacks[UInt32(idx)] = fb }
            }
        }
        self.symToVocabId = s2v
        self.symFallbackVocabIds = fallbacks

        // Precompute flat UTF-8 byte table for O(1) zero-allocation decode()
        let denseLimit = (maxId >= 0 && maxId <= 2_000_000) ? (maxId + 1) : 0
        var flatBytes: [UInt8] = []
        flatBytes.reserveCapacity(vocab.count * 6)
        var ranges = [(offset: Int32, length: Int32)](repeating: (0, -1), count: denseLimit)
        var extra: [Int: [UInt8]] = [:]
        var tmpBytes: [UInt8] = []
        tmpBytes.reserveCapacity(64)
        for (id, tok) in inv {
            tmpBytes.removeAll(keepingCapacity: true)
            for ch in tok {
                if let b = c2b[ch] {
                    tmpBytes.append(b)
                } else {
                    tmpBytes.append(contentsOf: String(ch).utf8)
                }
            }
            if id >= 0 && id < denseLimit {
                let off = Int32(flatBytes.count)
                flatBytes.append(contentsOf: tmpBytes)
                ranges[id] = (off, Int32(tmpBytes.count))
            } else {
                extra[id] = tmpBytes
            }
        }
        self.decodeBytesFlat = flatBytes
        self.decodeRange = ranges
        self.decodeExtra = extra
    }

    /// Loads a Hugging Face `tokenizer.json` directly with zero Python or external dependencies.
    public static func load(from url: URL) throws -> BPETokenizer {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let vocabRaw = model["vocab"] as? [String: Any]
        else {
            throw NSError(domain: "WholeChip.BPETokenizer", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Invalid Hugging Face tokenizer.json at \(url.path)"
            ])
        }
        var vocab: [String: Int] = [:]
        vocab.reserveCapacity(vocabRaw.count)
        for (k, v) in vocabRaw {
            if let id = v as? Int { vocab[k] = id }
            else if let n = v as? NSNumber { vocab[k] = n.intValue }
        }
        if let added = root["added_tokens"] as? [[String: Any]] {
            for entry in added {
                if let content = entry["content"] as? String, let id = entry["id"] as? Int {
                    vocab[content] = id
                }
            }
        }
        var merges: [String] = []
        if let mStrings = model["merges"] as? [String] {
            merges = mStrings
        } else if let mPairs = model["merges"] as? [[String]] {
            merges = mPairs.compactMap { $0.count == 2 ? "\($0[0]) \($0[1])" : nil }
        }
        let bos = vocab["<|begin_of_text|>"] ?? vocab["<s>"] ?? vocab["<|im_start|>"] ?? 1
        let eos = vocab["<|end_of_text|>"] ?? vocab["</s>"] ?? vocab["<|im_end|>"] ?? 2
        return BPETokenizer(vocab: vocab, merges: merges, bosTokenId: bos, eosTokenId: eos)
    }

    public func encode(_ text: String, addBOS: Bool = false) -> [Int] {
        var ids: [Int] = []
        ids.reserveCapacity((text.utf8.count / 3) + (addBOS ? 2 : 1))
        if addBOS { ids.append(bosTokenId) }

        let utf8Bytes = Array(text.utf8)
        let totalLen = utf8Bytes.count
        if totalLen == 0 { return ids }

        let hasMerges = !mergeTable.isEmpty
        var syms: [UInt32] = []
        syms.reserveCapacity(64)

        @inline(__always)
        func processChunk(_ start: Int, _ end: Int) {
            let len = end - start
            syms.removeAll(keepingCapacity: true)
            for idx in start..<end {
                syms.append(byteToSymId[Int(utf8Bytes[idx])])
            }
            if len > 1 && hasMerges {
                var count = len
                while count > 1 {
                    var bestRank: Int32 = Int32.max
                    var bestIdx = -1
                    var bestMerged: UInt32 = 0
                    var i = 0
                    let limit = count - 1
                    while i < limit {
                        let key = (UInt64(syms[i]) << 32) | UInt64(syms[i + 1])
                        if let entry = mergeTable[key], entry.rank < bestRank {
                            bestRank = entry.rank
                            bestIdx = i
                            bestMerged = entry.mergedSym
                        }
                        i += 1
                    }
                    if bestIdx < 0 { break }
                    syms[bestIdx] = bestMerged
                    // Shift tail left by 1 without reallocating
                    var j = bestIdx + 1
                    let newCount = count - 1
                    while j < newCount {
                        syms[j] = syms[j + 1]
                        j += 1
                    }
                    count = newCount
                }
                for i in 0..<count {
                    let sym = syms[i]
                    let vid = symToVocabId[Int(sym)]
                    if vid >= 0 {
                        ids.append(Int(vid))
                    } else if let fb = symFallbackVocabIds[sym] {
                        ids.append(contentsOf: fb)
                    }
                }
            } else {
                for sym in syms {
                    let vid = symToVocabId[Int(sym)]
                    if vid >= 0 {
                        ids.append(Int(vid))
                    } else if let fb = symFallbackVocabIds[sym] {
                        ids.append(contentsOf: fb)
                    }
                }
            }
        }

        var chunkStart = 0
        for i in 0..<totalLen {
            let b = utf8Bytes[i]
            if b == 0x20 || b == 0x09 || (b == 0x0A && (i == 0 || utf8Bytes[i - 1] != 0x0D)) {
                if i > chunkStart {
                    processChunk(chunkStart, i)
                }
                chunkStart = i
            }
        }
        if totalLen > chunkStart {
            processChunk(chunkStart, totalLen)
        }
        return ids
    }

    public func decode(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)
        let denseCount = decodeRange.count
        decodeBytesFlat.withUnsafeBufferPointer { flat in
            guard let base = flat.baseAddress else { return }
            for id in ids {
                if id >= 0 && id < denseCount {
                    let r = decodeRange[id]
                    if r.length > 0 {
                        let start = Int(r.offset)
                        bytes.append(contentsOf: UnsafeBufferPointer(start: base.advanced(by: start), count: Int(r.length)))
                    }
                } else if let extraBytes = decodeExtra[id] {
                    bytes.append(contentsOf: extraBytes)
                }
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static func buildGPT2ByteMaps() -> ([UInt8: Character], [Character: UInt8]) {
        var bs: [Int] = []
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var b2c: [UInt8: Character] = [:]
        var c2b: [Character: UInt8] = [:]
        for i in 0..<bs.count {
            if let scalar = UnicodeScalar(cs[i]) {
                let ch = Character(scalar)
                b2c[UInt8(bs[i])] = ch
                c2b[ch] = UInt8(bs[i])
            }
        }
        return (b2c, c2b)
    }
}
