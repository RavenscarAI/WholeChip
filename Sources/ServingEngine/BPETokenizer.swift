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

    public init(vocab: [String: Int], merges: [String], bosTokenId: Int = 1, eosTokenId: Int = 2) {
        self.vocab = vocab
        var inv: [Int: String] = [:]
        inv.reserveCapacity(vocab.count)
        for (k, v) in vocab { inv[v] = k }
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
        var ids: [Int] = addBOS ? [bosTokenId] : []
        let chunks = splitWords(text)
        for chunk in chunks {
            let bytes = Array(chunk.utf8)
            var symbols = bytes.map { String(byteToChar[$0] ?? " ") }
            if symbols.count > 1 && !mergeRanks.isEmpty {
                while symbols.count > 1 {
                    var bestRank = Int.max
                    var bestIdx = -1
                    for i in 0..<(symbols.count - 1) {
                        let pair = "\(symbols[i]) \(symbols[i + 1])"
                        if let r = mergeRanks[pair], r < bestRank {
                            bestRank = r
                            bestIdx = i
                        }
                    }
                    if bestIdx < 0 { break }
                    symbols[bestIdx] = symbols[bestIdx] + symbols[bestIdx + 1]
                    symbols.remove(at: bestIdx + 1)
                }
            }
            for sym in symbols {
                if let id = vocab[sym] {
                    ids.append(id)
                } else {
                    for b in sym.utf8 {
                        let cStr = String(byteToChar[b] ?? " ")
                        if let id = vocab[cStr] { ids.append(id) }
                    }
                }
            }
        }
        return ids
    }

    public func decode(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(ids.count * 4)
        for id in ids {
            guard let tok = idToToken[id] else { continue }
            for ch in tok {
                if let b = charToByte[ch] {
                    bytes.append(b)
                } else {
                    bytes.append(contentsOf: String(ch).utf8)
                }
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    private func splitWords(_ text: String) -> [String] {
        var out: [String] = []
        var cur = ""
        for ch in text {
            if ch == " " || ch == "\n" || ch == "\t" {
                if !cur.isEmpty { out.append(cur); cur = "" }
                cur.append(ch)
            } else {
                cur.append(ch)
            }
        }
        if !cur.isEmpty { out.append(cur) }
        return out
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
