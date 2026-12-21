import Foundation

/// Token ids to text, as the model's tokenizer decodes them: special tokens dropped, "▁" to a space, byte-fallback
/// pieces (<0xNN>) joined into UTF-8, the leading space stripped, then trimmed (as the processor does).
final class Detokenizer {
    private let pieces: [[UInt8]]
    private let isByte: [Bool]
    private let special: Set<Int>

    private struct Vocab: Decodable {
        let pieces: [String]
        let special: [Int]
    }

    init(folder: URL) throws {
        let vocab = try JSONDecoder().decode(Vocab.self, from: Data(contentsOf: folder.appendingPathComponent("vocab.json")))
        special = Set(vocab.special)
        var bytes: [[UInt8]] = []
        var flags: [Bool] = []
        for piece in vocab.pieces {
            if piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">"), let b = UInt8(piece.dropFirst(3).prefix(2), radix: 16) {
                bytes.append([b])
                flags.append(true)
            } else {
                bytes.append(Array(piece.replacingOccurrences(of: "\u{2581}", with: " ").utf8))
                flags.append(false)
            }
        }
        pieces = bytes
        isByte = flags
    }

    /// Beam search retries uncertain words and the end token. A single byte of a multibyte
    /// character may belong to a word, even though it cannot be decoded on its own.
    func wordMask(vocab: Int, eos: Int) -> [UInt8] {
        var mask = [UInt8](repeating: 1, count: vocab)
        for i in pieces.indices.prefix(vocab) where i != eos {
            if special.contains(i) { mask[i] = 0; continue }
            if isByte[i], pieces[i][0] >= 128 { continue }
            let piece = String(decoding: pieces[i], as: UTF8.self)
            mask[i] = piece.unicodeScalars.contains(where: CharacterSet.alphanumerics.contains) ? 1 : 0
        }
        return mask
    }

    func decode(_ ids: [Int]) -> String {
        var out: [UInt8] = []
        for id in ids where id >= 0 && id < pieces.count && !special.contains(id) {
            out += pieces[id]
        }
        var text = String(decoding: out, as: UTF8.self)
        if text.hasPrefix(" ") { text.removeFirst() }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Decodes token ids alongside per-token softmax probabilities into whitespace-split words with
    /// exact geometric-mean confidence (`exp(mean(log(p)))`) per word.
    func decodeWithWordConfidences(_ ids: [Int], probs: [Double]) -> (text: String, wordConfidences: [(text: String, confidence: Double)], meanConfidence: Double?) {
        var bytes: [UInt8] = []
        var byteProbs: [Double] = []
        var logSumAll = 0.0
        var nProbTokens = 0
        for (idx, id) in ids.enumerated() where id >= 0 && id < pieces.count && !special.contains(id) {
            let p = idx < probs.count ? max(1e-12, min(1.0, probs[idx])) : 1.0
            let piece = pieces[id]
            if !piece.isEmpty {
                logSumAll += log(p)
                nProbTokens += 1
                bytes.append(contentsOf: piece)
                byteProbs.append(contentsOf: repeatElement(p, count: piece.count))
            }
        }
        let fullText = String(decoding: bytes, as: UTF8.self)
        var wordsOut: [(text: String, confidence: Double)] = []
        var curBytes: [UInt8] = []
        var curLogProbs: [Double] = []
        var lastTokenProb: Double? = nil
        func flushWord() {
            guard !curBytes.isEmpty else { return }
            let w = String(decoding: curBytes, as: UTF8.self).precomposedStringWithCompatibilityMapping
            if !w.isEmpty {
                // Use token-level geometric mean via byte-deduped run probs
                let gm = curLogProbs.isEmpty ? 1.0 : exp(curLogProbs.reduce(0, +) / Double(curLogProbs.count))
                wordsOut.append((w, gm))
            }
            curBytes.removeAll(keepingCapacity: true)
            curLogProbs.removeAll(keepingCapacity: true)
            lastTokenProb = nil
        }
        for i in 0..<bytes.count {
            let b = bytes[i]
            // ASCII whitespace: space (0x20), tab (0x09), LF (0x0A), CR (0x0D)
            if b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D {
                flushWord()
            } else {
                curBytes.append(b)
                let p = byteProbs[i]
                if lastTokenProb == nil || lastTokenProb != p {
                    curLogProbs.append(log(p))
                    lastTokenProb = p
                }
            }
        }
        flushWord()
        var trimmed = fullText
        if trimmed.hasPrefix(" ") { trimmed.removeFirst() }
        trimmed = trimmed.trimmingCharacters(in: .whitespacesAndNewlines)
        let meanConf = nProbTokens > 0 ? exp(logSumAll / Double(nProbTokens)) : nil
        return (trimmed, wordsOut, meanConf)
    }
}
