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

    /// piece -> id, with bytes as "<0xNN>": the vocabulary `tokens(of:)` encodes with.
    private lazy var ids = Dictionary(pieces.indices.filter { !special.contains($0) }.map { i in
        (isByte[i] ? String(format: "<0x%02X>", pieces[i][0]) : String(decoding: pieces[i], as: UTF8.self), i)
    }, uniquingKeysWith: { first, _ in first })

    /// The model's tokens for `text`, each decoded on its own, as transformers' `tokenize` gives them, except that the
    /// bytes of a character outside the vocabulary stay together (transformers leaves such characters untimed).
    /// The tokenizer's merges are every split of every piece into two others, ranked by the piece's id, so the
    /// vocabulary is all it takes to encode. Quadratic in the length of the text, which is one chunk's.
    func tokens(of text: String) -> [String] {
        let encoded = AlignmentTokenizer.bpe(" " + WordTimes.splitWords(text).joined(separator: " "), vocab: ids, unk: nil) { a, b in
            guard !isByte[a], !isByte[b], let id = ids[String(decoding: pieces[a] + pieces[b], as: UTF8.self)] else { return nil }
            return (id, id)
        }
        var out: [String] = [], bytes: [UInt8] = []
        for id in encoded + [-1] {
            if id >= 0 && isByte[id] { bytes += pieces[id]; continue }
            out += String(decoding: bytes, as: UTF8.self).map(String.init)
            bytes = []
            if id >= 0 { out.append(String(decoding: pieces[id], as: UTF8.self).trimmingCharacters(in: .whitespaces)) }
        }
        return out.filter { !$0.isEmpty }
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
}
