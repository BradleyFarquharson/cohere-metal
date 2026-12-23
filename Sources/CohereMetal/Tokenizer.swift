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

    /// The words of `decode(ids)`, split as `WordTimes.splitWords` splits them, each with the geometric mean of the
    /// probabilities (`probs`, one for each id) of the tokens that spell it. None when there are no probabilities.
    func confidences(_ ids: [Int], probs: [Float]) -> [Engine.WordConfidence] {
        guard !probs.isEmpty else { return [] }
        var bytes: [UInt8] = [], owners: [Int] = []  // the token each byte came from
        for (i, id) in ids.enumerated() where id >= 0 && id < pieces.count && !special.contains(id) {
            bytes += pieces[id]
            owners += repeatElement(i, count: pieces[id].count)
        }
        // Byte tokens can spell broken UTF-8, which reads as U+FFFD in `decode`: longer or shorter than the bytes it stands for.
        var text = "", owner: [Int] = []
        var parser = Unicode.UTF8.ForwardParser(), rest = bytes.makeIterator(), at = 0
        parsing: while true {
            let scalar: Unicode.Scalar, length: Int
            switch parser.parseScalar(from: &rest) {
            case .valid(let encoded): (scalar, length) = (Unicode.UTF8.decode(encoded), encoded.count)
            case .error(let count): (scalar, length) = ("\u{FFFD}", count)
            case .emptyInput: break parsing
            }
            text.unicodeScalars.append(scalar)
            owner += repeatElement(owners[at], count: UTF8.width(scalar))
            at += length
        }

        var out: [Engine.WordConfidence] = [], word = "", tokens: [Int] = []
        func endWord() {
            guard !word.isEmpty else { return }
            let mean = exp(tokens.reduce(0) { $0 + log(Double(probs[$1])) } / Double(tokens.count))
            out += WordTimes.splitWords(word).map { .init(text: $0, confidence: mean) }
            word = ""
            tokens = []
        }
        var byte = 0
        for character in text {
            let end = byte + character.utf8.count
            if character.isWhitespace {
                endWord()
            } else {
                word.append(character)
                for token in owner[byte..<end] where token != tokens.last { tokens.append(token) }
            }
            byte = end
        }
        endWord()
        return out
    }
}
