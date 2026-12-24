import Foundation
import XCTest
@testable import CohereMetal

final class ConfidenceTests: XCTestCase {
    private let pieces = ["▁Hello", ",", "▁", "<end>", "wor", "ld", "\u{A0}big", "—", "<0xC3>", "<0xA9>", "<0xE6>", "a\u{301}", "ﬁ", "\u{A8}"]

    private func tokenizer(_ pieces: [String]? = nil, special: [Int] = [3]) throws -> Detokenizer {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let vocab = try JSONSerialization.data(withJSONObject: ["pieces": pieces ?? self.pieces, "special": special])
        try vocab.write(to: dir.appendingPathComponent("vocab.json"))
        return try Detokenizer(folder: dir)
    }

    func testAWordsConfidenceIsTheMeanOfItsTokens() throws {
        let t = try tokenizer()
        // two tokens of one word that happen to be equally likely both count
        let split = t.confidences([4, 4, 5, 3], probs: [0.5, 0.5, 0.125, 0.9])
        XCTAssertEqual(split.map(\.text), ["worworld"])
        XCTAssertEqual(split[0].confidence, pow(0.5 * 0.5 * 0.125, 1.0 / 3), accuracy: 1e-6)
        // a token that is only a space belongs to no word, and a no-break space ends one
        let words = t.confidences([0, 1, 2, 7, 2, 4, 6, 3], probs: [0.9, 0.4, 0.01, 0.3, 0.01, 0.8, 0.7, 0.01])
        XCTAssertEqual(words.map(\.text), ["Hello,", "—", "wor", "big"])
        for (word, expected) in zip(words, [0.6, 0.3, 0.8, 0.7]) { XCTAssertEqual(word.confidence, expected, accuracy: 1e-6, word.text) }
        XCTAssertEqual(t.confidences([0, 3], probs: []), [])
    }

    func testEveryWordOfTheTextHasAConfidence() throws {
        let t = try tokenizer()
        var random = SystemRandomNumberGenerator()
        for _ in 0..<5000 {  // broken UTF-8 and characters that NFKC takes apart among them
            let ids = (0..<Int.random(in: 0...12, using: &random)).map { _ in Int.random(in: 0..<pieces.count, using: &random) }
            XCTAssertEqual(t.confidences(ids, probs: ids.map { _ in 0.5 }).map(\.text), WordTimes.splitWords(t.decode(ids)), "\(ids)")
        }
    }

    func testTokensOfChineseAndJapaneseHaveTheirOwnConfidence() throws {
        // the decoder wrote "今", "天" and a space; the text's own tokens are "今天" and, after the space, "馆" (three bytes)
        let bytes = Array("馆".utf8).map { String(format: "<0x%02X>", $0) }
        let t = try tokenizer(["今", "天", "今天", "，", "▁", "<end>"] + bytes, special: [5])
        let ids = [0, 1, 3, 4, 6, 7, 8, 5], probs: [Float] = [0.8, 0.2, 0.01, 0.01, 0.5, 0.25, 0.125, 0.01]
        let words = t.confidences(ids, probs: probs, of: ["今天", ",", "馆"])  // "，" is normalized
        XCTAssertEqual(words.map(\.text), ["今天", ",", "馆"])
        for (word, expected) in zip(words, [0.4, 0.01, 0.25]) { XCTAssertEqual(word.confidence, expected, accuracy: 1e-6, word.text) }
        XCTAssertEqual(t.confidences(ids, probs: [], of: ["今天", ",", "馆"]), [])
        XCTAssertEqual(t.confidences(ids, probs: probs, of: ["今天"]), [], "words of another text")
    }

    func testTokensAreReadOnlyAsFarAsTheyWereWritten() {
        // position, done: the step that ends the text writes past the position and leaves it; running out of steps moves on
        XCTAssertEqual(Engine.tokensWritten([20, 1], maxLen: 512), 22)
        XCTAssertEqual(Engine.tokensWritten([20, 0], maxLen: 512), 21)
        XCTAssertEqual(Engine.tokensWritten([511, 1], maxLen: 512), 512)
    }

    func testFloatPCMAtOddAddress() {
        let samples: [Float] = (0..<64).map { Float($0) / 64 - 0.5 }
        var framed = Data([0x7f])
        for sample in samples { withUnsafeBytes(of: sample.bitPattern.littleEndian) { framed.append(contentsOf: $0) } }
        framed.append(contentsOf: [1, 2, 3])  // not a whole sample
        XCTAssertEqual(AudioLoader.fromPCMFloat32(framed.dropFirst()), samples)
        XCTAssertEqual(AudioLoader.fromPCMFloat32(Data([1, 2])), [])
    }
}
