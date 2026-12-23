import XCTest
@testable import CohereMetal

final class LiveTypingTests: XCTestCase {
    /// Feeds passes 0.1 s apart and keeps a box up to date from the edits, checking every edit against the typed text.
    private func play(_ passes: [String], mode: LiveTyping.Mode = .fix, final: String? = nil) -> (LiveTyping, [String]) {
        var typing = LiveTyping(mode: mode), box = "", seen: [String] = []
        for (i, pass) in passes.enumerated() {
            for e in typing.hear(pass, at: Double(i + 1) / 10) { box = e.applied(to: box) }
            XCTAssertEqual(box, typing.text)
            seen.append(box)
        }
        if let final {
            for e in typing.finish(final) { box = e.applied(to: box) }
            XCTAssertEqual(box, final)
        }
        return (typing, seen)
    }

    func testTypesAWordOnceItHoldsAndKeepsTheNewestBack() {
        let (typing, seen) = play(Array(repeating: "We finally got him.", count: 5))
        // "We" and "finally" held for 0.3 s; "him" is the newest and stays back.
        XCTAssertEqual(seen[2], "")
        XCTAssertEqual(seen[3], "We finally got")
        XCTAssertEqual(typing.tail, "him")
    }

    func testPunctuationWaitsForTheNextWord() {
        let passes = Array(repeating: "Hello there, and", count: 4) + Array(repeating: "Hello there, and then you", count: 4)
        let (_, seen) = play(passes)
        XCTAssertEqual(seen[3], "Hello there")  // no comma yet
        XCTAssertEqual(seen[7], "Hello there, and then")
    }

    func testCommasThatComeAndGoAreNeverFixedLive() {
        let passes = (0..<12).map { $0 % 2 == 0 ? "followers and the post was" : "followers, and the post was" }
        let (typing, seen) = play(passes, final: "Followers, and the post was gone.")
        // Typed once and only ever added to.
        for (a, b) in zip(seen, seen.dropFirst()) { XCTAssertTrue(b.hasPrefix(a), "\(a) -> \(b)") }
        XCTAssertEqual(typing.text, "Followers, and the post was gone.")
    }

    func testAWordThePassesChangeIsFixedOnceTheyAgree() {
        let passes = Array(repeating: "if we accept those who", count: 5) + Array(repeating: "if we except those who came", count: 9)
        let (_, seen) = play(passes)
        XCTAssertEqual(seen[4], "if we accept those")
        XCTAssertTrue(seen[8].hasPrefix("if we accept"), "too soon: \(seen[8])")
        XCTAssertEqual(seen.last, "if we except those who")
    }

    func testAppendOnlyNeverTakesBackBeforeTheEnd() {
        let passes = Array(repeating: "if we accept those who", count: 5) + Array(repeating: "if we except those who came", count: 9)
        let (typing, seen) = play(passes, mode: .appendOnly, final: "If we except those who came.")
        for (a, b) in zip(seen, seen.dropFirst()) { XCTAssertTrue(b.hasPrefix(a), "\(a) -> \(b)") }
        XCTAssertEqual(typing.text, "If we except those who came.")
    }

    func testPiecesJoinWithASpace() {
        var typing = LiveTyping(), box = ""
        for i in 1...5 { for e in typing.hear("One two three", at: Double(i) / 10) { box = e.applied(to: box) } }
        for e in typing.finishPiece("One two three.") { box = e.applied(to: box) }
        for i in 1...5 { for e in typing.hear("Four five six", at: Double(i) / 10) { box = e.applied(to: box) } }
        XCTAssertEqual(box, "One two three. Four five")
        for e in typing.finish("Four, five, six.") { box = e.applied(to: box) }
        XCTAssertEqual(box, "One two three. Four, five, six.")
    }

    func testEditsCountUTF16() {
        let e = LiveTyping.edits(from: "café 👍 ok", to: "café 👍 no")
        XCTAssertEqual(e, [LiveTyping.Edit(offset: 8, delete: 2, insert: "no")])
        let f = LiveTyping.edits(from: "a 👍 b", to: "a 👎 b")
        XCTAssertEqual(f, [LiveTyping.Edit(offset: 2, delete: 2, insert: "👎")])
    }

    func testEditsTouchOnlyWhatChanged() {
        let old = "the post too or the other side of it", new = "the post, too, or the other side of them"
        let edits = LiveTyping.edits(from: old, to: new)
        XCTAssertEqual(edits.count, 3)  // two commas and one word, last first
        XCTAssertEqual(edits.first, LiveTyping.Edit(offset: 34, delete: 2, insert: "them"))
        var box = old
        for e in edits { box = e.applied(to: box) }
        XCTAssertEqual(box, new)
        for (a, b) in [("", "Hello there."), ("Hello there", ""), ("a b c", "a x c d"), ("One. Two", "One, two")] {
            var box = a
            for e in LiveTyping.edits(from: a, to: b) { box = e.applied(to: box) }
            XCTAssertEqual(box, b)
        }
    }

    func testEachReadIsTheNextOnesGuessUntilThePieceEnds() throws {
        let model = try ChunkTests.FakeModel()
        let live = try LiveTranscription(model)
        let speech = (0..<16000).map { $0 % 2 == 0 ? Float(0.3) : -0.3 }
        live.append(speech); try live.update()
        live.append(speech); try live.update()
        XCTAssertEqual(model.guesses, [[], [1]])
        XCTAssertEqual(model.read.last?.count, 32000)
        try live.update()  // no new sound
        XCTAssertEqual(model.read.count, 2)

        live.append([Float](repeating: 0, count: 20000)); try live.update()  // a pause: the piece is read whole
        XCTAssertEqual(model.guesses, [[], [1], [2]])
        live.append(speech); try live.update()  // and the next one starts without a guess
        XCTAssertEqual(model.guesses, [[], [1], [2], []])
        XCTAssertEqual(try live.finish().text, "words words")
        XCTAssertEqual(model.read.count, 4, "the last read already had all the sound")
    }
}
