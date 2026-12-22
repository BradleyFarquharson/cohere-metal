import Foundation
import XCTest
@testable import CohereMetal

final class CohereMetalTests: XCTestCase {
    #if os(macOS)
    func testEvalRejectsBeamWithTimestampsBeforeLoadingTheModel() throws {
        let cli = Bundle(for: Self.self).bundleURL.deletingLastPathComponent().appendingPathComponent("cohere-metal")
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: cli.path), "CLI product not built")
        let output = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let process = Process(), error = Pipe()
        process.executableURL = cli
        process.environment = ["COHERE_METAL_DIR": output.path]
        process.arguments = ["eval", "--beam", "--timestamps", "--manifest", "/dev/null", "--out", output.path]
        process.standardError = error
        try process.run()
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 2)
        let message = String(decoding: error.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        XCTAssertTrue(message.contains("--beam does not give word times"), message)
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path))
    }
    #endif

    /// `cohere-metal serve` answers 422 for `EngineError.unsupported`, so a language the bundle lacks must throw it.
    func testLanguageTheBundleLacksIsUnsupported() throws {
        let folder = Model.defaultFolder
        try XCTSkipUnless(FileManager.default.fileExists(atPath: folder.appendingPathComponent("index.json").path),
                          "no exported model at \(folder.path)")
        let engine = try Engine(folder: folder)
        let noise = (0..<16000).map { _ in Float.random(in: -0.1...0.1) }  // loud enough to pass the silence check
        XCTAssertThrowsError(try engine.transcribe(noise, language: "xx")) { error in
            guard case EngineError.unsupported = error else { return XCTFail("expected .unsupported, got \(error)") }
        }
    }

    func testLoopDetection() {
        XCTAssertFalse(Engine.hasLoop("This is a normal dictation sentence about Apple Silicon."))
        XCTAssertFalse(Engine.hasLoop("one two three four five six seven eight nine"))
        XCTAssertTrue(Engine.hasLoop("the the the the the and then something else happened today"))
        XCTAssertTrue(Engine.hasLoop("thank you thank you thank you thank you thank you for listening"))
        XCTAssertTrue(Engine.hasLoop("in the morning in the morning in the morning in the morning in the morning"))
    }

    func testTokenCapLeavesRoomForFastSpeech() {
        // 80 ms per encoder frame: a second is 13 frames, the longest clip about 440
        XCTAssertGreaterThanOrEqual(Engine.tokenCap(encoderFrames: 1), 16)
        XCTAssertEqual(Engine.tokenCap(encoderFrames: 125), 266)  // 10 s: 25 tokens a second and 16 more
    }

    func testPeakAmplitudeAndSilenceThreshold() {
        let silent = [Float](repeating: 0, count: 1600)
        XCTAssertEqual(Engine.peakAmplitude(silent[...]), 0)
        XCTAssertLessThan(Engine.peakAmplitude(silent[...]), Engine.silencePeakThreshold)

        var quiet = [Float](repeating: 0, count: 1600)
        quiet[500] = -0.005
        XCTAssertEqual(Engine.peakAmplitude(quiet[...]), 0.005, accuracy: 1e-6)
        XCTAssertGreaterThan(Engine.peakAmplitude(quiet[...]), Engine.silencePeakThreshold)
    }

    func testQuietMidpointFindsSilentRegion() {
        // 10 seconds at 16 kHz: loud everywhere except a 0.5 s quiet valley at 4.5..5.0 s
        var audio = [Float](repeating: 0.5, count: 10 * 16000)
        for i in (72000)..<(80000) { audio[i] = 0.0 }
        let cut = Engine.quietMidpoint(audio[...], win: 1600)
        XCTAssertGreaterThanOrEqual(cut, 72000)
        XCTAssertLessThanOrEqual(cut, 80000)
    }

    func testPCM16Conversion() {
        var bytes = Data()
        for sample in [Int16(0), Int16(16384), Int16(-16384), Int16(-32768)] {
            var le = sample.littleEndian
            bytes.append(Data(bytes: &le, count: 2))
        }
        let floats = AudioLoader.fromPCM16(bytes)
        XCTAssertEqual(floats.count, 4)
        XCTAssertEqual(floats[0], 0.0, accuracy: 1e-6)
        XCTAssertEqual(floats[1], 0.5, accuracy: 1e-6)
        XCTAssertEqual(floats[2], -0.5, accuracy: 1e-6)
        XCTAssertEqual(floats[3], -1.0, accuracy: 1e-6)

    }

    func testPCM16ConversionAtOddAddress() {
        // Samples behind a one-byte header, taken as a slice: the PCM then starts at an odd address, where an Int16
        // must not be read through a typed pointer. Long enough that Data keeps it on the heap rather than inline.
        let samples = (0..<64).map { Int16(truncatingIfNeeded: $0 &* 1021 &- 32768) }
        var framed = Data([0x7f])
        for sample in samples {
            var le = sample.littleEndian
            framed.append(Data(bytes: &le, count: 2))
        }
        framed.append(0x01)  // an odd byte at the end is dropped
        let pcm = framed.dropFirst()
        pcm.withUnsafeBytes { XCTAssertEqual(Int(bitPattern: $0.baseAddress!) % 2, 1, "the slice should start at an odd address") }
        XCTAssertEqual(AudioLoader.fromPCM16(pcm), samples.map { Float($0) / 32768 })
    }

    func testLastAlignmentCapture() throws {
        XCTAssertEqual(try AlignmentHeads.lastCapture(ctc: 8, boundary: 18, layers: 24), 18)
        XCTAssertEqual(try AlignmentHeads.lastCapture(ctc: 23, boundary: 0, layers: 24), 23)
        XCTAssertThrowsError(try AlignmentHeads.lastCapture(ctc: -1, boundary: 8, layers: 24))
        XCTAssertThrowsError(try AlignmentHeads.lastCapture(ctc: 8, boundary: 24, layers: 24))
        XCTAssertThrowsError(try AlignmentHeads.lastCapture(ctc: 8, boundary: 8, layers: 24))
    }

    func testWordTimesSplitAndForcedAlign() {
        XCTAssertEqual(WordTimes.splitWords("Hello,   world!\nTest"), ["Hello,", "world!", "Test"])

        // 5 frames, 3 classes (0 = 'a', 1 = 'b', 2 = blank), targets = [0, 1]
        let blank = 2
        let C = 3
        let lp: [Float] = [
            -0.1, -5.0, -5.0,  // frame 0 -> 0
            -0.1, -5.0, -5.0,  // frame 1 -> 0
            -5.0, -5.0, -0.1,  // frame 2 -> blank
            -5.0, -0.1, -5.0,  // frame 3 -> 1
            -5.0, -0.1, -5.0,  // frame 4 -> 1
        ]
        let path = WordTimes.forcedAlign(lp, frames: 5, classes: C, targets: [0, 1], blank: blank)
        XCTAssertEqual(path, [0, 0, blank, 1, 1])
        let spans = WordTimes.mergeTokens(path, blank: blank)
        XCTAssertEqual(spans.count, 2)
        XCTAssertEqual(spans[0].start, 0)
        XCTAssertEqual(spans[0].end, 2)
        XCTAssertEqual(spans[1].start, 3)
        XCTAssertEqual(spans[1].end, 5)
    }

    func testWordBoundaryPlacement() {
        // 20 frames; word 1 around [2, 7], word 2 around [10, 16]
        var startScores = [Double](repeating: -2.0, count: 21)
        var endScores = [Double](repeating: -2.0, count: 21)
        startScores[3] = 0.0; endScores[7] = 0.0
        startScores[11] = 0.0; endScores[15] = 0.0
        let placed = WordTimes.placeWordBoundaries(
            start: startScores, end: endScores, anchors: [(2, 7), (10, 16)],
            window: 3, penalty: 0.1, minDuration: 2
        )
        XCTAssertEqual(placed?.count, 2)
        XCTAssertEqual(placed?[0].0, 3)
        XCTAssertEqual(placed?[0].1, 7)
        XCTAssertEqual(placed?[1].0, 11)
        XCTAssertEqual(placed?[1].1, 15)
    }

    func testChineseAndJapaneseAreTimedByToken() throws {
        XCTAssertTrue(WordTimes.isTimedByToken("OK", language: "ja"))
        XCTAssertFalse(WordTimes.isTimedByToken("今天", language: "en"))
        XCTAssertTrue(WordTimes.isTimedByToken("我用 Mac 学习", language: "auto"))
        XCTAssertFalse(WordTimes.isTimedByToken("The word 今天 means today", language: "auto"))
        XCTAssertFalse(WordTimes.isTimedByToken("오늘은 날씨가", language: "auto"))
        XCTAssertFalse(WordTimes.isTimedByToken("", language: "auto"))

        // the lowest id merges first ("天上" before "今天"); 馆 and 塔 are outside the vocabulary, so they come as bytes
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("cohere-tokens-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let pieces = (0..<256).map { String(format: "<0x%02X>", $0) } + ["\u{2581}", "今", "天", "上", "a", "b", ",", "天上", "今天", "\u{2581}a", "\u{2581}ab"]
        try JSONSerialization.data(withJSONObject: ["pieces": pieces, "special": []]).write(to: dir.appendingPathComponent("vocab.json"))
        let tokenizer = try Detokenizer(folder: dir)
        XCTAssertEqual(tokenizer.tokens(of: "今天，今天上馆塔 ab\nb"), ["今天", ",", "今", "天上", "馆", "塔", "ab", "b"])
        XCTAssertEqual(tokenizer.tokens(of: ""), [])
    }

    func testLanguageSeparator() {
        XCTAssertEqual(Engine.separator("en"), " ")
        XCTAssertEqual(Engine.separator("it"), " ")
        XCTAssertEqual(Engine.separator("zh"), "")
        XCTAssertEqual(Engine.separator("ja"), "")
    }
}
