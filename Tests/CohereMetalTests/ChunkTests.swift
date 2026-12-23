import Foundation
import Metal
import XCTest
@testable import CohereMetal

/// The clip handling every model shares (Chunks.swift), with a pretend model that notes which samples it was given.
final class ChunkTests: XCTestCase {
    final class FakeModel: ChunkModel {
        let folder = URL(fileURLWithPath: "/nowhere")
        let config: Model.Config
        let device: MTLDevice
        let gpuProfile = GPUProfile.apple9Compact
        var read: [Range<Int>] = []
        /// The guess each `transcribe(_:mode:language:guess:)` came with. It answers with the number of reads as its token.
        var guesses: [[Int]] = []
        /// What a chunk says, and whether the decoder ran to its cap.
        var answer: (ArraySlice<Float>) -> (String, Bool) = { _ in ("words", false) }

        init() throws {
            guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device required") }
            self.device = device
            config = try JSONDecoder().decode(Model.Config.self, from: Data("""
            {"model": "fake", "eos": 3, "max_length": 100, "prompts": {"en": {"clean": [1], "verbatim": [2]}, "zh": {"clean": [1]}},
             "mel": {"n_fft": 512, "hop": 160, "win": 400, "bins": 128, "preemphasis": 0.97, "log_guard": 0.1, "norm_eps": 0.1,
                     "max_clip_s": 35, "overlap_s": 5, "min_energy_window": 1600},
             "encoder": {"layers": 1, "dim": 8, "heads": 1, "ffn": 8, "conv_kernel": 9, "eps": 0.1, "rope_theta": 10000},
             "decoder": {"layers": 1, "dim": 8, "heads": 1, "kv_heads": 1, "head_dim": 8, "ffn": 8, "vocab": 10, "max_positions": 100,
                         "eps": 0.1, "rope_theta": 10000}}
            """.utf8))
        }

        func transcribeChunk(_ audio: ArraySlice<Float>, mode: Engine.Mode, language: String) throws -> (String, Engine.Timing, Bool) {
            _ = try config.prompt(language, mode)
            read.append(audio.startIndex..<audio.endIndex)
            let (text, hitCap) = answer(audio)
            var timing = Engine.Timing()
            timing.tokens = 5; timing.encoder = 1
            return (text, timing, hitCap)
        }
        func transcribeChunkBeam(_ audio: ArraySlice<Float>, mode: Engine.Mode, language: String, beamWidth: Int, marginTau: Float,
                                 lengthAlpha: Double, maxBeamTokens: Int?, isCancelled: () -> Bool) throws -> Engine.BeamResult {
            let (text, timing, _) = try transcribeChunk(audio, mode: mode, language: language)
            return Engine.BeamResult(text: text, greedyText: "greedy", minMargin: Float(read.count), didBeam: read.count == 2, timing: timing,
                                     tokens: 5, reachedEnd: read.count != 2)
        }
        func prepareBeamSearch() throws {}
        func transcribe(_ audio: [Float], mode: Engine.Mode, language: String) throws -> (text: String, timing: Engine.Timing) {
            try transcribeChunks(chunks(audio), mode: mode, language: language)
        }
        func transcribe(_ audio: [Float], mode: Engine.Mode, language: String, guess: [Int]) throws
            -> (text: String, tokens: [Int], timing: Engine.Timing) {
            guesses.append(guess)
            let r = try transcribe(audio, mode: mode, language: language)
            return (r.text, [read.count], r.timing)
        }
        func transcribe(_ audio: [Float], mode: Engine.Mode, language: String, timestamps: Bool) throws -> Engine.Transcript { fatalError() }
        func align(_ audio: [Float], text: String, language: String) throws
            -> (words: [Engine.Word], timing: Engine.Timing, alignSeconds: Double, alignmentError: String?) { fatalError() }
        func transcribeBeam(_ audio: [Float], mode: Engine.Mode, language: String, beamWidth: Int, marginTau: Float, lengthAlpha: Double,
                            maxBeamTokens: Int?, isCancelled: () -> Bool) throws -> Engine.BeamResult {
            try transcribeChunksBeam(chunks(audio), mode: mode, language: language, beamWidth: beamWidth, marginTau: marginTau,
                                     lengthAlpha: lengthAlpha, maxBeamTokens: maxBeamTokens, isCancelled: isCancelled)
        }
        func keepWarm() throws { try transcribeSilence() }
    }

    private func sound(_ seconds: Int) -> [Float] { (0..<seconds * 16000).map { $0 % 2 == 0 ? 0.3 : -0.3 } }

    func testLongRecordingsAreCutAtTheQuietestPointAndReadWhole() throws {
        let model = try FakeModel()
        var audio = sound(80)
        for i in 32 * 16000..<33 * 16000 { audio[i] = 0.01 }  // a pause inside the last 5 s of the first piece
        let (text, timing) = try model.transcribe(audio, mode: .clean, language: "en")
        XCTAssertEqual(model.read.first?.lowerBound, 0)
        XCTAssertEqual(model.read.last?.upperBound, audio.count)
        for (a, b) in zip(model.read, model.read.dropFirst()) { XCTAssertEqual(a.upperBound, b.lowerBound) }
        XCTAssertTrue((32 * 16000...33 * 16000).contains(model.read[0].upperBound), "\(model.read[0])")
        XCTAssertTrue(model.read.allSatisfy { $0.count <= 35 * 16000 })
        XCTAssertEqual(text, Array(repeating: "words", count: model.read.count).joined(separator: " "))
        XCTAssertEqual(timing.tokens, 5 * model.read.count)
    }

    func testSilenceIsNeverRead() throws {
        let model = try FakeModel()
        XCTAssertEqual(try model.transcribe([Float](repeating: 0, count: 5 * 16000), mode: .clean, language: "en").text, "")
        XCTAssertEqual(model.read, [])
        try model.keepWarm()  // reads silence on purpose
        XCTAssertEqual(model.read, [0..<16000])
    }

    func testALoopingChunkIsReadAgainInHalves() throws {
        let model = try FakeModel()
        model.answer = { $0.count > 10 * 16000 ? ("the the the the the and then something else happened today", false) : ("half", false) }
        let (text, timing) = try model.transcribe(sound(12), mode: .clean, language: "en")
        XCTAssertEqual(text, "half half")
        XCTAssertEqual(model.read.count, 3)
        XCTAssertEqual(model.read[1].upperBound, model.read[2].lowerBound)
        XCTAssertEqual(timing.tokens, 10, "the dropped text's tokens don't count")
        XCTAssertEqual(timing.encoder, 3, "but its time does")

        // A chunk that always runs to its cap stops being halved: twice, or below 8 s.
        model.read = []; model.answer = { _ in ("cap", true) }
        XCTAssertEqual(try model.transcribe(sound(30), mode: .clean, language: "en").text, "cap cap cap cap")
        XCTAssertEqual(model.read.count, 7)
        model.read = []
        XCTAssertEqual(try model.transcribe(sound(7), mode: .clean, language: "en").text, "cap")
        XCTAssertEqual(model.read.count, 1)
    }

    func testChineseJoinsWithoutSpacesAndUnknownLanguagesAreUnsupported() throws {
        let model = try FakeModel()
        let text = try model.transcribe(sound(60), mode: .clean, language: "zh").text
        XCTAssertEqual(text, String(repeating: "words", count: model.read.count))
        for (language, mode) in [("xx", Engine.Mode.clean), ("zh", .verbatim)] {
            XCTAssertThrowsError(try model.transcribe(sound(1), mode: mode, language: language)) { error in
                guard case EngineError.unsupported = error else { return XCTFail("expected .unsupported, got \(error)") }
            }
        }
    }

    func testTheSecondLookAddsUpItsChunks() throws {
        let model = try FakeModel()
        func look(_ cancelled: @escaping () -> Bool = { false }) throws -> Engine.BeamResult {
            try model.transcribeBeam(sound(80), mode: .clean, language: "en", beamWidth: 4, marginTau: 0.5, lengthAlpha: 0.8,
                                     maxBeamTokens: nil, isCancelled: cancelled)
        }
        let r = try look()
        let n = model.read.count
        XCTAssertGreaterThanOrEqual(n, 3)
        XCTAssertEqual(r.greedyText, Array(repeating: "greedy", count: n).joined(separator: " "))
        XCTAssertEqual(r.minMargin, 1)
        XCTAssertTrue(r.didBeam)
        XCTAssertFalse(r.reachedEnd)
        XCTAssertEqual(r.tokens, 5 * n)
        model.read = []
        XCTAssertThrowsError(try look { model.read.count == 1 }) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(model.read.count, 1)
    }
}
