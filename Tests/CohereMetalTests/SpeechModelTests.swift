#if os(macOS)
import Foundation
import XCTest
@testable import CohereMetal

/// Every model from start to finish, through the interface they share: the standard one in the default folder (or
/// $COHERE_METAL_DIR), and a small one when $COHERE_METAL_COMPACT names its folder. The speech comes from macOS's voice.
final class SpeechModelTests: XCTestCase {
    private static let sentence = "The quick brown fox jumps over the lazy dog."
    private var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    }
    override func tearDown() { try? FileManager.default.removeItem(at: dir) }

    private func folders() throws -> [URL] {
        let small = ProcessInfo.processInfo.environment["COHERE_METAL_COMPACT"].map { [URL(fileURLWithPath: $0, isDirectory: true)] } ?? []
        let there = ([Model.defaultFolder] + small).filter { f in
            ["index.json", "compact.json"].contains { FileManager.default.fileExists(atPath: f.appendingPathComponent($0).path) }
        }
        try XCTSkipIf(there.isEmpty, "no exported model")
        return there
    }

    private func speech() throws -> URL {
        let wav = dir.appendingPathComponent("fox.wav"), say = Process()
        say.executableURL = URL(fileURLWithPath: "/usr/bin/say")
        say.arguments = ["-o", wav.path, "--file-format=WAVE", "--data-format=LEI16@16000", Self.sentence]
        try say.run(); say.waitUntilExit()
        try XCTSkipUnless(say.terminationStatus == 0, "macOS has no voice installed")
        return wav
    }

    func testEveryModelReadsSpeech() throws {
        let audio = try AudioLoader.load16kMono(url: speech())
        for folder in try folders() {
            let model = try SpeechModels.open(folder), name = folder.lastPathComponent
            XCTAssertEqual(model is CompactEngine, SpeechModels.isCompact(folder), name)
            try model.keepWarm()
            let text = try model.transcribe(audio, mode: .clean, language: "en").text
            XCTAssertTrue(text.lowercased().contains("quick brown fox"), "\(name): \(text)")
            XCTAssertEqual(try model.transcribe(audio, mode: .clean, language: "en", timestamps: false).text, text, name)
            XCTAssertEqual(try model.transcribeBeam(audio, mode: .clean, language: "en", beamWidth: 4, marginTau: 0, lengthAlpha: 0.8,
                                                    maxBeamTokens: nil, isCancelled: { false }).text, text, name)
            XCTAssertThrowsError(try model.transcribe(audio, mode: .clean, language: "xx"), name) { error in
                guard case EngineError.unsupported = error else { return XCTFail("\(name): expected .unsupported, got \(error)") }
            }
            if model is CompactEngine {
                XCTAssertThrowsError(try model.transcribe(audio, mode: .clean, language: "en", timestamps: true), name) { error in
                    guard case EngineError.unsupported = error else { return XCTFail("\(name): expected .unsupported, got \(error)") }
                }
            }
        }
    }

    func testConfidenceNeverChangesTheWords() throws {
        let audio = try AudioLoader.load16kMono(url: speech())
        for folder in try folders() {
            let name = folder.lastPathComponent
            guard !SpeechModels.isCompact(folder) else {
                let model = try SpeechModels.open(folder)
                XCTAssertThrowsError(try model.transcribe(audio, mode: .clean, language: "en", timestamps: false, confidence: true), name) { error in
                    guard case EngineError.unsupported = error else { return XCTFail("\(name): expected .unsupported, got \(error)") }
                }
                continue
            }
            for rows in [[:], [.head: 4]] as [[Engine.Role: Int]] {
                let model = try Engine(folder: folder, rows: rows)
                let text = try model.transcribe(audio).text
                let r = try model.transcribe(audio, confidence: true)
                XCTAssertEqual(r.text, text, name)
                XCTAssertEqual(r.wordConfidences.map(\.text), WordTimes.splitWords(text), name)
                XCTAssertTrue(r.wordConfidences.allSatisfy { $0.confidence > 0 && $0.confidence <= 1.0001 }, name)
                XCTAssertGreaterThan(try XCTUnwrap(r.meanConfidence), 0.5, name)

                // the last token's probability, worked out again here from the scores its step left behind
                let at = Engine.tokensWritten(model.state.contents().assumingMemoryBound(to: Int32.self), maxLen: model.maxLen) - 1
                let id = Int(model.tokens.contents().assumingMemoryBound(to: Int32.self)[at]), state = model.beamState!
                let scores = UnsafeBufferPointer(start: state.logitsShared.contents().assumingMemoryBound(to: Float.self), count: model.cfg.decoder.vocab)
                let expected = 1 / scores.reduce(0.0) { $0 + exp(Double($1) - Double(scores[id])) }
                XCTAssertEqual(Double(state.probsBuf.contents().assumingMemoryBound(to: Float.self)[at]), expected, accuracy: 1e-4, name)

                if model.model.entries.keys.contains(where: { $0.hasPrefix("align") }) {
                    let timed = try model.transcribe(audio, timestamps: true, confidence: true)
                    XCTAssertEqual(timed.words.map(\.confidence), timed.wordConfidences.map(\.confidence), name)
                    XCTAssertNil(try model.transcribe(audio, timestamps: true).words[0].confidence, name)
                }
                XCTAssertNil(try model.transcribe([Float](repeating: 0, count: 32000), confidence: true).meanConfidence, name)
            }
        }
    }

    func testAGuessNeverChangesTheWords() throws {
        let audio = try AudioLoader.load16kMono(url: speech())
        for folder in try folders() {
            let model = try SpeechModels.open(folder), name = folder.lastPathComponent
            try model.prepareGuesses()
            let text = try model.transcribe(audio, mode: .clean, language: "en").text
            let first = try model.transcribe(audio, mode: .clean, language: "en", guess: [])
            XCTAssertEqual(first.text, text, name)
            XCTAssertEqual(first.tokens.isEmpty, !(model is CompactEngine), name)
            for guess in [first.tokens, Array(first.tokens.prefix(6)), first.tokens.map { $0 + 1 }, Array(400..<440)] {
                let r = try model.transcribe(audio, mode: .clean, language: "en", guess: guess)
                XCTAssertEqual(r.text, text, "\(name), guess \(guess)")
                XCTAssertEqual(r.tokens, first.tokens, "\(name), guess \(guess)")
                if model is CompactEngine { XCTAssertGreaterThan(r.timing.guessRounds, 0, name) }
            }
            XCTAssertEqual(try model.transcribe([Float](repeating: 0, count: 32000), mode: .clean, language: "en", guess: first.tokens).text, "", name)
        }
    }

    func testEveryModelTypesLive() throws {
        let audio = try AudioLoader.load16kMono(url: speech())
        for folder in try folders() {
            let model = try SpeechModels.open(folder), name = folder.lastPathComponent
            let live = try LiveTranscription(model)
            var box = "", sizes: [Int] = []
            for start in stride(from: 0, to: audio.count, by: 1600) {
                live.append(Array(audio[start..<min(start + 1600, audio.count)]))
                for edit in try live.update() { box = edit.applied(to: box) }
                sizes.append(box.count)
            }
            XCTAssertGreaterThan(sizes.filter { $0 > 0 }.count, 5, "\(name): words should come while the sound does")
            let (edits, text) = try live.finish()
            for edit in edits { box = edit.applied(to: box) }
            XCTAssertEqual(box, text, name)
            XCTAssertTrue(text.lowercased().contains("quick brown fox"), "\(name): \(text)")
        }
    }

    func testTheActorRunsEveryModel() async throws {
        let audio = try AudioLoader.load16kMono(url: speech())
        for folder in try folders() {
            let transcriber = try CohereTranscriber(folder: folder)
            let text = try await transcriber.transcribe(audio).text
            XCTAssertTrue(text.lowercased().contains("quick brown fox"), "\(folder.lastPathComponent): \(text)")
        }
    }

    func testTheServerRunsEveryModel() throws {
        let cli = Bundle(for: Self.self).bundleURL.deletingLastPathComponent().appendingPathComponent("cohere-metal")
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: cli.path), "CLI product not built")
        let wav = try Data(contentsOf: speech())
        for folder in try folders() {
            let name = folder.lastPathComponent, port = Int.random(in: 20000...60000), server = Process()
            server.executableURL = cli
            server.arguments = ["serve", "--port", "\(port)", "--compact", folder.path]
            server.standardOutput = FileHandle.nullDevice
            try server.run()
            defer { server.terminate(); server.waitUntilExit() }
            func send(_ method: String, _ path: String, _ body: Data? = nil) -> (status: Int, json: [String: Any])? {
                var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
                request.httpMethod = method; request.httpBody = body
                if body != nil { request.setValue("audio/wav", forHTTPHeaderField: "Content-Type") }
                var out: (Int, [String: Any])?
                let done = DispatchSemaphore(value: 0)
                URLSession.shared.dataTask(with: request) { data, response, _ in
                    if let http = response as? HTTPURLResponse, let data {
                        out = (http.statusCode, (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:])
                    }
                    done.signal()
                }.resume()
                done.wait()
                return out
            }
            var health = send("GET", "/health")
            for _ in 0..<150 where health == nil && server.isRunning { Thread.sleep(forTimeInterval: 0.2); health = send("GET", "/health") }
            XCTAssertEqual(health?.status, 200, name)
            XCTAssertEqual(send("POST", "/v1/warmup")?.status, 200, name)
            let read = send("POST", "/v1/audio/transcriptions?language=en", wav)
            XCTAssertEqual(read?.status, 200, name)
            XCTAssertTrue((read?.json["text"] as? String ?? "").lowercased().contains("quick brown fox"), "\(name): \(read?.json ?? [:])")
            XCTAssertEqual(send("POST", "/v1/audio/transcriptions?language=xx", wav)?.status, 422, name)
            if SpeechModels.isCompact(folder) {
                XCTAssertEqual(send("POST", "/v1/audio/transcriptions?timestamps=true", wav)?.status, 422, name)
                XCTAssertEqual(send("POST", "/v1/audio/align?text=hello", wav)?.status, 422, name)
            }
        }
    }
}
#endif
