import Foundation

extension Engine {
    /// A word and when it was said, in seconds from the start of the audio (10 ms steps).
    public struct Word: Equatable, Codable, Sendable {
        public let text: String
        public let start: Double
        public let end: Double
        public let confidence: Double?

        public init(text: String, start: Double, end: Double, confidence: Double? = nil) {
            self.text = text
            self.start = start
            self.end = end
            self.confidence = confidence
        }
    }

    public struct WordConfidence: Equatable, Codable, Sendable {
        public let text: String
        public let confidence: Double
    }

    /// A transcript with every word's start and end.
    public struct Transcript: Sendable {
        public let text: String
        /// Each word of `text` that has letters or digits, in order (words of punctuation alone have no time).
        public let words: [Word]
        public let wordConfidences: [WordConfidence]
        public let meanConfidence: Double?
        public let timing: Timing
        /// CPU seconds spent aligning the words, on top of `timing.total`.
        public let alignSeconds: Double
        /// Why words were left out or kept the coarser 80 ms times of the word timestamp head, worded as transformers
        /// words it (`alignment_error`); nil when every word was placed.
        public let alignmentError: String?
    }

    public func transcribe(_ audio: [Float], mode: Mode = .clean, language: String = "en",
                           timestamps: Bool, confidence: Bool = false) throws -> Transcript {
        guard timestamps else {
            if !confidence {
                let (text, timing) = try transcribe(audio, mode: mode, language: language)
                return Transcript(text: text, words: [], wordConfidences: [], meanConfidence: nil,
                                  timing: timing, alignSeconds: 0, alignmentError: nil)
            }
            let mel = model.config.mel
            let limit = Int((mel.max_clip_s - mel.overlap_s) * 16000)
            let chunks = audio.count <= limit ? [audio[...]] : Engine.split(audio, config: mel)
            var out = Timed()
            for chunk in chunks {
                try confChunk(chunk, mode: mode, language: language, depth: 0, into: &out)
            }
            let meanC = out.wordConfs.isEmpty ? nil : exp(out.wordConfs.map { log(max(1e-12, $0.confidence)) }.reduce(0, +) / Double(out.wordConfs.count))
            return Transcript(text: out.texts.joined(separator: Engine.separator(language)), words: [],
                              wordConfidences: out.wordConfs, meanConfidence: meanC,
                              timing: out.timing, alignSeconds: 0, alignmentError: nil)
        }
        guard language != "zh" && language != "ja" else {
            throw EngineError.unsupported("word timestamps for '\(language)' aren't supported yet (Chinese and Japanese are timed by token).")
        }
        if alignment == nil {
            alignment = (try AlignmentHeads(gpu: gpu, model: model), try AlignmentTokenizer(folder: model.folder))
        }
        let mel = model.config.mel
        let limit = Int((mel.max_clip_s - mel.overlap_s) * 16000)
        let chunks = audio.count <= limit ? [audio[...]] : Engine.split(audio, config: mel)
        var out = Timed()
        // Each chunk's times start where the frames of the chunks before it end, as transformers offsets them.
        var offset = 0
        for chunk in chunks {
            try timeChunk(chunk, mode: mode, language: language, offset: offset, depth: 0, confidence: confidence, into: &out)
            offset += chunk.count / mel.hop
        }
        let meanC: Double? = confidence && !out.wordConfs.isEmpty
            ? exp(out.wordConfs.map { log(max(1e-12, $0.confidence)) }.reduce(0, +) / Double(out.wordConfs.count))
            : nil
        return Transcript(text: out.texts.joined(separator: Engine.separator(language)), words: out.words,
                          wordConfidences: out.wordConfs, meanConfidence: meanC, timing: out.timing,
                          alignSeconds: out.alignSeconds, alignmentError: out.errors.isEmpty ? nil : out.errors.joined(separator: " "))
    }

    /// Force-aligns an existing transcript `text` to a single audio clip (up to 35 s, 16 kHz mono float samples) using
    /// the model's word timestamp heads. Skips the decoder completely, so only the GPU encoder and alignment heads run.
    public func align(_ audio: [Float], text: String, language: String = "en") throws
        -> (words: [Word], timing: Timing, alignSeconds: Double, alignmentError: String?) {
        guard language != "zh" && language != "ja" else {
            throw EngineError.unsupported("word timestamps for '\(language)' aren't supported yet (Chinese and Japanese are timed by token).")
        }
        let maxSamples = Int((model.config.mel.max_clip_s * 16000).rounded())
        guard audio.count <= maxSamples else {
            throw EngineError.unsupported("forced alignment supports clips up to \(Int(model.config.mel.max_clip_s)) s (got \(String(format: "%.1f", Double(audio.count) / 16000)) s)")
        }
        if alignment == nil {
            alignment = (try AlignmentHeads(gpu: gpu, model: model), try AlignmentTokenizer(folder: model.folder))
        }
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              Engine.peakAmplitude(audio[...]) >= Engine.silencePeakThreshold else {
            return ([], Timing(), 0, nil)
        }
        let (T, _, _, T3) = frames(audio.count)
        guard T >= 2 else { return ([], Timing(), 0, nil) }
        var out = Timed()
        try timeWords(text, T: T, T3: T3, offset: 0, into: &out) { classes in
            // The transcript is already known, so both heads can run in the encoder pass.
            try encodeForAlignment(audio[...], heads: alignment!.heads, classes: classes)
        }
        return (out.words, out.timing, out.alignSeconds, out.errors.first)
    }

    private struct Timed {
        var texts: [String] = [], words: [Word] = [], wordConfs: [WordConfidence] = [], errors: [String] = []
        var timing = Timing(), alignSeconds = 0.0
    }

    private func confChunk(_ chunk: ArraySlice<Float>, mode: Mode, language: String, depth: Int, into out: inout Timed) throws {
        guard Engine.peakAmplitude(chunk) >= Engine.silencePeakThreshold else { return }
        let r = try transcribeChunkDetailed(chunk, mode: mode, language: language, heads: nil, confidence: true)
        out.timing.add(r.timing)
        if needsRecovery(chunk, text: r.text, hitCap: r.hitCap, depth: depth) {
            let cut = Engine.quietMidpoint(chunk, win: model.config.mel.min_energy_window)
            try confChunk(chunk[chunk.startIndex..<cut], mode: mode, language: language, depth: depth + 1, into: &out)
            try confChunk(chunk[cut..<chunk.endIndex], mode: mode, language: language, depth: depth + 1, into: &out)
            return
        }
        if !r.text.isEmpty { out.texts.append(r.text) }
        out.wordConfs.append(contentsOf: r.wordConfidences.map { WordConfidence(text: $0.text, confidence: $0.confidence) })
    }

    /// One chunk starting `offset` frames into the audio: skipped when silent, split in two at its quietest point near
    /// the middle when the decoder loops or runs out of steps (each half then timed on its own), otherwise aligned.
    private func timeChunk(_ chunk: ArraySlice<Float>, mode: Mode, language: String, offset: Int, depth: Int,
                           confidence: Bool = false, into out: inout Timed) throws {
        guard Engine.peakAmplitude(chunk) >= Engine.silencePeakThreshold else { return }
        let hop = model.config.mel.hop
        let r = try transcribeChunkDetailed(chunk, mode: mode, language: language, heads: alignment!.heads, confidence: confidence)
        let text = r.text
        out.timing.add(r.timing)
        if needsRecovery(chunk, text: text, hitCap: r.hitCap, depth: depth) {
            let cut = Engine.quietMidpoint(chunk, win: model.config.mel.min_energy_window)
            try timeChunk(chunk[chunk.startIndex..<cut], mode: mode, language: language, offset: offset, depth: depth + 1, confidence: confidence, into: &out)
            try timeChunk(chunk[cut..<chunk.endIndex], mode: mode, language: language,
                          offset: offset + (cut - chunk.startIndex) / hop, depth: depth + 1, confidence: confidence, into: &out)
            return
        }
        let (T, _, _, T3) = frames(chunk.count)
        guard !text.isEmpty && T >= 2 else { return }
        let preCount = out.words.count
        try timeWords(text, T: T, T3: T3, offset: offset, into: &out) { classes in
            // The boundary head ran with the encoder. Only the CTC rows depend on the decoded text.
            var timing = Timing()
            let submit = Date()
            let cb = gpu.queue.makeCommandBuffer()!
            let pass = Pass(cb, profiler: profiler)
            try alignment!.heads.encodeCTC(pass, classes: classes, T3: T3)
            pass.end()
            cb.commit()
            timing.cpuEncode = Date().timeIntervalSince(submit)
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            timing.encoder = Date().timeIntervalSince(submit)
            return timing
        }
        if confidence {
            out.wordConfs.append(contentsOf: r.wordConfidences.map { WordConfidence(text: $0.text, confidence: $0.confidence) })
            var cursor = 0
            for idx in preCount..<out.words.count {
                let w = out.words[idx]
                var matched: Double? = nil
                for j in cursor..<r.wordConfidences.count {
                    if r.wordConfidences[j].text == w.text {
                        matched = r.wordConfidences[j].confidence
                        cursor = j + 1
                        break
                    }
                }
                if let c = matched {
                    out.words[idx] = Word(text: w.text, start: w.start, end: w.end, confidence: c)
                }
            }
        }
        out.texts.append(text)
    }

    /// Keep both heads in encoder time and charge only tokenization and path finding to CPU alignment.
    private func timeWords(_ text: String, T: Int, T3: Int, offset: Int, into out: inout Timed,
                           scoreCTC: ([Int]) throws -> Timing) throws {
        let (heads, tokenizer) = alignment!
        let hop = model.config.mel.hop
        let start = Date()
        var gpuTime = Timing()
        let (timed, error) = try WordTimes.align(text: text, tokenizer: tokenizer, heads: heads, T: T, T3: T3) { classes in
            gpuTime = try scoreCTC(classes)
        }
        out.timing.add(gpuTime)
        func seconds(_ frame: Int) -> Double { (Double((offset + frame) * hop) / 16000 * 100).rounded() / 100 }
        out.words += timed.map { Word(text: $0.text, start: seconds($0.start), end: seconds($0.end)) }
        if let error { out.errors.append(error) }
        out.alignSeconds += Date().timeIntervalSince(start) - gpuTime.total
    }
}
