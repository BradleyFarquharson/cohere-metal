import Foundation

extension Engine {
    /// A word and when it was said, in seconds from the start of the audio (10 ms steps).
    public struct Word: Equatable, Codable {
        public let text: String
        public let start: Double
        public let end: Double
    }

    /// A transcript with every word's start and end.
    public struct Transcript {
        public let text: String
        /// Each word of `text` that has letters or digits, in order (words of punctuation alone have no time).
        public let words: [Word]
        public let timing: Timing
        /// CPU seconds spent aligning the words, on top of `timing.total`.
        public let alignSeconds: Double
        /// Why words were left out or kept the coarser 80 ms times of the word timestamp head, worded as transformers
        /// words it (`alignment_error`); nil when every word was placed.
        public let alignmentError: String?
    }

    /// Transcribes 16 kHz mono samples in [-1, 1) and, with `timestamps`, times every word with the model's own word
    /// timestamp heads, as transformers' `align_word_timestamps` does. Without timestamps this is exactly
    /// `transcribe(_:mode:)`. With them the encoder pass that transcribes also feeds the two small heads, and each
    /// chunk's words are aligned on the CPU; the transcript is the same either way.
    public func transcribe(_ audio: [Float], mode: Mode = .clean, timestamps: Bool) throws -> Transcript {
        guard timestamps else {
            let (text, timing) = try transcribe(audio, mode: mode)
            return Transcript(text: text, words: [], timing: timing, alignSeconds: 0, alignmentError: nil)
        }
        if alignment == nil {
            alignment = (try AlignmentHeads(gpu: gpu, model: model), try AlignmentTokenizer(folder: model.folder))
        }
        let (heads, tokenizer) = alignment!
        let mel = model.config.mel
        let limit = Int((mel.max_clip_s - mel.overlap_s) * 16000)
        let chunks = audio.count <= limit ? [audio[...]] : Engine.split(audio, config: mel)
        var timing = Timing(), alignSeconds = 0.0
        var texts: [String] = [], words: [Word] = [], errors: [String] = []
        // Each chunk's times start where the frames of the chunks before it end, as transformers offsets them.
        var offset = 0
        for chunk in chunks {
            let (text, t) = try transcribeChunk(chunk, mode: mode, heads: heads)
            timing.mel += t.mel; timing.encoder += t.encoder; timing.decoder += t.decoder
            timing.tokens += t.tokens; timing.steps += t.steps; timing.cpuEncode += t.cpuEncode
            let T = chunk.count / mel.hop
            if !text.isEmpty && T >= 2 {
                let start = Date()
                let (timed, error) = WordTimes.align(text: text, tokenizer: tokenizer, heads: heads, T: T, T3: (T + 7) / 8)
                func seconds(_ frame: Int) -> Double { (Double((offset + frame) * mel.hop) / 16000 * 100).rounded() / 100 }
                words += timed.map { Word(text: $0.text, start: seconds($0.start), end: seconds($0.end)) }
                if let error { errors.append(error) }
                alignSeconds += Date().timeIntervalSince(start)
                texts.append(text)
            }
            offset += T
        }
        return Transcript(text: texts.joined(separator: " "), words: words, timing: timing, alignSeconds: alignSeconds,
                          alignmentError: errors.isEmpty ? nil : errors.joined(separator: " "))
    }
}
