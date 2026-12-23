import Foundation

/// Words typed as they're said: append sound as it arrives, call `update()` as often as you like (each call reads the
/// unfinished piece again when there's new sound), and apply the edits it returns to the text box. `finish()` gives
/// the last edit and the whole text. Not thread-safe: call it from one place, as the model is.
///
/// A take is cut into pieces at pauses (and, without one, before the model's 35 s limit), and each finished piece is
/// read once more from start to end, so the box matches what the model gives for those pieces.
public final class LiveTranscription {
    public let model: any SpeechModel
    public let mode: Engine.Mode
    public let language: String
    public private(set) var typing: LiveTyping

    /// What has been typed so far, and the newest words not typed yet.
    public var text: String { typing.text }
    public var tail: String { typing.tail }
    /// How many of the last `update()`'s edits, from the first, came from a piece ending at a pause and being read
    /// again whole.
    public private(set) var pieceEdits = 0
    /// Seconds of sound appended so far.
    public var seconds: Double { Double(samples.count) / Double(Self.rate) }

    /// A pause this long ends a piece. Shorter pieces are read without the words around them: on one-minute takes,
    /// 0.6 s gave 3.01% wrong words and 1.0 s 2.82%, against 2.67% reading 35 s at a time (README, "Live typing").
    public static let pause = 1.0
    /// A piece with no pause is cut at its quietest moment once it's this long.
    public static let longest = 28.0
    /// The least new sound worth reading the piece again for.
    public static let every = 0.05

    static let rate = 16000
    static let frame = 320  // 20 ms

    private var samples: [Float] = []
    private var pieceStart = 0
    private var readUpTo = 0
    /// The last read: which sound, its text, and its tokens, which are a good guess at what a longer read will say.
    private var last: (range: Range<Int>, text: String, tokens: [Int]) = (0..<0, "", [])
    /// Loudness of each 20 ms frame of the take.
    private var levels: [Float] = []
    private var loudest: Float = 0

    public init(_ model: any SpeechModel, mode: Engine.Mode = .clean, language: String = "en", typing: LiveTyping.Mode = .fix) throws {
        guard Engine.separator(language) == " " else {
            throw EngineError.unsupported("live typing needs a language written with spaces between words, not '\(language)'")
        }
        try model.prepareGuesses()
        self.model = model
        self.mode = mode
        self.language = language
        self.typing = LiveTyping(mode: typing)
    }

    /// More sound: 16 kHz mono samples in [-1, 1).
    public func append(_ more: [Float]) {
        samples += more
        while (levels.count + 1) * Self.frame <= samples.count {
            let start = levels.count * Self.frame
            var sum: Float = 0
            for v in samples[start..<(start + Self.frame)] { sum += v * v }
            let level = (sum / Float(Self.frame)).squareRoot()
            levels.append(level)
            loudest = max(loudest, level)
        }
    }

    /// Reads the unfinished piece again if there's new sound, ending it at a pause. Returns the changes to make to the
    /// box, in the order to make them.
    @discardableResult
    public func update() throws -> [LiveTyping.Edit] {
        guard samples.count - readUpTo >= Int(Self.every * Double(Self.rate)) else { return [] }
        var edits: [LiveTyping.Edit] = []
        if let cut = pieceEnd() {
            edits = typing.finishPiece(try read(pieceStart..<cut))
            pieceStart = cut
        }
        pieceEdits = edits.count
        readUpTo = samples.count
        if hasSpeech(pieceStart..<samples.count) {
            let now = Double(samples.count - pieceStart) / Double(Self.rate)
            edits += typing.hear(try read(pieceStart..<samples.count), at: now)
        }
        return edits
    }

    /// The take is over: reads the last piece once more. Returns the edits that make the box match, and the whole text.
    public func finish() throws -> (edits: [LiveTyping.Edit], text: String) {
        let before = typing.text
        try update()
        typing.finish(hasSpeech(pieceStart..<samples.count) ? try read(pieceStart..<samples.count) : "")
        pieceStart = samples.count
        return (LiveTyping.edits(from: before, to: typing.text), typing.text)
    }

    /// Whether any 20 ms frame of `range` is louder than the take's quiet level.
    private func hasSpeech(_ range: Range<Int>) -> Bool {
        let quiet = quietLevel
        return levels[min(range.lowerBound / Self.frame, levels.count)..<min(range.upperBound / Self.frame, levels.count)]
            .contains { $0 >= quiet }
    }

    private var quietLevel: Float { max(1e-3, 0.08 * loudest) }

    private func read(_ range: Range<Int>) throws -> String {
        if range == last.range { return last.text }
        var audio = Array(samples[range])
        // Very short sound reads badly: give the model at least a second.
        if audio.count < Self.rate { audio += [Float](repeating: 0, count: Self.rate - audio.count) }
        let guess = range.lowerBound == last.range.lowerBound ? last.tokens : []
        let r = try model.transcribe(audio, mode: mode, language: language, guess: guess)
        last = (range, r.text, r.tokens)
        return r.text
    }

    /// Where the unfinished piece ends, if it has: after speech, at the start of a pause of `pause` seconds; or, once it
    /// is `longest` seconds, at its quietest moment in the last five seconds.
    private func pieceEnd() -> Int? {
        let first = pieceStart / Self.frame, end = levels.count
        let quiet = quietLevel
        let need = Int(Self.pause * Double(Self.rate)) / Self.frame
        var run = 0
        for f in stride(from: end - 1, through: first, by: -1) {
            guard levels[f] < quiet else { break }
            run += 1
        }
        let spoke = levels[first..<(end - run)].contains { $0 >= quiet }
        // A little of the pause stays with the piece: a word's last sound is quiet.
        if run >= need, spoke { return min((end - run) * Self.frame + Self.rate / 5, samples.count) }
        guard end - first >= Int(Self.longest * Double(Self.rate)) / Self.frame else { return nil }
        let window = max(first, end - 5 * Self.rate / Self.frame)..<end
        let q = window.min { levels[$0] < levels[$1] }!
        return q * Self.frame
    }
}
