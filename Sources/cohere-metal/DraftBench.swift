import CohereMetal
import Foundation

/// Times made-up guesses against plain transcription, clip by clip in rotating order, and checks the words stay the same.
/// A perfect guess is the plain transcript, a realistic one has 5.3% of its tokens wrong, extra or missing (what a 22M
/// guesser trained for the 2.15B model gets), and nonsense has nothing to do with the clip.
func draftBench(engine: CompactEngine, manifest: String, output: String) throws {
    struct Clip: Decodable { let id: String; let wav: String }
    struct Seeded: RandomNumberGenerator {
        var s: UInt64
        mutating func next() -> UInt64 {  // splitmix64
            s &+= 0x9E3779B97F4A7C15
            var z = s
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
    }
    let clips = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n").map { try JSONDecoder().decode(Clip.self, from: Data($0.utf8)) }
    var rng = Seeded(s: 7)
    func spoil(_ tokens: [Int]) -> [Int] {
        var out: [Int] = []
        for t in tokens {
            guard Double.random(in: 0..<1, using: &rng) < 0.053 else { out.append(t); continue }
            let kind = Double.random(in: 0..<1, using: &rng), other = Int.random(in: 300..<13000, using: &rng)
            if kind < 0.6 { out.append(other) } else if kind < 0.8 { out += [t, other] }
        }
        return out
    }
    func read(_ audio: [Float], _ guess: [Int]) throws -> (text: String, tokens: [Int], timing: Engine.Timing) {
        try engine.transcribe(audio, mode: .clean, language: "en", guess: guess)
    }
    try engine.prepareGuesses()
    let names = ["plain", "perfect", "realistic", "nonsense"]
    var lines = Data(), total = [Double](repeating: 0, count: 4), same = [Int](repeating: 0, count: 4)
    for (n, clip) in clips.enumerated() {
        let audio = try readAudio(clip.wav)
        let plain = try read(audio, []).tokens
        let guesses = [[], plain, spoil(plain), plain.map { _ in Int.random(in: 300..<13000, using: &rng) }]
        var row: [String: Any] = ["id": clip.id, "dur": Double(audio.count) / 16000, "tokens": plain.count]
        for j in guesses.indices {
            let k = (j + n) % guesses.count
            let t0 = DispatchTime.now().uptimeNanoseconds
            let out = try read(audio, guesses[k])
            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            total[k] += ms
            same[k] += out.tokens == plain ? 1 : 0
            row[names[k]] = ["ms": ms, "rounds": out.timing.guessRounds, "accepted": out.timing.guessedRight, "same": out.tokens == plain]
        }
        lines.append(try JSONSerialization.data(withJSONObject: row)); lines.append(0x0a)
    }
    try lines.write(to: URL(fileURLWithPath: output))
    for k in names.indices {
        print("\(names[k].padding(toLength: 10, withPad: " ", startingAt: 0)) \(String(format: "%6.2f ms a clip, %.2fx", total[k] / Double(clips.count), total[0] / total[k])), same words in \(same[k]) of \(clips.count)")
    }
}
