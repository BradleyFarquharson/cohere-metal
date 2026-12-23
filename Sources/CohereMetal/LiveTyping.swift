import Foundation

/// Decides what to type into a text box while someone is still speaking, from the model's passes over the sound so
/// far. A pass's newest words keep changing as more sound arrives, so a word is typed only once it has come out the
/// same for `typeAfter` seconds of speech, and the last `hold` words of a pass are never typed (the model often
/// changes its mind about them). A word's punctuation is typed with the word after it: whether a comma follows is the
/// thing passes disagree on most.
///
/// In `.fix` mode a typed word is put right as soon as the passes have agreed on a different word for `fixAfter`
/// seconds; commas and capitals are left for the end. `.appendOnly` never takes anything back while the take runs,
/// for boxes where the app can't check what it typed is still there. Either way `finishPiece` and `finish` give the
/// edit that makes the box match the final pass exactly.
///
/// Measured on 300 LibriSpeech dev clips played at speaking speed (`cohere-metal livebench`, README "Live typing").
public struct LiveTyping: Sendable {
    public enum Mode: String, Sendable { case fix, appendOnly = "append" }

    /// Replace `delete` UTF-16 units at `offset` (counted from the start of what has been typed) with `insert`.
    /// Counted in UTF-16 so the numbers match the ranges macOS's accessibility API and `NSString` use. An update's
    /// edits come last first, so making them in order leaves each one's offset right.
    public struct Edit: Equatable, Sendable {
        public let offset: Int
        public let delete: Int
        public let insert: String
        public init(offset: Int, delete: Int, insert: String) { self.offset = offset; self.delete = delete; self.insert = insert }

        /// `text` with this edit made.
        public func applied(to text: String) -> String {
            let u = Array(text.utf16)
            return String(decoding: u[..<offset], as: UTF16.self) + insert
                + String(decoding: u[min(u.count, offset + delete)...], as: UTF16.self)
        }
    }

    public static let typeAfter = 0.3
    public static let fixAfter = 0.7
    public static let hold = 1

    public let mode: Mode
    /// Everything typed so far: finished pieces' final text, then the unfinished piece's typed words.
    public private(set) var text = ""
    /// The unfinished piece's newest words, not typed yet (for a preview beside the box).
    public private(set) var tail = ""

    private var finished = ""
    /// The unfinished piece's typed words, as typed (the last one without its trailing punctuation on screen).
    private var typed: [String] = []
    /// The latest pass's words, each with the moment (seconds of sound) since which its place has held that word.
    private var seen: [(word: String, plain: String, since: Double)] = []

    public init(mode: Mode = .fix) { self.mode = mode }

    /// Another pass over the unfinished piece, `now` seconds into it: the text the model gives for the sound so far.
    /// Returns what to change in the box, if anything.
    @discardableResult
    public mutating func hear(_ passText: String, at now: Double) -> [Edit] {
        var words = passText.split(whereSeparator: \.isWhitespace).map(String.init)
        // Every pass ends like a finished sentence, though the speaker is still mid-sentence.
        if let last = words.last, last.hasSuffix("."), !last.hasSuffix("..") { words[words.count - 1] = String(last.dropLast()) }
        seen = words.enumerated().map { i, w in
            let p = Self.plain(w)
            return (w, p, i < seen.count && seen[i].plain == p ? seen[i].since : now)
        }
        // Words that have held their place long enough, short of the newest `hold`.
        var settled = 0
        while settled < words.count - Self.hold, now - seen[settled].since >= Self.typeAfter { settled += 1 }

        if let k = typed.indices.first(where: { $0 < seen.count && seen[$0].plain != Self.plain(typed[$0]) }) {
            // The passes now say something else at word k. Put it right once they've said it for `fixAfter`, and only
            // the word changes: punctuation and capitals wait for the end.
            guard mode == .fix, k < settled, now - seen[k].since >= Self.fixAfter else { return render() }
            typed.removeSubrange(k...)
        }
        if settled > typed.count {
            // The last typed word's trailing punctuation goes in now, as this pass has it.
            if let last = typed.indices.last {
                typed[last] = Self.core(typed[last]) + Self.trailing(words[last])
            }
            typed += words[typed.count..<settled]
        }
        return render()
    }

    /// The unfinished piece is over: `final` is the model's text for all of it. Types whatever it needs to.
    @discardableResult
    public mutating func finishPiece(_ final: String) -> [Edit] {
        let final = final.trimmingCharacters(in: .whitespaces)
        if !final.isEmpty { finished += (finished.isEmpty ? "" : " ") + final }
        typed = []
        seen = []
        return render()
    }

    /// The take is over, `final` being the last piece's text: the edit that makes the box match.
    @discardableResult
    public mutating func finish(_ final: String) -> [Edit] { finishPiece(final) }

    private mutating func render() -> [Edit] {
        var piece = typed
        if let last = piece.indices.last { piece[last] = Self.core(piece[last]) }
        let open = piece.joined(separator: " ")
        let next = finished.isEmpty || open.isEmpty ? finished + open : finished + " " + open
        tail = seen.dropFirst(typed.count).map(\.word).joined(separator: " ")
        let edits = Self.edits(from: text, to: next)
        text = next
        return edits
    }

    /// The edits that turn `old` into `new`, changing only what differs: words, punctuation and spaces are compared
    /// as separate pieces, so a comma that appears costs one character and the words around it stay. Last first.
    public static func edits(from old: String, to new: String) -> [Edit] {
        guard old != new else { return [] }
        let a = tokens(old), b = tokens(new)
        let diff = b.difference(from: a)
        var removed = Set<Int>(), inserted = Set<Int>()
        for change in diff {
            switch change {
            case .remove(let i, _, _): removed.insert(i)
            case .insert(let j, _, _): inserted.insert(j)
            }
        }
        var out: [Edit] = []
        var i = 0, j = 0, offset = 0
        while i < a.count || j < b.count {
            if i < a.count, j < b.count, !removed.contains(i), !inserted.contains(j) {
                offset += a[i].utf16.count; i += 1; j += 1
                continue
            }
            var gone = 0, put = ""
            while i < a.count, removed.contains(i) { gone += a[i].utf16.count; i += 1 }
            while j < b.count, inserted.contains(j) { put += b[j]; j += 1 }
            out.append(Edit(offset: offset, delete: gone, insert: put))
            offset += gone
        }
        return out.reversed()
    }

    /// Runs of letters and digits (with apostrophes), runs of spaces, and single other characters.
    static func tokens(_ s: String) -> [String] {
        var out: [String] = []
        var current = "", kind = 0
        for ch in s {
            let k = ch.isLetter || ch.isNumber || ch == "'" ? 1 : ch.isWhitespace ? 2 : 3
            if k == kind, k != 3 { current.append(ch) } else {
                if !current.isEmpty { out.append(current) }
                current = String(ch); kind = k
            }
        }
        if !current.isEmpty { out.append(current) }
        return out
    }

    /// A word without capitals or punctuation: what passes are compared on.
    static func plain(_ word: String) -> String { word.lowercased().filter { $0.isLetter || $0.isNumber || $0 == "'" } }

    /// A word without the punctuation after its last letter or digit.
    static func core(_ word: String) -> String {
        guard let end = word.lastIndex(where: { $0.isLetter || $0.isNumber }) else { return word }
        return String(word[...end])
    }

    static func trailing(_ word: String) -> String { String(word.dropFirst(core(word).count)) }
}
