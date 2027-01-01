import Foundation

/// Pure text normalization, readability filtering, repetition folding, and duplicate detection
/// shared across live preview and final ASR turns.
public enum CaptionTextGuard {
    private static let strippedScalars: CharacterSet = {
        var set = CharacterSet.whitespacesAndNewlines
        set.formUnion(.punctuationCharacters)
        set.formUnion(.symbols)
        set.insert(charactersIn: "，。！？、；：“”‘’（）《》【】—…·～")
        return set
    }()

    /// Strips whitespace, punctuation, and symbols for robust cross-turn duplicate comparison.
    public static func normalizeForComparison(_ text: String) -> String {
        let filtered = text.unicodeScalars.filter { !strippedScalars.contains($0) }
        return String(String.UnicodeScalarView(filtered)).lowercased()
    }

    /// Character-bigram Dice similarity (with containment check) on normalized strings.
    /// Returns a value in `0.0...1.0`.
    public static func similarity(_ a: String, _ b: String) -> Double {
        let na = normalizeForComparison(a)
        let nb = normalizeForComparison(b)
        guard !na.isEmpty, !nb.isEmpty else { return 0.0 }
        if na == nb { return 1.0 }

        let charsA = Array(na)
        let charsB = Array(nb)
        let shorter = min(charsA.count, charsB.count)
        let longer = max(charsA.count, charsB.count)

        if shorter >= 4 && (na.contains(nb) || nb.contains(na)) {
            let ratio = Double(shorter) / Double(longer)
            return max(ratio, ratio >= 0.70 ? 0.85 : ratio)
        }

        if shorter < 2 {
            return 0.0
        }

        var bigramsA: [String: Int] = [:]
        bigramsA.reserveCapacity(charsA.count - 1)
        for i in 0..<(charsA.count - 1) {
            let key = String([charsA[i], charsA[i + 1]])
            bigramsA[key, default: 0] += 1
        }

        var overlap = 0
        for i in 0..<(charsB.count - 1) {
            let key = String([charsB[i], charsB[i + 1]])
            if let remaining = bigramsA[key], remaining > 0 {
                overlap += 1
                bigramsA[key] = remaining - 1
            }
        }

        let total = (charsA.count - 1) + (charsB.count - 1)
        return total > 0 ? (2.0 * Double(overlap)) / Double(total) : 0.0
    }

    /// Returns true if `candidate` is effectively a duplicate of `existing`.
    public static func isDuplicate(
        _ candidate: String,
        of existing: String,
        threshold: Double = 0.78
    ) -> Bool {
        let nc = normalizeForComparison(candidate)
        let ne = normalizeForComparison(existing)
        guard nc.count >= 3, ne.count >= 3 else { return nc == ne && !nc.isEmpty }
        return similarity(nc, ne) >= threshold
    }

    /// Validates live preview text: allows Chinese, numbers, and mixed Latin words,
    /// while hiding pure punctuation/symbol noise and single-character jitter.
    public static func isReadablePreview(_ text: String) -> Bool {
        let chars = Array(text.filter { !$0.isWhitespace })
        guard chars.count >= 2 else { return false }
        if chars.contains(where: { $0 == "@" || $0 == "#" || $0 == "\u{FFFD}" }) { return false }
        let meaningful = meaningfulCount(chars)
        guard meaningful >= 2, meaningful * 2 >= chars.count else { return false }
        if chars.count >= 4, let first = chars.first, chars.allSatisfy({ $0 == first }) { return false }
        return true
    }

    /// Validates finalized text: allows single meaningful words (e.g. "好", "对") while rejecting noise.
    public static func isReadableFinal(_ text: String) -> Bool {
        let chars = Array(text.filter { !$0.isWhitespace })
        guard !chars.isEmpty else { return false }
        if chars.contains(where: { $0 == "@" || $0 == "#" || $0 == "\u{FFFD}" }) { return false }
        let meaningful = meaningfulCount(chars)
        guard meaningful >= 1, meaningful * 2 >= chars.count else { return false }
        if chars.count >= 4, let first = chars.first, chars.allSatisfy({ $0 == first }) { return false }
        return true
    }

    /// Folds decoder hallucination loops (repeated 2–4 char phrases >= 3x, or 1 char >= 4x).
    public static func tidyRepetitions(_ text: String) -> String {
        let chars = Array(text)
        var index = 0
        var out: [Character] = []
        out.reserveCapacity(chars.count)
        while index < chars.count {
            if let folded = repeatedPhrase(chars, from: index) {
                out.append(contentsOf: folded.phrase)
                index += folded.consumed
                continue
            }
            let char = chars[index]
            var run = 1
            while index + run < chars.count, chars[index + run] == char { run += 1 }
            out.append(contentsOf: repeatElement(char, count: run >= 4 ? 2 : run))
            index += run
        }
        return String(out)
    }

    private static func meaningfulCount(_ chars: [Character]) -> Int {
        var count = 0
        for char in chars {
            guard let scalar = char.unicodeScalars.first else { continue }
            let value = scalar.value
            if (0x4E00...0x9FFF).contains(value)
                || (0x3400...0x4DBF).contains(value)
                || CharacterSet.alphanumerics.contains(scalar) {
                count += 1
            }
        }
        return count
    }

    private static func repeatedPhrase(
        _ chars: [Character],
        from index: Int
    ) -> (phrase: [Character], consumed: Int)? {
        for length in stride(from: 4, through: 2, by: -1) {
            guard index + length * 3 <= chars.count else { continue }
            let phrase = Array(chars[index..<(index + length)])
            var repeats = 1
            while index + (repeats + 1) * length <= chars.count {
                let next = index + repeats * length
                guard Array(chars[next..<(next + length)]) == phrase else { break }
                repeats += 1
            }
            if repeats >= 3 { return (phrase, repeats * length) }
        }
        return nil
    }
}
