import Foundation

/// Commits a shared prefix only after `agreementWindow` hypotheses agree, so locked characters do not jump.
public struct LocalAgreementStabilizer: Sendable {
    public struct Update: Equatable, Sendable {
        public let committed: String
        public let tentative: String
    }

    private let agreementWindow: Int
    private var committedPrefix: String = ""
    private var recentHypotheses: [String] = []

    public init(agreementWindow: Int = 2) {
        self.agreementWindow = max(2, agreementWindow)
    }

    /// Feed a new full hypothesis for the active turn and return the stabilized `(committed, tentative)` split.
    public mutating func ingest(hypothesis: String) -> Update {
        let trimmed = hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return Update(committed: committedPrefix, tentative: "")
        }

        recentHypotheses.append(trimmed)
        if recentHypotheses.count > agreementWindow {
            recentHypotheses.removeFirst(recentHypotheses.count - agreementWindow)
        }

        if recentHypotheses.count == agreementWindow {
            let lcp = Self.longestCommonPrefix(recentHypotheses)
            // Monotonicity guard: never shrink or rewrite already-committed characters.
            if lcp.count > committedPrefix.count && lcp.hasPrefix(committedPrefix) {
                committedPrefix = lcp
            }
        }

        let tentative: String
        if trimmed.hasPrefix(committedPrefix) {
            tentative = String(trimmed.dropFirst(committedPrefix.count))
        } else if trimmed.count > committedPrefix.count {
            // Keep committed text locked, but still display newly spoken tail if an earlier char was revised.
            tentative = String(trimmed.dropFirst(committedPrefix.count))
        } else {
            tentative = ""
        }

        return Update(committed: committedPrefix, tentative: tentative)
    }

    /// Finalize the active turn (e.g. on VAD endpoint + confirmed Qwen3-ASR pass), locking all text.
    public mutating func finalize(confirmedText: String) -> Update {
        let clean = confirmedText.trimmingCharacters(in: .whitespacesAndNewlines)
        committedPrefix = clean.isEmpty ? committedPrefix : clean
        recentHypotheses.removeAll()
        return Update(committed: committedPrefix, tentative: "")
    }

    public mutating func reset() {
        committedPrefix = ""
        recentHypotheses.removeAll()
    }

    public static func longestCommonPrefix(_ strings: [String]) -> String {
        guard let first = strings.first else { return "" }
        var prefixChars = Array(first)
        for candidate in strings.dropFirst() {
            let candChars = Array(candidate)
            let limit = min(prefixChars.count, candChars.count)
            var matched = 0
            while matched < limit && prefixChars[matched] == candChars[matched] {
                matched += 1
            }
            prefixChars = Array(prefixChars.prefix(matched))
            if prefixChars.isEmpty { break }
        }
        return String(prefixChars)
    }
}
