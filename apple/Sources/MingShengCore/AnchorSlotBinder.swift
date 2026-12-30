import Foundation

/// Binds a diarizer track to a person.
/// A clean, non-overlapping stretch of at least 3 seconds can bind a track when an embedding is present.
/// A frozen profile is never updated.
/// A track with no binding stays anonymous until someone taps a name. It is not assigned to a family member by slot number.
public final class AnchorSlotBinder: @unchecked Sendable {
    public let minAnchorSeconds: Double
    public let similarityThreshold: Float

    private var profiles: [String: SpeakerProfile]
    private var trackBindings: [Int: String] = [:]

    public init(
        profiles: [SpeakerProfile] = SpeakerProfile.defaultFamily,
        minAnchorSeconds: Double = 3.0,
        similarityThreshold: Float = 0.58
    ) {
        self.minAnchorSeconds = minAnchorSeconds
        self.similarityThreshold = similarityThreshold
        self.profiles = Dictionary(uniqueKeysWithValues: profiles.map { ($0.id, $0) })
    }

    public func allProfiles() -> [SpeakerProfile] {
        Array(profiles.values)
    }

    public func profile(for id: String) -> SpeakerProfile? {
        profiles[id]
    }

    /// Enroll or update a family member's voiceprint from a clean >= 10s reference embedding.
    public func enroll(profileId: String, embedding: [Float]) {
        guard var existing = profiles[profileId] else { return }
        existing.embedding = Self.l2Normalize(embedding)
        profiles[profileId] = existing
    }

    /// Resolve a speaker profile for an incoming audio segment.
    /// - Parameters:
    ///   - trackId: Anonymous diarizer slot index.
    ///   - audioChannel: Unused. The microphone is one mixed stream.
    ///   - durationSeconds: Segment length; embeddings are ignored if < `minAnchorSeconds`.
    ///   - isOverlap: True if >= 2 diarizer channels exceed activity threshold simultaneously.
    ///   - embedding: Optional voiceprint. The live app does not compute one; a missing embedding stays unnamed until a tap.
    public func resolveSpeaker(
        trackId: Int,
        audioChannel: Int,
        durationSeconds: Double,
        isOverlap: Bool,
        embedding: [Float]?
    ) -> SpeakerProfile {
        _ = audioChannel
        // Only update track-to-profile binding on clean, non-overlapping >= 3.0 s anchors.
        if !isOverlap, durationSeconds >= minAnchorSeconds, let rawVec = embedding {
            let normVec = Self.l2Normalize(rawVec)
            if let bestId = bestMatchingProfile(for: normVec) {
                trackBindings[trackId] = bestId
                // Update running centroid only for non-frozen speakers.
                if var profile = profiles[bestId], !profile.isFrozen, let oldEmb = profile.embedding {
                    let blended = zip(oldEmb, normVec).map { 0.85 * $0 + 0.15 * $1 }
                    profile.embedding = Self.l2Normalize(blended)
                    profiles[bestId] = profile
                }
            }
        }

        if let boundId = trackBindings[trackId], let profile = profiles[boundId] {
            return profile
        }

        let keys: [SpeakerColorKey] = [.spk1, .spk2, .spk3, .spk4, .spk5]
        return SpeakerProfile(
            id: "track-\(trackId)",
            name: "说话人\(trackId + 1)",
            colorKey: keys[abs(trackId) % keys.count]
        )
    }

    public func speakerId(for trackId: Int) -> String? {
        trackBindings[trackId]
    }

    /// Replace the people without dropping a track binding that still points at one of them.
    public func replaceProfiles(_ profiles: [SpeakerProfile]) {
        let next = Dictionary(uniqueKeysWithValues: profiles.map { ($0.id, $0) })
        trackBindings = trackBindings.filter { next[$0.value] != nil }
        self.profiles = next
    }

    /// Manual 1-tap caregiver reassignment binds this diarizer track immediately.
    public func overrideBinding(trackId: Int, speakerId: String) {
        if profiles[speakerId] != nil {
            trackBindings[trackId] = speakerId
        }
    }

    /// The enrolled person this voice matches, when the best score clears the threshold and the next one.
    public func enrolledMatch(for embedding: [Float]) -> String? {
        let norm = Self.l2Normalize(embedding)
        var bestId: String?
        var best: Float = -1
        var second: Float = -1
        for (id, profile) in profiles {
            guard let ref = profile.embedding, ref.count == norm.count else { continue }
            let score = Self.cosineSimilarity(ref, norm)
            if score > best {
                second = best
                best = score
                bestId = id
            } else if score > second {
                second = score
            }
        }
        guard let bestId, best >= similarityThreshold else { return nil }
        guard second < similarityThreshold || best >= second + 0.06 else { return nil }
        return bestId
    }

    public func freeze(profileId: String) {
        guard var existing = profiles[profileId] else { return }
        existing.isFrozen = true
        profiles[profileId] = existing
    }

    private func bestMatchingProfile(for normVec: [Float]) -> String? {
        var bestId: String?
        var bestScore: Float = similarityThreshold
        for (id, profile) in profiles {
            guard let ref = profile.embedding, ref.count == normVec.count else { continue }
            let score = Self.cosineSimilarity(ref, normVec)
            if score >= bestScore {
                bestScore = score
                bestId = id
            }
        }
        return bestId
    }

    public static func l2Normalize(_ v: [Float]) -> [Float] {
        let norm = sqrt(v.reduce(0) { $0 + $1 * $1 })
        guard norm > 1e-6 else { return v }
        return v.map { $0 / norm }
    }

    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Float = 0
        var normA: Float = 0
        var normB: Float = 0
        for i in 0..<a.count {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 1e-6 ? dot / denom : 0
    }
}
