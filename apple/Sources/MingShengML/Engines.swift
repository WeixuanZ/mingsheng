import Foundation
import MingShengCore

/// Scripted captions for the browser demo and tests. This does not listen.
public final class MockDinnerReplayEngine: SpeechEngine, @unchecked Sendable {
    public let engineName = "Demo Replay (FluidAudio-ANE + Qwen3-ASR-1.7B Simulated)"

    private var task: Task<Void, Never>?
    private var turnsById: [String: CaptionTurn] = [:]
    private var profilesById: [String: SpeakerProfile] = [:]
    private var onEventHandler: (@Sendable (CompanionMessage) -> Void)?

    public init() {}

    public func start(
        profiles: [SpeakerProfile],
        onEvent: @escaping @Sendable (CompanionMessage) -> Void
    ) async throws {
        self.profilesById = Dictionary(uniqueKeysWithValues: profiles.map { ($0.id, $0) })
        self.onEventHandler = onEvent
        onEvent(.hello(
            protocolVersion: 1,
            deviceName: "MingSheng Demo Engine",
            engine: engineName,
            speakers: profiles
        ))

        let script: [(String, String, [String], Bool, [String], Int)] = [
            ("turn-001", "mom", [
                "爸，今天炖了",
                "爸，今天炖了您最爱喝的排骨萝卜汤，",
                "爸，今天炖了您最爱喝的排骨萝卜汤，趁热先喝一小碗。"
            ], false, [], 1),
            ("turn-002", "grandpa", [
                "好，味道挺鲜的。",
                "好，味道挺鲜的。小明周末还回来吃饭吗？"
            ], false, [], 2),
            ("turn-003", "son", [
                "回来呀爷爷！我周六下午",
                "回来呀爷爷！我周六下午带点心过来，陪您下两盘棋。"
            ], false, [], 1),
            ("turn-004", "daughter", [
                "记得少买太甜的——对，买低糖的那家老字号就行。"
            ], true, ["小红", "妈妈"], 1),
            ("turn-005", "daughter", [
                "爷爷您先吃菜，",
                "爷爷您先吃菜，我把空调温度调高一点。"
            ], false, [], 1)
        ]

        task = Task {
            var seq = 1
            for (turnId, speakerId, steps, isOverlap, overlapNames, ch) in script {
                var stabilizer = LocalAgreementStabilizer(agreementWindow: 2)
                let profile = self.profilesById[speakerId] ?? SpeakerProfile.defaultFamily[0]
                for (idx, hyp) in steps.enumerated() {
                    if Task.isCancelled { return }
                    let isLast = (idx == steps.count - 1)
                    let update = isLast ? stabilizer.finalize(confirmedText: hyp) : stabilizer.ingest(hypothesis: hyp)
                    let turn = CaptionTurn(
                        turnId: turnId,
                        seq: seq,
                        speakerId: profile.id,
                        speakerName: isOverlap ? overlapNames.joined(separator: " · ") : profile.name,
                        colorKey: isOverlap ? .spk4 : profile.colorKey,
                        committedText: update.committed,
                        tentativeText: update.tentative,
                        isFinal: isLast,
                        isOverlap: isOverlap,
                        overlapSpeakers: overlapNames,
                        audioChannel: ch,
                        latencyMs: isLast ? 1080 : 540
                    )
                    seq += 1
                    self.turnsById[turnId] = turn
                    onEvent(.captionUpsert(turn))
                    try? await Task.sleep(nanoseconds: isLast ? 1_400_000_000 : 750_000_000)
                }
            }
        }
    }

    public func stop() async {
        task?.cancel()
        task = nil
    }

    public func setFetchProgress(_ handler: (@Sendable (ModelFetchUpdate) -> Void)?) {}

    public func reassignSpeaker(turnId: String, newSpeakerId: String) async {
        guard var turn = turnsById[turnId], let profile = profilesById[newSpeakerId] else { return }
        turn.speakerId = profile.id
        turn.speakerName = profile.name
        turn.colorKey = profile.colorKey
        turn.isOverlap = false
        turn.overlapSpeakers = []
        turn.seq += 1
        turnsById[turnId] = turn
        onEventHandler?(.captionUpsert(turn))
    }

    public func voiceprint(for speakerId: String) -> [Float]? {
        profilesById[speakerId]?.embedding
    }

    public func setProfiles(_ profiles: [SpeakerProfile]) {
        profilesById = Dictionary(uniqueKeysWithValues: profiles.map { ($0.id, $0) })
    }
}
