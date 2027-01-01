import XCTest
@testable import MingShengCore

final class MingShengCoreTests: XCTestCase {
    func testLocalAgreementStabilizerLocksMonotonicPrefix() {
        var stabilizer = LocalAgreementStabilizer(agreementWindow: 2)
        let u1 = stabilizer.ingest(hypothesis: "爸，今天炖了排骨")
        XCTAssertEqual(u1.committed, "")
        XCTAssertEqual(u1.tentative, "爸，今天炖了排骨")

        let u2 = stabilizer.ingest(hypothesis: "爸，今天炖了排骨萝卜汤")
        XCTAssertEqual(u2.committed, "爸，今天炖了排骨")
        XCTAssertEqual(u2.tentative, "萝卜汤")

        let finalUpdate = stabilizer.finalize(confirmedText: "爸，今天炖了排骨萝卜汤。")
        XCTAssertEqual(finalUpdate.committed, "爸，今天炖了排骨萝卜汤。")
        XCTAssertEqual(finalUpdate.tentative, "")
    }

    func testLocalAgreementStabilizerDoesNotFreezeOnEarlierRevision() {
        var stabilizer = LocalAgreementStabilizer(agreementWindow: 2)
        _ = stabilizer.ingest(hypothesis: "我觉的今天")
        let u2 = stabilizer.ingest(hypothesis: "我觉的今天天气")
        XCTAssertEqual(u2.committed, "我觉的今天")
        XCTAssertEqual(u2.tentative, "天气")

        let u3 = stabilizer.ingest(hypothesis: "我觉得今天天气真不错")
        XCTAssertEqual(u3.committed, "我觉的今天")
        XCTAssertEqual(u3.tentative, "天气真不错")
    }

    func testCaptionTextGuardDetectsDuplicateTurns() {
        let a = "他可以根据说话的声音来确定是哪个人说的。"
        let b = "他可以根据说话的声音来确定是哪个人说的。"
        let c = "可以根据说话的声音来确定是哪个人说的"
        let d = "要不然我这个。"

        XCTAssertTrue(CaptionTextGuard.isDuplicate(a, of: b))
        XCTAssertTrue(CaptionTextGuard.isDuplicate(c, of: a))
        XCTAssertFalse(CaptionTextGuard.isDuplicate(d, of: a))
    }

    func testCaptionTextGuardReadabilityAndTidy() {
        XCTAssertTrue(CaptionTextGuard.isReadablePreview("3点钟"))
        XCTAssertTrue(CaptionTextGuard.isReadablePreview("OK好的"))
        XCTAssertFalse(CaptionTextGuard.isReadablePreview("..."))
        XCTAssertFalse(CaptionTextGuard.isReadablePreview("啊啊啊啊"))
        XCTAssertTrue(CaptionTextGuard.isReadableFinal("好"))
        XCTAssertEqual(CaptionTextGuard.tidyRepetitions("好好好好好"), "好好")
        XCTAssertEqual(CaptionTextGuard.tidyRepetitions("可以可以可以可以"), "可以")
    }

    func testAudioMathValleySplitFindsQuietGap() {
        var audio = [Float](repeating: 0.25, count: 40_000)
        for i in 29_000..<31_000 { audio[i] = 0.002 }
        let split = AudioMath.findSplitValley(in: audio, searchLast: 20_000, window: 1_280, step: 320)
        XCTAssertTrue((29_000...31_000).contains(split), "Expected split inside quiet valley, got \(split)")
    }

    func testAudioMathCrossfadeJoinAndWaveformCosine() {
        let left = [Float](repeating: 0.5, count: 500)
        let right = [Float](repeating: -0.5, count: 500)
        let joined = AudioMath.crossfadeJoin(left, right, fadeSamples: 100)
        XCTAssertEqual(joined.count, 900)
        XCTAssertLessThan(abs(joined[450]), 0.05)

        let same = AudioMath.waveformCosine(left, left)
        XCTAssertGreaterThan(same, 0.99)
    }

    func testAudioMathSpatialCueAndTrackPanSeparateLeftAndRightSeats() {
        // Synthesize two independent wideband signals (400 Hz + 1100 Hz vs 650 Hz + 1700 Hz)
        let n = 4_000
        var voiceA = [Float](repeating: 0, count: n)
        var voiceB = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let t = Float(i) / 16_000.0
            voiceA[i] = 0.20 * sin(2 * .pi * 400 * t) + 0.12 * sin(2 * .pi * 1100 * t)
            voiceB[i] = 0.20 * sin(2 * .pi * 650 * t) + 0.12 * sin(2 * .pi * 1700 * t)
        }

        // Voice A sits on the Left side (louder in Left, arrives 4 samples earlier in Left)
        var leftA = [Float](repeating: 0, count: n)
        var rightA = [Float](repeating: 0, count: n)
        for i in 4..<n {
            leftA[i] = voiceA[i]
            rightA[i] = 0.45 * voiceA[i - 4]
        }
        let cueA = AudioMath.spatialCue(left: leftA, right: rightA)
        XCTAssertTrue(cueA.isValid)
        XCTAssertLessThan(cueA.pan, -0.5)
        XCTAssertGreaterThan(cueA.coherence, 0.85)

        // Voice B sits on the Right side (louder in Right, arrives 4 samples earlier in Right)
        var leftB = [Float](repeating: 0, count: n)
        var rightB = [Float](repeating: 0, count: n)
        for i in 4..<n {
            leftB[i] = 0.45 * voiceB[i - 4]
            rightB[i] = voiceB[i]
        }
        let cueB = AudioMath.spatialCue(left: leftB, right: rightB)
        XCTAssertTrue(cueB.isValid)
        XCTAssertGreaterThan(cueB.pan, 0.5)
        XCTAssertLessThan(AudioMath.spatialSimilarity(cueA, cueB), 0.35)

        // Concurrent mixture of A (Left) + B (Right): trackPan identifies which separated voice is Left vs Right
        let mixL = zip(leftA, leftB).map(+)
        let mixR = zip(rightA, rightB).map(+)
        let panA = AudioMath.trackPan(track: voiceA, left: mixL, right: mixR)
        let panB = AudioMath.trackPan(track: voiceB, left: mixL, right: mixR)
        XCTAssertNotNil(panA)
        XCTAssertNotNil(panB)
        XCTAssertLessThan(panA ?? 0, -0.15)
        XCTAssertGreaterThan(panB ?? 0, 0.15)
    }

    func testAudioMathOptimalPairAssignmentMaximizesJointScore() {
        let scores: [Int: [Float]] = [
            0: [0.70, 0.65],
            1: [0.85, 0.20]
        ]
        let assigned = AudioMath.optimalPairAssignment(speakers: [0, 1], scores: scores)
        XCTAssertEqual(assigned.count, 2)
        XCTAssertEqual(assigned[0].speaker, 0)
        XCTAssertEqual(assigned[0].track, 1)
        XCTAssertEqual(assigned[1].speaker, 1)
        XCTAssertEqual(assigned[1].track, 0)
    }

    func testTapBindsTrackAndFrozenGrandpaCentroidDoesNotDrift() {
        let binder = AnchorSlotBinder()
        let grandpaRef: [Float] = [1.0, 0.0, 0.0, 0.0]
        binder.enroll(profileId: "grandpa", embedding: grandpaRef)

        let unbound = binder.resolveSpeaker(trackId: 9, audioChannel: 1, durationSeconds: 0.5, isOverlap: true, embedding: [0, 1, 0, 0])
        XCTAssertNotEqual(unbound.id, "grandpa")

        binder.overrideBinding(trackId: 9, speakerId: "grandpa")
        XCTAssertEqual(binder.speakerId(for: 9), "grandpa")
        let bound = binder.resolveSpeaker(trackId: 9, audioChannel: 1, durationSeconds: 0.4, isOverlap: true, embedding: nil)
        XCTAssertEqual(bound.id, "grandpa")

        _ = binder.resolveSpeaker(trackId: 0, audioChannel: 1, durationSeconds: 4.0, isOverlap: false, embedding: [0.9, 0.4, 0, 0])
        XCTAssertEqual(binder.profile(for: "grandpa")?.embedding, grandpaRef)
    }

    func testCompanionMessageRoundTripCodable() throws {
        let turn = CaptionTurn(
            turnId: "turn-42",
            seq: 3,
            speakerId: "grandpa",
            speakerName: "爷爷",
            colorKey: .grandpa,
            committedText: "好，味道挺鲜的。",
            tentativeText: "",
            isFinal: true,
            audioChannel: 2
        )
        let msg = CompanionMessage.captionUpsert(turn)
        let data = try JSONEncoder().encode(msg)
        let decoded = try JSONDecoder().decode(CompanionMessage.self, from: data)
        XCTAssertEqual(decoded, msg)
    }
}
