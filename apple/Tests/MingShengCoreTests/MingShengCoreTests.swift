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

    func testAnchorSlotBinderRespectsChannel2LapelAndFrozenGrandpaCentroid() {
        let binder = AnchorSlotBinder()
        let grandpaRef: [Float] = [1.0, 0.0, 0.0, 0.0]
        binder.enroll(profileId: "grandpa", embedding: grandpaRef)

        // Channel 2 lapel always resolves to Grandpa even on short 0.5s or overlapped segments
        let ch2 = binder.resolveSpeaker(trackId: 9, audioChannel: 2, durationSeconds: 0.5, isOverlap: true, embedding: [0, 1, 0, 0])
        XCTAssertEqual(ch2.id, "grandpa")

        // Frozen Grandpa centroid must never drift when receiving a noisy embedding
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
