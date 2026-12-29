import Foundation
import GroupActivities
import MingShengCore

/// SharePlay activity. Joining devices render the same full-size caption canvas
/// (Apple TV, iPad, or Mac). This is not a pixel mirror of the phone.
public struct CaptionShareActivity: GroupActivity {
    public static let activityIdentifier = "com.mingsheng.live-captions"

    public var metadata: GroupActivityMetadata {
        var metadata = GroupActivityMetadata()
        metadata.type = .generic
        metadata.title = "明声家庭字幕"
        metadata.subtitle = "在更大的屏幕上阅读实时中文字幕"
        return metadata
    }

    public init() {}
}

struct ShareCaptionEnvelope: Codable, Sendable {
    var sender: String
    var kind: String
    var json: String?
}

/// Keeps one SharePlay session: the table device sends captions, larger screens only display them.
@MainActor
public final class SharePlayCoordinator: ObservableObject {
    public static let shared = SharePlayCoordinator()

    @Published public private(set) var isSharing = false
    @Published public private(set) var isRemoteDisplay = false
    @Published public var lastError: String?

    public var snapshotProvider: (@MainActor () -> [CompanionMessage])?
    public var onRemoteMessage: (@MainActor (CompanionMessage) -> Void)?
    public var onBecameRemoteDisplay: (@MainActor () async -> Void)?
    public var onShareEnded: (@MainActor () -> Void)?

    private let localID = UUID().uuidString
    private var wantsHost = false
    private var session: GroupSession<CaptionShareActivity>?
    private var messenger: GroupSessionMessenger?
    private var listenTask: Task<Void, Never>?
    private var receiveTask: Task<Void, Never>?

    private init() {}

    public func startListening() {
        guard listenTask == nil else { return }
        listenTask = Task { [weak self] in
            for await session in CaptionShareActivity.sessions() {
                await self?.adopt(session)
            }
        }
    }

    /// Presents the system SharePlay sheet (FaceTime people, including Apple TV).
    public func beginSharePlay() async -> String? {
        startListening()
        wantsHost = true
        lastError = nil
        let activity = CaptionShareActivity()
        switch await activity.prepareForActivation() {
        case .activationPreferred:
            do {
                _ = try await activity.activate()
                return nil
            } catch {
                if session == nil { wantsHost = false }
                let message = "没能开始共享。请先登录 Apple 账户，再用 FaceTime 邀请 Apple TV、iPad 或 Mac。"
                lastError = message
                return message
            }
        case .activationDisabled:
            if session == nil { wantsHost = false }
            let message = "这台设备现在不能用 SharePlay。可以改用同一 Wi-Fi 上的浏览器大屏。"
            lastError = message
            return message
        case .cancelled:
            if session == nil { wantsHost = false }
            return nil
        @unknown default:
            if session == nil { wantsHost = false }
            return nil
        }
    }

    public func endSharePlay() {
        if wantsHost {
            session?.end()
        } else {
            session?.leave()
        }
        teardown(ended: true)
    }

    public func send(_ message: CompanionMessage) {
        guard messenger != nil, wantsHost || isRemoteDisplay else { return }
        let envelope = ShareCaptionEnvelope(sender: localID, kind: "payload", json: ShareWire.jsonString(message))
        let messenger = messenger
        Task {
            try? await messenger?.send(envelope, to: .all)
        }
    }

    private func adopt(_ session: GroupSession<CaptionShareActivity>) {
        receiveTask?.cancel()
        self.session?.leave()
        let messenger = GroupSessionMessenger(session: session)
        self.session = session
        self.messenger = messenger
        let joiningAsDisplay = !wantsHost
        if joiningAsDisplay {
            isRemoteDisplay = true
        }
        isSharing = true
        session.join()

        receiveTask = Task { [weak self] in
            for await (envelope, _) in messenger.messages(of: ShareCaptionEnvelope.self) {
                await self?.ingest(envelope)
            }
        }

        if joiningAsDisplay {
            Task { await onBecameRemoteDisplay?() }
            let request = ShareCaptionEnvelope(sender: localID, kind: "requestSnapshot", json: nil)
            Task { try? await messenger.send(request, to: .all) }
        } else {
            pushSnapshot()
        }
    }

    private func ingest(_ envelope: ShareCaptionEnvelope) {
        guard envelope.sender != localID else { return }
        if envelope.kind == "requestSnapshot" {
            if wantsHost { pushSnapshot() }
            return
        }
        guard let json = envelope.json,
              let data = json.data(using: .utf8),
              let message = try? JSONDecoder().decode(CompanionMessage.self, from: data) else { return }
        onRemoteMessage?(message)
    }

    private func pushSnapshot() {
        for message in snapshotProvider?() ?? [] {
            send(message)
        }
    }

    private func teardown(ended: Bool) {
        receiveTask?.cancel()
        receiveTask = nil
        messenger = nil
        session = nil
        wantsHost = false
        let wasRemote = isRemoteDisplay
        isSharing = false
        isRemoteDisplay = false
        if ended, wasRemote || true {
            onShareEnded?()
        }
    }
}

enum ShareWire {
    static func jsonString(_ message: CompanionMessage) -> String? {
        guard let data = encode(message) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func encode(_ message: CompanionMessage) -> Data? {
        switch message {
        case let .captionUpsert(turn):
            let object: [String: Any] = [
                "type": "caption_upsert",
                "turn_id": turn.turnId,
                "seq": turn.seq,
                "speaker_id": turn.speakerId,
                "speaker_name": turn.speakerName,
                "color_key": turn.colorKey.rawValue,
                "committed_text": turn.committedText,
                "tentative_text": turn.tentativeText,
                "is_final": turn.isFinal,
                "is_overlap": turn.isOverlap,
                "overlap_speakers": turn.overlapSpeakers,
                "audio_channel": turn.audioChannel,
                "latency_ms": turn.latencyMs,
                "timestamp_ms": turn.timestampMs
            ]
            return try? JSONSerialization.data(withJSONObject: object)
        default:
            return try? JSONEncoder().encode(message)
        }
    }
}
