import Foundation

/// Verified WCAG AAA (7:1+ contrast) speaker palette keys shared across SwiftUI and Web Display.
public enum SpeakerColorKey: String, Codable, CaseIterable, Sendable {
    case grandpa
    case spk1
    case spk2
    case spk3
    case spk4
    case spk5

    /// Hex color on Warm Charcoal dark surface (#141619) — all >= 9.1:1 contrast.
    public var darkModeHex: String {
        switch self {
        case .grandpa: return "#F2EFE9" // 15.79:1
        case .spk1:    return "#F5B841" // 10.20:1
        case .spk2:    return "#7CC6FE" // 9.81:1
        case .spk3:    return "#5ED4B3" // 9.96:1
        case .spk4:    return "#FFA07A" // 9.12:1
        case .spk5:    return "#E0A4F5" // 9.32:1
        }
    }

    /// Hex color on Warm Paper light surface (#F8F7F4) — AAA for large 18pt+ / 48pt CJK text.
    public var lightModeHex: String {
        switch self {
        case .grandpa: return "#1C1E21" // 15.59:1
        case .spk1:    return "#004E89" // 8.00:1
        case .spk2:    return "#005E47" // 7.28:1
        case .spk3:    return "#9E3600" // 6.57:1 (AAA large)
        case .spk4:    return "#6B2D5C" // 9.10:1
        case .spk5:    return "#2D3A8C" // 8.85:1
        }
    }
}

public struct SpeakerProfile: Identifiable, Codable, Equatable, Sendable {
    public let id: String
    public var name: String
    public var colorKey: SpeakerColorKey
    /// When true, a later clean stretch does not move this person's voiceprint.
    public var isFrozen: Bool
    /// Folder name under Documents/loras. Nil means this person stays on Qwen3-ASR.
    public var loraFolder: String?
    /// Normalized CAM++ / WeSpeaker embedding vector (optional until enrolled).
    public var embedding: [Float]?

    enum CodingKeys: String, CodingKey {
        case id
        case name
        case colorKey = "color_key"
        case isFrozen = "is_frozen"
        case embedding
        case loraFolder = "lora_folder"
    }

    public init(
        id: String,
        name: String,
        colorKey: SpeakerColorKey,
        isFrozen: Bool = false,
        embedding: [Float]? = nil,
        loraFolder: String? = nil
    ) {
        self.id = id
        self.name = name
        self.colorKey = colorKey
        self.isFrozen = isFrozen
        self.embedding = embedding
        self.loraFolder = loraFolder
    }

    public static let defaultFamily: [SpeakerProfile] = [
        SpeakerProfile(id: "grandpa", name: "爷爷", colorKey: .grandpa, isFrozen: true),
        SpeakerProfile(id: "mom", name: "妈妈", colorKey: .spk1, isFrozen: false),
        SpeakerProfile(id: "son", name: "小明", colorKey: .spk2, isFrozen: false),
        SpeakerProfile(id: "daughter", name: "小红", colorKey: .spk3, isFrozen: false),
        SpeakerProfile(id: "guest", name: "家人", colorKey: .spk4, isFrozen: false)
    ]
}

public struct CaptionTurn: Identifiable, Codable, Equatable, Sendable {
    public let turnId: String
    public var seq: Int
    public var speakerId: String
    public var speakerName: String
    public var colorKey: SpeakerColorKey
    /// Solid text is the Qwen3-ASR line. Dotted text is the Paraformer preview and can still change.
    public var committedText: String
    /// Live tentative tail rendered in muted dotted-underline style.
    public var tentativeText: String
    public var isFinal: Bool
    public var isOverlap: Bool
    public var overlapSpeakers: [String]
    public var audioChannel: Int
    public var latencyMs: Int
    public var timestampMs: Int64

    public var id: String { turnId }

    enum CodingKeys: String, CodingKey {
        case turnId = "turn_id"
        case seq
        case speakerId = "speaker_id"
        case speakerName = "speaker_name"
        case colorKey = "color_key"
        case committedText = "committed_text"
        case tentativeText = "tentative_text"
        case isFinal = "is_final"
        case isOverlap = "is_overlap"
        case overlapSpeakers = "overlap_speakers"
        case audioChannel = "audio_channel"
        case latencyMs = "latency_ms"
        case timestampMs = "timestamp_ms"
    }

    public init(
        turnId: String,
        seq: Int,
        speakerId: String,
        speakerName: String,
        colorKey: SpeakerColorKey,
        committedText: String,
        tentativeText: String = "",
        isFinal: Bool = false,
        isOverlap: Bool = false,
        overlapSpeakers: [String] = [],
        audioChannel: Int = 1,
        latencyMs: Int = 550,
        timestampMs: Int64 = Int64(Date().timeIntervalSince1970 * 1000)
    ) {
        self.turnId = turnId
        self.seq = seq
        self.speakerId = speakerId
        self.speakerName = speakerName
        self.colorKey = colorKey
        self.committedText = committedText
        self.tentativeText = tentativeText
        self.isFinal = isFinal
        self.isOverlap = isOverlap
        self.overlapSpeakers = overlapSpeakers
        self.audioChannel = audioChannel
        self.latencyMs = latencyMs
        self.timestampMs = timestampMs
    }
}

public enum CompanionMessage: Codable, Equatable, Sendable {
    case hello(protocolVersion: Int, deviceName: String, engine: String, speakers: [SpeakerProfile])
    case captionUpsert(CaptionTurn)
    case reassignSpeaker(turnId: String, newSpeakerId: String)
    case sessionControl(action: String)

    enum CodingKeys: String, CodingKey {
        case type
        case protocolVersion = "protocol_version"
        case deviceName = "device_name"
        case engine
        case speakers
        case turnId = "turn_id"
        case newSpeakerId = "new_speaker_id"
        case action
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let type = try container.decode(String.self, forKey: .type)
        switch type {
        case "hello":
            let v = try container.decode(Int.self, forKey: .protocolVersion)
            let d = try container.decode(String.self, forKey: .deviceName)
            let e = try container.decode(String.self, forKey: .engine)
            let s = try container.decode([SpeakerProfile].self, forKey: .speakers)
            self = .hello(protocolVersion: v, deviceName: d, engine: e, speakers: s)
        case "caption_upsert":
            let turn = try CaptionTurn(from: decoder)
            self = .captionUpsert(turn)
        case "reassign_speaker":
            let t = try container.decode(String.self, forKey: .turnId)
            let s = try container.decode(String.self, forKey: .newSpeakerId)
            self = .reassignSpeaker(turnId: t, newSpeakerId: s)
        case "session_control":
            let a = try container.decode(String.self, forKey: .action)
            self = .sessionControl(action: a)
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .type,
                in: container,
                debugDescription: "Unknown CompanionMessage type: \(type)"
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case let .hello(v, d, e, s):
            try container.encode("hello", forKey: .type)
            try container.encode(v, forKey: .protocolVersion)
            try container.encode(d, forKey: .deviceName)
            try container.encode(e, forKey: .engine)
            try container.encode(s, forKey: .speakers)
        case let .captionUpsert(turn):
            try container.encode("caption_upsert", forKey: .type)
            try turn.encode(to: encoder)
        case let .reassignSpeaker(turnId, newSpeakerId):
            try container.encode("reassign_speaker", forKey: .type)
            try container.encode(turnId, forKey: .turnId)
            try container.encode(newSpeakerId, forKey: .newSpeakerId)
        case let .sessionControl(action):
            try container.encode("session_control", forKey: .type)
            try container.encode(action, forKey: .action)
        }
    }
}
