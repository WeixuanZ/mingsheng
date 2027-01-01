import AVFoundation
import Foundation
import MingShengCore

/// Detects the current Apple hardware tier and selects the optimal non-contending model profile.
public enum HardwareTier: String, Sendable {
    case appleSiliconMac      // M1–M5 Mac (16–32 GB+): FluidAudio ANE + Qwen3-ASR-1.7B 8-bit MLX
    case iPhonePro12GB        // iPhone 17 Pro+ (12 GB, increased-memory-limit): FluidAudio ANE + Qwen3-ASR-1.7B 4-bit MLX
    case iPhonePro8GB         // iPhone 15/16 Pro (8 GB, ~4.5 GB Jetsam cap): FluidAudio ANE + Qwen3-ASR-0.6B MLX

    public static func detectCurrent() -> HardwareTier {
        #if os(macOS)
        return .appleSiliconMac
        #else
        let ramGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
        return ramGB >= 10.0 ? .iPhonePro12GB : .iPhonePro8GB
        #endif
    }

    public var recommendedASRModel: String {
        switch self {
        case .appleSiliconMac:  return "Qwen3-ASR-1.7B (8-bit MLX) + Paraformer"
        case .iPhonePro12GB:    return "Qwen3-ASR-1.7B (4-bit MLX) + Paraformer"
        case .iPhonePro8GB:     return "Qwen3-ASR-0.6B (4-bit MLX) + Paraformer"
        }
    }
}

/// What the screen shows while a model is coming down.
public struct ModelFetchUpdate: Sendable, Equatable {
    public var name: String
    public var fraction: Double?
    public var note: String

    public init(name: String, fraction: Double?, note: String) {
        self.name = name
        self.fraction = fraction
        self.note = note
    }
}

/// A model already stored on this device, or one this device still needs.
public struct StoredModel: Identifiable, Sendable, Equatable {
    public let id: String
    public let title: String
    public let detail: String
    public let bytes: Int64
    public let ready: Bool

    public init(id: String, title: String, detail: String, bytes: Int64, ready: Bool) {
        self.id = id
        self.title = title
        self.detail = detail
        self.bytes = bytes
        self.ready = ready
    }
}

/// Pluggable on-device speech engine for iPhone and Apple Silicon Mac.
public protocol SpeechEngine: AnyObject, Sendable {
    var engineName: String { get }
    func start(
        profiles: [SpeakerProfile],
        onEvent: @escaping @Sendable (CompanionMessage) -> Void
    ) async throws
    func stop() async
    func reassignSpeaker(turnId: String, newSpeakerId: String) async
    func voiceprint(for speakerId: String) -> [Float]?
    func setProfiles(_ profiles: [SpeakerProfile])
    func setFetchProgress(_ handler: (@Sendable (ModelFetchUpdate) -> Void)?)
}

/// 16 kHz capture supporting stereo L/R spatial side-channel when the hardware provides >= 2 channels,
/// with automatic mono fallback.
public final class MicrophoneCapture: @unchecked Sendable {
#if os(tvOS)
    public init() {}
    public func start(
        enableVoiceProcessingAEC: Bool = true,
        onPCM: @escaping @Sendable (_ samples: [Float]) -> Void
    ) throws {}
    @discardableResult
    public func startStereo(
        enableVoiceProcessingAEC: Bool = false,
        onAudio: @escaping @Sendable (_ mono: [Float], _ left: [Float], _ right: [Float]) -> Void
    ) throws -> Bool {
        false
    }
    public func stop() {}
#else
    private let engine = AVAudioEngine()
    private var isRunning = false

    public init() {}

    public func start(
        enableVoiceProcessingAEC: Bool = true,
        onPCM: @escaping @Sendable (_ samples: [Float]) -> Void
    ) throws {
        _ = try startStereo(enableVoiceProcessingAEC: enableVoiceProcessingAEC) { mono, _, _ in
            onPCM(mono)
        }
    }

    /// Starts 16 kHz capture. Returns `true` if a live 2-channel stereo signal is active (populating `left`/`right`),
    /// or `false` if running in mono mode (`left` and `right` are empty).
    @discardableResult
    public func startStereo(
        enableVoiceProcessingAEC: Bool = false,
        onAudio: @escaping @Sendable (_ mono: [Float], _ left: [Float], _ right: [Float]) -> Void
    ) throws -> Bool {
        guard !isRunning else { return false }
        let inputNode = engine.inputNode

        if enableVoiceProcessingAEC {
            try? inputNode.setVoiceProcessingEnabled(true)
        }

        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw NSError(domain: "MingShengAudio", code: 2, userInfo: [NSLocalizedDescriptionKey: "麦克风不可用"])
        }

        let captureStereo = inputFormat.channelCount >= 2
        let targetChannels: AVAudioChannelCount = captureStereo ? 2 : 1
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: targetChannels,
            interleaved: false
        ), let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            throw NSError(domain: "MingShengAudio", code: 1, userInfo: [NSLocalizedDescriptionKey: "麦克风不可用"])
        }

        inputNode.installTap(onBus: 0, bufferSize: 1600, format: inputFormat) { buffer, _ in
            let frameCapacity = AVAudioFrameCount(Double(buffer.frameLength) * (16_000.0 / inputFormat.sampleRate)) + 16
            guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: frameCapacity) else { return }
            var error: NSError?
            var consumed = false
            converter.convert(to: outBuffer, error: &error) { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return buffer
            }
            guard error == nil, let floatData = outBuffer.floatChannelData else { return }
            let count = Int(outBuffer.frameLength)
            guard count > 0 else { return }

            if captureStereo, outBuffer.format.channelCount >= 2 {
                let leftPtr = floatData[0]
                let rightPtr = floatData[1]
                let left = Array(UnsafeBufferPointer(start: leftPtr, count: count))
                let right = Array(UnsafeBufferPointer(start: rightPtr, count: count))
                var mono = [Float](repeating: 0, count: count)
                for i in 0..<count {
                    mono[i] = 0.5 * (leftPtr[i] + rightPtr[i])
                }
                onAudio(mono, left, right)
            } else {
                let mono = Array(UnsafeBufferPointer(start: floatData[0], count: count))
                onAudio(mono, [], [])
            }
        }

        engine.prepare()
        try engine.start()
        isRunning = true
        return captureStereo
    }

    public func stop() {
        guard isRunning else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        isRunning = false
    }
#endif
}
