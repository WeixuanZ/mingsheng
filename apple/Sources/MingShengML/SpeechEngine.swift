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
    /// When true, a real second channel is Grandpa's lapel. A stereo microphone stays one table.
    func setLapelConnected(_ connected: Bool)
    func reassignSpeaker(turnId: String, newSpeakerId: String) async
    func setFetchProgress(_ handler: (@Sendable (ModelFetchUpdate) -> Void)?)
}

/// 16 kHz capture. Every channel of one microphone is mixed into the table.
/// A second channel is treated as Grandpa's lapel only after `setLapelConnected(true)`.
/// Voice-processing AEC is enabled before the tap is installed.
public final class DualChannelAudioCapture: @unchecked Sendable {
#if os(tvOS)
    public init() {}
    public func setLapelConnected(_ connected: Bool) {}
    public func start(
        enableVoiceProcessingAEC: Bool = true,
        onPCMFrame: @escaping @Sendable (_ channel: Int, _ samples: [Float]) -> Void
    ) throws {}
    public func stop() {}
#else
    private let engine = AVAudioEngine()
    private let stateLock = NSLock()
    private var lapelConnected = false
    private var isRunning = false

    public init() {}

    public func setLapelConnected(_ connected: Bool) {
        stateLock.lock()
        lapelConnected = connected
        stateLock.unlock()
    }

    public func start(
        enableVoiceProcessingAEC: Bool = true,
        onPCMFrame: @escaping @Sendable (_ channel: Int, _ samples: [Float]) -> Void
    ) throws {
        guard !isRunning else { return }
        let inputNode = engine.inputNode

        if enableVoiceProcessingAEC {
            try? inputNode.setVoiceProcessingEnabled(true)
        }

        let inputFormat = inputNode.outputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw NSError(domain: "MingShengAudio", code: 2, userInfo: [NSLocalizedDescriptionKey: "麦克风还没有准备好"])
        }
        let inputChannels = max(1, Int(inputFormat.channelCount))
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: AVAudioChannelCount(min(2, inputChannels)),
            interleaved: false
        ), let converter = AVAudioConverter(from: inputFormat, to: targetFormat) else {
            throw NSError(domain: "MingShengAudio", code: 1, userInfo: [NSLocalizedDescriptionKey: "无法把麦克风转成 16 kHz"])
        }

        inputNode.installTap(onBus: 0, bufferSize: 1600, format: inputFormat) { [weak self] buffer, _ in
            guard let self else { return }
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
            let channelCount = Int(targetFormat.channelCount)
            self.stateLock.lock()
            let split = self.lapelConnected && channelCount >= 2
            self.stateLock.unlock()
            if split {
                onPCMFrame(1, Array(UnsafeBufferPointer(start: floatData[0], count: count)))
                onPCMFrame(2, Array(UnsafeBufferPointer(start: floatData[1], count: count)))
                return
            }
            var mixed = [Float](repeating: 0, count: count)
            let scale = 1 / Float(channelCount)
            for channel in 0..<channelCount {
                let samples = floatData[channel]
                for index in 0..<count {
                    mixed[index] += samples[index] * scale
                }
            }
            onPCMFrame(1, mixed)
        }

        engine.prepare()
        try engine.start()
        isRunning = true
    }

    public func stop() {
        guard isRunning else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        isRunning = false
    }
#endif
}
