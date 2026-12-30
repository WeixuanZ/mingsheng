#if os(iOS) || os(macOS)
import AVFoundation
import FluidAudio
import Foundation
import MLX
import MLXAudioSTT
import MingShengCore

public enum ModelSpeechError: LocalizedError, Sendable {
    case microphoneDenied
    case modelsUnavailable(String)

    public var errorDescription: String? {
        switch self {
        case .microphoneDenied:
            return "请在「设置」>「隐私与安全性」>「麦克风」中允许明声。"
        case .modelsUnavailable(let detail):
            return "模型未就绪。\(detail)"
        }
    }
}

/// Optional personal model for one speaker. Absent means every track stays on Qwen3-ASR.
/// Present means a merged Whisper export (config.json and safetensors), not a raw PEFT folder.
/// Sortformer assigns the track. A tap binds that track to `speakerId`. Only that speaker uses this model.
public enum PersonalLoRA {
    public static let speakerId = "grandpa"

    public static func directory() -> URL? {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let url = docs.appendingPathComponent("grandpa-lora")
        let config = url.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: config.path) else { return nil }
        return url
    }
}

/// Paraformer draws the unsettled line. Qwen3-ASR locks everyone else.
/// Sortformer splits the mix into speaker slots. Each slot is its own line.
/// A tap binds that slot. The bound Grandpa slot is locked by the personal Whisper model.
public final class TableSpeechEngine: SpeechEngine, @unchecked Sendable {
    public private(set) var engineName: String

    private let tier: HardwareTier
    private let audio = MicrophoneCapture()
    private var binder: AnchorSlotBinder
    private let lock = NSLock()
    private let inferLock = NSLock()

    private var paraformer: ParaformerManager?
    private var qwen: Qwen3ASRModel?
    private var personal: WhisperModel?
    private var sortformer: SortformerDiarizer?
    private var vad: VadManager?

    private var pendingIn: [Float] = []
    private var lanes: [Int: Stream] = [:]
    private var laneFedUntil: [Int: Int] = [:]
    private var seenSamples = 0
    private var audioBuffer: [Float] = []
    private var turnSerial = 0
    private var turnTracks: [String: Int] = [:]
    private var utteranceAudio: [String: [Float]] = [:]
    private var utteranceOrder: [String] = []
    private var isActive = false
    private var loopTask: Task<Void, Never>?
    private var onEvent: (@Sendable (CompanionMessage) -> Void)?
    private var profiles: [SpeakerProfile] = []
    private var contextPrompt = ""
    private let progressLock = NSLock()
    private var progressHandler: (@Sendable (ModelFetchUpdate) -> Void)?

    /// Paraformer's decoder accepts a bounded number of frames, so a turn closes before that.
    private let maxUtteranceSamples = 16_000 * 8
    private let previewStride = 9_600

    public init(tier: HardwareTier = .detectCurrent()) {
        self.tier = tier
        self.binder = AnchorSlotBinder()
        switch tier {
        case .appleSiliconMac: engineName = "Qwen3-ASR-1.7B-8bit + Paraformer"
        case .iPhonePro12GB: engineName = "Qwen3-ASR-1.7B-4bit + Paraformer"
        case .iPhonePro8GB: engineName = "Qwen3-ASR-0.6B-4bit + Paraformer"
        }
    }

    private var qwenRepo: String {
        switch tier {
        case .appleSiliconMac: return "mlx-community/Qwen3-ASR-1.7B-8bit"
        case .iPhonePro12GB: return "mlx-community/Qwen3-ASR-1.7B-4bit"
        case .iPhonePro8GB: return "mlx-community/Qwen3-ASR-0.6B-4bit"
        }
    }

    public func start(
        profiles: [SpeakerProfile],
        onEvent: @escaping @Sendable (CompanionMessage) -> Void
    ) async throws {
        self.profiles = profiles
        binder = AnchorSlotBinder(profiles: profiles)
        contextPrompt = "家庭成员: " + profiles.map(\.name).joined(separator: "、")
        self.onEvent = onEvent

        #if os(iOS)
        guard await AVAudioApplication.requestRecordPermission() else {
            throw ModelSpeechError.microphoneDenied
        }
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker, .allowBluetoothHFP])
        try session.setActive(true)
        #endif

        do {
            ModelMirror.onQwenProgress = { [weak self] fraction, note in
                self?.emit(ModelFetchUpdate(name: "Qwen3-ASR", fraction: fraction, note: note))
            }
            emit(ModelFetchUpdate(name: "Qwen3-ASR", fraction: 0, note: "检查文件"))
            let qwenDir = try await ModelMirror.qwenDirectory(repo: qwenRepo)
            emit(ModelFetchUpdate(name: "Qwen3-ASR", fraction: nil, note: "加载中"))
            qwen = try await Qwen3ASRModel.fromModelDirectory(qwenDir)
            await ModelMirror.prepareFluidAudio()
            do {
                try await loadFluidModels()
            } catch {
                guard ModelMirror.shouldRetryOnMirror(error) else { throw error }
                ModelMirror.useMirror()
                emit(ModelFetchUpdate(name: "Qwen3-ASR", fraction: nil, note: "镜像"))
                try await loadFluidModels()
            }
        } catch let error as ModelSpeechError {
            throw error
        } catch {
            throw ModelSpeechError.modelsUnavailable(ModelMirror.explain(error))
        }

        if let directory = PersonalLoRA.directory() {
            do {
                personal = try await WhisperModel.fromDirectory(directory)
            } catch {
                throw ModelSpeechError.modelsUnavailable("LoRA")
            }
            engineName += " + grandpa-lora"
        }

        isActive = true
        onEvent(.hello(
            protocolVersion: 1,
            deviceName: ProcessInfo.processInfo.hostName,
            engine: engineName,
            speakers: profiles
        ))
        try audio.start(enableVoiceProcessingAEC: true) { [weak self] samples in
            guard let self, self.isActive, !samples.isEmpty else { return }
            self.lock.lock()
            self.pendingIn.append(contentsOf: samples)
            self.lock.unlock()
        }
        loopTask = Task { [weak self] in
            await self?.runLoop()
        }
    }

    public func stop() async {
        isActive = false
        loopTask?.cancel()
        audio.stop()
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
        #endif
    }

    public func setProfiles(_ profiles: [SpeakerProfile]) {
        self.profiles = profiles
        binder.replaceProfiles(profiles)
        contextPrompt = "家庭成员: " + profiles.map(\.name).joined(separator: "、")
    }

    public func setFetchProgress(_ handler: (@Sendable (ModelFetchUpdate) -> Void)?) {
        progressLock.lock()
        progressHandler = handler
        progressLock.unlock()
    }

    private func emit(_ update: ModelFetchUpdate) {
        progressLock.lock()
        let handler = progressHandler
        progressLock.unlock()
        handler?(update)
    }

    private func loadFluidModels() async throws {
        paraformer = try await ParaformerManager.load(precision: .fp16, progressHandler: fluidProgress("Paraformer"))
        vad = try await VadManager(progressHandler: fluidProgress("Silero"))
        let diarizer = SortformerDiarizer()
        let models = try await SortformerModels.loadFromHuggingFace(
            config: diarizer.config,
            progressHandler: fluidProgress("Sortformer")
        )
        diarizer.initialize(models: models)
        sortformer = diarizer
    }

    private func fluidProgress(_ name: String) -> ProgressHandler {
        return { [weak self] snap in
            let note: String
            switch snap.phase {
            case .listing:
                note = "检查文件"
            case .downloading(let done, let total):
                note = total > 0 ? "\(done)/\(total)" : "下载中"
            case .compiling:
                note = "准备中"
            }
            self?.emit(ModelFetchUpdate(name: name, fraction: snap.fractionCompleted, note: note))
        }
    }

    public func reassignSpeaker(turnId: String, newSpeakerId: String) async {
        lock.lock()
        let track = turnTracks[turnId]
        let audio = utteranceAudio[turnId]
        lock.unlock()
        if let track {
            binder.overrideBinding(trackId: track, speakerId: newSpeakerId)
        }
        guard newSpeakerId == PersonalLoRA.speakerId,
              let audio, audio.count > 1_600,
              let profile = binder.profile(for: newSpeakerId) else { return }
        let started = ContinuousClock.now
        let text = personalText(audio)
        guard !text.isEmpty else { return }
        let elapsed = max(0, Int(started.duration(to: .now) / .milliseconds(1)))
        onEvent?(.captionUpsert(CaptionTurn(
            turnId: turnId,
            seq: turnSerial,
            speakerId: profile.id,
            speakerName: profile.name,
            colorKey: profile.colorKey,
            committedText: text,
            isFinal: true,
            audioChannel: 1,
            latencyMs: elapsed
        )))
    }

    private func runLoop() async {
        while isActive && !Task.isCancelled {
            lock.lock()
            let chunk = pendingIn
            pendingIn.removeAll(keepingCapacity: true)
            lock.unlock()

            if !chunk.isEmpty {
                await separate(chunk)
            }
            try? await Task.sleep(nanoseconds: 80_000_000)
        }
    }

    /// Sortformer returns time ranges per speaker slot. Each slot gets only its own range,
    /// so a second voice is a second line instead of one mixed caption.
    private func separate(_ samples: [Float]) async {
        seenSamples += samples.count
        audioBuffer.append(contentsOf: samples)
        let maxKeep = 16_000 * 20
        if audioBuffer.count > maxKeep {
            audioBuffer.removeFirst(audioBuffer.count - maxKeep)
        }
        let origin = seenSamples - audioBuffer.count
        guard let sortformer else { return }
        do {
            sortformer.addAudio(samples)
            guard let update = try sortformer.process() else { return }
            let segments = (update.finalizedSegments + update.tentativeSegments)
                .filter { $0.endTime > $0.startTime }
            let now = Float(seenSamples) / 16_000
            let speakers = Set(segments.map(\.speakerIndex))
            for speaker in speakers {
                let mine = segments.filter { $0.speakerIndex == speaker }.sorted { $0.startTime < $1.startTime }
                let from = laneFedUntil[speaker] ?? 0
                var ranges: [(Int, Int)] = []
                for segment in mine {
                    let start = max(from, Int(segment.startTime * 16_000))
                    let end = min(seenSamples, Int(segment.endTime * 16_000))
                    guard end > start else { continue }
                    if var last = ranges.last, start <= last.1 {
                        last.1 = max(last.1, end)
                        ranges[ranges.count - 1] = last
                    } else {
                        ranges.append((start, end))
                    }
                }
                var pieces: [Float] = []
                var fedEnd = from
                for range in ranges {
                    let lower = max(0, range.0 - origin)
                    let upper = min(audioBuffer.count, range.1 - origin)
                    guard upper > lower else { continue }
                    pieces.append(contentsOf: audioBuffer[lower..<upper])
                    fedEnd = max(fedEnd, range.1)
                }
                guard !pieces.isEmpty else { continue }
                laneFedUntil[speaker] = fedEnd
                let stream = lane(speaker)
                let latest = mine[mine.count - 1]
                let others = segments.filter {
                    $0.speakerIndex != speaker && $0.endTime > latest.startTime && $0.startTime < latest.endTime
                }
                stream.overlap = !others.isEmpty
                stream.overlapNames = others.map { name(for: $0.speakerIndex) }
                await feed(stream, samples: pieces)
            }
            for speaker in Array(lanes.keys) {
                guard let stream = lanes[speaker], stream.speaking else { continue }
                let latestEnd = segments.filter { $0.speakerIndex == speaker }.map(\.endTime).max() ?? 0
                if now - latestEnd > 0.45 {
                    await closeTurn(stream)
                }
            }
        } catch {
            fail("说话人分离已停止。")
        }
    }

    private func lane(_ speaker: Int) -> Stream {
        if let existing = lanes[speaker] { return existing }
        let created = Stream()
        created.track = speaker
        lanes[speaker] = created
        return created
    }

    private func feed(_ stream: Stream, samples: [Float]) async {
        guard let vad else { return }
        stream.pending.append(contentsOf: samples)
        if stream.state == nil {
            stream.state = await vad.makeStreamState()
        }
        while stream.pending.count >= VadManager.chunkSize {
            let chunk = Array(stream.pending.prefix(VadManager.chunkSize))
            stream.pending.removeFirst(VadManager.chunkSize)
            guard let state = stream.state else { return }
            let result: VadStreamResult
            do {
                result = try await vad.processStreamingChunk(chunk, state: state, returnSeconds: true)
            } catch {
                fail("语音活动检测已停止。")
                return
            }
            stream.state = result.state
            if result.event?.kind == .speechStart, !stream.speaking {
                openTurn(stream)
            }
            if stream.speaking {
                stream.utterance.append(contentsOf: chunk)
                stream.sincePreview += chunk.count
            }
            if result.event?.kind == .speechEnd, stream.speaking {
                await closeTurn(stream)
            } else if stream.utterance.count >= maxUtteranceSamples {
                await closeTurn(stream)
                openTurn(stream)
            } else if stream.speaking, stream.sincePreview >= previewStride {
                await preview(stream)
            }
        }
    }

    private func openTurn(_ stream: Stream) {
        stream.speaking = true
        stream.utterance.removeAll(keepingCapacity: true)
        stream.sincePreview = 0
        stream.stabilizer.reset()
        turnSerial += 1
        stream.overlapNames = stream.overlap ? stream.overlapNames : []
        stream.started = .now
        stream.turnId = "t-\(turnSerial)-\(stream.track)"
        lock.lock()
        turnTracks[stream.turnId] = stream.track
        lock.unlock()
    }

    private func preview(_ stream: Stream) async {
        guard let paraformer else { return }
        stream.sincePreview = 0
        let audio = stream.utterance
        let started = ContinuousClock.now
        let hypothesis: String
        do {
            hypothesis = try await paraformer.transcribe(audio: audio)
        } catch {
            fail("流式识别已停止。")
            return
        }
        let trimmed = hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let update = stream.stabilizer.ingest(hypothesis: trimmed)
        let dotted = update.committed + update.tentative
        guard Self.readablePreview(dotted) else { return }
        emit(stream: stream, committed: "", tentative: dotted, isFinal: false, started: started)
    }

    /// Early Paraformer guesses on a short chunk are often symbols. Keep those off the screen.
    static func readablePreview(_ text: String) -> Bool {
        let chars = Array(text.filter { !$0.isWhitespace })
        guard chars.count >= 2 else { return false }
        var han = 0
        for char in chars {
            let value = char.unicodeScalars.first?.value ?? 0
            let isHan = (0x4E00...0x9FFF).contains(value)
            if isHan {
                han += 1
                continue
            }
            if char.isPunctuation { continue }
            return false
        }
        guard han >= 2 else { return false }
        if let first = chars.first, chars.filter({ $0 == first }).count * 2 > chars.count, chars.count < 6 {
            return false
        }
        return true
    }

    private func closeTurn(_ stream: Stream) async {
        let audio = stream.utterance
        let started = ContinuousClock.now
        stream.speaking = false
        stream.utterance.removeAll(keepingCapacity: true)
        stream.sincePreview = 0
        stream.stabilizer.reset()
        guard audio.count > 1_600 else { return }
        remember(stream.turnId, audio)
        let speakerId = stream.overlap ? nil : binder.speakerId(for: stream.track)
        let text = lockText(audio, speakerId: speakerId)
        guard !text.isEmpty else { return }
        emit(stream: stream, committed: text, tentative: "", isFinal: true, started: started)
    }

    private func lockText(_ audio: [Float], speakerId: String?) -> String {
        if speakerId == PersonalLoRA.speakerId, personal != nil {
            return personalText(audio)
        }
        inferLock.lock()
        defer { inferLock.unlock() }
        guard let qwen else { return "" }
        return qwen.generate(audio: MLXArray(audio), context: contextPrompt, language: "Chinese")
            .text
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func personalText(_ audio: [Float]) -> String {
        inferLock.lock()
        defer { inferLock.unlock() }
        guard let personal else { return "" }
        return personal.generate(
            audio: MLXArray(audio),
            generationParameters: STTGenerateParameters(language: "zh")
        ).text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func remember(_ turnId: String, _ audio: [Float]) {
        lock.lock()
        utteranceAudio[turnId] = audio
        utteranceOrder.removeAll { $0 == turnId }
        utteranceOrder.append(turnId)
        while utteranceOrder.count > 8 {
            utteranceAudio.removeValue(forKey: utteranceOrder.removeFirst())
        }
        lock.unlock()
    }

    private func emit(
        stream: Stream,
        committed: String,
        tentative: String,
        isFinal: Bool,
        started: ContinuousClock.Instant
    ) {
        let profile = binder.resolveSpeaker(
            trackId: stream.track,
            audioChannel: 1,
            durationSeconds: 0,
            isOverlap: stream.overlap,
            embedding: nil
        )
        let names = stream.overlap ? stream.overlapNames : []
        let elapsed = max(0, Int(started.duration(to: .now) / .milliseconds(1)))
        let turn = CaptionTurn(
            turnId: stream.turnId,
            seq: turnSerial,
            speakerId: profile.id,
            speakerName: names.count > 1 ? names.joined(separator: " · ") : profile.name,
            colorKey: profile.colorKey,
            committedText: committed,
            tentativeText: tentative,
            isFinal: isFinal,
            isOverlap: stream.overlap,
            overlapSpeakers: names,
            audioChannel: 1,
            latencyMs: elapsed
        )
        onEvent?(.captionUpsert(turn))
    }

    private func name(for track: Int) -> String {
        binder.resolveSpeaker(
            trackId: track,
            audioChannel: 1,
            durationSeconds: 0,
            isOverlap: true,
            embedding: nil
        ).name
    }

    private func fail(_ text: String) {
        guard isActive else { return }
        isActive = false
        audio.stop()
        let turn = CaptionTurn(
            turnId: "model-stopped",
            seq: 0,
            speakerId: "mingsheng",
            speakerName: "明声",
            colorKey: .spk4,
            committedText: text,
            isFinal: true,
            audioChannel: 1,
            latencyMs: 0
        )
        onEvent?(.captionUpsert(turn))
    }
}

private final class Stream {
    var pending: [Float] = []
    var state: VadStreamState?
    var utterance: [Float] = []
    var speaking = false
    var sincePreview = 0
    var track = 0
    var overlap = false
    var overlapNames: [String] = []
    var started = ContinuousClock.now
    var turnId = ""
    var stabilizer = LocalAgreementStabilizer(agreementWindow: 2)
}
#endif
