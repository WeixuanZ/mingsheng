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
            return "需要允许麦克风。请到「设置 → 隐私与安全性 → 麦克风」里打开明声。"
        case .modelsUnavailable(let detail):
            return "模型没有准备好。\(detail)"
        }
    }
}

/// Optional lapel model. Absent means channel 2 is still Qwen3-ASR, labeled 爷爷.
/// Present means a merged Whisper export (config.json and safetensors), not a raw PEFT folder.
public enum LapelWeights {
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

/// Paraformer draws the unsettled line. Qwen3-ASR locks it.
/// Sortformer names the track. A tap binds that track.
/// Channel 2 is the lapel: always 爷爷, and the merged LoRA when that export is present.
public final class TableSpeechEngine: SpeechEngine, @unchecked Sendable {
    public private(set) var engineName: String

    private let tier: HardwareTier
    private let audio = DualChannelAudioCapture()
    private var binder: AnchorSlotBinder
    private let lock = NSLock()

    private var paraformer: ParaformerManager?
    private var qwen: Qwen3ASRModel?
    private var lapelModel: WhisperModel?
    private var sortformer: SortformerDiarizer?
    private var vad: VadManager?

    private var tableIn: [Float] = []
    private var lapelIn: [Float] = []
    private var table = Stream()
    private var lapel = Stream()
    private var trackId = 0
    private var overlap = false
    private var overlapNames: [String] = []
    private var turnSerial = 0
    private var turnTracks: [String: Int] = [:]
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
                self?.emit(ModelFetchUpdate(name: "听写", fraction: fraction, note: note))
            }
            emit(ModelFetchUpdate(name: "听写", fraction: 0, note: "正在查看文件"))
            let qwenDir = try await ModelMirror.qwenDirectory(repo: qwenRepo)
            emit(ModelFetchUpdate(name: "听写", fraction: nil, note: "正在打开"))
            qwen = try await Qwen3ASRModel.fromModelDirectory(qwenDir)
            await ModelMirror.prepareFluidAudio()
            do {
                try await loadFluidModels()
            } catch {
                guard ModelMirror.shouldRetryOnMirror(error) else { throw error }
                ModelMirror.useMirror()
                emit(ModelFetchUpdate(name: "听写", fraction: nil, note: "官网暂不下，改用镜像"))
                try await loadFluidModels()
            }
        } catch let error as ModelSpeechError {
            throw error
        } catch {
            throw ModelSpeechError.modelsUnavailable(ModelMirror.explain(error))
        }

        if let directory = LapelWeights.directory() {
            do {
                lapelModel = try await WhisperModel.fromDirectory(directory)
            } catch {
                throw ModelSpeechError.modelsUnavailable("领夹上的模型打不开。")
            }
            engineName += " + 领夹 LoRA"
        }

        isActive = true
        onEvent(.hello(
            protocolVersion: 1,
            deviceName: ProcessInfo.processInfo.hostName,
            engine: engineName,
            speakers: profiles
        ))
        try audio.start(enableVoiceProcessingAEC: true) { [weak self] channel, samples in
            guard let self, self.isActive, !samples.isEmpty else { return }
            self.lock.lock()
            if channel == 2 {
                self.lapelIn.append(contentsOf: samples)
            } else {
                self.tableIn.append(contentsOf: samples)
            }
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

    public func setLapelConnected(_ connected: Bool) {
        audio.setLapelConnected(connected)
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
        paraformer = try await ParaformerManager.load(precision: .fp16, progressHandler: fluidProgress("跟着说"))
        vad = try await VadManager(progressHandler: fluidProgress("有没有人说话"))
        let diarizer = SortformerDiarizer()
        let models = try await SortformerModels.loadFromHuggingFace(
            config: diarizer.config,
            progressHandler: fluidProgress("分清是谁")
        )
        diarizer.initialize(models: models)
        sortformer = diarizer
    }

    private func fluidProgress(_ name: String) -> ProgressHandler {
        return { [weak self] snap in
            let note: String
            switch snap.phase {
            case .listing:
                note = "正在查看有哪些文件"
            case .downloading(let done, let total):
                note = total > 0 ? "已完成 \(done) 个，共 \(total) 个" : "正在下载"
            case .compiling:
                note = "第一次打开要准备一下"
            }
            self?.emit(ModelFetchUpdate(name: name, fraction: snap.fractionCompleted, note: note))
        }
    }

    public func reassignSpeaker(turnId: String, newSpeakerId: String) async {
        lock.lock()
        let track = turnTracks[turnId]
        lock.unlock()
        if let track {
            binder.overrideBinding(trackId: track, speakerId: newSpeakerId)
        }
    }

    private func runLoop() async {
        while isActive && !Task.isCancelled {
            lock.lock()
            let tableChunk = tableIn
            let lapelChunk = lapelIn
            tableIn.removeAll(keepingCapacity: true)
            lapelIn.removeAll(keepingCapacity: true)
            lock.unlock()

            if !tableChunk.isEmpty {
                await diarize(tableChunk)
                await feed(table, samples: tableChunk, channel: 1)
            }
            if !lapelChunk.isEmpty {
                await feed(lapel, samples: lapelChunk, channel: 2)
            }
            try? await Task.sleep(nanoseconds: 80_000_000)
        }
    }

    private func diarize(_ samples: [Float]) async {
        guard let sortformer else { return }
        sortformer.addAudio(samples)
        do {
            guard let update = try sortformer.process() else { return }
            let current = update.tentativeSegments.max(by: { $0.endTime < $1.endTime })
                ?? update.finalizedSegments.max(by: { $0.endTime < $1.endTime })
            guard let latest = current else {
                setOverlap(false, names: [])
                return
            }
            trackId = latest.speakerIndex
            let segments = update.finalizedSegments + update.tentativeSegments
            let others = segments.filter { $0.speakerIndex != latest.speakerIndex && $0.endTime > latest.startTime }
            var names: [String] = [name(for: latest.speakerIndex)]
            for speaker in others {
                let label = name(for: speaker.speakerIndex)
                if !names.contains(label) { names.append(label) }
            }
            setOverlap(!others.isEmpty, names: names)
        } catch {
            fail("说话人分离停了。\(error.localizedDescription)")
        }
    }

    private func feed(_ stream: Stream, samples: [Float], channel: Int) async {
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
                fail("语音活动检测停了。\(error.localizedDescription)")
                return
            }
            stream.state = result.state
            if result.event?.kind == .speechStart, !stream.speaking {
                openTurn(stream, channel: channel)
            }
            if stream.speaking {
                stream.utterance.append(contentsOf: chunk)
                stream.sincePreview += chunk.count
            }
            if result.event?.kind == .speechEnd, stream.speaking {
                await closeTurn(stream, channel: channel)
            } else if stream.utterance.count >= maxUtteranceSamples {
                await closeTurn(stream, channel: channel)
                openTurn(stream, channel: channel)
            } else if stream.speaking, stream.sincePreview >= previewStride {
                await preview(stream, channel: channel)
            }
        }
    }

    private func openTurn(_ stream: Stream, channel: Int) {
        stream.speaking = true
        stream.utterance.removeAll(keepingCapacity: true)
        stream.sincePreview = 0
        stream.stabilizer.reset()
        turnSerial += 1
        stream.track = channel == 2 ? 0 : trackId
        stream.overlap = channel == 1 && overlap
        stream.overlapNames = stream.overlap ? overlapNames : []
        stream.started = .now
        stream.turnId = "t-\(turnSerial)-\(channel)-\(stream.track)"
        if channel == 1 {
            lock.lock()
            turnTracks[stream.turnId] = stream.track
            lock.unlock()
        }
    }

    private func preview(_ stream: Stream, channel: Int) async {
        guard let paraformer else { return }
        stream.sincePreview = 0
        let audio = stream.utterance
        let started = ContinuousClock.now
        let hypothesis: String
        do {
            hypothesis = try await paraformer.transcribe(audio: audio)
        } catch {
            fail("Paraformer 停了。\(error.localizedDescription)")
            return
        }
        let trimmed = hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let update = stream.stabilizer.ingest(hypothesis: trimmed)
        let dotted = update.committed + update.tentative
        emit(stream: stream, channel: channel, committed: "", tentative: dotted, isFinal: false, started: started)
    }

    private func closeTurn(_ stream: Stream, channel: Int) async {
        let audio = stream.utterance
        let started = ContinuousClock.now
        stream.speaking = false
        stream.utterance.removeAll(keepingCapacity: true)
        stream.sincePreview = 0
        stream.stabilizer.reset()
        guard audio.count > 1_600 else { return }
        let text = lockText(audio, channel: channel)
        guard !text.isEmpty else { return }
        emit(stream: stream, channel: channel, committed: text, tentative: "", isFinal: true, started: started)
    }

    private func lockText(_ audio: [Float], channel: Int) -> String {
        let mx = MLXArray(audio)
        if channel == 2, let lapelModel {
            return lapelModel.generate(
                audio: mx,
                generationParameters: STTGenerateParameters(language: "zh")
            ).text.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard let qwen else { return "" }
        return qwen.generate(audio: mx, context: contextPrompt, language: "Chinese")
            .text
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func emit(
        stream: Stream,
        channel: Int,
        committed: String,
        tentative: String,
        isFinal: Bool,
        started: ContinuousClock.Instant
    ) {
        let profile = binder.resolveSpeaker(
            trackId: stream.track,
            audioChannel: channel,
            durationSeconds: 0,
            isOverlap: channel == 1 && stream.overlap,
            embedding: nil
        )
        let names = channel == 1 && stream.overlap ? stream.overlapNames : []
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
            isOverlap: channel == 1 && stream.overlap,
            overlapSpeakers: names,
            audioChannel: channel,
            latencyMs: elapsed
        )
        onEvent?(.captionUpsert(turn))
    }

    private func setOverlap(_ active: Bool, names: [String]) {
        overlap = active
        overlapNames = active ? names : []
        if table.speaking {
            table.overlap = overlap
            table.overlapNames = overlapNames
        }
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
