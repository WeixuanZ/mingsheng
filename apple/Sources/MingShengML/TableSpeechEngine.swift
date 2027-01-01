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

/// A merged Whisper export for one person. The folder name is what you attach to that person.
/// Look in Documents/loras/<name>, and also Documents/grandpa-lora from an older install.
public enum PersonalModels {
    public struct Folder: Identifiable, Sendable, Equatable {
        public var id: String { name }
        public var name: String
        public var url: URL
    }

    public static func folders() -> [Folder] {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return []
        }
        var found: [Folder] = []
        let root = docs.appendingPathComponent("loras", isDirectory: true)
        if let names = try? FileManager.default.contentsOfDirectory(atPath: root.path) {
            for name in names.sorted() {
                let url = root.appendingPathComponent(name, isDirectory: true)
                if FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) {
                    found.append(Folder(name: name, url: url))
                }
            }
        }
        let legacy = docs.appendingPathComponent("grandpa-lora", isDirectory: true)
        if FileManager.default.fileExists(atPath: legacy.appendingPathComponent("config.json").path),
           !found.contains(where: { $0.name == "grandpa-lora" }) {
            found.append(Folder(name: "grandpa-lora", url: legacy))
        }
        return found
    }

    public static func url(named name: String) -> URL? {
        folders().first { $0.name == name }?.url
    }
}

/// Redesigned multi-lane on-device speech pipeline with Stereo Spatial Side-Channel:
/// 1. Stereo 16 kHz capture (iPhone L/R mic array with automatic mono fallback) + 80 Hz HPF + 512 ms pre-roll.
/// 2. Silero VAD streaming endpointing (768 ms natural-pause tolerance, 8 s soft split, 12 s valley-split carry-over)
///    + Sortformer diarization timeline on exact sample clock.
/// 3. Non-blocking Paraformer live preview lane (trailing 8 s window, never freezes on revisions).
/// 4. Bounded FIFO finalization worker (max 4 queued turns) driving Qwen3-ASR / personal Whisper on a dedicated
///    serial MLX DispatchQueue, fused with CAM++ voiceprints + stereo ILD/ITD spatial seat tracking,
///    non-blocking MossFormer2 overlap separation with spatial+voiceprint 2x2 optimal assignment & crossfade stitching,
///    chronological piece emission, and intra-/cross-turn duplicate suppression.
public final class TableSpeechEngine: SpeechEngine, @unchecked Sendable {
    public private(set) var engineName: String

    private let tier: HardwareTier
    private let audio = MicrophoneCapture()
    private var binder: AnchorSlotBinder
    private let lock = NSLock()
    /// Dedicated serial queue for MLX GPU inference so cooperative threads are never blocked.
    private let mlxQueue = DispatchQueue(label: "com.mingsheng.mlx", qos: .userInitiated)

    private var paraformer: ParaformerManager?
    private var qwen: Qwen3ASRModel?
    private var personalModels: [String: WhisperModel] = [:]
    private var sortformer: SortformerDiarizer?
    private var vad: VadManager?
    private var embedder: CampPlusEmbedder?
    private let separator = OverlapSeparator()

    // Audio & VAD state (owned exclusively by runLoop)
    private var pendingIn: [Float] = []
    private var pendingLeft: [Float] = []
    private var pendingRight: [Float] = []
    private var mix = Stream()
    private var preRoll: [Float] = []
    private var preRollLeft: [Float] = []
    private var preRollRight: [Float] = []
    private var noiseFloor: Float = 0.008
    private var hpMono = HighPassFilter()
    private var hpLeft = HighPassFilter()
    private var hpRight = HighPassFilter()
    private var sortformerHeld = 0
    private var catchUpUntil = 0
    private var nextSample = 0
    private var isStereoActive = false

    // Shared synchronized state (protected by `lock`)
    private var spans: [SpeechSpan] = []
    private var trackVoice: [Int: [Float]] = [:]
    private var trackSpatial: [Int: SpatialCue] = [:]
    private var trackAlias: [Int: Int] = [:]
    private var pendingJobs: [PendingTurn] = []
    private var activeJobSeconds: Double = 0
    private var jobWakeup: CheckedContinuation<Void, Never>?
    private var previewBusy = false
    private var closedTurns: [String] = []
    private var lastReportedLag = -1.0
    private var turnSerial = 0
    private var turnTracks: [String: Int] = [:]
    private var turnDecoder: [String: String] = [:]
    private var utteranceAudio: [String: [Float]] = [:]
    private var utteranceOrder: [String] = []
    private var isActive = false
    private var recentContext = ""
    private var recentContextAt: ContinuousClock.Instant?
    private var lastFinalText = ""
    private var lastFinalSpeaker = -1
    private var lastFinalAt: ContinuousClock.Instant?

    private var loopTask: Task<Void, Never>?
    private var workerTask: Task<Void, Never>?
    private var onEvent: (@Sendable (CompanionMessage) -> Void)?
    private var profiles: [SpeakerProfile] = []
    private let progressLock = NSLock()
    private var progressHandler: (@Sendable (ModelFetchUpdate) -> Void)?

    // Pipeline tuning constants (16 kHz mono / stereo)
    private let preRollSamples = 8_192            // 512 ms pre-roll so soft initial syllables are never clipped
    private let minUtteranceSamples = 3_200       // 200 ms minimum turn duration
    private let silenceCloseSamples = 12_288      // 768 ms trailing silence preserves mid-sentence breathing pauses
    private let keepTailSamples = 4_096           // 256 ms tail pad preserves soft sentence-final particles
    private let softSplitSamples = 16_000 * 8     // 8.0 s natural-pause split target
    private let maxUtteranceSamples = 16_000 * 12 // 12.0 s valley-split cap (Qwen3-ASR handles full sentences cleanly)
    private let paraformerWindowSamples = 16_000 * 8 // Paraformer frame budget cap (trailing 8 s)
    private let previewStrideFast = 5_600         // 350 ms preview cadence during first 4 seconds
    private let previewStrideMid = 9_600          // 600 ms preview cadence for 4–8 seconds
    private let previewStrideSlow = 14_400        // 900 ms preview cadence beyond 8 seconds
    private let maxQueuedJobs = 4                 // Bounded backpressure cap prevents lockup spirals

    public init(tier: HardwareTier = .detectCurrent()) {
        self.tier = tier
        self.binder = AnchorSlotBinder(profiles: [])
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
        self.binder = AnchorSlotBinder(profiles: profiles, minAnchorSeconds: 1.0, similarityThreshold: 0.58)
        self.onEvent = onEvent
        resetSessionState()

        #if os(iOS)
        guard await AVAudioApplication.requestRecordPermission() else {
            throw ModelSpeechError.microphoneDenied
        }
        try Self.configureTableAudioSession(AVAudioSession.sharedInstance())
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
                guard ModelRegistry.baseURL != ModelMirror.mirror else { throw error }
                ModelMirror.useMirror()
                emit(ModelFetchUpdate(name: "Qwen3-ASR", fraction: nil, note: "镜像"))
                try await loadFluidModels()
            }
        } catch let error as ModelSpeechError {
            throw error
        } catch {
            throw ModelSpeechError.modelsUnavailable(ModelMirror.explain(error))
        }

        lock.lock()
        isActive = true
        lock.unlock()

        onEvent(.hello(
            protocolVersion: 1,
            deviceName: ProcessInfo.processInfo.hostName,
            engine: engineName,
            speakers: profiles
        ))
        onEvent(.sessionControl(action: "pace 0.0"))

        isStereoActive = try audio.startStereo(enableVoiceProcessingAEC: false) { [weak self] mono, left, right in
            guard let self, !mono.isEmpty else { return }
            self.lock.lock()
            if self.isActive {
                self.pendingIn.append(contentsOf: mono)
                if !left.isEmpty && left.count == mono.count && right.count == mono.count {
                    self.pendingLeft.append(contentsOf: left)
                    self.pendingRight.append(contentsOf: right)
                }
                // Hard ring guard: never accumulate > 10 seconds of unprocessed mic audio.
                let limit = 16_000 * 10
                if self.pendingIn.count > limit {
                    let drop = self.pendingIn.count - 16_000 * 4
                    self.pendingIn.removeFirst(drop)
                    if self.pendingLeft.count >= drop { self.pendingLeft.removeFirst(drop) }
                    if self.pendingRight.count >= drop { self.pendingRight.removeFirst(drop) }
                }
            }
            self.lock.unlock()
        }

        workerTask = Task { [weak self] in
            await self?.finalizationLoop()
        }
        loopTask = Task { [weak self] in
            await self?.runLoop()
        }
    }

    public func stop() async {
        lock.lock()
        isActive = false
        let wakeup = jobWakeup
        jobWakeup = nil
        pendingJobs.removeAll()
        pendingIn.removeAll()
        pendingLeft.removeAll()
        pendingRight.removeAll()
        activeJobSeconds = 0
        previewBusy = false
        lock.unlock()

        wakeup?.resume()
        loopTask?.cancel()
        workerTask?.cancel()
        loopTask = nil
        workerTask = nil
        audio.stop()
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
        #endif
    }

    private func resetSessionState() {
        mix = Stream()
        preRoll.removeAll(keepingCapacity: true)
        preRollLeft.removeAll(keepingCapacity: true)
        preRollRight.removeAll(keepingCapacity: true)
        noiseFloor = 0.008
        hpMono = HighPassFilter()
        hpLeft = HighPassFilter()
        hpRight = HighPassFilter()
        sortformerHeld = 0
        catchUpUntil = 0
        nextSample = 0
        isStereoActive = false

        lock.lock()
        pendingIn.removeAll(keepingCapacity: true)
        pendingLeft.removeAll(keepingCapacity: true)
        pendingRight.removeAll(keepingCapacity: true)
        spans.removeAll(keepingCapacity: true)
        trackVoice.removeAll(keepingCapacity: true)
        trackSpatial.removeAll(keepingCapacity: true)
        trackAlias.removeAll(keepingCapacity: true)
        pendingJobs.removeAll(keepingCapacity: true)
        activeJobSeconds = 0
        previewBusy = false
        closedTurns.removeAll(keepingCapacity: true)
        lastReportedLag = -1.0
        turnTracks.removeAll(keepingCapacity: true)
        turnDecoder.removeAll(keepingCapacity: true)
        utteranceAudio.removeAll(keepingCapacity: true)
        utteranceOrder.removeAll(keepingCapacity: true)
        recentContext = ""
        recentContextAt = nil
        lastFinalText = ""
        lastFinalSpeaker = -1
        lastFinalAt = nil
        lock.unlock()
    }

    public func setProfiles(_ profiles: [SpeakerProfile]) {
        lock.lock()
        self.profiles = profiles
        binder.replaceProfiles(profiles)
        lock.unlock()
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
        vad = try await VadManager(
            config: VadConfig(defaultThreshold: 0.45),
            progressHandler: fluidProgress("Silero")
        )
        let diarizer = SortformerDiarizer(config: .balancedV2_1)
        let models = try await SortformerModels.loadFromHuggingFace(
            config: diarizer.config,
            progressHandler: fluidProgress("Sortformer")
        )
        diarizer.initialize(models: models)
        sortformer = diarizer
        if embedder == nil {
            embedder = try? await CampPlusEmbedder.load(progressHandler: fluidProgress("CAM++"))
        }
        let separator = self.separator
        Task { [weak self] in
            await separator.prepare { fraction, note in
                self?.emit(ModelFetchUpdate(name: "MossFormer2", fraction: fraction, note: note))
            }
        }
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
        let previous = turnDecoder[turnId] ?? "qwen"
        if let track {
            binder.overrideBinding(trackId: track, speakerId: newSpeakerId)
        }
        let profile = binder.profile(for: newSpeakerId)
        lock.unlock()

        guard let profile else { return }
        if let audio, audio.count >= 8_000, let embedder,
           let vector = try? await embedder.embed(audio: Self.voiceSample(audio)) {
            lock.lock()
            binder.enroll(profileId: newSpeakerId, embedding: vector)
            binder.freeze(profileId: newSpeakerId)
            if let track {
                trackVoice[canonicalLocked(track)] = AnchorSlotBinder.l2Normalize(vector)
            }
            lock.unlock()
        }

        let folder = profile.loraFolder
        let next = folder ?? "qwen"
        guard next != previous, let audio, audio.count >= 6_400 else { return }
        let started = ContinuousClock.now
        let text = await lockText(Self.forRecognition(audio, floor: noiseFloor), speakerId: folder == nil ? nil : newSpeakerId)
        guard CaptionTextGuard.isReadableFinal(text.text) else { return }

        lock.lock()
        turnDecoder[turnId] = text.decoder
        let seq = turnSerial
        lock.unlock()

        let elapsed = max(0, Int(started.duration(to: .now) / .milliseconds(1)))
        onEvent?(.captionUpsert(CaptionTurn(
            turnId: turnId,
            seq: seq,
            speakerId: profile.id,
            speakerName: profile.name,
            colorKey: profile.colorKey,
            committedText: text.text,
            isFinal: true,
            audioChannel: 1,
            latencyMs: elapsed
        )))
    }

    public func voiceprint(for speakerId: String) -> [Float]? {
        lock.lock()
        defer { lock.unlock() }
        return binder.profile(for: speakerId)?.embedding
    }

    private func isEngineActive() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return isActive
    }

    private func runLoop() async {
        while isEngineActive() && !Task.isCancelled {
            lock.lock()
            let monoChunk = pendingIn
            let leftChunk = pendingLeft
            let rightChunk = pendingRight
            pendingIn.removeAll(keepingCapacity: true)
            pendingLeft.removeAll(keepingCapacity: true)
            pendingRight.removeAll(keepingCapacity: true)
            lock.unlock()

            if !monoChunk.isEmpty {
                let hasStereo = leftChunk.count == monoChunk.count && rightChunk.count == monoChunk.count
                await ingest(
                    mono: monoChunk,
                    left: hasStereo ? leftChunk : [],
                    right: hasStereo ? rightChunk : []
                )
            }
            reportLag()
            let sleepNs: UInt64 = mix.speaking ? 40_000_000 : 80_000_000
            try? await Task.sleep(nanoseconds: sleepNs)
        }
    }

    private func popNextJob() -> PendingTurn? {
        lock.lock()
        defer { lock.unlock() }
        guard !pendingJobs.isEmpty else { return nil }
        let job = pendingJobs.removeFirst()
        activeJobSeconds = Double(job.audio.count) / 16_000
        return job
    }

    private func finalizationLoop() async {
        while isEngineActive() && !Task.isCancelled {
            if let job = popNextJob() {
                await closeTurn(job)
                lock.lock()
                activeJobSeconds = 0
                lock.unlock()
                reportLag()
                continue
            }

            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                lock.lock()
                if !pendingJobs.isEmpty || !isActive {
                    lock.unlock()
                    continuation.resume()
                } else {
                    jobWakeup = continuation
                    lock.unlock()
                }
            }
        }
    }

    #if os(iOS)
    /// Prefers stereo built-in mic capture (2 spaced mics for spatial ILD/ITD cues + mono sum for ASR).
    /// Falls back cleanly to `.measurement` + `.omnidirectional` mono on devices without stereo mic support.
    private static func configureTableAudioSession(_ session: AVAudioSession) throws {
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
        try? session.setPreferredSampleRate(48_000)
        try? session.setPreferredIOBufferDuration(0.02)
        try session.setActive(true)

        if enableStereoBuiltInMic(session), session.inputNumberOfChannels >= 2 {
            return
        }

        // Stereo unavailable on this device/route -> use raw measurement omnidirectional mono.
        if (try? session.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker])) == nil,
           (try? session.setCategory(.playAndRecord, mode: .measurement, options: [])) == nil {
            try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
        }
        try? session.setPreferredSampleRate(48_000)
        try? session.setPreferredIOBufferDuration(0.02)
        try session.setActive(true)
        hearTheWholeTableOmni(session)
    }

    private static func enableStereoBuiltInMic(_ session: AVAudioSession) -> Bool {
        guard let mic = session.availableInputs?.first(where: { $0.portType == .builtInMic }) else {
            return false
        }
        let stereoSources = (mic.dataSources ?? []).filter {
            $0.supportedPolarPatterns?.contains(.stereo) == true
        }
        guard let chosen = stereoSources.first(where: { $0.orientation == .front })
            ?? stereoSources.first(where: { $0.orientation == .back })
            ?? stereoSources.first else {
            return false
        }
        do {
            try chosen.setPreferredPolarPattern(.stereo)
            try mic.setPreferredDataSource(chosen)
            try session.setPreferredInput(mic)
            // Lock stereo orientation to portrait so rotating the display does not flip Left/Right seat tracking.
            try? session.setPreferredInputOrientation(.portrait)
            try? session.setPreferredInputNumberOfChannels(2)
            return true
        } catch {
            return false
        }
    }

    /// Fallback omnidirectional setup when stereo is unavailable.
    private static func hearTheWholeTableOmni(_ session: AVAudioSession) {
        guard let mic = session.availableInputs?.first(where: { $0.portType == .builtInMic }) else { return }
        let source = mic.dataSources?.first {
            $0.supportedPolarPatterns?.contains(.omnidirectional) == true
        } ?? mic.selectedDataSource
        if let source, source.supportedPolarPatterns?.contains(.omnidirectional) == true {
            try? source.setPreferredPolarPattern(.omnidirectional)
            try? mic.setPreferredDataSource(source)
        }
        try? session.setPreferredInput(mic)
    }
    #endif

    private func ingest(mono: [Float], left: [Float], right: [Float]) async {
        let heard = hpMono.process(mono)
        let heardL = left.isEmpty ? [] : hpLeft.process(left)
        let heardR = right.isEmpty ? [] : hpRight.process(right)
        guard !heard.isEmpty else { return }
        let active = mix.speaking || Self.isForeground(heard, floor: noiseFloor) || nextSample < catchUpUntil
        noteSpeakers(heard, run: active)
        await feed(mix, samples: heard, left: heardL, right: heardR)
    }

    private func observeRoomNoise(_ samples: [Float], vadProbability: Float) {
        guard !mix.speaking && vadProbability < 0.25 else { return }
        let level = AudioMath.rms(samples)
        if level < noiseFloor {
            noiseFloor = 0.80 * noiseFloor + 0.20 * level
        } else if level < noiseFloor * 2.2 {
            noiseFloor = 0.97 * noiseFloor + 0.03 * level
        }
        noiseFloor = min(max(noiseFloor, 0.001), 0.04)
    }

    static func isForeground(_ samples: [Float], floor: Float) -> Bool {
        AudioMath.rms(samples) >= max(floor * 1.5, 0.003)
    }

    static func rms(_ samples: [Float]) -> Float {
        AudioMath.rms(samples)
    }

    private func reportLag() {
        lock.lock()
        let pendingAudio = pendingIn.count
        let queuedSeconds = pendingJobs.reduce(0.0) { $0 + Double($1.audio.count) / 16_000 }
        let active = activeJobSeconds
        let previousLag = lastReportedLag
        lock.unlock()

        let behind = Double(pendingAudio) / 16_000 + queuedSeconds + active
        let shown = behind >= 1.2 ? behind : 0
        let previous = previousLag >= 1.2 ? previousLag : 0
        guard abs(shown - previous) >= 0.8 || (shown >= 1.2) != (previous >= 1.2) || previousLag < 0 else { return }

        lock.lock()
        lastReportedLag = behind
        lock.unlock()
        onEvent?(.sessionControl(action: String(format: "pace %.1f", shown)))
    }

    private func noteSpeakers(_ samples: [Float], run: Bool) {
        guard let sortformer else { return }
        do {
            sortformer.addAudio(samples)
            sortformerHeld += samples.count
            guard run || sortformerHeld >= 8_000 else { return }
            sortformerHeld = 0
            guard let update = try sortformer.process() else { return }
            let keepAfter = nextSample - 16_000 * 35
            lock.lock()
            spans.removeAll { $0.tentative }
            for segment in update.finalizedSegments {
                addSpanLocked(segment, tentative: false)
            }
            for segment in update.tentativeSegments {
                addSpanLocked(segment, tentative: true)
            }
            spans.removeAll { $0.end < keepAfter }
            lock.unlock()
        } catch {
            return
        }
    }

    private func addSpanLocked(_ segment: DiarizerSegment, tentative: Bool) {
        let start = Int((segment.startTime * 16_000).rounded(.down))
        let end = Int((segment.endTime * 16_000).rounded(.up))
        guard end > start else { return }
        if !tentative,
           let index = spans.lastIndex(where: {
               !$0.tentative && $0.speaker == segment.speakerIndex && start <= $0.end + 1_600
           }) {
            spans[index].start = min(spans[index].start, start)
            spans[index].end = max(spans[index].end, end)
            return
        }
        spans.append(SpeechSpan(speaker: segment.speakerIndex, start: start, end: end, tentative: tentative))
    }

    private func feed(_ stream: Stream, samples: [Float], left: [Float], right: [Float]) async {
        guard let vad else { return }
        let start = nextSample
        nextSample += samples.count
        stream.pending.append(contentsOf: samples)
        let stereoChunkValid = left.count == samples.count && right.count == samples.count && !left.isEmpty
        if stereoChunkValid {
            stream.pendingLeft.append(contentsOf: left)
            stream.pendingRight.append(contentsOf: right)
        } else {
            stream.pendingLeft.removeAll(keepingCapacity: true)
            stream.pendingRight.removeAll(keepingCapacity: true)
        }

        var cursor = start - (stream.pending.count - samples.count)
        if stream.state == nil {
            stream.state = await vad.makeStreamState()
        }

        while stream.pending.count >= VadManager.chunkSize {
            let chunk = Array(stream.pending.prefix(VadManager.chunkSize))
            stream.pending.removeFirst(VadManager.chunkSize)

            let chunkL: [Float]
            let chunkR: [Float]
            if stream.pendingLeft.count >= VadManager.chunkSize && stream.pendingRight.count >= VadManager.chunkSize {
                chunkL = Array(stream.pendingLeft.prefix(VadManager.chunkSize))
                chunkR = Array(stream.pendingRight.prefix(VadManager.chunkSize))
                stream.pendingLeft.removeFirst(VadManager.chunkSize)
                stream.pendingRight.removeFirst(VadManager.chunkSize)
            } else {
                chunkL = []
                chunkR = []
            }

            let chunkStart = cursor
            cursor += chunk.count

            guard let state = stream.state else { return }
            let result: VadStreamResult
            do {
                result = try await vad.processStreamingChunk(chunk, state: state, returnSeconds: true)
            } catch {
                fail("语音活动检测已停止。")
                return
            }
            stream.state = result.state
            observeRoomNoise(chunk, vadProbability: result.probability)

            let hasVoiceEnergy = Self.isForeground(chunk, floor: noiseFloor)
            if result.event?.kind == .speechStart {
                stream.vadOpen = true
            }
            if result.event?.kind == .speechEnd {
                stream.vadOpen = false
            }

            let speechStartTriggered = !stream.speaking
                && hasVoiceEnergy
                && (stream.vadOpen || result.probability >= 0.50)

            if speechStartTriggered {
                let lead = Array(preRoll.suffix(preRollSamples))
                let hasPreStereo = preRollLeft.count >= lead.count && preRollRight.count >= lead.count && !chunkL.isEmpty
                let leadL = hasPreStereo ? Array(preRollLeft.suffix(lead.count)) : []
                let leadR = hasPreStereo ? Array(preRollRight.suffix(lead.count)) : []
                openTurn(
                    stream,
                    preRoll: lead,
                    preRollLeft: leadL,
                    preRollRight: leadR,
                    sampleOrigin: max(0, chunkStart - lead.count)
                )
                stream.silenceSamples = 0
            }

            if stream.speaking {
                // Always append contiguous PCM during speech so syllables are never chopped
                // and sampleOrigin + index stays 100% locked to Sortformer's wall-clock timeline.
                stream.utterance.append(contentsOf: chunk)
                if !chunkL.isEmpty && stream.left.count + chunkL.count == stream.utterance.count {
                    stream.left.append(contentsOf: chunkL)
                    stream.right.append(contentsOf: chunkR)
                } else if !stream.left.isEmpty {
                    stream.left.removeAll(keepingCapacity: true)
                    stream.right.removeAll(keepingCapacity: true)
                }
                stream.sincePreview += chunk.count

                if result.probability >= 0.30 || (result.probability >= 0.20 && hasVoiceEnergy) {
                    stream.silenceSamples = 0
                } else {
                    stream.silenceSamples += chunk.count
                }

                let endByVad = !stream.vadOpen && stream.silenceSamples >= (hasVoiceEnergy ? 8_192 : VadManager.chunkSize)
                let endBySilence = stream.silenceSamples >= silenceCloseSamples
                let endBySoftPause = stream.utterance.count >= softSplitSamples
                    && result.probability < 0.38
                    && stream.silenceSamples >= VadManager.chunkSize
                let endByMaxLength = stream.utterance.count >= maxUtteranceSamples

                if endByVad || endBySilence || endBySoftPause {
                    scheduleClose(stream)
                } else if endByMaxLength {
                    let splitAt = AudioMath.findSplitValley(in: stream.utterance, searchLast: 24_000)
                    let head = Array(stream.utterance.prefix(splitAt))
                    let carry = Array(stream.utterance.dropFirst(splitAt))
                    let hasStereoUtterance = stream.left.count == stream.utterance.count && stream.right.count == stream.utterance.count
                    let headL = hasStereoUtterance ? Array(stream.left.prefix(splitAt)) : []
                    let headR = hasStereoUtterance ? Array(stream.right.prefix(splitAt)) : []
                    let carryL = hasStereoUtterance ? Array(stream.left.dropFirst(splitAt)) : []
                    let carryR = hasStereoUtterance ? Array(stream.right.dropFirst(splitAt)) : []
                    let nextOrigin = stream.sampleOrigin + splitAt

                    scheduleClose(
                        stream,
                        overrideAudio: head,
                        overrideLeft: headL,
                        overrideRight: headR,
                        trimSilence: false
                    )
                    if stream.vadOpen || hasVoiceEnergy || !carry.isEmpty {
                        openTurn(
                            stream,
                            preRoll: carry,
                            preRollLeft: carryL,
                            preRollRight: carryR,
                            sampleOrigin: nextOrigin
                        )
                        stream.silenceSamples = 0
                    }
                } else if shouldLaunchPreview(stream) {
                    launchPreview(from: stream)
                }
            }

            // Maintain rolling 512 ms pre-roll buffers for the next utterance start.
            preRoll.append(contentsOf: chunk)
            if preRoll.count > preRollSamples * 2 {
                preRoll.removeFirst(preRoll.count - preRollSamples)
            }
            if !chunkL.isEmpty {
                preRollLeft.append(contentsOf: chunkL)
                preRollRight.append(contentsOf: chunkR)
                if preRollLeft.count > preRollSamples * 2 {
                    preRollLeft.removeFirst(preRollLeft.count - preRollSamples)
                }
                if preRollRight.count > preRollSamples * 2 {
                    preRollRight.removeFirst(preRollRight.count - preRollSamples)
                }
            } else {
                preRollLeft.removeAll(keepingCapacity: true)
                preRollRight.removeAll(keepingCapacity: true)
            }
        }
    }

    private func openTurn(
        _ stream: Stream,
        preRoll: [Float],
        preRollLeft: [Float],
        preRollRight: [Float],
        sampleOrigin: Int
    ) {
        stream.speaking = true
        stream.utterance.removeAll(keepingCapacity: true)
        stream.utterance.append(contentsOf: preRoll)
        stream.left.removeAll(keepingCapacity: true)
        stream.right.removeAll(keepingCapacity: true)
        if preRollLeft.count == preRoll.count && preRollRight.count == preRoll.count {
            stream.left.append(contentsOf: preRollLeft)
            stream.right.append(contentsOf: preRollRight)
        }
        stream.sincePreview = 0
        stream.silenceSamples = 0
        stream.sampleOrigin = sampleOrigin
        stream.overlap = false
        stream.overlapNames = []
        stream.started = .now

        let label = resolveLiveLabel(origin: sampleOrigin, end: sampleOrigin + max(preRoll.count, 1), fallback: stream.track)
        stream.track = label.track

        lock.lock()
        turnSerial += 1
        let serial = turnSerial
        let turnId = "t-\(serial)-\(stream.track)"
        turnTracks[turnId] = stream.track
        lock.unlock()

        stream.turnId = turnId
        emitLine(
            turnId: turnId,
            track: stream.track,
            overlap: false,
            names: [],
            committed: "",
            tentative: "…",
            isFinal: false,
            started: stream.started
        )
    }

    private func scheduleClose(
        _ stream: Stream,
        overrideAudio: [Float]? = nil,
        overrideLeft: [Float]? = nil,
        overrideRight: [Float]? = nil,
        trimSilence: Bool = true
    ) {
        var audio = overrideAudio ?? stream.utterance
        var left = overrideLeft ?? stream.left
        var right = overrideRight ?? stream.right
        let hasStereo = left.count == audio.count && right.count == audio.count && !left.isEmpty
        if !hasStereo {
            left = []
            right = []
        }

        if trimSilence,
           stream.silenceSamples > keepTailSamples,
           audio.count > (stream.silenceSamples - keepTailSamples) + minUtteranceSamples {
            let cut = stream.silenceSamples - keepTailSamples
            audio.removeLast(cut)
            if hasStereo {
                left.removeLast(cut)
                right.removeLast(cut)
            }
        }

        let job = PendingTurn(
            audio: audio,
            left: left,
            right: right,
            origin: stream.sampleOrigin,
            turnId: stream.turnId,
            fallbackTrack: stream.track
        )

        stream.speaking = false
        stream.utterance.removeAll(keepingCapacity: true)
        stream.left.removeAll(keepingCapacity: true)
        stream.right.removeAll(keepingCapacity: true)
        stream.sincePreview = 0
        stream.silenceSamples = 0
        stream.overlap = false
        stream.overlapNames = []
        catchUpUntil = nextSample + 16_000

        guard job.audio.count >= minUtteranceSamples else {
            emitLine(
                turnId: job.turnId,
                track: canonical(job.fallbackTrack),
                overlap: false,
                names: [],
                committed: "",
                tentative: "",
                isFinal: true,
                started: .now
            )
            return
        }

        var droppedTurns: [PendingTurn] = []
        lock.lock()
        while pendingJobs.count >= maxQueuedJobs {
            droppedTurns.append(pendingJobs.removeFirst())
        }
        pendingJobs.append(job)
        let wakeup = jobWakeup
        jobWakeup = nil
        lock.unlock()

        for dropped in droppedTurns {
            emitLine(
                turnId: dropped.turnId,
                track: canonical(dropped.fallbackTrack),
                overlap: false,
                names: [],
                committed: "",
                tentative: "",
                isFinal: true,
                started: .now
            )
        }
        wakeup?.resume()
        reportLag()
    }

    private func shouldLaunchPreview(_ stream: Stream) -> Bool {
        guard stream.utterance.count >= 6_400 else { return false }
        let stride: Int
        if stream.utterance.count <= 16_000 * 4 {
            stride = previewStrideFast
        } else if stream.utterance.count <= 16_000 * 8 {
            stride = previewStrideMid
        } else {
            stride = previewStrideSlow
        }
        guard stream.sincePreview >= stride else { return false }
        lock.lock()
        let busy = previewBusy
        let backlog = pendingJobs.count
        lock.unlock()
        return !busy && backlog <= 1
    }

    private func launchPreview(from stream: Stream) {
        stream.sincePreview = 0
        lock.lock()
        previewBusy = true
        lock.unlock()

        let audio = stream.utterance
        let origin = stream.sampleOrigin
        let turnId = stream.turnId
        let fallbackTrack = stream.track

        Task { [weak self] in
            guard let self else { return }
            defer {
                self.lock.lock()
                self.previewBusy = false
                self.lock.unlock()
            }
            await self.preview(
                audio: audio,
                origin: origin,
                turnId: turnId,
                fallbackTrack: fallbackTrack
            )
        }
    }

    /// Runs Paraformer on the utterance so far. Turns longer than 8 seconds keep the line already shown.
    private func preview(
        audio: [Float],
        origin: Int,
        turnId: String,
        fallbackTrack: Int
    ) async {
        let started = ContinuousClock.now
        guard isEngineActive(), !isClosed(turnId), let paraformer else { return }
        // Past 8 seconds the model would only hear the tail, and showing that tail
        // would erase the start of the sentence already on the line.
        guard audio.count <= paraformerWindowSamples else { return }
        let hypothesis: String
        do {
            hypothesis = try await paraformer.transcribe(audio: Self.forPreview(audio))
        } catch {
            return
        }
        guard isEngineActive(), !isClosed(turnId) else { return }
        let cleaned = CaptionTextGuard.tidyRepetitions(
            hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        )
        guard CaptionTextGuard.isReadablePreview(cleaned) else { return }

        let label = resolveLiveLabel(origin: origin, end: origin + audio.count, fallback: fallbackTrack)
        emitLine(
            turnId: turnId,
            track: label.track,
            overlap: label.overlap,
            names: label.overlapNames,
            committed: "",
            tentative: cleaned,
            isFinal: false,
            started: started
        )
    }

    private func isClosed(_ turnId: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return closedTurns.contains(turnId)
    }

    static func forPreview(_ audio: [Float]) -> [Float] {
        guard audio.count > 1_600 else { return audio }
        return AudioMath.peakSafeLevel(audio, targetRMS: 0.07, maxGain: 3.5)
    }

    static func forRecognition(_ audio: [Float], floor: Float) -> [Float] {
        guard audio.count > 1_600 else { return audio }
        let trimmed = trimQuietEdges(audio, floor: floor)
        let speech = trimmed.count >= 3_200 ? trimmed : audio
        return AudioMath.peakSafeLevel(speech, targetRMS: 0.07, maxGain: 4.0)
    }

    static func voiceSample(_ audio: [Float]) -> [Float] {
        let window = 16_000 * 2
        guard audio.count > window else { return audio }
        let step = 4_000
        var bestStart = 0
        var best = Float(-1)
        var start = 0
        while start + window <= audio.count {
            let level = windowEnergy(audio, start: start, count: window)
            if level > best {
                best = level
                bestStart = start
            }
            start += step
        }
        return Array(audio[bestStart..<(bestStart + window)])
    }

    private static func windowEnergy(_ audio: [Float], start: Int, count: Int) -> Float {
        var energy: Float = 0
        let end = start + count
        for index in start..<end { energy += audio[index] * audio[index] }
        return energy
    }

    private static func trimQuietEdges(_ audio: [Float], floor: Float) -> [Float] {
        let frame = 320
        let gate = max(0.003, floor * 1.4)
        func loud(_ start: Int) -> Bool {
            let end = min(audio.count, start + frame)
            guard end > start else { return false }
            var energy: Float = 0
            for index in start..<end { energy += audio[index] * audio[index] }
            return sqrt(energy / Float(end - start)) > gate
        }
        var first = 0
        while first + frame < audio.count, !loud(first) { first += frame }
        var last = audio.count
        while last - frame > first, !loud(last - frame) { last -= frame }
        let start = max(0, first - 1_600)
        let end = min(audio.count, last + 1_600)
        guard end - start >= 3_200 else { return audio }
        return Array(audio[start..<end])
    }

    /// Overlap stays on Qwen. A known personal model waits its turn. Everyone else is recognized while the voice + spatial cue are matched.
    private func transcribe(_ piece: Piece) async -> (speaker: Int, text: String, decoder: String) {
        let speech = Self.forRecognition(piece.audio, floor: noiseFloor)
        if piece.overlap {
            let decoded = await lockText(speech, speakerId: nil)
            return (canonical(piece.speaker), decoded.text, decoded.decoder)
        }
        let track = canonical(piece.speaker)
        let hasPersonalLoRA: Bool = {
            lock.lock()
            defer { lock.unlock() }
            guard let known = binder.speakerId(for: track) else { return false }
            return binder.profile(for: known)?.loraFolder != nil
        }()

        if hasPersonalLoRA {
            let speaker = await stableTrack(track, audio: piece.audio, spatial: piece.spatial)
            let boundId = boundSpeakerId(for: speaker)
            let decoded = await lockText(speech, speakerId: boundId)
            return (speaker, decoded.text, decoded.decoder)
        }

        async let speakerTask = stableTrack(track, audio: piece.audio, spatial: piece.spatial)
        async let earlyTask = lockText(speech, speakerId: nil)
        let speaker = await speakerTask
        if let matched = boundSpeakerId(for: speaker), hasLoRA(for: matched) {
            _ = await earlyTask
            let decoded = await lockText(speech, speakerId: matched)
            return (speaker, decoded.text, decoded.decoder)
        }
        let decoded = await earlyTask
        return (speaker, decoded.text, decoded.decoder)
    }

    private func boundSpeakerId(for track: Int) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return binder.speakerId(for: track)
    }

    private func hasLoRA(for speakerId: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return binder.profile(for: speakerId)?.loraFolder != nil
    }

    private func closeTurn(_ job: PendingTurn) async {
        let audio = job.audio
        let origin = job.origin
        let started = ContinuousClock.now

        for _ in 0..<3 {
            if Self.spansCover(spansCopy(), origin: origin, count: audio.count) { break }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }

        let pieces = await pieces(
            of: audio,
            left: job.left,
            right: job.right,
            origin: origin,
            fallbackTrack: job.fallbackTrack,
            spans: spansCopy()
        )
        var emitted = false
        var emittedTexts: [String] = []

        for piece in pieces {
            guard piece.audio.count >= 4_800 else { continue }
            let decoded = await transcribe(piece)
            guard CaptionTextGuard.isReadableFinal(decoded.text) else { continue }

            if emittedTexts.contains(where: { CaptionTextGuard.isDuplicate(decoded.text, of: $0, threshold: 0.75) }) {
                continue
            }

            if isRecentDuplicate(decoded.text, speaker: decoded.speaker) {
                continue
            }

            let turnId: String
            if !emitted {
                turnId = job.turnId
            } else {
                lock.lock()
                turnSerial += 1
                let serial = turnSerial
                lock.unlock()
                turnId = "t-\(serial)-\(decoded.speaker)"
            }

            lock.lock()
            turnTracks[turnId] = decoded.speaker
            turnDecoder[turnId] = decoded.decoder
            lastFinalText = decoded.text
            lastFinalSpeaker = decoded.speaker
            lastFinalAt = .now
            lock.unlock()

            remember(turnId, piece.audio)
            emitLine(
                turnId: turnId,
                track: decoded.speaker,
                overlap: piece.overlap,
                names: piece.names,
                committed: decoded.text,
                tentative: "",
                isFinal: true,
                started: started
            )
            emittedTexts.append(decoded.text)
            emitted = true
        }

        if !emitted {
            emitLine(
                turnId: job.turnId,
                track: canonical(job.fallbackTrack),
                overlap: false,
                names: [],
                committed: "",
                tentative: "",
                isFinal: true,
                started: started
            )
        }
    }

    /// Valley-split carry-over can decode the same words twice for one voice.
    /// A different person saying something similar is a real line and is kept.
    private func isRecentDuplicate(_ text: String, speaker: Int) -> Bool {
        lock.lock()
        let prevText = lastFinalText
        let prevSpeaker = lastFinalSpeaker
        let prevAt = lastFinalAt
        lock.unlock()
        guard speaker == prevSpeaker, let prevAt, !prevText.isEmpty else { return false }
        let elapsedMs = prevAt.duration(to: .now) / .milliseconds(1)
        guard elapsedMs <= 2_500 else { return false }
        let norm = CaptionTextGuard.normalizeForComparison(text)
        guard norm.count >= 4 else { return false }
        return CaptionTextGuard.isDuplicate(text, of: prevText, threshold: 0.88)
    }

    private func resolveLiveLabel(
        origin: Int,
        end: Int,
        fallback: Int
    ) -> (track: Int, overlap: Bool, overlapNames: [String]) {
        let snapshot = spansCopy()
        var coverage: [Int: Int] = [:]
        for span in snapshot where span.end > origin && span.start < end {
            let count = min(span.end, end) - max(span.start, origin)
            guard count > 0 else { continue }
            coverage[canonical(span.speaker), default: 0] += count
        }
        let real = coverage.filter { $0.value >= 6_400 }
        guard let top = real.max(by: { $0.value < $1.value }) else {
            return (canonical(fallback), false, [])
        }
        let others = real.filter { $0.key != top.key && ($0.value * 5 >= top.value || $0.value >= 12_800) }.keys.sorted()
        return (top.key, !others.isEmpty, others.map { name(for: $0) })
    }

    private struct Piece {
        var speaker: Int
        var audio: [Float]
        var spatial: SpatialCue
        var overlap: Bool
        var names: [String]
        var firstSample: Int
    }

    private func pieces(
        of audio: [Float],
        left: [Float],
        right: [Float],
        origin: Int,
        fallbackTrack: Int,
        spans: [SpeechSpan]
    ) async -> [Piece] {
        let hasStereo = left.count == audio.count && right.count == audio.count && !left.isEmpty
        let fullCue = hasStereo ? AudioMath.spatialCue(left: left, right: right) : .invalid
        let end = origin + audio.count
        let hit = spans.filter { $0.end > origin && $0.start < end }
        guard !hit.isEmpty else {
            return [Piece(
                speaker: canonical(fallbackTrack),
                audio: audio,
                spatial: fullCue,
                overlap: false,
                names: [],
                firstSample: origin
            )]
        }

        var coverage: [Int: Int] = [:]
        var earliest: [Int: Int] = [:]
        for span in hit {
            let lower = max(span.start, origin)
            let upper = min(span.end, end)
            guard upper > lower else { continue }
            let spk = canonical(span.speaker)
            coverage[spk, default: 0] += upper - lower
            earliest[spk] = min(earliest[spk] ?? lower, lower)
        }

        let primary = coverage.max(by: { $0.value < $1.value })?.value ?? 0
        let speakers = coverage.filter {
            $0.value >= 9_600 && ($0.value * 6 >= primary || $0.value >= 16_000)
        }.map(\.key).sorted()

        if speakers.count <= 1 {
            let speaker = speakers.first ?? coverage.max(by: { $0.value < $1.value })?.key ?? canonical(fallbackTrack)
            return [Piece(
                speaker: speaker,
                audio: audio,
                spatial: fullCue,
                overlap: false,
                names: [],
                firstSample: earliest[speaker] ?? origin
            )]
        }

        let qualifiedSet = Set(speakers)
        let points = changePoints(hit, origin: origin, end: end)
        var runs: [(lower: Int, upper: Int, active: Set<Int>)] = []
        for index in 0..<(points.count - 1) {
            let lower = points[index]
            let upper = points[index + 1]
            guard upper > lower else { continue }
            let active = Set(
                hit.filter { $0.start < upper && $0.end > lower }
                    .map { canonical($0.speaker) }
                    .filter { qualifiedSet.contains($0) }
            )
            runs.append((lower, upper, active))
        }

        var separated: [Int: [Int: [Float]]] = [:]
        var trusted: [Int: Set<Int>] = [:]
        var spatialSoloOverride: [Int: Int] = [:]
        let separatorReady = await separator.isReady

        for (index, run) in runs.enumerated() where run.active.count == 2 && run.upper - run.lower >= 8_000 {
            let localStart = max(0, min(audio.count, run.lower - origin))
            let localEnd = max(localStart, min(audio.count, run.upper - origin))
            let runL = hasStereo ? Array(left[localStart..<localEnd]) : []
            let runR = hasStereo ? Array(right[localStart..<localEnd]) : []

            // Spatial bleed rejection: if the two speakers sit on different sides of the table,
            // yet the stereo signal is a single ultra-coherent point source sitting squarely on one speaker's seat,
            // skip MossFormer2 and attribute directly to that speaker.
            if hasStereo, let solo = spatialFalseOverlapDominant(
                active: run.active,
                left: runL,
                right: runR,
                coverage: coverage
            ) {
                spatialSoloOverride[index] = solo
                continue
            }

            guard separatorReady else { continue }
            let window = separationWindow(audio: audio, origin: origin, lower: run.lower, upper: run.upper)
            guard let tracks = await separator.separate(window.samples) else { continue }
            let runLength = run.upper - run.lower
            let cut = tracks.map { Array($0.dropFirst(window.overlapAt).prefix(runLength)) }
            guard cut.count == 2, cut.allSatisfy({ $0.count == runLength }) else { continue }
            let refs = references(in: runs, audio: audio, origin: origin, speakers: run.active)
            let assigned = await assign(
                cut,
                to: run.active,
                references: refs,
                left: runL,
                right: runR
            )
            separated[index] = assigned.audio
            trusted[index] = assigned.trusted
        }

        var built: [Int: [Float]] = [:]
        var builtLeft: [Int: [Float]] = [:]
        var builtRight: [Int: [Float]] = [:]
        var builtFirst: [Int: Int] = [:]
        var guessed = Set<Int>()
        var mixedSegments: [(audio: [Float], speakers: Set<Int>, firstSample: Int)] = []
        var lastSolo: Int?
        var gap: [Float] = []
        var gapL: [Float] = []
        var gapR: [Float] = []

        func appendToBuilt(speaker: Int, slice: [Float], sliceL: [Float], sliceR: [Float], sampleAt: Int) {
            if builtFirst[speaker] == nil {
                builtFirst[speaker] = sampleAt
            }
            if let existing = built[speaker], !existing.isEmpty {
                built[speaker] = AudioMath.crossfadeJoin(existing, slice, fadeSamples: 160)
            } else {
                built[speaker] = slice
            }
            if !sliceL.isEmpty && sliceL.count == slice.count && sliceR.count == slice.count {
                builtLeft[speaker, default: []].append(contentsOf: sliceL)
                builtRight[speaker, default: []].append(contentsOf: sliceR)
            }
        }

        for (index, run) in runs.enumerated() {
            let localStart = max(0, min(audio.count, run.lower - origin))
            let localEnd = max(localStart, min(audio.count, run.upper - origin))
            guard localEnd > localStart else { continue }
            let slice = Array(audio[localStart..<localEnd])
            let sliceL = hasStereo ? Array(left[localStart..<localEnd]) : []
            let sliceR = hasStereo ? Array(right[localStart..<localEnd]) : []

            if let solo = spatialSoloOverride[index] {
                gap.removeAll(keepingCapacity: true)
                gapL.removeAll(keepingCapacity: true)
                gapR.removeAll(keepingCapacity: true)
                appendToBuilt(speaker: solo, slice: slice, sliceL: sliceL, sliceR: sliceR, sampleAt: run.lower)
                lastSolo = solo
            } else if run.active.count == 1, let speaker = run.active.first {
                if lastSolo == speaker && !gap.isEmpty {
                    appendToBuilt(speaker: speaker, slice: gap, sliceL: gapL, sliceR: gapR, sampleAt: run.lower - gap.count)
                }
                gap.removeAll(keepingCapacity: true)
                gapL.removeAll(keepingCapacity: true)
                gapR.removeAll(keepingCapacity: true)
                appendToBuilt(speaker: speaker, slice: slice, sliceL: sliceL, sliceR: sliceR, sampleAt: run.lower)
                lastSolo = speaker
            } else if run.active.count > 1, let tracks = separated[index] {
                gap.removeAll(keepingCapacity: true)
                gapL.removeAll(keepingCapacity: true)
                gapR.removeAll(keepingCapacity: true)
                lastSolo = nil
                let sure = trusted[index] ?? []
                for speaker in run.active.sorted() {
                    guard let track = tracks[speaker] else { continue }
                    appendToBuilt(speaker: speaker, slice: track, sliceL: [], sliceR: [], sampleAt: run.lower)
                    if !sure.contains(speaker) { guessed.insert(speaker) }
                }
            } else if run.active.count > 1 {
                gap.removeAll(keepingCapacity: true)
                gapL.removeAll(keepingCapacity: true)
                gapR.removeAll(keepingCapacity: true)
                lastSolo = nil
                if var last = mixedSegments.last, last.speakers == run.active {
                    last.audio.append(contentsOf: slice)
                    mixedSegments[mixedSegments.count - 1] = last
                } else {
                    mixedSegments.append((audio: slice, speakers: run.active, firstSample: run.lower))
                }
            } else if gap.count < 16_000 {
                gap.append(contentsOf: slice)
                if !sliceL.isEmpty {
                    gapL.append(contentsOf: sliceL)
                    gapR.append(contentsOf: sliceR)
                }
            }
        }

        var result: [Piece] = []
        for speaker in built.keys {
            guard let piece = built[speaker], piece.count >= 5_600 else { continue }
            let unsure = guessed.contains(speaker)
            let names = unsure ? speakers.filter { $0 != speaker }.map { name(for: $0) } : []
            let pL = builtLeft[speaker] ?? []
            let pR = builtRight[speaker] ?? []
            let cue = (!pL.isEmpty && pL.count == pR.count) ? AudioMath.spatialCue(left: pL, right: pR) : .invalid
            result.append(Piece(
                speaker: speaker,
                audio: piece,
                spatial: cue,
                overlap: unsure,
                names: names,
                firstSample: builtFirst[speaker] ?? earliest[speaker] ?? origin
            ))
        }
        for mixed in mixedSegments where mixed.audio.count >= 8_000 {
            let names = mixed.speakers.sorted().map { name(for: $0) }
            let speaker = mixed.speakers.max(by: { (coverage[$0] ?? 0) < (coverage[$1] ?? 0) }) ?? speakers[0]
            result.append(Piece(
                speaker: speaker,
                audio: mixed.audio,
                spatial: .invalid,
                overlap: true,
                names: names,
                firstSample: mixed.firstSample
            ))
        }

        if !result.isEmpty {
            return result.sorted { $0.firstSample < $1.firstSample }
        }

        let dominant = canonical(coverage.max(by: { $0.value < $1.value })?.key ?? fallbackTrack)
        return [Piece(
            speaker: dominant,
            audio: audio,
            spatial: fullCue,
            overlap: false,
            names: [],
            firstSample: earliest[dominant] ?? origin
        )]
    }

    /// Detects false-positive Sortformer overlaps when stereo L/R shows a single ultra-coherent point source
    /// sitting squarely on one speaker's known table seat while the second speaker sits elsewhere.
    private func spatialFalseOverlapDominant(
        active: Set<Int>,
        left: [Float],
        right: [Float],
        coverage: [Int: Int]
    ) -> Int? {
        let cue = AudioMath.spatialCue(left: left, right: right)
        guard cue.isValid, cue.coherence >= 0.88 else { return nil }
        let pair = Array(active.sorted().prefix(2))
        guard pair.count == 2 else { return nil }

        lock.lock()
        let seat0 = trackSpatial[canonicalLocked(pair[0])]
        let seat1 = trackSpatial[canonicalLocked(pair[1])]
        lock.unlock()

        guard let seat0, let seat1, seat0.isValid, seat1.isValid else { return nil }
        guard abs(seat0.pan - seat1.pan) >= 0.25 else { return nil }

        let d0 = abs(cue.pan - seat0.pan)
        let d1 = abs(cue.pan - seat1.pan)
        if d0 < 0.12 && d1 >= 0.22 {
            return pair[0]
        }
        if d1 < 0.12 && d0 >= 0.22 {
            return pair[1]
        }
        _ = coverage
        return nil
    }

    private func references(
        in runs: [(lower: Int, upper: Int, active: Set<Int>)],
        audio: [Float],
        origin: Int,
        speakers: Set<Int>
    ) -> [Int: [Float]] {
        var refs: [Int: [Float]] = [:]
        for run in runs where run.active.count == 1 {
            guard let speaker = run.active.first, speakers.contains(speaker) else { continue }
            let localStart = max(0, min(audio.count, run.lower - origin))
            let localEnd = max(localStart, min(audio.count, run.upper - origin))
            guard localEnd > localStart else { continue }
            refs[speaker, default: []].append(contentsOf: audio[localStart..<localEnd])
        }
        return refs
    }

    private func separationWindow(
        audio: [Float],
        origin: Int,
        lower: Int,
        upper: Int
    ) -> (samples: [Float], overlapAt: Int) {
        let localLower = max(0, min(audio.count, lower - origin))
        let localUpper = max(localLower, min(audio.count, upper - origin))
        let span = localUpper - localLower
        let target = min(8 * 16_000, max(3 * 16_000, span))
        var extra = target - span
        var start = localLower
        var end = localUpper
        let leftRoom = start
        let rightRoom = audio.count - end
        let left = min(leftRoom, extra / 2)
        let right = min(rightRoom, extra - left)
        start -= left
        end += right
        extra -= left + right
        if extra > 0, start >= extra {
            start -= extra
        } else if extra > 0 {
            end = min(audio.count, end + extra)
        }
        var samples = Array(audio[start..<end])
        let overlapAt = localLower - start
        if samples.count < 3 * 16_000 {
            samples.append(contentsOf: [Float](repeating: 0, count: 3 * 16_000 - samples.count))
        }
        if samples.count > 8 * 16_000 {
            samples = Array(samples.prefix(8 * 16_000))
        }
        return (samples, overlapAt)
    }

    /// Globally optimal 2-speaker to 2-track assignment fusing CAM++ voiceprints with stereo Left/Right track pan.
    private func assign(
        _ tracks: [[Float]],
        to speakers: Set<Int>,
        references: [Int: [Float]],
        left: [Float],
        right: [Float]
    ) async -> (audio: [Int: [Float]], trusted: Set<Int>) {
        let people = speakers.sorted()
        guard tracks.count == 2, people.count >= 2 else { return ([:], []) }
        let pair = Array(people.prefix(2))

        // Estimate each separated track's spatial side (-1 Left ... +1 Right) if stereo channels are available.
        let trackPan0 = (!left.isEmpty && left.count == right.count)
            ? AudioMath.trackPan(track: tracks[0], left: left, right: right)
            : nil
        let trackPan1 = (!left.isEmpty && left.count == right.count)
            ? AudioMath.trackPan(track: tracks[1], left: left, right: right)
            : nil

        var refVectors: [Int: [Float]] = [:]
        var seatPans: [Int: Float] = [:]
        for speaker in pair {
            lock.lock()
            let canon = canonicalLocked(speaker)
            let clusterVec = trackVoice[canon]
            let enrolledVec = binder.speakerId(for: canon).flatMap { binder.profile(for: $0)?.embedding }
            if let seat = trackSpatial[canon], seat.isValid {
                seatPans[speaker] = seat.pan
            }
            lock.unlock()

            if let embedder, let sample = references[speaker], sample.count >= 8_000,
               let vector = try? await embedder.embed(audio: Self.voiceSample(sample)) {
                refVectors[speaker] = AnchorSlotBinder.l2Normalize(vector)
            } else if let known = enrolledVec ?? clusterVec {
                refVectors[speaker] = known
            }
        }

        var trackVectors: [[Float]?] = [nil, nil]
        if let embedder, !refVectors.isEmpty {
            for idx in 0..<2 {
                let sample = Self.voiceSample(tracks[idx])
                if let vec = try? await embedder.embed(audio: sample) {
                    trackVectors[idx] = AnchorSlotBinder.l2Normalize(vec)
                }
            }
        }

        var scoreTable: [Int: [Float]] = [:]
        for speaker in pair {
            var s0: Float = 0
            var s1: Float = 0
            var hasVoice = false
            var hasSpatial = false

            if let ref = refVectors[speaker], let v0 = trackVectors[0], let v1 = trackVectors[1] {
                s0 = CampPlusEmbedder.cosine(ref, v0)
                s1 = CampPlusEmbedder.cosine(ref, v1)
                hasVoice = true
            }

            if let seatPan = seatPans[speaker], let p0 = trackPan0, let p1 = trackPan1 {
                let sp0 = max(0, 1.0 - abs(seatPan - p0) / 2.0)
                let sp1 = max(0, 1.0 - abs(seatPan - p1) / 2.0)
                if hasVoice {
                    s0 = 0.75 * s0 + 0.25 * sp0
                    s1 = 0.75 * s1 + 0.25 * sp1
                } else {
                    s0 = sp0
                    s1 = sp1
                }
                hasSpatial = true
            }

            if hasVoice || hasSpatial {
                scoreTable[speaker] = [s0, s1]
            }
        }

        guard !scoreTable.isEmpty else {
            return ([pair[0]: tracks[0], pair[1]: tracks[1]], [])
        }

        let matched = AudioMath.optimalPairAssignment(speakers: pair, scores: scoreTable)
        var audio: [Int: [Float]] = [:]
        var trusted = Set<Int>()
        for entry in matched {
            audio[entry.speaker] = tracks[entry.track]
            if entry.score >= 0.44 {
                trusted.insert(entry.speaker)
            }
        }
        return (audio, trusted)
    }

    private func spansCopy() -> [SpeechSpan] {
        lock.lock()
        defer { lock.unlock() }
        return spans
    }

    private static func spansCover(_ spans: [SpeechSpan], origin: Int, count: Int) -> Bool {
        let labeledThrough = spans.map(\.end).max() ?? 0
        return labeledThrough >= origin + (count * 3) / 5
    }

    private func changePoints(_ hit: [SpeechSpan], origin: Int, end: Int) -> [Int] {
        var points: Set<Int> = [origin, end]
        for span in hit {
            points.insert(min(max(span.start, origin), end))
            points.insert(min(max(span.end, origin), end))
        }
        return points.sorted()
    }

    private func currentContext(for audioCount: Int) -> String {
        guard audioCount >= 12_800 else { return "" }
        lock.lock()
        let text = recentContext
        let at = recentContextAt
        lock.unlock()
        guard let at, at.duration(to: .now) / .seconds(1) <= 12 else { return "" }
        return text
    }

    private func lockText(_ audio: [Float], speakerId: String?) async -> (text: String, decoder: String) {
        let personalFolder: String? = {
            guard let speakerId else { return nil }
            lock.lock()
            defer { lock.unlock() }
            return binder.profile(for: speakerId)?.loraFolder
        }()

        if let folder = personalFolder, let model = await personalModel(named: folder) {
            let text = await runWhisperOnMLXQueue(model: model, audio: audio)
            return (text, folder)
        }

        guard let qwen = self.qwen else { return ("", "qwen") }
        let context = currentContext(for: audio.count)
        let text = await runQwenOnMLXQueue(model: qwen, audio: audio, context: context)
        return (text, "qwen")
    }

    private func runQwenOnMLXQueue(
        model: Qwen3ASRModel,
        audio: [Float],
        context: String
    ) async -> String {
        await withCheckedContinuation { continuation in
            mlxQueue.async {
                let raw = model.generate(
                    audio: MLXArray(audio),
                    context: context,
                    language: "Chinese"
                ).text.trimmingCharacters(in: .whitespacesAndNewlines)
                continuation.resume(returning: CaptionTextGuard.tidyRepetitions(raw))
            }
        }
    }

    private func runWhisperOnMLXQueue(model: WhisperModel, audio: [Float]) async -> String {
        await withCheckedContinuation { continuation in
            mlxQueue.async {
                let raw = model.generate(
                    audio: MLXArray(audio),
                    generationParameters: STTGenerateParameters(language: "zh")
                ).text.trimmingCharacters(in: .whitespacesAndNewlines)
                continuation.resume(returning: CaptionTextGuard.tidyRepetitions(raw))
            }
        }
    }

    private func personalModel(named folder: String) async -> WhisperModel? {
        lock.lock()
        let cached = personalModels[folder]
        lock.unlock()
        if let cached { return cached }
        guard let url = PersonalModels.url(named: folder) else { return nil }
        guard let model = try? await WhisperModel.fromDirectory(url) else { return nil }
        lock.lock()
        personalModels[folder] = model
        lock.unlock()
        return model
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

    private func emitLine(
        turnId: String,
        track: Int,
        overlap: Bool,
        names: [String],
        committed: String,
        tentative: String,
        isFinal: Bool,
        started: ContinuousClock.Instant
    ) {
        lock.lock()
        let profile = binder.resolveSpeaker(
            trackId: track,
            audioChannel: 1,
            durationSeconds: 0,
            isOverlap: overlap,
            embedding: nil
        )
        let seq = turnSerial
        if isFinal {
            closedTurns.removeAll { $0 == turnId }
            closedTurns.append(turnId)
            if closedTurns.count > 48 { closedTurns.removeFirst() }
            if committed.count >= 2 {
                recentContext = String(committed.suffix(24))
                recentContextAt = .now
            }
        }
        lock.unlock()

        let elapsed = max(0, Int(started.duration(to: .now) / .milliseconds(1)))
        let turn = CaptionTurn(
            turnId: turnId,
            seq: seq,
            speakerId: profile.id,
            speakerName: names.count > 1 ? names.joined(separator: " · ") : profile.name,
            colorKey: profile.colorKey,
            committedText: committed,
            tentativeText: tentative,
            isFinal: isFinal,
            isOverlap: overlap,
            overlapSpeakers: names,
            audioChannel: 1,
            latencyMs: elapsed
        )
        onEvent?(.captionUpsert(turn))
    }

    /// Keeps a voice on the same cluster by fusing CAM++ voiceprints with stereo table-seat SpatialCue.
    private func stableTrack(_ track: Int, audio: [Float], spatial: SpatialCue) async -> Int {
        let sample = Self.voiceSample(Self.forRecognition(audio, floor: noiseFloor))
        let canEmbed = sample.count >= 8_000 && embedder != nil
        let rawVector: [Float]? = canEmbed ? (try? await embedder?.embed(audio: sample)) : nil
        let normVector = rawVector.map { AnchorSlotBinder.l2Normalize($0) }

        lock.lock()
        defer { lock.unlock() }

        let baseTrack = canonicalLocked(track)

        // Short replies (< 0.5 s) have no CAM++ embedding, but stereo spatial cues can still anchor them to a seat.
        guard let normVector else {
            guard spatial.isValid && spatial.coherence >= 0.50 else { return baseTrack }
            let ownSpatial = trackSpatial[baseTrack].map { AudioMath.spatialSimilarity(spatial, $0) } ?? 0
            var bestTrack = baseTrack
            var bestSpatial = ownSpatial
            for (other, seat) in trackSpatial where other != baseTrack {
                let sim = AudioMath.spatialSimilarity(spatial, seat)
                if sim > bestSpatial {
                    bestSpatial = sim
                    bestTrack = other
                }
            }
            if bestTrack != baseTrack && bestSpatial >= 0.86 && bestSpatial > ownSpatial + 0.18 {
                return bestTrack
            }
            return baseTrack
        }

        func fusedScore(voiceSim: Float, for cluster: Int) -> Float {
            guard spatial.isValid, spatial.coherence >= 0.45,
                  let seat = trackSpatial[cluster], seat.isValid else {
                return voiceSim
            }
            let spatialSim = AudioMath.spatialSimilarity(spatial, seat)
            // ±0.04 tie-break/guard: reinforces same-seat speakers and prevents opposite-seat speakers from merging.
            return voiceSim + 0.08 * (spatialSim - 0.5)
        }

        let ownReference = trackVoice[baseTrack]
        let ownScore = ownReference.map { fusedScore(voiceSim: CampPlusEmbedder.cosine(normVector, $0), for: baseTrack) } ?? -1

        var bestTrack = baseTrack
        var bestScore = ownScore
        for (other, reference) in trackVoice where other != baseTrack {
            let score = fusedScore(voiceSim: CampPlusEmbedder.cosine(normVector, reference), for: other)
            if score > bestScore {
                bestScore = score
                bestTrack = other
            }
        }

        let chosen: Int
        if ownReference == nil && bestTrack != baseTrack && bestScore >= 0.55 {
            chosen = bestTrack
            trackAlias[baseTrack] = chosen
        } else if ownReference != nil && bestTrack != baseTrack && bestScore >= 0.58 && bestScore > ownScore + 0.06 {
            chosen = bestTrack
            trackAlias[baseTrack] = chosen
        } else {
            chosen = baseTrack
        }

        if let person = binder.enrolledMatch(for: normVector) {
            let bound = binder.speakerId(for: chosen)
            if bound == nil || bound == person {
                binder.overrideBinding(trackId: chosen, speakerId: person)
            }
        }

        if sample.count >= 16_000 {
            if let old = trackVoice[chosen], old.count == normVector.count {
                let mixed = zip(old, normVector).map { 0.82 * $0 + 0.18 * $1 }
                trackVoice[chosen] = AnchorSlotBinder.l2Normalize(mixed)
            } else {
                trackVoice[chosen] = normVector
            }
        } else if trackVoice[chosen] == nil {
            trackVoice[chosen] = normVector
        }

        if spatial.isValid && spatial.coherence >= 0.50 {
            if let existingSeat = trackSpatial[chosen] {
                trackSpatial[chosen] = existingSeat.blended(with: spatial, weight: 0.25)
            } else {
                trackSpatial[chosen] = spatial
            }
        }

        return chosen
    }

    private func canonical(_ track: Int) -> Int {
        lock.lock()
        defer { lock.unlock() }
        return canonicalLocked(track)
    }

    private func canonicalLocked(_ track: Int) -> Int {
        var seen = Set<Int>()
        var current = track
        while let next = trackAlias[current], seen.insert(current).inserted {
            current = next
        }
        return current
    }

    private func name(for track: Int) -> String {
        lock.lock()
        defer { lock.unlock() }
        return binder.resolveSpeaker(
            trackId: canonicalLocked(track),
            audioChannel: 1,
            durationSeconds: 0,
            isOverlap: true,
            embedding: nil
        ).name
    }

    private func fail(_ text: String) {
        lock.lock()
        let wasActive = isActive
        isActive = false
        lock.unlock()
        guard wasActive else { return }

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

private struct HighPassFilter {
    private var previousIn: Float = 0
    private var previousOut: Float = 0
    private let alpha: Float = 0.9690537

    mutating func process(_ samples: [Float]) -> [Float] {
        var out = [Float]()
        out.reserveCapacity(samples.count)
        var prevIn = previousIn
        var prevOut = previousOut
        for sample in samples {
            let filtered = alpha * (prevOut + sample - prevIn)
            prevIn = sample
            prevOut = filtered
            out.append(filtered)
        }
        previousIn = prevIn
        previousOut = prevOut
        return out
    }
}

private struct PendingTurn {
    var audio: [Float]
    var left: [Float]
    var right: [Float]
    var origin: Int
    var turnId: String
    var fallbackTrack: Int
}

private struct SpeechSpan {
    var speaker: Int
    var start: Int
    var end: Int
    var tentative: Bool
}

private final class Stream {
    var pending: [Float] = []
    var pendingLeft: [Float] = []
    var pendingRight: [Float] = []
    var state: VadStreamState?
    var utterance: [Float] = []
    var left: [Float] = []
    var right: [Float] = []
    var speaking = false
    var vadOpen = false
    var silenceSamples = 0
    var sincePreview = 0
    var track = 0
    var overlap = false
    var overlapNames: [String] = []
    var sampleOrigin = 0
    var started = ContinuousClock.now
    var turnId = ""
}
#endif
