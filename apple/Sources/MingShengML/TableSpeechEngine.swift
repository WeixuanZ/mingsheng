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

/// Paraformer draws the unsettled line. Qwen3-ASR locks a person who has no model of their own.
/// A person with a LoRA folder is locked by that Whisper export. Overlap stays on Qwen3-ASR.
public final class TableSpeechEngine: SpeechEngine, @unchecked Sendable {
    public private(set) var engineName: String

    private let tier: HardwareTier
    private let audio = MicrophoneCapture()
    private var binder: AnchorSlotBinder
    private let lock = NSLock()
    private let inferLock = NSLock()

    private var paraformer: ParaformerManager?
    private var qwen: Qwen3ASRModel?
    private var personalModels: [String: WhisperModel] = [:]
    private var sortformer: SortformerDiarizer?
    private var vad: VadManager?

    private var pendingIn: [Float] = []
    private var mix = Stream()
    private var noiseFloor: Float = 0.01
    private var highpassIn: Float = 0
    private var highpassOut: Float = 0
    private var sortformerHeld = 0
    private var catchUpUntil = 0
    private var nextSample = 0
    private var spans: [SpeechSpan] = []
    private var embedder: CampPlusEmbedder?
    private let separator = OverlapSeparator()
    private var trackVoice: [Int: [Float]] = [:]
    private var trackAlias: [Int: Int] = [:]
    private var lockChain: Task<Void, Never>?
    private var lockingSeconds: Double = 0
    private var previewBusy = false
    private var closedTurns: [String] = []
    private var lastReportedLag = -1.0
    private var turnSerial = 0
    private var turnTracks: [String: Int] = [:]
    private var turnDecoder: [String: String] = [:]
    private var utteranceAudio: [String: [Float]] = [:]
    private var utteranceOrder: [String] = []
    private var isActive = false
    private var loopTask: Task<Void, Never>?
    private var onEvent: (@Sendable (CompanionMessage) -> Void)?
    private var profiles: [SpeakerProfile] = []
    private var recentContext = ""
    private let progressLock = NSLock()
    private var progressHandler: (@Sendable (ModelFetchUpdate) -> Void)?

    /// Paraformer's decoder accepts a bounded number of frames, so a turn closes before that.
    private let maxUtteranceSamples = 16_000 * 8
    private let previewStride = 6_400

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
        binder = AnchorSlotBinder(profiles: profiles, minAnchorSeconds: 1.0, similarityThreshold: 0.64)
        self.onEvent = onEvent

        #if os(iOS)
        guard await AVAudioApplication.requestRecordPermission() else {
            throw ModelSpeechError.microphoneDenied
        }
        let session = AVAudioSession.sharedInstance()
        // Call processing keeps one nearby voice and deletes the others. The table needs the raw microphone.
        if (try? session.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker])) == nil,
           (try? session.setCategory(.playAndRecord, mode: .measurement, options: [])) == nil {
            try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
        }
        try? session.setPreferredSampleRate(48_000)
        try? session.setPreferredIOBufferDuration(0.02)
        try session.setActive(true)
        Self.hearTheWholeTable(session)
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

        isActive = true
        onEvent(.hello(
            protocolVersion: 1,
            deviceName: ProcessInfo.processInfo.hostName,
            engine: engineName,
            speakers: profiles
        ))
        try audio.start(enableVoiceProcessingAEC: false) { [weak self] samples in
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
            config: VadConfig(defaultThreshold: 0.55),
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
        lock.unlock()
        if let track {
            binder.overrideBinding(trackId: track, speakerId: newSpeakerId)
        }
        guard let profile = binder.profile(for: newSpeakerId) else { return }
        if let audio, audio.count >= 8_000, let embedder, let vector = try? await embedder.embed(audio: audio) {
            binder.enroll(profileId: newSpeakerId, embedding: vector)
            binder.freeze(profileId: newSpeakerId)
        }
        let folder = profile.loraFolder
        let next = folder ?? "qwen"
        guard next != previous, let audio, audio.count >= 6_400 else { return }
        let started = ContinuousClock.now
        let text = await lockText(audio, speakerId: folder == nil ? nil : newSpeakerId)
        guard Self.readableFinal(text.text) else { return }
        lock.lock()
        turnDecoder[turnId] = text.decoder
        lock.unlock()
        let elapsed = max(0, Int(started.duration(to: .now) / .milliseconds(1)))
        onEvent?(.captionUpsert(CaptionTurn(
            turnId: turnId,
            seq: turnSerial,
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
        binder.profile(for: speakerId)?.embedding
    }

    private func runLoop() async {
        while isActive && !Task.isCancelled {
            lock.lock()
            let chunk = pendingIn
            pendingIn.removeAll(keepingCapacity: true)
            lock.unlock()

            if !chunk.isEmpty {
                await ingest(chunk)
            }
            reportLag()
            try? await Task.sleep(nanoseconds: 80_000_000)
        }
    }

    /// A beam aimed at one side of the phone drops the person opposite. Hear every direction.
    private static func hearTheWholeTable(_ session: AVAudioSession) {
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

    /// Table rumble is not speech. Voices sit above 80 Hz.
    private func highpass(_ samples: [Float]) -> [Float] {
        let alpha: Float = 0.9690537
        var previousIn = highpassIn
        var previousOut = highpassOut
        var heard = [Float]()
        heard.reserveCapacity(samples.count)
        for sample in samples {
            let filtered = alpha * (previousOut + sample - previousIn)
            previousIn = sample
            previousOut = filtered
            heard.append(filtered)
        }
        highpassIn = previousIn
        highpassOut = previousOut
        return heard
    }

    /// Room tone does not open a line. A voice louder than the room does.
    private func ingest(_ samples: [Float]) async {
        let heard = highpass(samples)
        observeLevel(heard)
        let active = mix.speaking || Self.isForeground(heard, floor: noiseFloor) || nextSample < catchUpUntil
        guard !heard.isEmpty else { return }
        noteSpeakers(heard, run: active)
        await feed(mix, samples: heard)
    }

    private func observeLevel(_ samples: [Float]) {
        let level = Self.rms(samples)
        if level < noiseFloor {
            noiseFloor = 0.8 * noiseFloor + 0.2 * level
        } else if level < noiseFloor * 2.8 {
            noiseFloor = 0.98 * noiseFloor + 0.02 * level
        }
        noiseFloor = min(max(noiseFloor, 0.001), 0.08)
    }

    /// About 9 dB above the room, and not a whisper of the noise itself.
    static func isForeground(_ samples: [Float], floor: Float) -> Bool {
        rms(samples) >= max(floor * 2.8, 0.007)
    }

    static func rms(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var energy: Float = 0
        for sample in samples { energy += sample * sample }
        return sqrt(energy / Float(samples.count))
    }

    private func reportLag() {
        lock.lock()
        let pending = pendingIn.count
        let locking = lockingSeconds
        lock.unlock()
        let behind = Double(pending) / 16_000 + locking
        let shown = behind >= 1 ? behind : 0
        let previous = lastReportedLag >= 1 ? lastReportedLag : 0
        guard abs(shown - previous) >= 0.8 || (shown >= 1) != (previous >= 1) else { return }
        lastReportedLag = behind
        onEvent?(.sessionControl(action: String(format: "pace %.1f", behind)))
    }

    private func noteSpeakers(_ samples: [Float], run: Bool) {
        guard let sortformer else { return }
        do {
            sortformer.addAudio(samples)
            sortformerHeld += samples.count
            guard run || sortformerHeld >= 8_000 else { return }
            sortformerHeld = 0
            guard let update = try sortformer.process() else { return }
            let keepAfter = nextSample - 16_000 * 30
            lock.lock()
            spans.removeAll { $0.tentative }
            for segment in update.finalizedSegments {
                addSpan(segment, tentative: false)
            }
            for segment in update.tentativeSegments {
                addSpan(segment, tentative: true)
            }
            spans.removeAll { $0.end < keepAfter }
            lock.unlock()
        } catch {
            return
        }
    }

    private func addSpan(_ segment: DiarizerSegment, tentative: Bool) {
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

    private func feed(_ stream: Stream, samples: [Float]) async {
        guard let vad else { return }
        let start = nextSample
        nextSample += samples.count
        stream.pending.append(contentsOf: samples)
        var cursor = start - (stream.pending.count - samples.count)
        if stream.state == nil {
            stream.state = await vad.makeStreamState()
        }
        while stream.pending.count >= VadManager.chunkSize {
            let chunk = Array(stream.pending.prefix(VadManager.chunkSize))
            stream.pending.removeFirst(VadManager.chunkSize)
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
            let foreground = Self.isForeground(chunk, floor: noiseFloor)
            if result.event?.kind == .speechStart {
                stream.vadOpen = true
            }
            if result.event?.kind == .speechEnd {
                stream.vadOpen = false
            }
            if stream.vadOpen, !stream.speaking, foreground {
                openTurn(stream)
                stream.sampleOrigin = chunkStart
                stream.belowFloor = 0
            }
            if stream.speaking {
                if foreground {
                    stream.belowFloor = 0
                    stream.utterance.append(contentsOf: chunk)
                    stream.sincePreview += chunk.count
                } else {
                    stream.belowFloor += chunk.count
                }
            }
            if stream.speaking, !stream.vadOpen || stream.belowFloor >= 9_600 {
                scheduleClose(stream)
            } else if stream.utterance.count >= maxUtteranceSamples {
                scheduleClose(stream)
                if stream.vadOpen, foreground {
                    openTurn(stream)
                    stream.sampleOrigin = cursor
                }
            } else if stream.speaking, !previewBusy, stream.sincePreview >= previewStride(stream) {
                previewBusy = true
                stream.sincePreview = 0
                let audio = stream.utterance
                let turnId = stream.turnId
                let track = stream.track
                let overlap = stream.overlap
                let names = stream.overlapNames
                Task { [weak self] in
                    await self?.preview(
                        audio: audio,
                        turnId: turnId,
                        track: track,
                        overlap: overlap,
                        names: names
                    )
                    self?.previewBusy = false
                }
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
        emit(stream: stream, committed: "", tentative: "…", isFinal: false, started: stream.started)
    }

    private func scheduleClose(_ stream: Stream) {
        let job = PendingTurn(
            audio: stream.utterance,
            origin: stream.sampleOrigin,
            turnId: stream.turnId
        )
        stream.speaking = false
        stream.utterance.removeAll(keepingCapacity: true)
        stream.sincePreview = 0
        stream.stabilizer.reset()
        catchUpUntil = nextSample + 16_000
        guard job.audio.count > 1_600 else { return }
        lock.lock()
        lockingSeconds += Double(job.audio.count) / 16_000
        lock.unlock()
        let prior = lockChain
        lockChain = Task { [weak self] in
            await prior?.value
            await self?.closeTurn(job)
            guard let self else { return }
            self.lock.lock()
            self.lockingSeconds = max(0, self.lockingSeconds - Double(job.audio.count) / 16_000)
            self.lock.unlock()
        }
    }

    /// The batch preview is slower than a pause. Show it unless the solid line already replaced this turn.
    private func preview(
        audio: [Float],
        turnId: String,
        track: Int,
        overlap: Bool,
        names: [String]
    ) async {
        guard !isClosed(turnId), let paraformer else { return }
        let started = ContinuousClock.now
        let hypothesis: String
        do {
            hypothesis = try await paraformer.transcribe(audio: Self.forRecognition(audio, floor: noiseFloor))
        } catch {
            return
        }
        guard !isClosed(turnId) else { return }
        let trimmed = hypothesis.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let stillThisTurn = mix.turnId == turnId
        let shown: String
        if stillThisTurn {
            let update = mix.stabilizer.ingest(hypothesis: trimmed)
            let dotted = update.committed + update.tentative
            if Self.readablePreview(dotted) {
                shown = dotted
            } else if Self.readablePreview(update.committed) {
                shown = update.committed
            } else {
                return
            }
            label(mix)
        } else if Self.readablePreview(trimmed) {
            shown = trimmed
        } else {
            return
        }
        emitLine(
            turnId: turnId,
            track: stillThisTurn ? mix.track : track,
            overlap: stillThisTurn ? mix.overlap : overlap,
            names: stillThisTurn && mix.overlap ? mix.overlapNames : names,
            committed: "",
            tentative: shown,
            isFinal: false,
            started: started
        )
    }

    private func isClosed(_ turnId: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return closedTurns.contains(turnId)
    }

    /// Hide symbol noise. A normal Chinese fragment is shown, including punctuation.
    static func readablePreview(_ text: String) -> Bool {
        let chars = Array(text.filter { !$0.isWhitespace })
        guard chars.count >= 2 else { return false }
        if chars.contains(where: { $0 == "@" || $0 == "#" || $0 == "�" }) { return false }
        var han = 0
        for char in chars {
            let value = char.unicodeScalars.first?.value ?? 0
            if (0x4E00...0x9FFF).contains(value) { han += 1 }
        }
        guard han >= 2, han * 2 >= chars.count else { return false }
        if chars.count >= 4, let first = chars.first, chars.allSatisfy({ $0 == first }) { return false }
        return true
    }

    /// A finished line may be a single word. A live line waits until two characters are real.
    static func readableFinal(_ text: String) -> Bool {
        let chars = Array(text.filter { !$0.isWhitespace })
        guard !chars.isEmpty else { return false }
        if chars.contains(where: { $0 == "@" || $0 == "#" || $0 == "\u{FFFD}" }) { return false }
        var han = 0
        for char in chars {
            let value = char.unicodeScalars.first?.value ?? 0
            if (0x4E00...0x9FFF).contains(value) { han += 1 }
        }
        guard han >= 1, han * 2 >= chars.count else { return false }
        if chars.count >= 4, let first = chars.first, chars.allSatisfy({ $0 == first }) { return false }
        return true
    }

    /// A stuck recognizer repeats itself. A real laugh of three stays.
    static func tidy(_ text: String) -> String {
        let chars = Array(text)
        var index = 0
        var out: [Character] = []
        while index < chars.count {
            if let folded = repeatedPhrase(chars, from: index) {
                out.append(contentsOf: folded.phrase)
                index += folded.consumed
                continue
            }
            let char = chars[index]
            var run = 1
            while index + run < chars.count, chars[index + run] == char { run += 1 }
            out.append(contentsOf: repeatElement(char, count: run >= 4 ? 2 : run))
            index += run
        }
        return String(out)
    }

    private static func repeatedPhrase(
        _ chars: [Character],
        from index: Int
    ) -> (phrase: [Character], consumed: Int)? {
        for length in stride(from: 4, through: 2, by: -1) {
            guard index + length * 3 <= chars.count else { continue }
            let phrase = Array(chars[index..<(index + length)])
            var repeats = 1
            while index + (repeats + 1) * length <= chars.count {
                let next = index + repeats * length
                guard Array(chars[next..<(next + length)]) == phrase else { break }
                repeats += 1
            }
            if repeats >= 3 { return (phrase, repeats * length) }
        }
        return nil
    }

    /// The voice print is the loudest two seconds, not the pauses or the other person at the edges.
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

    /// The first four seconds update often. A long sentence is recognized less often, so the lock can keep the GPU.
    private func previewStride(_ stream: Stream) -> Int {
        stream.utterance.count > 16_000 * 4 ? 16_000 : previewStride
    }

    /// Quiet edges, and anything sitting at the room level, make the recognizer invent words.
    static func forRecognition(_ audio: [Float], floor: Float) -> [Float] {
        guard audio.count > 1_600 else { return audio }
        let trimmed = trimQuietEdges(audio, floor: floor)
        let speech = trimmed.count >= 3_200 ? trimmed : audio
        return leveled(speech)
    }

    private static func trimQuietEdges(_ audio: [Float], floor: Float) -> [Float] {
        let frame = 320
        let gate = max(0.008, floor * 2.2)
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
        let start = max(0, first - 480)
        let end = min(audio.count, last + 480)
        guard end - start >= 3_200 else { return audio }
        return Array(audio[start..<end])
    }

    private static func leveled(_ audio: [Float]) -> [Float] {
        var energy: Float = 0
        for sample in audio { energy += sample * sample }
        let rms = sqrt(energy / Float(max(audio.count, 1)))
        guard rms > 0.004, rms < 0.12 else { return audio }
        let gain = min(3, 0.06 / rms)
        guard gain > 1.05 else { return audio }
        return audio.map { max(-1, min(1, $0 * gain)) }
    }

    /// Overlap stays on Qwen. A known personal model waits its turn. Everyone else is recognized while the voice is matched.
    private func transcribe(_ piece: Piece) async -> (speaker: Int, text: String, decoder: String) {
        let speech = Self.forRecognition(piece.audio, floor: noiseFloor)
        if piece.overlap {
            let decoded = await lockText(speech, speakerId: nil)
            return (canonical(piece.speaker), decoded.text, decoded.decoder)
        }
        let track = canonical(piece.speaker)
        if let known = binder.speakerId(for: track), binder.profile(for: known)?.loraFolder != nil {
            let speaker = await stableTrack(track, audio: piece.audio)
            let decoded = await lockText(speech, speakerId: binder.speakerId(for: speaker))
            return (speaker, decoded.text, decoded.decoder)
        }
        async let speakerTask = stableTrack(track, audio: piece.audio)
        async let earlyTask = lockText(speech, speakerId: nil)
        let speaker = await speakerTask
        if let matched = binder.speakerId(for: speaker), binder.profile(for: matched)?.loraFolder != nil {
            _ = await earlyTask
            let decoded = await lockText(speech, speakerId: matched)
            return (speaker, decoded.text, decoded.decoder)
        }
        let decoded = await earlyTask
        return (speaker, decoded.text, decoded.decoder)
    }

    private func closeTurn(_ job: PendingTurn) async {
        let audio = job.audio
        let origin = job.origin
        let started = ContinuousClock.now
        if !Self.spansCover(spansCopy(), origin: origin, count: audio.count) {
            try? await Task.sleep(nanoseconds: 800_000_000)
        }
        let pieces = await pieces(of: audio, origin: origin, spans: spansCopy())
        var emitted = false
        for (index, piece) in pieces.enumerated() {
            guard piece.audio.count >= 6_400 else { continue }
            if index > 0 { turnSerial += 1 }
            let decoded = await transcribe(piece)
            guard Self.readableFinal(decoded.text) else { continue }
            let turnId = index == 0 ? job.turnId : "t-\(turnSerial)-\(decoded.speaker)"
            lock.lock()
            turnTracks[turnId] = decoded.speaker
            turnDecoder[turnId] = decoded.decoder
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
            emitted = true
        }
        if !emitted {
            emitLine(
                turnId: job.turnId,
                track: canonical(mix.track),
                overlap: false,
                names: [],
                committed: "",
                tentative: "",
                isFinal: true,
                started: started
            )
        }
    }

    private func label(_ stream: Stream) {
        let origin = stream.sampleOrigin
        let end = origin + max(stream.utterance.count, 1)
        lock.lock()
        let snapshot = spans
        lock.unlock()
        var coverage: [Int: Int] = [:]
        for span in snapshot where span.end > origin && span.start < end {
            let count = min(span.end, end) - max(span.start, origin)
            guard count > 0 else { continue }
            coverage[canonical(span.speaker), default: 0] += count
        }
        let real = coverage.filter { $0.value >= 4_800 }
        guard let top = real.max(by: { $0.value < $1.value })?.key else { return }
        stream.track = top
        let others = real.keys.filter { $0 != top }
        stream.overlap = !others.isEmpty
        stream.overlapNames = others.sorted().map { name(for: $0) }
    }

    private struct Piece {
        var speaker: Int
        var audio: [Float]
        var overlap: Bool
        var names: [String]
    }

    private func pieces(of audio: [Float], origin: Int, spans: [SpeechSpan]) async -> [Piece] {
        let end = origin + audio.count
        let hit = spans.filter { $0.end > origin && $0.start < end }
        guard !hit.isEmpty else {
            return [Piece(speaker: mix.track, audio: audio, overlap: false, names: [])]
        }
        var coverage: [Int: Int] = [:]
        for span in hit {
            let lower = max(span.start, origin)
            let upper = min(span.end, end)
            guard upper > lower else { continue }
            coverage[canonical(span.speaker), default: 0] += upper - lower
        }
        let primary = coverage.max(by: { $0.value < $1.value })?.value ?? 0
        let speakers = coverage.filter { $0.value >= 9_600 && $0.value * 5 >= primary }.map(\.key).sorted()
        if speakers.count <= 1 {
            let speaker = speakers.first ?? coverage.max(by: { $0.value < $1.value })?.key ?? mix.track
            return [Piece(speaker: speaker, audio: audio, overlap: false, names: [])]
        }

        let points = changePoints(hit, origin: origin, end: end)
        var runs: [(lower: Int, upper: Int, active: Set<Int>)] = []
        for index in 0..<(points.count - 1) {
            let lower = points[index]
            let upper = points[index + 1]
            guard upper > lower else { continue }
            let active = Set(hit.filter { $0.start < upper && $0.end > lower }.map { canonical($0.speaker) })
            runs.append((lower, upper, active))
        }

        var separated: [Int: [Int: [Float]]] = [:]
        var trusted: [Int: Set<Int>] = [:]
        for (index, run) in runs.enumerated() where run.active.count == 2 && run.upper - run.lower >= 12_800 {
            let window = separationWindow(audio: audio, origin: origin, lower: run.lower, upper: run.upper)
            guard let tracks = await separator.separate(window.samples) else { continue }
            let cut = tracks.map { Array($0.dropFirst(window.overlapAt).prefix(run.upper - run.lower)) }
            guard cut.count == 2, cut.allSatisfy({ $0.count == run.upper - run.lower }) else { continue }
            let refs = references(in: runs, audio: audio, origin: origin, speakers: run.active)
            let assigned = await assign(cut, to: run.active, references: refs)
            separated[index] = assigned.audio
            trusted[index] = assigned.trusted
        }

        var built: [Int: [Float]] = [:]
        var guessed = Set<Int>()
        var mixedOverlap: [Float] = []
        var mixedSpeakers = Set<Int>()
        var lastSolo: Int?
        var gap: [Float] = []
        for (index, run) in runs.enumerated() {
            let slice = Array(audio[(run.lower - origin)..<(run.upper - origin)])
            if run.active.count == 1, let speaker = run.active.first {
                if lastSolo == speaker { built[speaker, default: []].append(contentsOf: gap) }
                gap.removeAll(keepingCapacity: true)
                built[speaker, default: []].append(contentsOf: slice)
                lastSolo = speaker
            } else if run.active.count > 1, let tracks = separated[index] {
                gap.removeAll(keepingCapacity: true)
                lastSolo = nil
                let sure = trusted[index] ?? []
                for speaker in run.active.sorted() {
                    guard let track = tracks[speaker] else { continue }
                    built[speaker, default: []].append(contentsOf: track)
                    if !sure.contains(speaker) { guessed.insert(speaker) }
                }
            } else if run.active.count > 1 {
                gap.removeAll(keepingCapacity: true)
                lastSolo = nil
                mixedOverlap.append(contentsOf: slice)
                mixedSpeakers.formUnion(run.active)
            } else if gap.count < 6_400 {
                gap.append(contentsOf: slice)
            }
        }

        var result: [Piece] = []
        for speaker in built.keys.sorted() {
            guard let piece = built[speaker], piece.count >= 6_400 else { continue }
            let unsure = guessed.contains(speaker)
            let names = unsure ? speakers.filter { $0 != speaker }.map { name(for: $0) } : []
            result.append(Piece(speaker: speaker, audio: piece, overlap: unsure, names: names))
        }
        if mixedOverlap.count >= 6_400 {
            let names = mixedSpeakers.sorted().map { name(for: $0) }
            let speaker = mixedSpeakers.sorted().first ?? speakers[0]
            result.append(Piece(speaker: speaker, audio: mixedOverlap, overlap: true, names: names))
        }
        if !result.isEmpty { return result }
        let speaker = canonical(coverage.max(by: { $0.value < $1.value })?.key ?? mix.track)
        let names = speakers.filter { $0 != speaker }.map { name(for: $0) }
        return [Piece(speaker: speaker, audio: audio, overlap: !names.isEmpty, names: names)]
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
            refs[speaker, default: []].append(contentsOf: audio[(run.lower - origin)..<(run.upper - origin)])
        }
        return refs
    }

    /// A real window around the overlap, at least 3 seconds and at most 8, so the separator is not fed silence.
    private func separationWindow(
        audio: [Float],
        origin: Int,
        lower: Int,
        upper: Int
    ) -> (samples: [Float], overlapAt: Int) {
        let localLower = lower - origin
        let localUpper = upper - origin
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

    private func assign(
        _ tracks: [[Float]],
        to speakers: Set<Int>,
        references: [Int: [Float]]
    ) async -> (audio: [Int: [Float]], trusted: Set<Int>) {
        let people = speakers.sorted()
        guard tracks.count == 2, people.count >= 2 else { return ([:], []) }
        let pair = Array(people.prefix(2))
        guard let embedder else {
            return ([pair[0]: tracks[0], pair[1]: tracks[1]], [])
        }
        var refVectors: [Int: [Float]] = [:]
        for speaker in pair {
            guard let sample = references[speaker], sample.count >= 8_000 else { continue }
            if let vector = try? await embedder.embed(audio: sample) {
                refVectors[speaker] = vector
            }
        }
        guard !refVectors.isEmpty else {
            return ([pair[0]: tracks[0], pair[1]: tracks[1]], [])
        }
        var trackVectors: [[Float]?] = []
        for track in tracks {
            trackVectors.append(try? await embedder.embed(audio: track))
        }
        var scores: [(speaker: Int, track: Int, cosine: Float)] = []
        for speaker in pair {
            guard let ref = refVectors[speaker] else { continue }
            for (track, vector) in trackVectors.enumerated() {
                guard let vector else { continue }
                scores.append((speaker, track, CampPlusEmbedder.cosine(ref, vector)))
            }
        }
        scores.sort { $0.cosine > $1.cosine }
        var usedSpeakers = Set<Int>()
        var usedTracks = Set<Int>()
        var audio: [Int: [Float]] = [:]
        var trusted = Set<Int>()
        for score in scores {
            guard !usedSpeakers.contains(score.speaker), !usedTracks.contains(score.track) else { continue }
            audio[score.speaker] = tracks[score.track]
            usedSpeakers.insert(score.speaker)
            usedTracks.insert(score.track)
            if score.cosine >= 0.45 { trusted.insert(score.speaker) }
        }
        for speaker in pair where audio[speaker] == nil {
            if let track = [0, 1].first(where: { !usedTracks.contains($0) }) {
                audio[speaker] = tracks[track]
                usedTracks.insert(track)
            }
        }
        return (audio, trusted)
    }

    private func spansCopy() -> [SpeechSpan] {
        lock.lock()
        defer { lock.unlock() }
        return spans
    }

    /// The diarizer lags the words. Wait only when it has not yet covered this sentence.
    private static func spansCover(_ spans: [SpeechSpan], origin: Int, count: Int) -> Bool {
        let labeledThrough = spans.map(\.end).max() ?? 0
        return labeledThrough >= origin + count / 2
    }

    private func changePoints(_ hit: [SpeechSpan], origin: Int, end: Int) -> [Int] {
        var points: Set<Int> = [origin, end]
        for span in hit {
            points.insert(min(max(span.start, origin), end))
            points.insert(min(max(span.end, origin), end))
        }
        return points.sorted()
    }

    private func lockText(_ audio: [Float], speakerId: String?) async -> (text: String, decoder: String) {
        if let speakerId,
           let folder = binder.profile(for: speakerId)?.loraFolder,
           let model = await personalModel(named: folder) {
            return (whisperText(model, audio), folder)
        }
        inferLock.lock()
        defer { inferLock.unlock() }
        guard let qwen else { return ("", "qwen") }
        let text = Self.tidy(qwen.generate(audio: MLXArray(audio), context: recentContext, language: "Chinese")
            .text
            .trimmingCharacters(in: .whitespacesAndNewlines))
        return (text, "qwen")
    }

    private func personalModel(named folder: String) async -> WhisperModel? {
        if let cached = personalModels[folder] { return cached }
        guard let url = PersonalModels.url(named: folder) else { return nil }
        guard let model = try? await WhisperModel.fromDirectory(url) else { return nil }
        personalModels[folder] = model
        return model
    }

    private func whisperText(_ model: WhisperModel, _ audio: [Float]) -> String {
        inferLock.lock()
        defer { inferLock.unlock() }
        return Self.tidy(model.generate(
            audio: MLXArray(audio),
            generationParameters: STTGenerateParameters(language: "zh")
        ).text.trimmingCharacters(in: .whitespacesAndNewlines))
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
        emitLine(
            turnId: stream.turnId,
            track: stream.track,
            overlap: stream.overlap,
            names: stream.overlap ? stream.overlapNames : [],
            committed: committed,
            tentative: tentative,
            isFinal: isFinal,
            started: started
        )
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
        let profile = binder.resolveSpeaker(
            trackId: track,
            audioChannel: 1,
            durationSeconds: 0,
            isOverlap: overlap,
            embedding: nil
        )
        let elapsed = max(0, Int(started.duration(to: .now) / .milliseconds(1)))
        let turn = CaptionTurn(
            turnId: turnId,
            seq: turnSerial,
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
        if isFinal {
            lock.lock()
            closedTurns.removeAll { $0 == turnId }
            closedTurns.append(turnId)
            if closedTurns.count > 32 { closedTurns.removeFirst() }
            lock.unlock()
            if committed.count >= 2 {
                recentContext = String(committed.suffix(24))
            }
        }
    }

    /// Keep a voice on the same slot when Sortformer swaps the index.
    private func stableTrack(_ track: Int, audio: [Float]) async -> Int {
        let sample = Self.voiceSample(Self.forRecognition(audio, floor: noiseFloor))
        guard sample.count >= 8_000, let embedder else { return track }
        guard let vector = try? await embedder.embed(audio: sample) else { return track }
        var bestTrack = track
        var bestScore = trackVoice[track].map { CampPlusEmbedder.cosine(vector, $0) } ?? 0
        let own = bestScore
        for (other, reference) in trackVoice where other != track {
            let score = CampPlusEmbedder.cosine(vector, reference)
            if score > bestScore {
                bestScore = score
                bestTrack = other
            }
        }
        let chosen = (bestTrack != track && bestScore >= 0.62 && bestScore > own + 0.08) ? bestTrack : track
        if chosen != track {
            trackAlias[track] = chosen
        }
        if let person = binder.enrolledMatch(for: vector) {
            let bound = binder.speakerId(for: chosen)
            if bound == nil || bound == person {
                binder.overrideBinding(trackId: chosen, speakerId: person)
            }
        }
        if let old = trackVoice[chosen], old.count == vector.count {
            let mixed = zip(old, vector).map { 0.8 * $0 + 0.2 * $1 }
            trackVoice[chosen] = AnchorSlotBinder.l2Normalize(mixed)
        } else {
            trackVoice[chosen] = vector
        }
        return chosen
    }

    private func canonical(_ track: Int) -> Int {
        var seen = Set<Int>()
        var current = track
        while let next = trackAlias[current], seen.insert(current).inserted {
            current = next
        }
        return current
    }

    private func name(for track: Int) -> String {
        binder.resolveSpeaker(
            trackId: canonical(track),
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

private struct PendingTurn {
    var audio: [Float]
    var origin: Int
    var turnId: String
}

private struct SpeechSpan {
    var speaker: Int
    var start: Int
    var end: Int
    var tentative: Bool
}

private final class Stream {
    var pending: [Float] = []
    var state: VadStreamState?
    var utterance: [Float] = []
    var speaking = false
    var vadOpen = false
    var belowFloor = 0
    var sincePreview = 0
    var track = 0
    var overlap = false
    var overlapNames: [String] = []
    var sampleOrigin = 0
    var started = ContinuousClock.now
    var turnId = ""
    var stabilizer = LocalAgreementStabilizer(agreementWindow: 2)
}
#endif
