import SwiftUI
import MingShengCore
import MingShengML
import MingShengCompanion
#if os(iOS)
import UIKit
#endif

public extension Color {
    init(hex: String) {
        let cleaned = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        var int: UInt64 = 0
        Scanner(string: cleaned).scanHexInt64(&int)
        let r = Double((int >> 16) & 0xFF) / 255.0
        let g = Double((int >> 8) & 0xFF) / 255.0
        let b = Double(int & 0xFF) / 255.0
        self.init(.sRGB, red: r, green: g, blue: b, opacity: 1.0)
    }
}

@MainActor
public final class CaptionViewModel: ObservableObject {
    @Published public var turns: [CaptionTurn] = []
    @Published public var speakers: [SpeakerProfile] = []
    @Published public var loraFolders: [String] = []
    @Published public var showPeople = false
    @Published public var fontSize: CGFloat
    @Published public var isDarkMode: Bool = true
    @Published public var isPaused: Bool = false
    @Published public var isAutoScrollPaused: Bool = false
    @Published public var statusText: String
    @Published public var behindSeconds: Double = 0
    @Published public var reassigningTurn: CaptionTurn?
    @Published public var showBigScreen: Bool = false
    @Published public var browserURL: String?
    @Published public var browserError: String?
    @Published public var shareHint: String?
    @Published public private(set) var isRemoteDisplay = false

    @Published public var hintText: String

    @Published public var downloadFraction: Double?
    @Published public var showModels = false
    @Published public var storedModels: [StoredModel] = []
    @Published public var pendingDelete: StoredModel?

    private var engine: SpeechEngine
    private var heldTurns: [CaptionTurn] = []
    private var retiredTurns: [String] = []
    private let companionServer = CompanionServer()
    private let browserDisplay = BrowserDisplayServer()
    private let share = SharePlayCoordinator.shared
    private var didStartEngine = false

    public init(engine: SpeechEngine? = nil) {
        #if os(tvOS)
        self.engine = engine ?? MockDinnerReplayEngine()
        #else
        self.engine = engine ?? TableSpeechEngine()
        #endif
        #if os(tvOS)
        self.fontSize = 64
        self.statusText = "等待共享"
        self.hintText = ""
        #else
        self.fontSize = 36
        self.statusText = "下载中"
        self.hintText = ""
        #endif
        share.startListening()
        share.snapshotProvider = { [weak self] in
            self?.snapshotMessages() ?? []
        }
        share.onRemoteMessage = { [weak self] message in
            self?.apply(message, fromShare: true)
        }
        share.onBecameRemoteDisplay = { [weak self] in
            await self?.enterRemoteDisplay()
        }
        share.onShareEnded = { [weak self] in
            self?.noteShareEnded()
        }
        browserDisplay.onClientMessage = { [weak self] message in
            Task { @MainActor in
                self?.apply(message, fromShare: false)
            }
        }
        browserDisplay.onRunningChange = { [weak self] running, error in
            Task { @MainActor in
                guard let self else { return }
                if running {
                    if let ip = LanAddress.bestIPv4() {
                        self.browserURL = "http://\(ip):\(self.browserDisplay.port)"
                        self.browserError = nil
                    } else {
                        self.browserURL = nil
                        self.browserError = "请连接 Wi-Fi。"
                    }
                } else if let error {
                    self.browserError = error
                    self.browserURL = nil
                }
            }
        }
        if let saved = Self.loadSpeakers() {
            speakers = saved
        }
        refreshLoRAFolders()
    }

    private static let speakersKey = "mingsheng.speakers"

    private static let stockIDs: Set<String> = ["grandpa", "mom", "son", "daughter", "guest"]

    private static func loadSpeakers() -> [SpeakerProfile]? {
        guard let data = UserDefaults.standard.data(forKey: speakersKey),
              let saved = try? JSONDecoder().decode([SpeakerProfile].self, from: data),
              !saved.isEmpty else { return nil }
        if Set(saved.map(\.id)) == stockIDs { return nil }
        return saved
    }

    private func saveSpeakers() {
        guard let data = try? JSONEncoder().encode(speakers) else { return }
        UserDefaults.standard.set(data, forKey: Self.speakersKey)
        engine.setProfiles(speakers)
    }

    public func addSpeaker(named raw: String) {
        let name = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return }
        let palette: [SpeakerColorKey] = [.spk1, .spk2, .spk3, .spk4, .spk5, .grandpa]
        let id = "p-\(UUID().uuidString.prefix(8))"
        speakers.append(SpeakerProfile(id: id, name: name, colorKey: palette[speakers.count % palette.count]))
        saveSpeakers()
    }

    public func removeSpeaker(id: String) {
        speakers.removeAll { $0.id == id }
        saveSpeakers()
    }

    public func setLoRA(_ folder: String?, for id: String) {
        guard let index = speakers.firstIndex(where: { $0.id == id }) else { return }
        speakers[index].loraFolder = folder
        saveSpeakers()
    }

    public func refreshLoRAFolders() {
        #if os(tvOS)
        loraFolders = []
        #else
        loraFolders = PersonalModels.folders().map(\.name)
        #endif
    }

    public func startSessionIfNeeded() {
        guard !didStartEngine, !isRemoteDisplay else { return }
        #if os(tvOS)
        return
        #else
        didStartEngine = true
        isPaused = false
        if !(engine is MockDinnerReplayEngine) {
            statusText = "下载中"
            hintText = ""
        }
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true
        #endif
        try? companionServer.start()
        engine.setFetchProgress { [weak self] update in
            Task { @MainActor in
                guard let self else { return }
                self.downloadFraction = update.fraction
                self.statusText = "下载中"
                self.hintText = "\(update.name) \(update.note)"
                self.refreshModels()
            }
        }
        Task {
            do {
                try await engine.start(profiles: speakers) { [weak self] message in
                    Task { @MainActor in
                        self?.apply(message, fromShare: false)
                    }
                }
            } catch {
                await MainActor.run {
                    self.downloadFraction = nil
                    self.statusText = "下载失败"
                    self.hintText = (error as? LocalizedError)?.errorDescription ?? "下载失败"
                    self.didStartEngine = false
                    #if os(iOS)
                    UIApplication.shared.isIdleTimerDisabled = false
                    #endif
                }
            }
        }
        #endif
    }

    public func togglePause() {
        isPaused.toggle()
        statusText = isPaused ? "已暂停" : (isRemoteDisplay ? "显示中" : "正在听")
        if !isPaused {
            for turn in heldTurns { upsert(turn) }
            heldTurns.removeAll()
        }
    }

    public func increaseFont() { fontSize = min(72, fontSize + 4) }
    public func decreaseFont() { fontSize = max(28, fontSize - 4) }

    public func reassign(turnId: String, to newSpeakerId: String) {
        if isRemoteDisplay {
            if let idx = turns.firstIndex(where: { $0.turnId == turnId }),
               let profile = speakers.first(where: { $0.id == newSpeakerId }) {
                turns[idx].speakerId = profile.id
                turns[idx].speakerName = profile.name
                turns[idx].colorKey = profile.colorKey
                turns[idx].isOverlap = false
                turns[idx].overlapSpeakers = []
            }
            share.send(.reassignSpeaker(turnId: turnId, newSpeakerId: newSpeakerId))
            reassigningTurn = nil
            return
        }
        Task {
            await engine.reassignSpeaker(turnId: turnId, newSpeakerId: newSpeakerId)
            let vector = engine.voiceprint(for: newSpeakerId)
            await MainActor.run {
                guard let vector, let index = speakers.firstIndex(where: { $0.id == newSpeakerId }) else { return }
                speakers[index].embedding = vector
                speakers[index].isFrozen = true
                saveSpeakers()
            }
        }
        if let index = turns.firstIndex(where: { $0.turnId == turnId }),
           let profile = speakers.first(where: { $0.id == newSpeakerId }) {
            let previousId = turns[index].speakerId
            let sameVoice = previousId.hasPrefix("track-")
            for cursor in turns.indices where turns[cursor].turnId == turnId || (sameVoice && turns[cursor].speakerId == previousId) {
                turns[cursor].speakerId = profile.id
                turns[cursor].speakerName = profile.name
                turns[cursor].colorKey = profile.colorKey
                turns[cursor].isOverlap = false
                turns[cursor].overlapSpeakers = []
            }
            relay(.captionUpsert(turns[index]), fromShare: false)
        }
        reassigningTurn = nil
    }

    public func retryDownload() {
        didStartEngine = false
        startSessionIfNeeded()
    }

    public func refreshModels() {
        #if os(tvOS)
        storedModels = []
        #else
        storedModels = ModelMirror.storedModels()
        #endif
    }

    public func deletePendingModel() {
        guard let pendingDelete else { return }
        #if !os(tvOS)
        ModelMirror.deleteStoredModel(id: pendingDelete.id)
        #endif
        self.pendingDelete = nil
        refreshModels()
    }

    public func beginSharePlay() async {
        shareHint = await share.beginSharePlay()
        if share.isSharing, shareHint == nil {
            statusText = isRemoteDisplay ? "显示中" : "共享中"
        }
    }

    public func endSharePlay() {
        share.endSharePlay()
    }

    public func toggleBrowserDisplay() {
        #if os(iOS)
        if browserURL != nil {
            browserDisplay.stop()
            browserURL = nil
            browserError = nil
            return
        }
        browserError = nil
        do {
            try browserDisplay.start()
            publishBrowserSnapshot()
        } catch {
            browserError = "无法打开"
        }
        #endif
    }

    private func enterRemoteDisplay() async {
        isRemoteDisplay = true
        await engine.stop()
        didStartEngine = false
        statusText = "显示中"
    }

    private func noteShareEnded() {
        if isRemoteDisplay {
            isRemoteDisplay = false
            #if os(tvOS)
            statusText = "等待共享"
            turns = []
            #else
            statusText = "已结束"
            startSessionIfNeeded()
            #endif
        } else if didStartEngine {
            statusText = isPaused ? "已暂停" : "正在听"
        }
    }

    private func apply(_ message: CompanionMessage, fromShare: Bool) {
        switch message {
        case let .sessionControl(action):
            if action.hasPrefix("pace ") {
                behindSeconds = Double(action.dropFirst(5)) ?? 0
                if !isPaused, statusText != "下载中", statusText != "下载失败" {
                    statusText = behindSeconds >= 1 ? "处理中" : (isRemoteDisplay ? "显示中" : "正在听")
                }
                return
            }
            isPaused = action == "pause"
            statusText = isPaused ? "已暂停" : (isRemoteDisplay ? "显示中" : "正在听")
            if !fromShare { relay(message, fromShare: true) }
            return
        case let .reassignSpeaker(turnId, newSpeakerId):
            guard !isRemoteDisplay else { return }
            reassign(turnId: turnId, to: newSpeakerId)
            return
        case let .hello(_, _, _, remoteSpeakers):
            if !remoteSpeakers.isEmpty { speakers = remoteSpeakers }
            if isRemoteDisplay {
                statusText = "显示中"
            } else if !isPaused {
                downloadFraction = nil
                statusText = "正在听"
                hintText = ""
            }
        case let .captionUpsert(turn):
            if isPaused, !isRemoteDisplay {
                hold(turn)
            } else {
                upsert(turn)
            }
        }
        if !fromShare {
            relay(message, fromShare: false)
        }
    }

    private func upsert(_ turn: CaptionTurn) {
        if turn.isFinal, turn.committedText.isEmpty, turn.tentativeText.isEmpty {
            if let idx = turns.firstIndex(where: { $0.turnId == turn.turnId }),
               !turns[idx].tentativeText.isEmpty,
               turns[idx].tentativeText != "…" {
                turns[idx].committedText = turns[idx].tentativeText
                turns[idx].tentativeText = ""
                turns[idx].isFinal = true
                retire(turn.turnId)
                return
            }
            turns.removeAll { $0.turnId == turn.turnId }
            retire(turn.turnId)
            return
        }
        if let idx = turns.firstIndex(where: { $0.turnId == turn.turnId }) {
            if turns[idx].isFinal, !turn.isFinal { return }
            turns[idx] = turn
            if turn.isFinal { retire(turn.turnId) }
        } else if retiredTurns.contains(turn.turnId), !turn.isFinal {
            return
        } else {
            turns.append(turn)
            if turns.count > 300 {
                turns.removeFirst(turns.count - 300)
            }
            if turn.isFinal { retire(turn.turnId) }
        }
    }

    private func retire(_ turnId: String) {
        retiredTurns.removeAll { $0 == turnId }
        retiredTurns.append(turnId)
        if retiredTurns.count > 32 { retiredTurns.removeFirst() }
    }

    private func hold(_ turn: CaptionTurn) {
        if let idx = heldTurns.firstIndex(where: { $0.turnId == turn.turnId }) {
            heldTurns[idx] = turn
        } else {
            heldTurns.append(turn)
        }
    }

    private func relay(_ message: CompanionMessage, fromShare: Bool) {
        if !fromShare {
            share.send(message)
        }
        companionServer.broadcast(message)
        browserDisplay.broadcast(message)
        publishBrowserSnapshot()
    }

    private func snapshotMessages() -> [CompanionMessage] {
        var messages: [CompanionMessage] = [
            .hello(protocolVersion: 1, deviceName: "明声", engine: engine.engineName, speakers: speakers)
        ]
        messages.append(contentsOf: turns.map { .captionUpsert($0) })
        return messages
    }

    private func publishBrowserSnapshot() {
        browserDisplay.setSnapshot(snapshotMessages())
    }
}

/// Full-screen caption canvas for iPhone, Apple Silicon Mac, and Apple TV.
public struct CaptionCanvasView: View {
    @StateObject private var vm: CaptionViewModel
    @Environment(\.verticalSizeClass) private var verticalSizeClass

    @MainActor
    public init(viewModel: CaptionViewModel? = nil) {
        _vm = StateObject(wrappedValue: viewModel ?? CaptionViewModel())
    }

    private var surface: Color { vm.isDarkMode ? Color(hex: "#141619") : Color(hex: "#F8F7F4") }
    private var ink: Color { vm.isDarkMode ? Color(hex: "#F2EFE9") : Color(hex: "#1C1E21") }
    private var mute: Color { vm.isDarkMode ? Color(hex: "#A8B0BA") : Color(hex: "#595F66") }

    public var body: some View {
        ZStack(alignment: .bottom) {
            surface.ignoresSafeArea()
            VStack(spacing: 0) {
                topBar
                Rectangle().fill(mute.opacity(0.22)).frame(height: 1)
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 28) {
                            if vm.turns.isEmpty {
                                emptyState
                            }
                            ForEach(vm.turns) { turn in
                                TurnRowView(turn: turn, fontSize: vm.fontSize, isDarkMode: vm.isDarkMode) {
                                    vm.reassigningTurn = turn
                                }
                                .id(turn.turnId)
                            }
                            Color.clear.frame(height: 48).id("bottom-anchor")
                        }
                        .padding(.horizontal, 20)
                        .padding(.vertical, 16)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .simultaneousGesture(DragGesture(minimumDistance: 24).onChanged { _ in
                        if !vm.turns.isEmpty { vm.isAutoScrollPaused = true }
                    })
                    .onChange(of: vm.turns) { _, _ in
                        guard !vm.isAutoScrollPaused else { return }
                        withAnimation(.easeOut(duration: 0.22)) {
                            proxy.scrollTo("bottom-anchor", anchor: .bottom)
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            if vm.isAutoScrollPaused, !vm.turns.isEmpty {
                Button {
                    vm.isAutoScrollPaused = false
                } label: {
                    Text("回到最新")
                        .font(.system(size: 22, weight: .bold))
                        .padding(.horizontal, 28)
                        .padding(.vertical, 14)
                        .background(ink)
                        .foregroundStyle(surface)
                        .clipShape(Capsule())
                }
                .buttonStyle(.plain)
                .padding(.bottom, 28)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(surface.ignoresSafeArea())
        .onAppear { vm.startSessionIfNeeded() }
        .sheet(item: $vm.reassigningTurn) { turn in
            PeopleSheet(vm: vm, turn: turn, ink: ink, mute: mute, surface: surface)
                #if os(iOS) || os(macOS)
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
                .presentationBackground(surface)
                #endif
        }
        .sheet(isPresented: $vm.showPeople) {
            PeopleSheet(vm: vm, turn: nil, ink: ink, mute: mute, surface: surface)
                #if os(iOS) || os(macOS)
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
                .presentationBackground(surface)
                #endif
        }
        .sheet(isPresented: $vm.showBigScreen) {
            bigScreenSheet
                #if os(iOS) || os(macOS)
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
                .presentationBackground(surface)
                #endif
        }
        .sheet(isPresented: $vm.showModels) {
            modelSheet
                #if os(iOS) || os(macOS)
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)
                .presentationBackground(surface)
                #endif
        }
        .confirmationDialog(
            "删除后需重新下载。",
            isPresented: Binding(
                get: { vm.pendingDelete != nil },
                set: { if !$0 { vm.pendingDelete = nil } }
            ),
            titleVisibility: .visible
        ) {
            Button("删除", role: .destructive) { vm.deletePendingModel() }
            Button("取消", role: .cancel) { vm.pendingDelete = nil }
        }
    }

    private var emptyState: some View {
        VStack(alignment: .leading, spacing: 12) {
            if vm.statusText == "下载中" {
                if let fraction = vm.downloadFraction {
                    ProgressView(value: min(max(fraction, 0), 1))
                        .tint(ink)
                } else {
                    ProgressView()
                        .tint(ink)
                }
            }
            Text(vm.hintText)
                .font(.system(size: verticalSizeClass == .compact ? 16 : 18))
                .foregroundStyle(mute)
                .fixedSize(horizontal: false, vertical: true)
                .opacity(vm.hintText.isEmpty ? 0 : 1)
            if vm.statusText == "下载失败" {
                Button("重试") { vm.retryDownload() }
                    .font(.system(size: 17, weight: .semibold))
                    .padding(.horizontal, 18)
                    .padding(.vertical, 10)
                    .foregroundStyle(surface)
                    .background(ink)
                    .clipShape(Capsule())
                    .buttonStyle(.plain)
            }
        }
        .padding(.top, verticalSizeClass == .compact ? 4 : 8)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var topBar: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(vm.isPaused || vm.behindSeconds >= 1 ? Color(hex: "#F5B841") : Color(hex: "#5ED4B3"))
                .frame(width: 8, height: 8)
            Text(statusLabel)
                .font(.system(size: 15, weight: .medium))
                .foregroundStyle(ink)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
                .layoutPriority(1)
            Spacer(minLength: 4)
            HStack(spacing: 0) {
                icon("minus", label: "减小字号", chrome: false, action: vm.decreaseFont)
                icon("plus", label: "增大字号", chrome: false, action: vm.increaseFont)
            }
            .overlay(Capsule().stroke(mute.opacity(0.35), lineWidth: 1))
            icon(vm.isDarkMode ? "sun.max" : "moon", label: vm.isDarkMode ? "浅色模式" : "深色模式") {
                vm.isDarkMode.toggle()
            }
            icon(vm.isPaused ? "play.fill" : "pause.fill", label: vm.isPaused ? "继续" : "暂停", prominent: true, action: vm.togglePause)
            #if !os(tvOS)
            icon("tv", label: "大屏") { vm.showBigScreen = true }
            icon("person.2", label: "人") {
                vm.refreshLoRAFolders()
                vm.showPeople = true
            }
            icon("internaldrive", label: "模型") {
                vm.refreshModels()
                vm.showModels = true
            }
            #endif
        }
        .padding(.horizontal, 12)
        .padding(.vertical, verticalSizeClass == .compact ? 4 : 8)
    }

    private var statusLabel: String {
        if vm.behindSeconds >= 1, !vm.isPaused, vm.statusText == "处理中" {
            return "处理中 \(Int(vm.behindSeconds.rounded()))s"
        }
        return vm.statusText
    }

    private func icon(
        _ system: String,
        label: String,
        prominent: Bool = false,
        chrome: Bool = true,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: system)
                .font(.system(size: 15, weight: .semibold))
                .frame(width: 34, height: 34)
                .foregroundStyle(prominent ? surface : ink)
                .background(prominent ? ink : Color.clear, in: Circle())
                .overlay(Circle().stroke(mute.opacity(chrome && !prominent ? 0.35 : 0), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }

    private var bigScreenSheet: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text("大屏")
                        .font(.system(size: 32, weight: .bold))
                        .foregroundStyle(ink)

                    VStack(alignment: .leading, spacing: 12) {
                        Text("同播共享")
                            .font(.system(size: 20, weight: .semibold))
                            .foregroundStyle(ink)
                        Text("FaceTime")
                            .font(.system(size: 16))
                            .foregroundStyle(mute)
                        if let shareHint = vm.shareHint {
                            Text(shareHint)
                                .font(.system(size: 16, weight: .semibold))
                                .foregroundStyle(Color(hex: "#9E3600"))
                        }
                        sheetButton("开始共享", filled: true) { Task { await vm.beginSharePlay() } }
                        sheetButton("停止共享", filled: false) { vm.endSharePlay() }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(vm.isDarkMode ? Color(hex: "#1E2228") : Color.white)
                    .clipShape(RoundedRectangle(cornerRadius: 16))

                    #if os(iOS)
                    VStack(alignment: .leading, spacing: 12) {
                        Text("浏览器")
                            .font(.system(size: 20, weight: .semibold))
                            .foregroundStyle(ink)
                        Text("Wi-Fi")
                            .font(.system(size: 16))
                            .foregroundStyle(mute)
                        if let browserURL = vm.browserURL {
                            Text(browserURL)
                                .font(.system(size: 20, weight: .semibold, design: .monospaced))
                                .foregroundStyle(ink)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        if let browserError = vm.browserError {
                            Text(browserError).foregroundStyle(Color(hex: "#9E3600"))
                        }
                        sheetButton(vm.browserURL == nil ? "打开" : "关闭", filled: true) {
                            vm.toggleBrowserDisplay()
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(vm.isDarkMode ? Color(hex: "#1E2228") : Color.white)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                    #endif
                }
                .padding(24)
                .frame(maxWidth: .infinity, alignment: .topLeading)
            }
            sheetButton("完成", filled: true) { vm.showBigScreen = false }
                .padding(.horizontal, 24)
                .padding(.bottom, 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(surface.ignoresSafeArea())
    }

    private var modelSheet: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text("模型")
                        .font(.system(size: 32, weight: .bold))
                        .foregroundStyle(ink)
                    ForEach(vm.storedModels) { model in
                        VStack(alignment: .leading, spacing: 8) {
                            HStack(alignment: .firstTextBaseline) {
                                Text(model.title)
                                    .font(.system(size: 20, weight: .semibold))
                                    .foregroundStyle(ink)
                                Spacer(minLength: 12)
                                Text(model.ready ? byteText(model.bytes) : "未下载")
                                    .font(.system(size: 15, weight: .medium))
                                    .foregroundStyle(mute)
                            }
                            HStack {
                                if !model.detail.isEmpty {
                                    Text(model.detail)
                                        .font(.system(size: 16))
                                        .foregroundStyle(mute)
                                }
                                Spacer(minLength: 8)
                                if model.ready {
                                    Button("删除") { vm.pendingDelete = model }
                                        .font(.system(size: 16, weight: .semibold))
                                        .foregroundStyle(Color(hex: "#9E3600"))
                                        .buttonStyle(.plain)
                                }
                            }
                        }
                        .padding(16)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(vm.isDarkMode ? Color(hex: "#1E2228") : Color.white)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                    }
                }
                .padding(24)
                .frame(maxWidth: .infinity, alignment: .topLeading)
            }
            VStack(spacing: 10) {
                if vm.storedModels.contains(where: { !$0.ready }) || vm.statusText == "下载失败" {
                    sheetButton("下载", filled: false) { vm.retryDownload() }
                }
                sheetButton("完成", filled: true) { vm.showModels = false }
            }
            .padding(.horizontal, 24)
            .padding(.bottom, 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(surface.ignoresSafeArea())
        .onAppear { vm.refreshModels() }
    }

    private func sheetButton(_ title: String, filled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 17, weight: .semibold))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 14)
                .foregroundStyle(filled ? surface : ink)
                .background(filled ? ink : Color.clear)
                .overlay(Capsule().stroke(ink.opacity(filled ? 0 : 0.45), lineWidth: 1))
                .clipShape(Capsule())
        }
        .buttonStyle(.plain)
    }

    private func byteText(_ bytes: Int64) -> String {
        if bytes < 1024 { return "\(bytes) B" }
        if bytes < 1_048_576 { return String(format: "%.0f KB", Double(bytes) / 1024) }
        let mb = Double(bytes) / 1_048_576
        if mb >= 1024 { return String(format: "%.1f GB", mb / 1024) }
        return String(format: "%.0f MB", mb)
    }
}

private struct PeopleSheet: View {
    @ObservedObject var vm: CaptionViewModel
    let turn: CaptionTurn?
    let ink: Color
    let mute: Color
    let surface: Color
    @State private var draft = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text(turn == nil ? "人" : "这句话是谁说的？")
                        .font(.system(size: 32, weight: .bold))
                        .foregroundStyle(ink)
                    if let turn {
                        Text(turn.committedText + turn.tentativeText)
                            .font(.system(size: 18))
                            .foregroundStyle(mute)
                            .lineLimit(3)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if vm.speakers.isEmpty {
                        Text("添加一个人，再把听到的声音交给他。")
                            .font(.system(size: 17))
                            .foregroundStyle(mute)
                    }
                    ForEach(vm.speakers) { speaker in
                        personRow(speaker)
                    }
                    HStack(spacing: 12) {
                        TextField("名字", text: $draft)
                            .textFieldStyle(.roundedBorder)
                            .font(.system(size: 18))
                        Button("添加") {
                            vm.addSpeaker(named: draft)
                            draft = ""
                        }
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(ink)
                        .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(card)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                }
                .padding(24)
                .frame(maxWidth: .infinity, alignment: .topLeading)
            }
            Button(turn == nil ? "完成" : "取消") {
                vm.reassigningTurn = nil
                vm.showPeople = false
            }
            .font(.system(size: 17, weight: .semibold))
            .frame(maxWidth: .infinity)
            .padding(.vertical, 14)
            .foregroundStyle(surface)
            .background(ink)
            .clipShape(Capsule())
            .buttonStyle(.plain)
            .padding(.horizontal, 24)
            .padding(.bottom, 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(surface.ignoresSafeArea())
        .onAppear { vm.refreshLoRAFolders() }
    }

    private var card: Color {
        vm.isDarkMode ? Color(hex: "#1E2228") : Color.white
    }

    private func personRow(_ speaker: SpeakerProfile) -> some View {
        HStack(spacing: 12) {
            Button {
                guard let turn else { return }
                vm.reassign(turnId: turn.turnId, to: speaker.id)
            } label: {
                HStack(spacing: 12) {
                    Circle()
                        .fill(Color(hex: vm.isDarkMode ? speaker.colorKey.darkModeHex : speaker.colorKey.lightModeHex))
                        .frame(width: 14, height: 14)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(speaker.name)
                            .font(.system(size: 22, weight: .semibold))
                            .foregroundStyle(ink)
                        if let folder = speaker.loraFolder {
                            Text(folder)
                                .font(.system(size: 14, weight: .medium))
                                .foregroundStyle(mute)
                        }
                    }
                    Spacer(minLength: 0)
                    if turn?.speakerId == speaker.id {
                        Image(systemName: "checkmark")
                            .font(.system(size: 16, weight: .bold))
                            .foregroundStyle(ink)
                    }
                }
            }
            .buttonStyle(.plain)
            if !vm.loraFolders.isEmpty || speaker.loraFolder != nil {
                Menu {
                    Button("无模型") { vm.setLoRA(nil, for: speaker.id) }
                    ForEach(vm.loraFolders, id: \.self) { folder in
                        Button(folder) { vm.setLoRA(folder, for: speaker.id) }
                    }
                } label: {
                    Image(systemName: "waveform")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(speaker.loraFolder == nil ? mute : ink)
                        .frame(width: 36, height: 36)
                }
            }
            Button {
                vm.removeSpeaker(id: speaker.id)
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(Color(hex: "#9E3600"))
                    .frame(width: 36, height: 36)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("删除")
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(card)
        .clipShape(RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(turn?.speakerId == speaker.id ? ink.opacity(0.7) : Color.clear, lineWidth: 1.5)
        )
    }
}

public struct TurnRowView: View {
    public let turn: CaptionTurn
    public let fontSize: CGFloat
    public let isDarkMode: Bool
    public let onTapSpeaker: () -> Void

    private var speakerColor: Color {
        Color(hex: isDarkMode ? turn.colorKey.darkModeHex : turn.colorKey.lightModeHex)
    }

    private var tentativeColor: Color {
        Color(hex: isDarkMode ? "#A8B0BA" : "#595F66")
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button(action: onTapSpeaker) {
                HStack(spacing: 8) {
                    Text(turn.speakerName)
                        .font(.system(size: max(18, fontSize * 0.38), weight: .bold))
                        .foregroundStyle(speakerColor)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(speakerColor.opacity(0.16), in: Capsule())
                    if !turn.isFinal {
                        ProgressView()
                            .controlSize(.small)
                            .tint(speakerColor)
                    }
                }
            }
            .buttonStyle(.plain)

            if turn.committedText.isEmpty, turn.tentativeText == "…" {
                EmptyView()
            } else {
                (
                    Text(turn.committedText)
                        .foregroundStyle(speakerColor)
                        .fontWeight(.medium)
                    +
                    Text(turn.tentativeText)
                        .foregroundStyle(tentativeColor)
                        .underline(true, pattern: .dot, color: tentativeColor)
                )
                .font(.system(size: fontSize))
                .lineSpacing(8)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            if turn.isOverlap {
                Text("同时说话")
                    .font(.system(size: 16, weight: .bold))
                    .foregroundStyle(speakerColor)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .overlay(Capsule().stroke(speakerColor.opacity(0.7), lineWidth: 1.5))
            }
        }
        .padding(.leading, 16)
        .overlay(alignment: .leading) {
            RoundedRectangle(cornerRadius: 3)
                .fill(speakerColor)
                .frame(width: 4)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
