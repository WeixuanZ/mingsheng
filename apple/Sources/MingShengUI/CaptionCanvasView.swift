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
    @Published public var speakers: [SpeakerProfile] = SpeakerProfile.defaultFamily
    @Published public var fontSize: CGFloat
    @Published public var isDarkMode: Bool = true
    @Published public var isPaused: Bool = false
    @Published public var isAutoScrollPaused: Bool = false
    @Published public var statusText: String
    @Published public var reassigningTurn: CaptionTurn?
    @Published public var showBigScreen: Bool = false
    @Published public var browserURL: String?
    @Published public var browserError: String?
    @Published public var shareHint: String?
    @Published public private(set) var isRemoteDisplay = false

    @Published public var hintText: String

    @Published public var lapelConnected = false
    @Published public var downloadFraction: Double?
    @Published public var showModels = false
    @Published public var storedModels: [StoredModel] = []
    @Published public var pendingDelete: StoredModel?

    private var engine: SpeechEngine
    private var heldTurns: [CaptionTurn] = []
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
        self.statusText = "等待 iPhone 共享字幕"
        self.hintText = "这台屏幕只显示字幕。用 iPhone 上的明声开始共享。"
        #else
        self.fontSize = 48
        self.statusText = "正在下载"
        self.hintText = "第一次要联网。下完以后，不联网也能听。"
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
                        self.browserError = "先连上 Wi-Fi，才能把字送到别的屏幕。"
                    }
                } else if let error {
                    self.browserError = error
                    self.browserURL = nil
                }
            }
        }
    }

    public func startSessionIfNeeded() {
        guard !didStartEngine, !isRemoteDisplay else { return }
        #if os(tvOS)
        return
        #else
        didStartEngine = true
        isPaused = false
        if !(engine is MockDinnerReplayEngine) {
            statusText = "正在下载"
            hintText = "第一次要联网。下完以后，不联网也能听。"
        }
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true
        #endif
        try? companionServer.start()
        engine.setFetchProgress { [weak self] update in
            Task { @MainActor in
                guard let self else { return }
                self.downloadFraction = update.fraction
                self.statusText = "正在下载"
                self.hintText = "\(update.name)。\(update.note)"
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
                    self.statusText = "还没准备好"
                    self.hintText = (error as? LocalizedError)?.errorDescription ?? "模型没下完。请再试一次。"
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
        statusText = isPaused ? "画面停了，还在听" : (isRemoteDisplay ? "正在这块屏幕上显示" : "正在听")
        if !isPaused {
            for turn in heldTurns { upsert(turn) }
            heldTurns.removeAll()
        }
    }

    public func toggleLapel() {
        lapelConnected.toggle()
        engine.setLapelConnected(lapelConnected)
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
        Task { await engine.reassignSpeaker(turnId: turnId, newSpeakerId: newSpeakerId) }
        if let idx = turns.firstIndex(where: { $0.turnId == turnId }),
           let profile = speakers.first(where: { $0.id == newSpeakerId }) {
            turns[idx].speakerId = profile.id
            turns[idx].speakerName = profile.name
            turns[idx].colorKey = profile.colorKey
            turns[idx].isOverlap = false
            turns[idx].overlapSpeakers = []
            relay(.captionUpsert(turns[idx]), fromShare: false)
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
            statusText = isRemoteDisplay ? "正在这块屏幕上显示" : "正在共享"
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
            browserError = "打不开。过一会儿再试。"
        }
        #endif
    }

    private func enterRemoteDisplay() async {
        isRemoteDisplay = true
        await engine.stop()
        didStartEngine = false
        statusText = "正在这块屏幕上显示"
    }

    private func noteShareEnded() {
        if isRemoteDisplay {
            isRemoteDisplay = false
            #if os(tvOS)
            statusText = "等待 iPhone 共享字幕"
            turns = []
            #else
            statusText = "共享已结束"
            startSessionIfNeeded()
            #endif
        } else if didStartEngine {
            statusText = isPaused ? "画面停了，还在听" : "正在听"
        }
    }

    private func apply(_ message: CompanionMessage, fromShare: Bool) {
        switch message {
        case let .sessionControl(action):
            isPaused = action == "pause"
            statusText = isPaused ? "画面停了，还在听" : (isRemoteDisplay ? "正在这块屏幕上显示" : "正在听")
            if !fromShare { relay(message, fromShare: true) }
            return
        case let .reassignSpeaker(turnId, newSpeakerId):
            guard !isRemoteDisplay else { return }
            reassign(turnId: turnId, to: newSpeakerId)
            return
        case let .hello(_, _, _, remoteSpeakers):
            if !remoteSpeakers.isEmpty { speakers = remoteSpeakers }
            if isRemoteDisplay {
                statusText = "正在这块屏幕上显示"
            } else if !isPaused {
                downloadFraction = nil
                statusText = "正在听"
                hintText = "请说话。灰字还没定，停一下就写成实线。点一下名字，记住是谁。"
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
        if let idx = turns.firstIndex(where: { $0.turnId == turn.turnId }) {
            turns[idx] = turn
        } else {
            turns.append(turn)
        }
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
                        LazyVStack(alignment: .leading, spacing: 34) {
                            if vm.turns.isEmpty {
                                emptyState
                            }
                            ForEach(vm.turns) { turn in
                                TurnRowView(turn: turn, fontSize: vm.fontSize, isDarkMode: vm.isDarkMode) {
                                    vm.reassigningTurn = turn
                                }
                                .id(turn.turnId)
                            }
                            Color.clear.frame(height: 96).id("bottom-anchor")
                        }
                        .padding(.horizontal, 20)
                        .padding(.vertical, verticalSizeClass == .compact ? 8 : 20)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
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
        .onAppear { vm.startSessionIfNeeded() }
        .sheet(item: $vm.reassigningTurn) { turn in
            reassignSheet(turn)
        }
        .sheet(isPresented: $vm.showBigScreen) {
            bigScreenSheet
        }
        .sheet(isPresented: $vm.showModels) {
            modelSheet
        }
        .confirmationDialog(
            "删掉之后要重新下载。",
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
            if vm.statusText == "正在下载" {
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
            if vm.statusText == "还没准备好" {
                Button("再试一次") { vm.retryDownload() }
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
                .fill(vm.isPaused ? Color(hex: "#F5B841") : Color(hex: "#5ED4B3"))
                .frame(width: 8, height: 8)
            Text(vm.statusText)
                .font(.system(size: 15, weight: .medium))
                .foregroundStyle(ink)
                .lineLimit(1)
            Spacer(minLength: 4)
            icon("textformat.size.smaller", label: "字小一点", action: vm.decreaseFont)
            icon("textformat.size.larger", label: "字大一点", action: vm.increaseFont)
            icon(vm.isDarkMode ? "sun.max" : "moon", label: vm.isDarkMode ? "换成浅色" : "换成深色") {
                vm.isDarkMode.toggle()
            }
            icon(vm.isPaused ? "play.fill" : "pause.fill", label: vm.isPaused ? "继续" : "暂停", prominent: true, action: vm.togglePause)
            #if !os(tvOS)
            icon("tv", label: "放到大屏幕") { vm.showBigScreen = true }
            icon("internaldrive", label: "手机里的模型") {
                vm.refreshModels()
                vm.showModels = true
            }
            #endif
        }
        .padding(.horizontal, 12)
        .padding(.vertical, verticalSizeClass == .compact ? 4 : 8)
    }

    private func icon(
        _ system: String,
        label: String,
        prominent: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: system)
                .font(.system(size: 15, weight: .semibold))
                .frame(width: 34, height: 34)
                .foregroundStyle(prominent ? surface : ink)
                .background(prominent ? ink : Color.clear, in: Circle())
                .overlay(Circle().stroke(mute.opacity(prominent ? 0 : 0.35), lineWidth: 1))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }

    private func reassignSheet(_ turn: CaptionTurn) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("这句话是谁说的？")
                .font(.system(size: 28, weight: .bold))
                .foregroundStyle(ink)
            Text(turn.committedText + turn.tentativeText)
                .font(.system(size: 18))
                .foregroundStyle(mute)
                .lineLimit(3)
            ForEach(vm.speakers) { speaker in
                Button {
                    vm.reassign(turnId: turn.turnId, to: speaker.id)
                } label: {
                    HStack(spacing: 12) {
                        Circle().fill(Color(hex: vm.isDarkMode ? speaker.colorKey.darkModeHex : speaker.colorKey.lightModeHex)).frame(width: 14, height: 14)
                        Text(speaker.name).font(.system(size: 22, weight: .semibold))
                        Spacer()
                    }
                    .padding(.vertical, 12)
                    .padding(.horizontal, 4)
                }
                .buttonStyle(.plain)
            }
            Button("取消") { vm.reassigningTurn = nil }
                .font(.system(size: 18, weight: .semibold))
                .padding(.top, 4)
        }
        .padding(28)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(surface)
    }

    private var bigScreenSheet: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                Text("放到大屏幕")
                    .font(.system(size: 32, weight: .bold))
                    .foregroundStyle(ink)
                Text("字还是这么大，不是把手机画面投出去。")
                    .font(.system(size: 18))
                    .foregroundStyle(mute)
                    .fixedSize(horizontal: false, vertical: true)

                VStack(alignment: .leading, spacing: 10) {
                    Text("一起看")
                        .font(.system(size: 22, weight: .bold))
                    Text("用 FaceTime 接到 Apple TV、iPad 或 Mac。对方也要打开明声。")
                        .font(.system(size: 17))
                        .foregroundStyle(mute)
                        .fixedSize(horizontal: false, vertical: true)
                    if let shareHint = vm.shareHint {
                        Text(shareHint)
                            .font(.system(size: 16, weight: .semibold))
                            .foregroundStyle(Color(hex: "#9E3600"))
                    }
                    HStack(spacing: 10) {
                        Button("开始共享") { Task { await vm.beginSharePlay() } }
                            .buttonStyle(.borderedProminent)
                        Button("停止共享") { vm.endSharePlay() }
                            .buttonStyle(.bordered)
                    }
                }
                .padding(18)
                .background(vm.isDarkMode ? Color(hex: "#1E2228") : Color.white)
                .clipShape(RoundedRectangle(cornerRadius: 16))

                #if os(iOS)
                VStack(alignment: .leading, spacing: 10) {
                    Text("用浏览器打开")
                        .font(.system(size: 22, weight: .bold))
                    Text("连同一个 Wi-Fi，在电脑、平板或电视的浏览器里打开下面的地址。不用安装。")
                        .font(.system(size: 17))
                        .foregroundStyle(mute)
                        .fixedSize(horizontal: false, vertical: true)
                    if let browserURL = vm.browserURL {
                        Text(browserURL)
                            .font(.system(size: 22, weight: .semibold, design: .monospaced))
                            .foregroundStyle(ink)
                            .textSelection(.enabled)
                    }
                    if let browserError = vm.browserError {
                        Text(browserError).foregroundStyle(Color(hex: "#9E3600"))
                    }
                    Button(vm.browserURL == nil ? "打开" : "关掉") {
                        vm.toggleBrowserDisplay()
                    }
                    .buttonStyle(.borderedProminent)
                }
                .padding(18)
                .background(vm.isDarkMode ? Color(hex: "#1E2228") : Color.white)
                .clipShape(RoundedRectangle(cornerRadius: 16))
                #endif

                Button("完成") { vm.showBigScreen = false }
                    .font(.system(size: 18, weight: .semibold))
            }
            .padding(24)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(surface)
    }

    private var modelSheet: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("手机里的模型")
                    .font(.system(size: 32, weight: .bold))
                    .foregroundStyle(ink)
                Text("存在这台手机上，不会上传。下完就可以离线用。")
                    .font(.system(size: 17))
                    .foregroundStyle(mute)
                    .fixedSize(horizontal: false, vertical: true)
                ForEach(vm.storedModels) { model in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(model.title)
                                .font(.system(size: 20, weight: .semibold))
                                .foregroundStyle(ink)
                            Spacer()
                            Text(model.ready ? byteText(model.bytes) : "还没有")
                                .font(.system(size: 15, weight: .medium))
                                .foregroundStyle(mute)
                        }
                        Text(model.detail)
                            .font(.system(size: 16))
                            .foregroundStyle(mute)
                        if model.ready {
                            Button("删除") { vm.pendingDelete = model }
                                .font(.system(size: 16, weight: .semibold))
                                .foregroundStyle(Color(hex: "#9E3600"))
                                .buttonStyle(.plain)
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(vm.isDarkMode ? Color(hex: "#1E2228") : Color.white)
                    .clipShape(RoundedRectangle(cornerRadius: 16))
                }
                Button("再试一次") { vm.retryDownload() }
                    .buttonStyle(.borderedProminent)
                #if !os(tvOS)
                VStack(alignment: .leading, spacing: 8) {
                    Toggle(isOn: Binding(
                        get: { vm.lapelConnected },
                        set: { newValue in
                            if newValue != vm.lapelConnected { vm.toggleLapel() }
                        }
                    )) {
                        Text("使用领夹麦")
                            .font(.system(size: 18, weight: .semibold))
                    }
                    .tint(ink)
                    Text("平时不要开。这不是手机自己的麦克风。")
                        .font(.system(size: 16))
                        .foregroundStyle(mute)
                        .fixedSize(horizontal: false, vertical: true)
                    Text("只有爷爷另外戴了夹在衣领上的麦，并且这一路单独进了手机，才打开。打开后，这一路记成爷爷。手机只有一路声音时，打开了也没有变化。")
                        .font(.system(size: 16))
                        .foregroundStyle(mute)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(16)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(vm.isDarkMode ? Color(hex: "#1E2228") : Color.white)
                .clipShape(RoundedRectangle(cornerRadius: 16))
                #endif
                Button("完成") { vm.showModels = false }
                    .font(.system(size: 18, weight: .semibold))
            }
            .padding(24)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(surface)
        .onAppear { vm.refreshModels() }
    }

    private func byteText(_ bytes: Int64) -> String {
        if bytes < 1_048_576 { return "不到 1 MB" }
        let mb = Double(bytes) / 1_048_576
        if mb >= 1024 { return String(format: "%.1f GB", mb / 1024) }
        return String(format: "%.0f MB", mb)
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
                Text(turn.speakerName)
                    .font(.system(size: max(18, fontSize * 0.38), weight: .bold))
                    .foregroundStyle(speakerColor)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(speakerColor.opacity(0.16), in: Capsule())
            }
            .buttonStyle(.plain)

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
