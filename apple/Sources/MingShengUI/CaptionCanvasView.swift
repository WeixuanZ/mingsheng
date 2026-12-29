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
        self.statusText = "正在准备模型"
        self.hintText = "第一次从 Hugging Face 下载模型。如果那个网站打不开，会改用 hf-mirror.com。下完之后可以离线用。虚线是还没定的字，停顿之后变成实线。说话人要你点一下名字。"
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
                        self.browserError = "先连上 Wi-Fi，才能把字幕送到别的屏幕。"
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
            statusText = "正在准备模型"
        }
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true
        #endif
        try? companionServer.start()
        Task {
            do {
                try await engine.start(profiles: speakers) { [weak self] message in
                    Task { @MainActor in
                        self?.apply(message, fromShare: false)
                    }
                }
            } catch {
                await MainActor.run {
                    self.statusText = "还不能听"
                    self.hintText = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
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
        statusText = isPaused ? "屏幕停住，还在听" : (isRemoteDisplay ? "正在大屏上显示" : "正在听")
        if !isPaused {
            for turn in heldTurns { upsert(turn) }
            heldTurns.removeAll()
        }
    }

    public func toggleLapel() {
        lapelConnected.toggle()
        engine.setLapelConnected(lapelConnected)
        hintText = lapelConnected
            ? "领夹打开。麦克风的第二声道记成爷爷，并使用领夹模型。只有一个声道时，这一开关不起作用。"
            : "领夹关闭。麦克风合成一路，一桌人由 Sortformer 分开。点名字才会记住这一轨。"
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

    public func beginSharePlay() async {
        shareHint = await share.beginSharePlay()
        if share.isSharing, shareHint == nil {
            statusText = isRemoteDisplay ? "正在大屏上显示" : "正在共享到大屏"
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
            browserError = "打不开浏览器大屏。请确认没有别的程序占用端口。"
        }
        #endif
    }

    private func enterRemoteDisplay() async {
        isRemoteDisplay = true
        await engine.stop()
        didStartEngine = false
        statusText = "正在大屏上显示"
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
            statusText = isPaused ? "已暂停" : "正在听"
        }
    }

    private func apply(_ message: CompanionMessage, fromShare: Bool) {
        switch message {
        case let .sessionControl(action):
            isPaused = action == "pause"
            statusText = isPaused ? "已暂停" : (isRemoteDisplay ? "正在大屏上显示" : "正在听")
            if !fromShare { relay(message, fromShare: true) }
            return
        case let .reassignSpeaker(turnId, newSpeakerId):
            guard !isRemoteDisplay else { return }
            reassign(turnId: turnId, to: newSpeakerId)
            return
        case let .hello(_, _, _, remoteSpeakers):
            if !remoteSpeakers.isEmpty { speakers = remoteSpeakers }
            if isRemoteDisplay {
                statusText = "正在大屏上显示"
            } else if !isPaused {
                statusText = "正在听"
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
                        .padding(.horizontal, 28)
                        .padding(.vertical, 28)
                        .frame(maxWidth: 980, alignment: .leading)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .simultaneousGesture(DragGesture(minimumDistance: 18).onChanged { _ in
                        vm.isAutoScrollPaused = true
                    })
                    .onChange(of: vm.turns) { _, _ in
                        guard !vm.isAutoScrollPaused else { return }
                        withAnimation(.easeOut(duration: 0.22)) {
                            proxy.scrollTo("bottom-anchor", anchor: .bottom)
                        }
                    }
                }
            }
            if vm.isAutoScrollPaused {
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
    }

    private var emptyState: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(vm.statusText)
                .font(.system(size: 36, weight: .semibold))
                .foregroundStyle(ink)
            Text(vm.hintText)
                .font(.system(size: 20))
                .foregroundStyle(mute)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.top, 24)
        .frame(maxWidth: 640, alignment: .leading)
    }

    private var topBar: some View {
        HStack(alignment: .center, spacing: 16) {
            VStack(alignment: .leading, spacing: 2) {
                Text("明声")
                    .font(.system(size: 20, weight: .bold))
                    .foregroundStyle(ink)
                HStack(spacing: 8) {
                    Circle()
                        .fill(vm.isPaused ? Color(hex: "#F5B841") : Color(hex: "#5ED4B3"))
                        .frame(width: 9, height: 9)
                    Text(vm.statusText)
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(mute)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: 8)
            HStack(spacing: 8) {
                control("A−", action: vm.decreaseFont)
                Text("\(Int(vm.fontSize))")
                    .font(.system(size: 15, weight: .semibold, design: .rounded))
                    .foregroundStyle(mute)
                    .frame(minWidth: 28)
                control("A+", action: vm.increaseFont)
                control(vm.isDarkMode ? "浅色" : "深色") { vm.isDarkMode.toggle() }
                #if !os(tvOS)
                control(vm.lapelConnected ? "领夹开" : "领夹", prominent: vm.lapelConnected, action: vm.toggleLapel)
                #endif
                control(vm.isPaused ? "继续" : "暂停", prominent: true, action: vm.togglePause)
                #if !os(tvOS)
                control("大屏") { vm.showBigScreen = true }
                #endif
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 14)
    }

    private func control(_ title: String, prominent: Bool = false, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 16, weight: .semibold))
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .foregroundStyle(prominent ? surface : ink)
                .background(prominent ? ink : Color.clear)
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(mute.opacity(prominent ? 0 : 0.45), lineWidth: 1))
                .clipShape(RoundedRectangle(cornerRadius: 12))
        }
        .buttonStyle(.plain)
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
                Text("放到更大的屏幕")
                    .font(.system(size: 32, weight: .bold))
                    .foregroundStyle(ink)
                Text("两条路都可以。大屏上是同样的大字字幕，不是把手机画面缩小投过去。")
                    .font(.system(size: 18))
                    .foregroundStyle(mute)
                    .fixedSize(horizontal: false, vertical: true)

                VStack(alignment: .leading, spacing: 10) {
                    Text("SharePlay")
                        .font(.system(size: 22, weight: .bold))
                    Text("用 FaceTime 共享到 Apple TV、iPad 或 Mac。那些设备上的明声会显示完整字幕，字号按远处阅读来排。")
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
                    Text("浏览器")
                        .font(.system(size: 22, weight: .bold))
                    Text("同一 Wi-Fi 上的电脑、平板或电视浏览器打开下面的地址。不需要安装明声。")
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
                    Button(vm.browserURL == nil ? "打开浏览器大屏" : "关闭浏览器大屏") {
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
            .padding(28)
            .frame(maxWidth: 640, alignment: .leading)
        }
        .background(surface)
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
            .lineSpacing(fontSize * 0.45)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: fontSize * 16, alignment: .leading)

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
