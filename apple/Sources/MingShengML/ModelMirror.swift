#if os(iOS) || os(macOS)
import FluidAudio
import Foundation

/// Hugging Face first. hf-mirror.com only if the official host does not answer.
public enum ModelMirror {
    static let official = "https://huggingface.co"
    static let mirror = "https://hf-mirror.com"
    private static let mirrorUntilKey = "mingsheng.mirrorUntil"

    private static var chosen: String?
    private static let choiceLock = NSLock()

    /// Points FluidAudio at Hugging Face, or at the mirror when Hugging Face does not answer
    /// and the Core ML files are not already on disk.
    static func prepareFluidAudio() async {
        guard !fluidModelsPresent() else { return }
        ModelRegistry.baseURL = await host()
    }

    static func shouldRetryOnMirror(_ error: Error) -> Bool {
        guard ModelRegistry.baseURL != mirror else { return false }
        if error is ModelSpeechError { return false }
        if error is URLError { return true }
        let ns = error as NSError
        if ns.domain == NSURLErrorDomain { return true }
        if let download = error as? DownloadError {
            switch download {
            case .rateLimited, .downloadFailed, .stalled, .invalidResponse, .htmlErrorResponse,
                    .networkDisabled, .modelNotFound, .invalidArtifact:
                return true
            case .modelMissing, .sizeLimitExceeded:
                return false
            }
        }
        let text = error.localizedDescription.lowercased()
        return text.contains("429") || text.contains("rate limit") || text.contains("timed out")
    }

    static func useMirror() {
        choiceLock.lock()
        chosen = mirror
        choiceLock.unlock()
        ModelRegistry.baseURL = mirror
        let until = Date().addingTimeInterval(6 * 60 * 60).timeIntervalSince1970
        UserDefaults.standard.set(until, forKey: mirrorUntilKey)
    }

    static func explain(_ error: Error) -> String {
        if let model = error as? ModelSpeechError, let text = model.errorDescription {
            return text
        }
        let text = error.localizedDescription.lowercased()
        if text.contains("429") || text.contains("rate limit") {
            return "请稍后再试"
        }
        if text.contains("network") || text.contains("offline") || text.contains("timed out")
            || text.contains("internet") || text.contains("连接") {
            return "请检查网络"
        }
        return "下载失败"
    }

    /// Called while the Qwen files themselves are transferring.
    static var onQwenProgress: (@Sendable (Double?, String) -> Void)?

    public static func storedModels() -> [StoredModel] {
        let repo = qwenRepo(for: HardwareTier.detectCurrent())
        let folder = repo.split(separator: "/").last.map(String.init) ?? repo
        let qwenURL = supportRootUnchecked()?.appendingPathComponent(folder, isDirectory: true)
        let qwenReady = qwenURL.map {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent(".complete").path)
        } ?? false
        var rows = [
            StoredModel(
                id: "qwen",
                title: "Qwen3-ASR",
                detail: "听写",
                bytes: qwenReady ? (qwenURL.map { byteSize(of: $0) } ?? 0) : 0,
                ready: qwenReady
            )
        ]
        let fluid = fluidRoot()
        for item in fluidFolders {
            let dir = modelDirectory(folder: item.folder, hint: item.hint, under: fluid)
            let ready = containsModel(dir)
            rows.append(StoredModel(
                id: item.id,
                title: item.title,
                detail: item.detail,
                bytes: ready ? byteSize(of: dir) : 0,
                ready: ready
            ))
        }
        let moss = mossRoot()
        let mossReady = FileManager.default.fileExists(
            atPath: moss.appendingPathComponent("model.mlpackage/Data/com.apple.CoreML/weights/weight.bin").path
        )
        rows.append(StoredModel(
            id: "moss",
            title: "MossFormer2",
            detail: "重叠",
            bytes: mossReady ? byteSize(of: moss) : 0,
            ready: mossReady
        ))
        return rows
    }

    public static func deleteStoredModel(id: String) {
        if id == "qwen" {
            if let root = try? supportRoot() {
                try? FileManager.default.removeItem(at: root)
            }
            return
        }
        if id == "moss" {
            try? FileManager.default.removeItem(at: mossRoot())
            return
        }
        guard let item = fluidFolders.first(where: { $0.id == id }) else { return }
        let dir = modelDirectory(folder: item.folder, hint: item.hint, under: fluidRoot())
        try? FileManager.default.removeItem(at: dir)
    }

    /// Two-speaker separator. Official host first, mirror if that fails.
    static func ensureMossPackage(progress: @escaping @Sendable (Double?, String) -> Void) async throws -> URL {
        let package = mossRoot().appendingPathComponent("model.mlpackage", isDirectory: true)
        let files: [(String, Int)] = [
            ("Manifest.json", 617),
            ("Data/com.apple.CoreML/model.mlmodel", 10_820_837),
            ("Data/com.apple.CoreML/weights/weight.bin", 187_584_512),
        ]
        let repo = "kkk4oru/mossformer2-ss-16k-coreml"
        for (index, file) in files.enumerated() {
            progress(Double(index) / Double(files.count), "\(index + 1)/\(files.count)")
            let dest = package.appendingPathComponent(file.0)
            if alreadyHave(dest, size: file.1) { continue }
            try FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            try await download(repo: repo, path: "model.mlpackage/\(file.0)", to: dest, expectedSize: file.1)
        }
        progress(1, "已下载")
        return package
    }

    private static func mossRoot() -> URL {
        fluidRoot().appendingPathComponent("mossformer2-ss", isDirectory: true)
    }

    /// A complete local copy of the MLX repo. Official host first, mirror if that fails.
    static func qwenDirectory(repo: String) async throws -> URL {
        let folder = repo.split(separator: "/").last.map(String.init) ?? repo
        let root = try supportRoot().appendingPathComponent(folder, isDirectory: true)
        let marker = root.appendingPathComponent(".complete")
        if FileManager.default.fileExists(atPath: marker.path) {
            return root
        }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let files = try await list(repo: repo)
        let needed = files.filter { $0.type == "file" }
        let total = max(needed.count, 1)
        for (index, file) in needed.enumerated() {
            onQwenProgress?(Double(index) / Double(total), "\(index + 1)/\(needed.count)")
            let dest = root.appendingPathComponent(file.path)
            if alreadyHave(dest, size: file.size) { continue }
            try FileManager.default.createDirectory(
                at: dest.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try await download(repo: repo, path: file.path, to: dest, expectedSize: file.size)
        }
        onQwenProgress?(1, "已下载")
        let config = root.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: config.path) else {
            throw ModelSpeechError.modelsUnavailable("下载未完成")
        }
        let contents = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        guard contents.contains(where: { $0.pathExtension == "safetensors" }) else {
            throw ModelSpeechError.modelsUnavailable("下载未完成")
        }
        try Data("ok".utf8).write(to: marker)
        return root
    }

    private struct TreeEntry: Decodable {
        let type: String
        let path: String
        let size: Int?
    }

    private static func host() async -> String {
        choiceLock.lock()
        let existing = chosen
        choiceLock.unlock()
        if let existing { return existing }
        if mirrorIsRemembered() {
            useMirror()
            return mirror
        }
        if await officialAnswers() {
            choiceLock.lock()
            if chosen == nil { chosen = official }
            let result = chosen ?? official
            choiceLock.unlock()
            return result
        }
        useMirror()
        return mirror
    }

    private static func officialAnswers() async -> Bool {
        guard let url = URL(string: "\(official)/api/models/mlx-community/Qwen3-ASR-0.6B-4bit/tree/main") else {
            return false
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 8
        request.httpMethod = "GET"
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 8
        config.timeoutIntervalForResource = 8
        config.waitsForConnectivity = false
        let probe = URLSession(configuration: config)
        do {
            let (_, response) = try await probe.data(for: request)
            let code = (response as? HTTPURLResponse)?.statusCode ?? 500
            return (200..<400).contains(code)
        } catch {
            return false
        }
    }

    private static func list(repo: String) async throws -> [TreeEntry] {
        let primary = await host()
        do {
            return try await list(repo: repo, host: primary)
        } catch {
            guard primary != mirror else { throw error }
            useMirror()
            return try await list(repo: repo, host: mirror)
        }
    }

    private static func list(repo: String, host: String) async throws -> [TreeEntry] {
        guard let url = URL(string: "\(host)/api/models/\(repo)/tree/main?recursive=true") else {
            throw ModelSpeechError.modelsUnavailable("地址无效")
        }
        let (data, response) = try await session.data(from: url)
        try check(response, what: "模型目录")
        do {
            return try JSONDecoder().decode([TreeEntry].self, from: data)
        } catch {
            throw ModelSpeechError.modelsUnavailable("无法读取")
        }
    }

    private static func download(repo: String, path: String, to dest: URL, expectedSize: Int?) async throws {
        let primary = await host()
        do {
            try await download(repo: repo, path: path, to: dest, expectedSize: expectedSize, host: primary)
        } catch {
            guard primary != mirror else { throw error }
            useMirror()
            try await download(repo: repo, path: path, to: dest, expectedSize: expectedSize, host: mirror)
        }
    }

    private static func download(
        repo: String,
        path: String,
        to dest: URL,
        expectedSize: Int?,
        host: String
    ) async throws {
        let escaped = path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? path
        guard let url = URL(string: "\(host)/\(repo)/resolve/main/\(escaped)") else {
            throw ModelSpeechError.modelsUnavailable("地址无效")
        }
        let (temp, response) = try await session.download(from: url)
        try check(response, what: path)
        if let expectedSize, byteCount(at: temp) != Int64(expectedSize) {
            try? FileManager.default.removeItem(at: temp)
            throw ModelSpeechError.modelsUnavailable("下载未完成")
        }
        if FileManager.default.fileExists(atPath: dest.path) {
            try FileManager.default.removeItem(at: dest)
        }
        try FileManager.default.moveItem(at: temp, to: dest)
    }

    private static func alreadyHave(_ url: URL, size: Int?) -> Bool {
        guard FileManager.default.fileExists(atPath: url.path) else { return false }
        guard let size else { return true }
        return byteCount(at: url) == Int64(size)
    }

    private static func byteCount(at url: URL) -> Int64? {
        guard let number = try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber else {
            return nil
        }
        return number.int64Value
    }

    private static func check(_ response: URLResponse, what _: String) throws {
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            if code == 429 {
                throw ModelSpeechError.modelsUnavailable("请稍后再试")
            }
            throw ModelSpeechError.modelsUnavailable("下载失败")
        }
    }

    private static func fluidModelsPresent() -> Bool {
        fluidFolders.allSatisfy { containsModel(fluidRoot().appendingPathComponent($0.folder, isDirectory: true)) }
    }

    private struct FluidFolder {
        let id: String
        let title: String
        let detail: String
        let folder: String
        let hint: String
    }

    private static let fluidFolders = [
        FluidFolder(id: "paraformer", title: "Paraformer", detail: "流式识别", folder: "paraformer-large-zh-coreml", hint: "paraformer"),
        FluidFolder(id: "vad", title: "Silero", detail: "语音活动检测", folder: "silero-vad-coreml", hint: "vad"),
        FluidFolder(id: "sortformer", title: "Sortformer", detail: "说话人分离", folder: "sortformer", hint: "sortformer"),
        FluidFolder(id: "campplus", title: "CAM++", detail: "声纹", folder: "campplus-coreml", hint: "camp"),
        FluidFolder(id: "localvqe", title: "LocalVQE", detail: "降噪", folder: "localvqe-coreml", hint: "localvqe"),
    ]

    private static func modelDirectory(folder: String, hint: String, under root: URL) -> URL {
        let direct = root.appendingPathComponent(folder, isDirectory: true)
        if containsModel(direct) { return direct }
        guard let children = try? FileManager.default.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) else { return direct }
        let needle = hint.lowercased()
        return children.first {
            $0.lastPathComponent.lowercased().contains(needle) && containsModel($0)
        } ?? direct
    }

    private static func qwenRepo(for tier: HardwareTier) -> String {
        switch tier {
        case .appleSiliconMac: return "mlx-community/Qwen3-ASR-1.7B-8bit"
        case .iPhonePro12GB: return "mlx-community/Qwen3-ASR-1.7B-4bit"
        case .iPhonePro8GB: return "mlx-community/Qwen3-ASR-0.6B-4bit"
        }
    }

    private static func mirrorIsRemembered() -> Bool {
        UserDefaults.standard.double(forKey: mirrorUntilKey) > Date().timeIntervalSince1970
    }

    private static func supportRootUnchecked() -> URL? {
        try? supportRoot()
    }

    private static func fluidRoot() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        return base.appendingPathComponent("FluidAudio/Models", isDirectory: true)
    }

    private static func containsModel(_ dir: URL) -> Bool {
        guard let files = try? FileManager.default.subpathsOfDirectory(atPath: dir.path) else { return false }
        return files.contains {
            $0.hasSuffix(".mlmodelc")
                || $0.contains(".mlmodelc/")
                || $0.hasSuffix("coremldata.bin")
                || $0.hasSuffix(".mlpackage")
        }
    }

    private static func byteSize(of url: URL) -> Int64 {
        guard let enumerator = FileManager.default.enumerator(
            at: url,
            includingPropertiesForKeys: [.fileSizeKey]
        ) else { return 0 }
        var total: Int64 = 0
        for case let file as URL in enumerator {
            total += Int64((try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        return total
    }

    private static func supportRoot() throws -> URL {
        guard let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            throw ModelSpeechError.modelsUnavailable("没有存储位置")
        }
        return base.appendingPathComponent("mingsheng-models", isDirectory: true)
    }

    private static let session: URLSession = {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 6 * 60 * 60
        config.waitsForConnectivity = true
        return URLSession(configuration: config)
    }()
}
#endif
