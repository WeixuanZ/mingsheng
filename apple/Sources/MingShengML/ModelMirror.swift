#if os(iOS) || os(macOS)
import FluidAudio
import Foundation

/// Hugging Face first. hf-mirror.com only if the official host does not answer.
enum ModelMirror {
    static let official = "https://huggingface.co"
    static let mirror = "https://hf-mirror.com"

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
            case .downloadFailed, .stalled, .invalidResponse, .htmlErrorResponse, .networkDisabled, .modelNotFound:
                return true
            default:
                return false
            }
        }
        return false
    }

    static func useMirror() {
        choiceLock.lock()
        chosen = mirror
        choiceLock.unlock()
        ModelRegistry.baseURL = mirror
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
        for file in files where file.type == "file" {
            let dest = root.appendingPathComponent(file.path)
            if alreadyHave(dest, size: file.size) { continue }
            try FileManager.default.createDirectory(
                at: dest.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try await download(repo: repo, path: file.path, to: dest, expectedSize: file.size)
        }
        let config = root.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: config.path) else {
            throw ModelSpeechError.modelsUnavailable("Qwen3-ASR 没有 config.json。")
        }
        let contents = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        guard contents.contains(where: { $0.pathExtension == "safetensors" }) else {
            throw ModelSpeechError.modelsUnavailable("Qwen3-ASR 的权重没有下完。")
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
        let picked = await officialAnswers() ? official : mirror
        choiceLock.lock()
        if chosen == nil { chosen = picked }
        let result = chosen ?? picked
        choiceLock.unlock()
        return result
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
            throw ModelSpeechError.modelsUnavailable("模型地址无效。")
        }
        let (data, response) = try await session.data(from: url)
        try check(response, what: "模型目录")
        do {
            return try JSONDecoder().decode([TreeEntry].self, from: data)
        } catch {
            throw ModelSpeechError.modelsUnavailable("模型目录读不了。\(error.localizedDescription)")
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
            throw ModelSpeechError.modelsUnavailable("\(path) 的地址无效。")
        }
        let (temp, response) = try await session.download(from: url)
        try check(response, what: path)
        if let expectedSize, byteCount(at: temp) != Int64(expectedSize) {
            try? FileManager.default.removeItem(at: temp)
            throw ModelSpeechError.modelsUnavailable("\(path) 没下完。")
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

    private static func check(_ response: URLResponse, what: String) throws {
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw ModelSpeechError.modelsUnavailable("\(what) 下载失败（\(code)）。")
        }
    }

    private static func fluidModelsPresent() -> Bool {
        guard let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            return false
        }
        let root = base.appendingPathComponent("FluidAudio/Models", isDirectory: true)
        let names = ["paraformer-large-zh", "silero-vad", "sortformer"]
        return names.allSatisfy { name in
            let dir = root.appendingPathComponent(name, isDirectory: true)
            guard let files = try? FileManager.default.subpathsOfDirectory(atPath: dir.path) else { return false }
            return files.contains { $0.hasSuffix(".mlmodelc") || $0.contains(".mlmodelc/") }
        }
    }

    private static func supportRoot() throws -> URL {
        guard let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            throw ModelSpeechError.modelsUnavailable("这台设备没有可以存放模型的目录。")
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
