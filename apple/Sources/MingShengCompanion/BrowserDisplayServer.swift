import CryptoKit
import Darwin
import Foundation
import Network
import MingShengCore

/// Best non-loopback IPv4 address so a caregiver can open the iPhone on another screen.
public enum LanAddress {
    public static func bestIPv4() -> String? {
        var pointer: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&pointer) == 0, let first = pointer else { return nil }
        defer { freeifaddrs(first) }

        var fallback: String?
        var cursor: UnsafeMutablePointer<ifaddrs>? = first
        while let iface = cursor {
            defer { cursor = iface.pointee.ifa_next }
            guard let sa = iface.pointee.ifa_addr else { continue }
            let flags = Int32(iface.pointee.ifa_flags)
            guard sa.pointee.sa_family == UInt8(AF_INET),
                  (flags & IFF_UP) != 0,
                  (flags & IFF_LOOPBACK) == 0 else { continue }

            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            var addr = sa.pointee
            let result = getnameinfo(
                &addr,
                socklen_t(sa.pointee.sa_len),
                &host,
                socklen_t(host.count),
                nil,
                0,
                NI_NUMERICHOST
            )
            guard result == 0 else { continue }
            let ip = String(cString: host)
            let name = String(cString: iface.pointee.ifa_name)
            if name == "en0" { return ip }
            if fallback == nil { fallback = ip }
        }
        return fallback
    }
}

/// Optional big-screen server for iPhone.
/// Serves `web-display/` and a same-origin WebSocket at `/ws` so any browser
/// on the Wi-Fi (laptop, iPad, TV) can show the captions.
public final class BrowserDisplayServer: @unchecked Sendable {
    public let port: UInt16
    public var onClientMessage: (@Sendable (CompanionMessage) -> Void)?
    public var onRunningChange: (@Sendable (Bool, String?) -> Void)?

    private let queue = DispatchQueue(label: "com.mingsheng.browser-display")
    private var listener: NWListener?
    private var sockets: [ObjectIdentifier: BrowserSocket] = [:]
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()
    private let lock = NSLock()
    private var snapshotFrames: [Data] = []
    public private(set) var isRunning = false

    public init(port: UInt16 = 8080) {
        self.port = port
    }

    public func setSnapshot(_ messages: [CompanionMessage]) {
        let frames = messages.compactMap { try? encoder.encode($0) }.map(Self.textFrame)
        lock.lock()
        snapshotFrames = frames
        lock.unlock()
    }

    public func broadcast(_ message: CompanionMessage) {
        guard let data = try? encoder.encode(message) else { return }
        let frame = Self.textFrame(data)
        queue.async { [weak self] in
            guard let self else { return }
            for socket in self.sockets.values where socket.isWebSocket {
                socket.send(frame)
            }
        }
    }

    public func start() throws {
        guard listener == nil else { return }
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            throw NSError(domain: "MingShengDisplay", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid port"])
        }
        let listener = try NWListener(using: params, on: nwPort)
        listener.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            switch state {
            case .ready:
                self.isRunning = true
                self.onRunningChange?(true, nil)
            case .failed(let error):
                self.isRunning = false
                self.onRunningChange?(false, error.localizedDescription)
            case .cancelled:
                self.isRunning = false
            default:
                break
            }
        }
        listener.newConnectionHandler = { [weak self] connection in
            self?.accept(connection)
        }
        listener.start(queue: queue)
        self.listener = listener
    }

    public func stop() {
        queue.async { [weak self] in
            guard let self else { return }
            self.listener?.cancel()
            self.listener = nil
            for socket in self.sockets.values {
                socket.connection.cancel()
            }
            self.sockets.removeAll()
            self.isRunning = false
        }
    }

    private func accept(_ connection: NWConnection) {
        let socket = BrowserSocket(connection: connection)
        sockets[ObjectIdentifier(connection)] = socket
        connection.stateUpdateHandler = { [weak self] state in
            if case .failed = state { self?.drop(connection) }
            if case .cancelled = state { self?.drop(connection) }
        }
        connection.start(queue: queue)
        receive(on: socket)
    }

    private func drop(_ connection: NWConnection) {
        sockets.removeValue(forKey: ObjectIdentifier(connection))
        connection.cancel()
    }

    private func receive(on socket: BrowserSocket) {
        socket.connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            if let data, !data.isEmpty {
                socket.buffer.append(data)
                self.consume(socket)
            }
            if error != nil || isComplete {
                self.drop(socket.connection)
                return
            }
            self.receive(on: socket)
        }
    }

    private func consume(_ socket: BrowserSocket) {
        if !socket.isWebSocket {
            guard let headerEnd = socket.buffer.range(of: Data("\r\n\r\n".utf8)) else { return }
            let head = socket.buffer.subdata(in: 0..<headerEnd.upperBound)
            socket.buffer.removeSubrange(0..<headerEnd.upperBound)
            let text = String(data: head, encoding: .utf8) ?? ""
            if text.lowercased().contains("upgrade: websocket") {
                upgrade(socket, request: text)
            } else {
                socket.send(Self.httpResponse(for: text))
                drop(socket.connection)
            }
        }
        guard socket.isWebSocket else { return }
        while let frame = Self.nextClientFrame(in: &socket.buffer) {
            if frame.opcode == 0x8 {
                drop(socket.connection)
                return
            }
            if frame.opcode == 0x1,
               let message = try? decoder.decode(CompanionMessage.self, from: frame.payload) {
                onClientMessage?(message)
            }
        }
    }

    private func upgrade(_ socket: BrowserSocket, request: String) {
        let key = request.split(separator: "\r\n").compactMap { line -> String? in
            let lower = line.lowercased()
            guard lower.hasPrefix("sec-websocket-key:") else { return nil }
            return line.split(separator: ":", maxSplits: 1).last.map { $0.trimmingCharacters(in: .whitespaces) }
        }.first ?? ""
        guard !key.isEmpty else {
            drop(socket.connection)
            return
        }
        let accept = Insecure.SHA1.hash(data: Data((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").utf8))
        let acceptB64 = Data(accept).base64EncodedString()
        let handshake = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: \(acceptB64)\r\n\r\n"
        socket.isWebSocket = true
        socket.send(Data(handshake.utf8))
        lock.lock()
        let frames = snapshotFrames
        lock.unlock()
        for frame in frames {
            socket.send(frame)
        }
    }

    private static func textFrame(_ payload: Data) -> Data {
        var frame = Data([0x81])
        let length = payload.count
        if length < 126 {
            frame.append(UInt8(length))
        } else if length < 65_536 {
            frame.append(126)
            frame.append(UInt8((length >> 8) & 0xFF))
            frame.append(UInt8(length & 0xFF))
        } else {
            frame.append(127)
            var big = UInt64(length).bigEndian
            withUnsafeBytes(of: &big) { frame.append(contentsOf: $0) }
        }
        frame.append(payload)
        return frame
    }

    private struct ClientFrame {
        var opcode: UInt8
        var payload: Data
    }

    private static func nextClientFrame(in buffer: inout Data) -> ClientFrame? {
        guard buffer.count >= 2 else { return nil }
        let opcode = buffer[0] & 0x0F
        let masked = (buffer[1] & 0x80) != 0
        var length = Int(buffer[1] & 0x7F)
        var offset = 2
        if length == 126 {
            guard buffer.count >= 4 else { return nil }
            length = Int(buffer[2]) << 8 | Int(buffer[3])
            offset = 4
        } else if length == 127 {
            guard buffer.count >= 10 else { return nil }
            length = 0
            for i in 2..<10 { length = (length << 8) | Int(buffer[i]) }
            offset = 10
        }
        let maskLen = masked ? 4 : 0
        guard buffer.count >= offset + maskLen + length else { return nil }
        let mask = masked ? buffer.subdata(in: offset..<(offset + 4)) : Data()
        let start = offset + maskLen
        var payload = buffer.subdata(in: start..<(start + length))
        if masked {
            for i in 0..<payload.count {
                payload[i] ^= mask[i % 4]
            }
        }
        buffer.removeSubrange(0..<(start + length))
        return ClientFrame(opcode: opcode, payload: payload)
    }

    private static let files = [
        "/": "index.html",
        "/index.html": "index.html",
        "/styles.css": "styles.css",
        "/app.js": "app.js",
        "/favicon.png": "favicon.png",
        "/apple-touch-icon.png": "apple-touch-icon.png",
        "/icon-192.png": "icon-192.png",
        "/icon-512.png": "icon-512.png"
    ]

    private static let types = [
        "html": "text/html; charset=utf-8",
        "css": "text/css; charset=utf-8",
        "js": "text/javascript; charset=utf-8",
        "png": "image/png"
    ]

    private static func httpResponse(for request: String) -> Data {
        let line = request.split(separator: "\r\n", maxSplits: 1).first.map(String.init) ?? ""
        let parts = line.split(separator: " ")
        let rawPath = parts.count >= 2 ? String(parts[1]) : "/"
        let path = rawPath.split(separator: "?", maxSplits: 1).first.map(String.init) ?? "/"
        guard let name = files[path], let url = bundledFile(name), let body = try? Data(contentsOf: url) else {
            let missing = Data("Not Found".utf8)
            let header = "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: \(missing.count)\r\nConnection: close\r\n\r\n"
            return Data(header.utf8) + missing
        }
        let ext = url.pathExtension.lowercased()
        let type = types[ext] ?? "application/octet-stream"
        let header = "HTTP/1.1 200 OK\r\nContent-Type: \(type)\r\nContent-Length: \(body.count)\r\nConnection: close\r\nCache-Control: no-cache\r\n\r\n"
        return Data(header.utf8) + body
    }

    private static func bundledFile(_ name: String) -> URL? {
        let base = (name as NSString).deletingPathExtension
        let ext = (name as NSString).pathExtension
        if let url = Bundle.main.url(forResource: base, withExtension: ext, subdirectory: "web-display") {
            return url
        }
        return Bundle.main.url(forResource: base, withExtension: ext)
    }
}

private final class BrowserSocket {
    let connection: NWConnection
    var buffer = Data()
    var isWebSocket = false

    init(connection: NWConnection) {
        self.connection = connection
    }

    func send(_ data: Data) {
        connection.send(content: data, completion: .contentProcessed { _ in })
    }
}
