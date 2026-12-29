import Foundation
import Network
import MingShengCore

/// Bonjour `_mingsheng._tcp` WebSocket for native companions.
/// iPhone captions are also mirrored by `BrowserDisplayServer` (any browser on Wi-Fi)
/// and by SharePlay (`CaptionShareActivity`) onto Apple TV, iPad, or Mac.
public final class CompanionServer: @unchecked Sendable {
    public static let bonjourType = "_mingsheng._tcp"
    private let port: UInt16
    private let queue = DispatchQueue(label: "com.mingsheng.companion.server")
    private var listener: NWListener?
    private var clients: [NWConnection] = []
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    public var onClientMessage: (@Sendable (CompanionMessage) -> Void)?

    public init(port: UInt16 = 8765) {
        self.port = port
    }

    public func start() throws {
        let wsOptions = NWProtocolWebSocket.Options()
        wsOptions.autoReplyPing = true
        let params = NWParameters.tcp
        params.defaultProtocolStack.applicationProtocols.insert(wsOptions, at: 0)

        let nwPort = NWEndpoint.Port(rawValue: port)!
        let listener = try NWListener(using: params, on: nwPort)
        listener.service = NWListener.Service(name: "MingSheng Compute Node", type: Self.bonjourType)

        listener.newConnectionHandler = { [weak self] conn in
            self?.accept(conn)
        }
        listener.start(queue: queue)
        self.listener = listener
    }

    public func stop() {
        listener?.cancel()
        listener = nil
        for c in clients { c.cancel() }
        clients.removeAll()
    }

    public func broadcast(_ message: CompanionMessage) {
        guard let data = try? encoder.encode(message) else { return }
        let metadata = NWProtocolWebSocket.Metadata(opcode: .text)
        let context = NWConnection.ContentContext(identifier: "caption", metadata: [metadata])
        queue.async { [weak self] in
            guard let self else { return }
            for client in self.clients {
                client.send(content: data, contentContext: context, isComplete: true, completion: .idempotent)
            }
        }
    }

    private func accept(_ conn: NWConnection) {
        clients.append(conn)
        conn.start(queue: queue)
        receiveLoop(on: conn)
    }

    private func receiveLoop(on conn: NWConnection) {
        conn.receiveMessage { [weak self] data, _, _, error in
            guard let self else { return }
            if let data, let msg = try? self.decoder.decode(CompanionMessage.self, from: data) {
                self.onClientMessage?(msg)
            }
            if error == nil {
                self.receiveLoop(on: conn)
            } else {
                self.clients.removeAll { $0 === conn }
            }
        }
    }
}

/// Optional native WebSocket client for another Apple device that embeds the caption stream.
public final class CompanionClient: @unchecked Sendable {
    private var webSocketTask: URLSessionWebSocketTask?
    private let session = URLSession(configuration: .default)
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    public init() {}

    public func connect(
        url: URL,
        onMessage: @escaping @Sendable (CompanionMessage) -> Void,
        onDisconnect: @escaping @Sendable () -> Void
    ) {
        let task = session.webSocketTask(with: url)
        self.webSocketTask = task
        task.resume()
        listen(task: task, onMessage: onMessage, onDisconnect: onDisconnect)
    }

    public func send(_ message: CompanionMessage) {
        guard let data = try? encoder.encode(message),
              let text = String(data: data, encoding: .utf8) else { return }
        webSocketTask?.send(.string(text)) { _ in }
    }

    public func disconnect() {
        webSocketTask?.cancel(with: .normalClosure, reason: nil)
        webSocketTask = nil
    }

    private func listen(
        task: URLSessionWebSocketTask,
        onMessage: @escaping @Sendable (CompanionMessage) -> Void,
        onDisconnect: @escaping @Sendable () -> Void
    ) {
        task.receive { [weak self] result in
            guard let self else { return }
            switch result {
            case .success(.string(let text)):
                if let data = text.data(using: .utf8),
                   let msg = try? self.decoder.decode(CompanionMessage.self, from: data) {
                    onMessage(msg)
                }
                self.listen(task: task, onMessage: onMessage, onDisconnect: onDisconnect)
            case .success(.data(let data)):
                if let msg = try? self.decoder.decode(CompanionMessage.self, from: data) {
                    onMessage(msg)
                }
                self.listen(task: task, onMessage: onMessage, onDisconnect: onDisconnect)
            default:
                onDisconnect()
            }
        }
    }
}
