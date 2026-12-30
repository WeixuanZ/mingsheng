#if os(iOS) || os(macOS)
@preconcurrency import CoreML
import Foundation

/// MossFormer2 splits two overlapping voices. One function is loaded at a time, for 3 to 8 seconds.
actor OverlapSeparator {
    private var compiled: URL?
    private var loaded: (seconds: Int, model: MLModel)?
    private var preparing: Task<URL?, Never>?

    func prepare(progress: @escaping @Sendable (Double?, String) -> Void) async {
        _ = await package(progress: progress)
    }

    /// Two tracks, cut back to `samples.count`. Nil when the model cannot run.
    func separate(_ samples: [Float]) async -> [[Float]]? {
        guard #available(iOS 18.0, macOS 15.0, *) else { return nil }
        guard samples.count >= 1_600 else { return nil }
        let original = samples.count
        let seconds = min(8, max(3, Int((Double(original) / 16_000).rounded(.up))))
        let length = seconds * 16_000
        guard let model = await model(seconds: seconds) else { return nil }
        var padded = samples
        if padded.count < length {
            padded.append(contentsOf: [Float](repeating: 0, count: length - padded.count))
        } else if padded.count > length {
            padded = Array(padded.prefix(length))
        }
        let target = Self.rms(Array(padded.prefix(original)))
        guard let array = try? MLMultiArray(shape: [1, length as NSNumber], dataType: .float32) else { return nil }
        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        for index in 0..<length {
            pointer[index] = padded[index]
        }
        let features = try? MLDictionaryFeatureProvider(dictionary: ["wave": MLFeatureValue(multiArray: array)])
        guard let features,
              let output = try? await model.prediction(from: features),
              let tracks = output.featureValue(for: "tracks")?.multiArrayValue else { return nil }
        let pair = Self.read(tracks, count: original)
        guard pair.count == 2 else { return nil }
        return pair.map { Self.matchRMS($0, to: target) }
    }

    private func model(seconds: Int) async -> MLModel? {
        if let loaded, loaded.seconds == seconds { return loaded.model }
        guard let compiled = await package(progress: { _, _ in }) else { return nil }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        if #available(iOS 18.0, macOS 15.0, *) {
            configuration.functionName = "s\(seconds)"
        } else {
            return nil
        }
        guard let model = try? MLModel(contentsOf: compiled, configuration: configuration) else { return nil }
        loaded = (seconds, model)
        return model
    }

    private func package(progress: @escaping @Sendable (Double?, String) -> Void) async -> URL? {
        if let compiled { return compiled }
        if let preparing {
            return await preparing.value
        }
        let task = Task { () -> URL? in
            guard let source = try? await ModelMirror.ensureMossPackage(progress: progress) else { return nil }
            progress(nil, "准备中")
            guard let built = try? await MLModel.compileModel(at: source) else { return nil }
            let kept = source.deletingLastPathComponent().appendingPathComponent("MossFormer2.mlmodelc")
            let files = FileManager.default
            if files.fileExists(atPath: kept.path) {
                try? files.removeItem(at: kept)
            }
            try? files.moveItem(at: built, to: kept)
            return files.fileExists(atPath: kept.path) ? kept : built
        }
        preparing = task
        let url = await task.value
        compiled = url
        preparing = nil
        return url
    }

    private static func read(_ array: MLMultiArray, count: Int) -> [[Float]] {
        guard array.shape.count == 3 else { return [] }
        let available = array.shape[2].intValue
        let n = min(count, available)
        guard n > 0 else { return [] }
        func track(_ index: Int) -> [Float] {
            var samples = [Float](repeating: 0, count: n)
            if array.dataType == .float32 {
                let strides = array.strides.map(\.intValue)
                let base = array.dataPointer.assumingMemoryBound(to: Float.self)
                for sample in 0..<n {
                    samples[sample] = base[index * strides[0] + sample * strides[2]]
                }
            } else {
                for sample in 0..<n {
                    samples[sample] = array[[index as NSNumber, 0, sample as NSNumber]].floatValue
                }
            }
            return samples
        }
        return [track(0), track(1)]
    }

    private static func rms(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        let energy = samples.reduce(Float(0)) { $0 + $1 * $1 }
        return sqrt(energy / Float(samples.count))
    }

    private static func matchRMS(_ samples: [Float], to target: Float) -> [Float] {
        let current = rms(samples)
        guard current > 1e-5, target > 1e-5 else { return samples }
        let gain = target / current
        return samples.map { $0 * gain }
    }
}
#endif
