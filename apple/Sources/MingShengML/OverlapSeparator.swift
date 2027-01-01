#if os(iOS) || os(macOS)
@preconcurrency import CoreML
import Foundation
import MingShengCore

/// MossFormer2 splits two overlapping voices on ANE.
/// Never blocks real-time transcription while downloading/compiling, pre-warms `s4`,
/// caches up to 2 quantized duration functions (`s4`, `s6`, `s8`), rejects single-speaker
/// bleed and duplicated tracks, and applies active-frame peak-safe normalization.
actor OverlapSeparator {
    private var compiled: URL?
    private var loadedModels: [Int: MLModel] = [:]
    private var loadOrder: [Int] = []
    private var preparing: Task<URL?, Never>?

    var isReady: Bool {
        compiled != nil
    }

    func prepare(progress: @escaping @Sendable (Double?, String) -> Void) async {
        guard let url = await package(progress: progress) else { return }
        // Pre-warm the 4-second function in the background so the first real overlap has zero load stall.
        _ = model(compiled: url, seconds: 4)
    }

    /// Two separated tracks trimmed back to `samples.count`.
    /// Returns `nil` immediately if not compiled, failed, or if the output is single-speaker bleed/duplication.
    func separate(_ samples: [Float]) async -> [[Float]]? {
        guard #available(iOS 18.0, macOS 15.0, *) else { return nil }
        // Never stall the live captioning pipeline waiting for background download/compilation.
        guard let compiled else { return nil }
        guard samples.count >= 1_600 else { return nil }

        let original = samples.count
        // Quantize to 3 buckets (4s, 6s, 8s) with a 2-model LRU cache for fast ANE inference without thrashing.
        let seconds: Int
        if original <= 4 * 16_000 {
            seconds = 4
        } else if original <= 6 * 16_000 {
            seconds = 6
        } else {
            seconds = 8
        }
        let length = seconds * 16_000

        guard let model = model(compiled: compiled, seconds: seconds) else { return nil }

        var padded = samples
        if padded.count < length {
            padded.append(contentsOf: [Float](repeating: 0, count: length - padded.count))
        } else if padded.count > length {
            padded = Array(padded.prefix(length))
        }

        let inputActive = AudioMath.activeRMS(Array(padded.prefix(original)))
        guard inputActive > 1e-4 else { return nil }

        guard let array = try? MLMultiArray(shape: [1, length as NSNumber], dataType: .float32) else { return nil }
        let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        for index in 0..<length {
            pointer[index] = padded[index]
        }

        guard let features = try? MLDictionaryFeatureProvider(dictionary: ["wave": MLFeatureValue(multiArray: array)]),
              let output = try? await model.prediction(from: features),
              let tracks = output.featureValue(for: "tracks")?.multiArrayValue else { return nil }

        let pair = Self.read(tracks, count: original)
        guard pair.count == 2 else { return nil }

        // Gate 1 (Energy ratio): reject single-speaker bleed (>15 dB quieter track).
        let rms0 = AudioMath.activeRMS(pair[0])
        let rms1 = AudioMath.activeRMS(pair[1])
        let louder = max(rms0, rms1)
        let quieter = min(rms0, rms1)
        guard louder > 1e-4, quieter / louder >= 0.18 else { return nil }

        // Gate 2 (Waveform correlation): reject phase-aligned single-speaker duplication across both tracks.
        guard AudioMath.waveformCosine(pair[0], pair[1]) < 0.75 else { return nil }

        let target = max(0.065, min(0.11, inputActive))
        return pair.map {
            AudioMath.peakSafeLevel($0, targetRMS: target, maxGain: 3.5, useActiveRMS: true)
        }
    }

    private func model(compiled: URL, seconds: Int) -> MLModel? {
        if let cached = loadedModels[seconds] {
            loadOrder.removeAll { $0 == seconds }
            loadOrder.append(seconds)
            return cached
        }
        guard #available(iOS 18.0, macOS 15.0, *) else { return nil }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        configuration.functionName = "s\(seconds)"
        guard let loaded = try? MLModel(contentsOf: compiled, configuration: configuration) else { return nil }
        if loadOrder.count >= 2 {
            let evicted = loadOrder.removeFirst()
            loadedModels.removeValue(forKey: evicted)
        }
        loadedModels[seconds] = loaded
        loadOrder.append(seconds)
        return loaded
    }

    private func package(progress: @escaping @Sendable (Double?, String) -> Void) async -> URL? {
        if let compiled { return compiled }
        if let preparing {
            return await preparing.value
        }
        let task = Task { () -> URL? in
            guard let source = try? await ModelMirror.ensureMossPackage(progress: progress) else { return nil }
            let kept = source.deletingLastPathComponent().appendingPathComponent("MossFormer2.mlmodelc")
            let files = FileManager.default
            if files.fileExists(atPath: kept.path) {
                return kept
            }
            progress(nil, "准备中")
            guard let built = try? await MLModel.compileModel(at: source) else { return nil }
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
}
#endif
