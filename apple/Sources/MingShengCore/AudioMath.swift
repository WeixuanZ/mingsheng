import Foundation

/// Spatial direction-of-arrival (DOA) cue extracted from iPhone stereo microphones (ILD + ITD + coherence).
public struct SpatialCue: Equatable, Sendable {
    /// Inter-channel level difference mapped to `[-1, +1]` (`-1` = Left/Bottom mic, `+1` = Right/Top mic).
    public let pan: Float
    /// Sub-sample inter-channel delay in samples at 16 kHz (`[-8, +8]`, positive = Right leads Left).
    public let lagSamples: Float
    /// Normalized cross-correlation peak in `[0, 1]`. High = single coherent source; low = diffuse/overlapping.
    public let coherence: Float
    /// True when stereo channels are present and have sufficient speech energy.
    public let isValid: Bool

    public static let invalid = SpatialCue(pan: 0, lagSamples: 0, coherence: 0, isValid: false)

    public init(pan: Float, lagSamples: Float, coherence: Float, isValid: Bool) {
        self.pan = pan
        self.lagSamples = lagSamples
        self.coherence = coherence
        self.isValid = isValid
    }

    /// Exponential moving average blend for tracking a speaker's stable table seat.
    public func blended(with newer: SpatialCue, weight: Float = 0.25) -> SpatialCue {
        guard isValid else { return newer }
        guard newer.isValid else { return self }
        let keep = 1.0 - weight
        return SpatialCue(
            pan: keep * pan + weight * newer.pan,
            lagSamples: keep * lagSamples + weight * newer.lagSamples,
            coherence: keep * coherence + weight * newer.coherence,
            isValid: true
        )
    }
}

/// Pure-Swift audio DSP, spatial DOA, boundary splitting, crossfade stitching, and 2-speaker assignment helpers.
public enum AudioMath {
    public static func rms(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var energy: Float = 0
        for sample in samples { energy += sample * sample }
        return sqrt(energy / Float(samples.count))
    }

    public static func peak(_ samples: [Float]) -> Float {
        var maxVal: Float = 0
        for sample in samples {
            let mag = abs(sample)
            if mag > maxVal { maxVal = mag }
        }
        return maxVal
    }

    /// Computes RMS over only the active frames (frames with RMS >= 15% of peak frame RMS),
    /// preventing silent padding from over-amplifying short speech bursts.
    public static func activeRMS(_ samples: [Float], frameSize: Int = 320) -> Float {
        guard samples.count >= frameSize else { return rms(samples) }
        var frameRMS: [Float] = []
        frameRMS.reserveCapacity(samples.count / frameSize)
        var maxFrame: Float = 0
        var offset = 0
        while offset + frameSize <= samples.count {
            var energy: Float = 0
            for i in offset..<(offset + frameSize) {
                let s = samples[i]
                energy += s * s
            }
            let level = sqrt(energy / Float(frameSize))
            frameRMS.append(level)
            if level > maxFrame { maxFrame = level }
            offset += frameSize
        }
        guard maxFrame > 1e-5 else { return 0 }
        let floor = maxFrame * 0.15
        var sumSq: Float = 0
        var count = 0
        for level in frameRMS where level >= floor {
            sumSq += level * level
            count += 1
        }
        return count > 0 ? sqrt(sumSq / Float(count)) : rms(samples)
    }

    /// Peak-safe RMS leveling: boosts distant speakers cleanly without clipping nearby loud transients.
    public static func peakSafeLevel(
        _ samples: [Float],
        targetRMS: Float = 0.07,
        maxGain: Float = 4.0,
        useActiveRMS: Bool = false
    ) -> [Float] {
        guard !samples.isEmpty else { return samples }
        let current = useActiveRMS ? activeRMS(samples) : rms(samples)
        guard current > 0.0025, current < 0.15 else { return samples }
        let maxAbs = peak(samples)
        guard maxAbs > 1e-5 else { return samples }
        let desired = targetRMS / current
        let ceiling = 0.92 / maxAbs
        let gain = min(maxGain, min(desired, ceiling))
        guard gain > 1.05 else { return samples }
        return samples.map { max(-1, min(1, $0 * gain)) }
    }

    /// Absolute normalized waveform cosine similarity in `0...1`.
    /// Near 1.0 means two tracks are phase-aligned duplicates of the same voice.
    public static func waveformCosine(_ a: [Float], _ b: [Float]) -> Float {
        let count = min(a.count, b.count)
        guard count > 0 else { return 0 }
        var dot: Float = 0
        var normA: Float = 0
        var normB: Float = 0
        for i in 0..<count {
            let va = a[i]
            let vb = b[i]
            dot += va * vb
            normA += va * va
            normB += vb * vb
        }
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 1e-6 ? abs(dot) / denom : 0
    }

    /// Extracts ILD pan, sub-sample ITD lag (within ±8 samples = ±0.5 ms at 16 kHz, covering ~14 cm iPhone mic spacing),
    /// and L/R coherence from a stereo audio pair.
    public static func spatialCue(left: [Float], right: [Float], maxLag: Int = 8) -> SpatialCue {
        let count = min(left.count, right.count)
        guard count >= maxLag * 4 + 64 else { return .invalid }

        let rmsL = rms(left)
        let rmsR = rms(right)
        guard max(rmsL, rmsR) >= 0.003 else { return .invalid }

        let db = 20.0 * log10(max(rmsR, 1e-5) / max(rmsL, 1e-5))
        let pan = tanh(db / 6.0)

        let step = count > 16_000 ? 2 : 1
        let start = maxLag
        let end = count - maxLag
        guard end > start else { return .invalid }

        var normL: Float = 0
        var normR: Float = 0
        var idx = start
        while idx < end {
            let l = left[idx]
            let r = right[idx]
            normL += l * l
            normR += r * r
            idx += step
        }
        let denom = sqrt(normL * normR)
        guard denom > 1e-6 else {
            return SpatialCue(pan: pan, lagSamples: 0, coherence: 0, isValid: true)
        }

        let numLags = maxLag * 2 + 1
        var corrs = [Float](repeating: 0, count: numLags)
        var bestIndex = maxLag
        var bestCorr: Float = -1

        for lag in -maxLag...maxLag {
            var dot: Float = 0
            var i = start
            while i < end {
                // Positive lag: left[i + lag] aligns with right[i] -> sound reached Right mic earlier.
                dot += left[i + lag] * right[i]
                i += step
            }
            let c = dot / denom
            let slot = lag + maxLag
            corrs[slot] = c
            if c > bestCorr {
                bestCorr = c
                bestIndex = slot
            }
        }

        var refinedLag = Float(bestIndex - maxLag)
        if bestIndex > 0 && bestIndex < numLags - 1 {
            let cPrev = corrs[bestIndex - 1]
            let cMid = corrs[bestIndex]
            let cNext = corrs[bestIndex + 1]
            let quadDenom = cPrev - 2.0 * cMid + cNext
            if abs(quadDenom) > 1e-6 {
                let delta = max(-0.5, min(0.5, 0.5 * (cPrev - cNext) / quadDenom))
                refinedLag += delta
            }
        }

        return SpatialCue(
            pan: pan,
            lagSamples: refinedLag,
            coherence: max(0, min(1, bestCorr)),
            isValid: true
        )
    }

    /// Spatial match score in `[0, 1]` (`1.0` = same direction around the table, `0.0` = opposite sides).
    public static func spatialSimilarity(_ a: SpatialCue, _ b: SpatialCue) -> Float {
        guard a.isValid, b.isValid else { return 0.5 }
        let panDiff = abs(a.pan - b.pan) / 2.0
        let lagDiff = min(1.0, abs(a.lagSamples - b.lagSamples) / 10.0)
        let dist = 0.65 * panDiff + 0.35 * lagDiff
        return max(0, 1.0 - dist)
    }

    /// Estimates the left/right pan (`[-1, +1]`) of a separated mono track by correlating it against
    /// the original stereo `left` and `right` channels across physical acoustic delays.
    public static func trackPan(track: [Float], left: [Float], right: [Float], maxLag: Int = 6) -> Float? {
        let count = min(track.count, min(left.count, right.count))
        guard count >= maxLag * 4 + 64 else { return nil }

        func maxCorr(with channel: [Float]) -> Float {
            let start = maxLag
            let end = count - maxLag
            let step = count > 16_000 ? 2 : 1
            var normT: Float = 0
            var normC: Float = 0
            var i = start
            while i < end {
                let t = track[i]
                let c = channel[i]
                normT += t * t
                normC += c * c
                i += step
            }
            let denom = sqrt(normT * normC)
            guard denom > 1e-6 else { return 0 }
            var best: Float = 0
            for lag in -maxLag...maxLag {
                var dot: Float = 0
                var j = start
                while j < end {
                    dot += track[j] * channel[j + lag]
                    j += step
                }
                let score = abs(dot) / denom
                if score > best { best = score }
            }
            return best
        }

        let cL = maxCorr(with: left)
        let cR = maxCorr(with: right)
        let sum = cL + cR
        guard sum > 0.12 else { return nil }
        return max(-1, min(1, ((cR - cL) / sum) * 2.5))
    }

    /// Finds the center sample index of the lowest-energy window within the trailing `searchLast` samples,
    /// so long continuous utterances split at a natural inter-syllable valley instead of mid-word.
    public static func findSplitValley(
        in samples: [Float],
        searchLast: Int = 24_000,
        window: Int = 1_280,
        step: Int = 320
    ) -> Int {
        guard samples.count > window * 2 else { return samples.count }
        let searchStart = max(window, samples.count - searchLast)
        let searchEnd = samples.count - window
        guard searchEnd > searchStart else { return samples.count }

        var bestCenter = samples.count - window / 2
        var bestEnergy = Float.greatestFiniteMagnitude
        var start = searchStart
        while start <= searchEnd {
            var energy: Float = 0
            for i in start..<(start + window) {
                let s = samples[i]
                energy += s * s
            }
            if energy < bestEnergy {
                bestEnergy = energy
                bestCenter = start + window / 2
            }
            start += step
        }
        return bestCenter
    }

    /// Joins two audio segments with a short raised-cosine crossfade to prevent splice clicks.
    public static func crossfadeJoin(
        _ left: [Float],
        _ right: [Float],
        fadeSamples: Int = 160
    ) -> [Float] {
        guard !left.isEmpty else { return right }
        guard !right.isEmpty else { return left }
        let fade = min(fadeSamples, min(left.count / 2, right.count / 2))
        guard fade >= 16 else {
            var out = left
            out.append(contentsOf: right)
            return out
        }

        var out: [Float] = []
        out.reserveCapacity(left.count + right.count - fade)
        out.append(contentsOf: left.prefix(left.count - fade))

        let leftTailStart = left.count - fade
        for i in 0..<fade {
            let t = Float(i) / Float(fade)
            let fadeIn = 0.5 - 0.5 * cos(Float.pi * t)
            let fadeOut = 1.0 - fadeIn
            out.append(left[leftTailStart + i] * fadeOut + right[i] * fadeIn)
        }
        out.append(contentsOf: right.dropFirst(fade))
        return out
    }

    /// Globally optimal 2-speaker to 2-track assignment maximizing total fused similarity.
    /// `scores[speaker]` must contain `[simToTrack0, simToTrack1]` for each speaker that has a reference.
    public static func optimalPairAssignment(
        speakers: [Int],
        scores: [Int: [Float]]
    ) -> [(speaker: Int, track: Int, score: Float)] {
        guard speakers.count >= 2 else { return [] }
        let s0 = speakers[0]
        let s1 = speakers[1]
        let r0 = scores[s0]
        let r1 = scores[s1]

        let d0 = (r0?.count ?? 0) >= 2 ? r0![0] : 0
        let d1 = (r1?.count ?? 0) >= 2 ? r1![1] : 0
        let x0 = (r0?.count ?? 0) >= 2 ? r0![1] : 0
        let x1 = (r1?.count ?? 0) >= 2 ? r1![0] : 0

        let directTotal = d0 + d1
        let swappedTotal = x0 + x1

        if swappedTotal > directTotal {
            return [
                (speaker: s0, track: 1, score: r0 != nil ? x0 : -1),
                (speaker: s1, track: 0, score: r1 != nil ? x1 : -1)
            ]
        } else {
            return [
                (speaker: s0, track: 0, score: r0 != nil ? d0 : -1),
                (speaker: s1, track: 1, score: r1 != nil ? d1 : -1)
            ]
        }
    }
}
