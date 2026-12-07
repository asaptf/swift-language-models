// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  GPUFeatures.swift — the log-mel features of Chapter 3, on the GPU.
//
//  VoiceDSP computes log-mel spectrograms in plain Swift loops, one clip at a
//  time. To train on thousands of clips we want the same numbers for a whole
//  batch at once, on the GPU, and — later, for the codec — with gradients.
//
//  Chapter 2 already wrote the DFT as two matrix products, so the GPU version
//  is a direct translation. We even reuse the very same tables: `DFT(n:)` and
//  `MelFilterbank(...)` from VoiceDSP are uploaded once as MLXArrays.
//
//      audio   [B, L]
//      frames  [B, F, n]        gather: frame f is samples f·hop ..< f·hop + n
//      re, im  [B, F, n/2+1]    frames · C,  frames · S   (window folded in)
//      power   [B, F, n/2+1]    re² + im²
//      mel     [B, F, M]        power · melWeights
//      logmel  [B, F, M]        log(mel + 0.01)
//
//  `./run.sh selftest --gpu` checks that this file and VoiceDSP agree.
// =============================================================================

import Foundation
import MLX
import VoiceDSP

/// Short-time power spectrum of a batch of clips, on the GPU.
public final class GPUSpectrum {
    public let n: Int
    public let hop: Int
    let cosTable: MLXArray     // [n, bins]
    let sinTable: MLXArray     // [n, bins]

    public init(n: Int, hop: Int) {
        let dft = DFT(n: n)
        self.n = n
        self.hop = hop
        cosTable = MLXArray(dft.cosTable, [n, dft.bins])
        sinTable = MLXArray(dft.sinTable, [n, dft.bins])
    }

    /// Slice [B, L] audio into overlapping frames [B, F, n].
    ///
    /// `take` with an index matrix [F, n] gathers all frames in one operation:
    /// row f of the matrix lists the sample positions f·hop, f·hop+1, ...
    public func frames(_ x: MLXArray) -> MLXArray {
        let count = (x.dim(1) - n) / hop + 1
        var index = [Int32](repeating: 0, count: count * n)
        for f in 0..<count { for t in 0..<n { index[f * n + t] = Int32(f * hop + t) } }
        return x.take(MLXArray(index, [count, n]), axis: 1)
    }

    /// |X|² for every frame of every clip: [B, F, n/2 + 1].
    public func power(_ x: MLXArray) -> MLXArray {
        let fr = frames(x)
        let re = matmul(fr, cosTable)
        let im = matmul(fr, sinTable)
        return re * re + im * im
    }
}

/// log(mel power + 0.01) for a batch of 8 kHz clips: [B, L] → [B, F, 40].
public final class GPULogMel {
    let spectrum: GPUSpectrum
    let melWeights: MLXArray   // [bins, mels]
    public let mels: Int

    public init(mels: Int = 40) {
        let (n, hop) = analysisSize(sampleRate: modelSampleRate)   // 256, 64
        spectrum = GPUSpectrum(n: n, hop: hop)
        let bank = MelFilterbank(mels: mels, n: n, sampleRate: modelSampleRate)
        melWeights = MLXArray(bank.weights, [bank.bins, mels])
        self.mels = mels
    }

    public func callAsFunction(_ audio: MLXArray) -> MLXArray {
        log(matmul(spectrum.power(audio), melWeights) + logFloor)
    }
}

/// Stack fitted clips into one [N, L] array.
public func stackClips(_ clips: [LabelledClip]) -> MLXArray {
    MLXArray(clips.flatMap { $0.samples }, [clips.count, clipLength])
}

/// The check behind `selftest --gpu`: how far GPULogMel is from VoiceDSP's
/// log-mel on the four test sounds, run as one batch on `device`. Measured as
/// the largest difference in mel POWER, divided by the loudest mel power of
/// that clip.
///
/// Why not compare the logarithms? In a quiet band the power is the small
/// leftover of large sums that mostly cancel, and log() magnifies any
/// difference there. Relative to the peak is the fair yardstick.
///
/// On MLX's CPU device the two agree to float32 precision (~10⁻⁶): the maths
/// is the same. On the GPU they differ by ~10⁻³, because for larger matrices
/// (a few hundred rows and up) MLX's GPU matrix multiply takes a faster path
/// that keeps fewer bits of each product. For a recogniser that is harmless;
/// it is still worth knowing that "the same computation" on another device is
/// not bit-for-bit the same.
public func gpuFeatureMismatch(on device: Device) -> Float {
    let sounds = TestSound.allCases.map { fitClip(synthesize($0, seconds: 0.7).samples) }
    let batch = MLXArray(sounds.flatMap { $0 }, [sounds.count, clipLength])
    let features = Device.withDefaultDevice(device) { () -> MLXArray in
        let out = GPULogMel()(batch)
        eval(out)
        return out
    }
    var worst: Float = 0
    for (i, s) in sounds.enumerated() {
        let cpu = logMelSpectrogram(Audio(samples: s, sampleRate: modelSampleRate)).values.map { exp($0) - logFloor }
        let mlx = features[i].asArray(Float.self).map { exp($0) - logFloor }
        let peak = cpu.max() ?? 1
        for (a, b) in zip(cpu, mlx) { worst = max(worst, abs(a - b) / peak) }
    }
    return worst
}
