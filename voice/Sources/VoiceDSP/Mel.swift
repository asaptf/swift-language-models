// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Mel.swift — bend the spectrum to the shape of human hearing.
//
//  A linear spectrum spends its bins evenly: at 8 kHz with n = 256, every bin
//  is 31.25 Hz wide, from 0 to 4000 Hz. Our ears do not work that way. We tell
//  100 Hz from 200 Hz easily, but 3100 Hz and 3200 Hz sound almost the same.
//  Pitch perception is roughly linear up to ~700 Hz and logarithmic above.
//
//  The mel scale captures that:
//
//      mel(f) = 2595 · log10(1 + f / 700)
//
//  Equal steps in mel sound like equal steps in pitch. A mel filterbank uses
//  that to pool the spectrum: 40 triangular filters whose centres are evenly
//  spaced in mel, so they are narrow at low frequencies (where detail matters)
//  and wide at high ones. 129 linear bins become 40 mel bands.
//
//  Each triangle rises from the previous filter's centre to its own and falls
//  to the next one's. Neighbouring triangles cross at half height, so between
//  the first and the last centre the filters add up to exactly 1 at every
//  frequency: no part of the spectrum is counted twice or forgotten.
//
//  Then the logarithm
//  ------------------
//  Loudness is perceived on a log scale too (that is why we use decibels), and
//  power in speech spans many orders of magnitude: a vowel can be 10 000×
//  stronger than the hiss between words. Taking log(power) squeezes that range
//  into numbers a neural network can handle and makes "twice as loud" the same
//  step everywhere.
//
//  log(0) is −∞, so we add a floor first: log(power + floor). The floor also
//  decides what counts as silence. With floor = 0.01, digital silence (exactly
//  0) and quiet background hiss (power ~1e-4) both land at ≈ log(0.01) = −4.6,
//  so a model cannot tell clips apart by the kind of silence they contain.
// =============================================================================

import Foundation

public func hzToMel(_ hz: Double) -> Double { 2595 * log10(1 + hz / 700) }
public func melToHz(_ mel: Double) -> Double { 700 * (pow(10, mel / 2595) - 1) }

/// Triangular filters, evenly spaced in mel between 0 Hz and sampleRate/2.
public struct MelFilterbank {
    public let mels: Int
    public let bins: Int
    /// Row-major [bins, mels]: weight of linear bin b in mel band m is
    /// `weights[b * mels + m]`.
    public let weights: [Float]
    /// Centre (peak) frequency of every filter in Hz.
    public let centreHz: [Double]

    public init(mels: Int, n: Int, sampleRate: Int) {
        self.mels = mels
        self.bins = n / 2 + 1
        // mels + 2 edges evenly spaced in mel: filter m uses edges m, m+1, m+2.
        let top = hzToMel(Double(sampleRate) / 2)
        let edges = (0...mels + 1).map { melToHz(top * Double($0) / Double(mels + 1)) }
        var w = [Float](repeating: 0, count: bins * mels)
        for b in 0..<bins {
            let f = Double(b) * Double(sampleRate) / Double(n)
            for m in 0..<mels {
                let lo = edges[m], mid = edges[m + 1], hi = edges[m + 2]
                var v = 0.0
                if f > lo && f <= mid { v = (f - lo) / (mid - lo) }        // rising side
                else if f > mid && f < hi { v = (hi - f) / (hi - mid) }    // falling side
                w[b * mels + m] = Float(v)
            }
        }
        weights = w
        centreHz = Array(edges[1...mels])
    }

    /// Pool a linear power spectrogram into mel bands: each output value is a
    /// weighted sum of the bins under one triangle. (Again a matrix product:
    /// [frames, bins] · [bins, mels].)
    public func apply(_ spec: Spectrogram) -> Spectrogram {
        precondition(spec.bands == bins, "filterbank built for a different frame size")
        var out = [Float](repeating: 0, count: spec.frames * mels)
        for f in 0..<spec.frames {
            for b in 0..<bins {
                let p = spec[f, b]
                if p == 0 { continue }
                let row = b * mels
                for m in 0..<mels { out[f * mels + m] += p * weights[row + m] }
            }
        }
        return Spectrogram(values: out, frames: spec.frames, bands: mels,
                           secondsPerFrame: spec.secondsPerFrame, bandHz: centreHz)
    }
}

/// The floor added before the logarithm. See the header for why 0.01.
public let logFloor: Float = 1e-2

/// The features the rest of Part 5 listens with: log(mel power + floor).
public func logMelSpectrogram(_ audio: Audio, mels: Int = 40) -> Spectrogram {
    let (n, hop) = analysisSize(sampleRate: audio.sampleRate)
    let power = powerSpectrogram(audio, n: n, hop: hop)
    let bank = MelFilterbank(mels: mels, n: n, sampleRate: audio.sampleRate)
    return bank.apply(power).map { log($0 + logFloor) }
}
