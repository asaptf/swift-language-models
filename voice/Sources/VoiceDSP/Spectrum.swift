// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Spectrum.swift — from "pressure over time" to "which pitches, when".
//
//  A waveform is hard to read: the word "seven" is ~5000 wiggles. What our ears
//  (and our models) care about is which FREQUENCIES are present and how they
//  change. The tool for that is the Discrete Fourier Transform (DFT).
//
//  The DFT, in one sentence
//  ------------------------
//  To ask "how much of frequency k is in this frame of n samples?", multiply the
//  frame point by point with a cosine and a sine that complete k full cycles
//  across the frame, and add the products up:
//
//      re[k] =  Σ_t x[t] · cos(2π·k·t / n)
//      im[k] = -Σ_t x[t] · sin(2π·k·t / n)          t = 0 … n-1
//      power[k] = re[k]² + im[k]²
//
//  If the frame contains that frequency, the products line up and the sum is
//  big; if not, positives and negatives cancel. We need the sine as well as the
//  cosine because a wave can start at any point of its cycle (its phase); the
//  pair catches it whatever the phase, and re² + im² throws the phase away.
//
//  Bin k corresponds to k · sampleRate / n hertz. Only k = 0 … n/2 are useful
//  ("bins" = n/2 + 1): above n/2 the pattern repeats as a mirror image — that
//  is the Nyquist limit again, seen from the other side.
//
//  It is just a matrix multiply
//  ----------------------------
//  Write the cosines into a table C[t, k] and the sines into S[t, k]. Then for a
//  frame x (a row of n numbers):   re = x · C,   im = x · S.
//  Stack many frames as rows of a matrix X and the whole spectrogram is two
//  matrix products: X·C and X·S. Real libraries use the FFT, an O(n log n)
//  shortcut that gives the same numbers; the matrix form is O(n²) but obvious,
//  and in Chapter 5 it lets us run the very same tables on the GPU.
//
//  Windows
//  -------
//  Cutting a frame out of a longer sound makes hard edges, and hard edges
//  smear energy into every bin ("spectral leakage"). So each frame is first
//  multiplied by a Hann window — a smooth bump that is 0 at the edges and 1 in
//  the middle. We fold the window straight into the tables: C[t, k] already
//  includes w[t].
//
//  Short-time Fourier transform (STFT)
//  -----------------------------------
//  Speech changes quickly, so we take many short overlapping frames: n samples
//  long, starting every `hop` samples. At 8 kHz, n = 256 is 32 ms — long enough
//  to resolve pitch harmonics, short enough that a vowel barely changes inside
//  it. hop = 64 (8 ms) gives 125 frames per second. Stack the power spectra of
//  all frames side by side and you get a spectrogram: time → right, frequency →
//  up, loudness → colour.
// =============================================================================

import Foundation

/// The periodic Hann window: 0.5 − 0.5·cos(2πt/n). Zero at t = 0, one at n/2.
public func hannWindow(_ n: Int) -> [Float] {
    (0..<n).map { t in Float(0.5 - 0.5 * cos(2 * Double.pi * Double(t) / Double(n))) }
}

/// Cosine and sine tables for an n-point DFT with the Hann window folded in.
public struct DFT {
    public let n: Int
    public let bins: Int          // n/2 + 1
    /// Row-major [n, bins]: element (t, k) lives at index t·bins + k.
    public let cosTable: [Float]
    public let sinTable: [Float]

    public init(n: Int) {
        precondition(n >= 2 && n % 2 == 0, "DFT size must be even")
        self.n = n
        self.bins = n / 2 + 1
        let w = hannWindow(n)
        var c = [Float](repeating: 0, count: n * bins)
        var s = [Float](repeating: 0, count: n * bins)
        for t in 0..<n {
            for k in 0..<bins {
                // (t·k) mod n keeps the angle small, so Float rounding stays tiny
                // even for large tables.
                let angle = 2 * Double.pi * Double((t * k) % n) / Double(n)
                c[t * bins + k] = w[t] * Float(cos(angle))
                s[t * bins + k] = -w[t] * Float(sin(angle))
            }
        }
        cosTable = c
        sinTable = s
    }

    /// Power spectrum of one frame of exactly n samples: |X[k]|² for k = 0…n/2.
    ///
    /// The loop order (t outside, k inside) is the row-times-matrix product
    /// x · C written out: each sample x[t] adds its row of the table, scaled by
    /// x[t], into the running sums. It walks the tables in memory order, which
    /// is what makes it fast enough in plain Swift.
    public func power(_ frame: ArraySlice<Float>) -> [Float] {
        precondition(frame.count == n)
        var re = [Float](repeating: 0, count: bins)
        var im = [Float](repeating: 0, count: bins)
        for (t, x) in frame.enumerated() where x != 0 {
            let row = t * bins
            for k in 0..<bins {
                re[k] += x * cosTable[row + k]
                im[k] += x * sinTable[row + k]
            }
        }
        return (0..<bins).map { re[$0] * re[$0] + im[$0] * im[$0] }
    }
}

/// A grid of numbers over (time frame, frequency band), stored row-major:
/// value of frame f, band b is `values[f * bands + b]`.
public struct Spectrogram {
    public var values: [Float]
    public let frames: Int
    public let bands: Int
    /// Seconds between frames (hop / sampleRate).
    public let secondsPerFrame: Double
    /// Centre frequency of every band in Hz, lowest first.
    public let bandHz: [Double]

    public init(values: [Float], frames: Int, bands: Int, secondsPerFrame: Double, bandHz: [Double]) {
        precondition(values.count == frames * bands && bandHz.count == bands)
        self.values = values
        self.frames = frames
        self.bands = bands
        self.secondsPerFrame = secondsPerFrame
        self.bandHz = bandHz
    }

    public subscript(frame: Int, band: Int) -> Float { values[frame * bands + band] }

    /// Apply `f` to every value (for example a logarithm).
    public func map(_ f: (Float) -> Float) -> Spectrogram {
        Spectrogram(values: values.map(f), frames: frames, bands: bands,
                    secondsPerFrame: secondsPerFrame, bandHz: bandHz)
    }
}

/// Short-time power spectrum: frames of `n` samples every `hop` samples.
/// Audio shorter than one frame is zero-padded to a single frame.
public func powerSpectrogram(_ audio: Audio, n: Int, hop: Int) -> Spectrogram {
    var x = audio.samples
    if x.count < n { x += [Float](repeating: 0, count: n - x.count) }
    let frames = (x.count - n) / hop + 1
    let dft = DFT(n: n)
    var values = [Float]()
    values.reserveCapacity(frames * dft.bins)
    for f in 0..<frames {
        values += dft.power(x[f * hop ..< f * hop + n])
    }
    let hzPerBin = Double(audio.sampleRate) / Double(n)
    return Spectrogram(values: values, frames: frames, bands: dft.bins,
                       secondsPerFrame: Double(hop) / Double(audio.sampleRate),
                       bandHz: (0..<dft.bins).map { Double($0) * hzPerBin })
}

/// A frame size of roughly 32 ms for any sample rate, rounded up to a power of
/// two (256 at 8 kHz, 512 at 16 kHz, 2048 at 44.1 kHz). The hop is a quarter
/// of it, so consecutive frames overlap by 75%.
public func analysisSize(sampleRate: Int) -> (n: Int, hop: Int) {
    var n = 64
    while Double(n) < 0.032 * Double(sampleRate) { n *= 2 }
    return (n, n / 4)
}
