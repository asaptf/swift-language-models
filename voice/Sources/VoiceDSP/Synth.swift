// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Synth.swift — test sounds whose spectrum we know in advance.
//
//  Before looking at speech it helps to look at sounds we built ourselves,
//  because then we know what the spectrogram SHOULD show:
//
//      sine   — one pure tone          → one horizontal line
//      chord  — three tones at once    → three horizontal lines
//      chirp  — a tone sliding upward  → one rising diagonal
//      vowel  — a buzz at 120 Hz with  → evenly spaced stripes (harmonics),
//               its harmonics shaped      brighter where the formants are
//               like the vowel "ah"
//
//  The vowel is a cartoon of how speech works (the "source-filter" model): the
//  vocal cords buzz at a pitch f0, producing every multiple of f0 at once; the
//  throat and mouth then act as a filter that boosts a few frequency regions,
//  the formants. Different vowels are different formant positions. Speech
//  recognisers, and our codec later, mostly have to track those bright regions.
// =============================================================================

import Foundation

public enum TestSound: String, CaseIterable {
    case sine, chord, chirp, vowel

    public var summary: String {
        switch self {
        case .sine:  return "440 Hz pure tone"
        case .chord: return "A major chord: 440 + 554 + 659 Hz"
        case .chirp: return "tone sliding from 100 Hz to 3500 Hz"
        case .vowel: return "120 Hz buzz shaped like the vowel \"ah\""
        }
    }
}

/// Make `seconds` of a test sound at `sampleRate`, peaking at 0.5 of full scale.
public func synthesize(_ kind: TestSound, seconds: Double = 1.5, sampleRate: Int = 8000) -> Audio {
    let count = Int(seconds * Double(sampleRate))
    let sr = Double(sampleRate)
    var x = [Float](repeating: 0, count: count)

    for i in 0..<count {
        let t = Double(i) / sr
        var v = 0.0
        switch kind {
        case .sine:
            v = sin(2 * .pi * 440 * t)
        case .chord:
            v = [440.0, 554.37, 659.26].reduce(0) { $0 + sin(2 * .pi * $1 * t) }
        case .chirp:
            // Frequency rises linearly from f0 to f1. Phase is the integral of
            // frequency: 2π (f0·t + (f1 − f0)·t² / 2T).
            let f0 = 100.0, f1 = 3500.0
            v = sin(2 * .pi * (f0 * t + (f1 - f0) * t * t / (2 * seconds)))
        case .vowel:
            // Harmonics k·f0 below Nyquist, each weighted by how close it is to
            // one of the three formants of "ah" (≈ 700, 1220, 2600 Hz).
            let f0 = 120.0
            var k = 1.0
            while k * f0 < sr / 2 {
                let f = k * f0
                let gain = formant(f, 700, 110) + 0.5 * formant(f, 1220, 120) + 0.25 * formant(f, 2600, 160)
                v += gain * sin(2 * .pi * f * t)
                k += 1
            }
        }
        x[i] = Float(v)
    }

    // Short fades in and out, so the start and end do not click.
    let fade = min(count / 2, sampleRate / 100)
    for i in 0..<fade {
        let g = Float(i) / Float(fade)
        x[i] *= g
        x[count - 1 - i] *= g
    }

    // Normalise the peak to 0.5.
    let peak = x.reduce(0) { max($0, abs($1)) }
    if peak > 0 { x = x.map { 0.5 * $0 / peak } }
    return Audio(samples: x, sampleRate: sampleRate)
}

/// A bell-shaped resonance of the given centre and width, 1 at the centre.
private func formant(_ f: Double, _ centre: Double, _ width: Double) -> Double {
    let d = (f - centre) / width
    return exp(-0.5 * d * d)
}
