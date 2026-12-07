// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Clip.swift — bring every recording to the same length and loudness.
//
//  Neural networks train on batches: a stack of examples processed together,
//  which only works if every example has the same shape. Our recordings range
//  from 0.14 s to 2.28 s, so each one is fitted to exactly `clipLength`
//  samples:
//
//      too long  → keep the loudest window of that length (the spoken digit,
//                  not the silence or the breath before it);
//      too short → put it in the middle and fill both sides with silence.
//
//  6144 samples = 0.768 s at 8 kHz. That keeps 98% of the dataset whole (see
//  `./run.sh dataset`) and is a multiple of 64, which the codec in Chapter 5
//  needs: it shrinks time by a factor of 64.
//
//  Then the loudness: peaks in the dataset range from 0.01 to 1.00. We scale
//  every clip so its peak is 0.9. That way "how loud did the speaker talk" is
//  no longer a clue a model could latch onto; the digit itself has to be.
// =============================================================================

import Foundation

/// The sample rate every model in Part 5 works at.
public let modelSampleRate = 8000

/// The length every clip is fitted to: 0.768 s at 8 kHz.
public let clipLength = 6144

/// Crop or pad `x` to `length` samples and scale its peak to `peak`.
///
/// To find the loudest window, we try every start position in steps of 64
/// samples (8 ms) and sum the squared samples inside — its energy. Summing
/// every 4th sample is plenty to compare windows and four times cheaper.
public func fitClip(_ x: [Float], length: Int = clipLength, peak: Float = 0.9) -> [Float] {
    var y: [Float]
    if x.count > length {
        var best = 0
        var bestEnergy: Float = -1
        for start in stride(from: 0, through: x.count - length, by: 64) {
            var energy: Float = 0
            for i in stride(from: start, to: start + length, by: 4) { energy += x[i] * x[i] }
            if energy > bestEnergy { bestEnergy = energy; best = start }
        }
        y = Array(x[best..<best + length])
    } else {
        y = [Float](repeating: 0, count: length)
        let offset = (length - x.count) / 2
        for i in 0..<x.count { y[offset + i] = x[i] }
    }
    // A clip that is (almost) pure silence stays as it is: scaling it up would
    // only amplify noise.
    let loudest = y.reduce(0) { max($0, abs($1)) }
    if loudest > 1e-4 {
        let gain = peak / loudest
        y = y.map { $0 * gain }
    }
    return y
}
