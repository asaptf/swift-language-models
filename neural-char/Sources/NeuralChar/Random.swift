// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  Random.swift — a tiny, seedable pseudo-random number generator (PRNG).
// =============================================================================
//
//  WHY DO WE NEED THIS?
//  --------------------
//  Training a neural network involves randomness in two places:
//
//    1. Initializing the model's weights to small random numbers (so that
//       different units learn different things — "symmetry breaking").
//    2. Sampling characters when we generate text from the trained model.
//
//  Swift's built-in `Double.random(in:)` uses the system random generator,
//  which is *non-deterministic*: you get different numbers every run. For a
//  teaching project we want the opposite — *reproducibility*. If you run the
//  program twice with the same input you should see the exact same loss curve
//  and the exact same generated text. That makes the behavior easy to reason
//  about and to compare across changes.
//
//  The fix is to supply our OWN generator, seeded with a fixed number. Swift
//  makes this clean: any type that conforms to the standard-library protocol
//  `RandomNumberGenerator` (just one required method, `next() -> UInt64`) can
//  be passed to APIs like `Double.random(in:using:)` and `Array.shuffled(using:)`.
//
//  THE ALGORITHM: SplitMix64
//  -------------------------
//  We implement "SplitMix64", a well-known, extremely small PRNG. It keeps a
//  single 64-bit integer of state. Each call advances the state by a fixed odd
//  constant (the fractional bits of the golden ratio) and then runs the result
//  through a "mixing" function — a sequence of XOR-shifts and multiplications
//  whose only job is to scramble the bits so the output looks random and has
//  no obvious patterns. It is not cryptographically secure, but it is more than
//  good enough for initializing weights and sampling characters.
//
//  Note the `&+` and `&*` operators: these are Swift's *overflow-wrapping*
//  arithmetic. Plain `+`/`*` would trap (crash) on overflow, but this hashing
//  scheme deliberately relies on wrap-around modulo 2^64, so we must opt in.

struct SplitMix64: RandomNumberGenerator {
    /// The entire internal state: a single 64-bit integer.
    private var state: UInt64

    /// Create a generator from a seed. The same seed always produces the same
    /// stream of numbers, which is exactly the reproducibility we want.
    init(seed: UInt64) {
        self.state = seed
    }

    /// Produce the next 64 random-looking bits. This is the single method the
    /// `RandomNumberGenerator` protocol requires; everything else (random
    /// Doubles in a range, shuffling, etc.) is built on top of it by the
    /// standard library.
    mutating func next() -> UInt64 {
        // Advance the state by the golden-ratio constant (must be odd so the
        // sequence visits all 2^64 states before repeating).
        state = state &+ 0x9E37_79B9_7F4A_7C15
        var z = state
        // Mixing: alternate XOR-with-shifted-self and multiply-by-constant.
        // Each step diffuses bits so that flipping one input bit changes many
        // output bits (the "avalanche" property).
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

// -----------------------------------------------------------------------------
//  A single shared generator for the whole program.
// -----------------------------------------------------------------------------
//  We seed it with a fixed constant so every run is identical. Change the seed
//  (or seed it from the clock) if you want different random behavior. Because
//  it is a global `var`, anything in the program can draw reproducible random
//  numbers from the same stream by passing `&rng` to a `using:` parameter.
var rng = SplitMix64(seed: 1_234_567)

// -----------------------------------------------------------------------------
//  Convenience helpers built on top of the shared generator.
// -----------------------------------------------------------------------------

/// A uniformly random `Double` in the half-open range `[low, high)`.
/// Used, for example, to scatter initial weights around zero.
func randomUniform(_ low: Double, _ high: Double) -> Double {
    return Double.random(in: low..<high, using: &rng)
}

/// Draw a sample from a 1-D categorical (discrete) probability distribution.
///
/// `probs` must be non-negative and should sum to (approximately) 1.0. The
/// function returns an *index* `i` with probability `probs[i]`. This is the
/// core operation behind generating text: the model gives us a probability for
/// each possible next character, and we randomly pick one according to those
/// probabilities.
///
/// HOW IT WORKS (inverse-transform / "roulette wheel" sampling):
/// Imagine laying each probability end-to-end on a number line from 0 to 1,
/// creating one segment per category. We throw a dart `r` uniformly into
/// `[0, 1)` and walk left to right, subtracting each probability from `r`
/// until `r` goes non-positive — the segment we landed in is our sample.
func sampleCategorical(_ probs: [Double]) -> Int {
    let total = probs.reduce(0, +)
    var r = Double.random(in: 0..<total, using: &rng)
    for (i, p) in probs.enumerated() {
        r -= p
        if r <= 0 { return i }
    }
    // Fallback for floating-point rounding: return the last index.
    return probs.count - 1
}
