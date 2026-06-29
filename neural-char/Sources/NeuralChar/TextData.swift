// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  TextData.swift — loading text and turning characters into numbers.
// =============================================================================
//
//  A neural network only understands numbers, but our data is text. This file
//  bridges the two:
//
//    1. `loadText()` obtains the raw training text — either from a file path
//       given on the command line, or from a small built-in sample.
//
//    2. `Vocabulary` discovers every unique character in that text and assigns
//       each one a stable integer id. Two lookup tables let us convert freely:
//         * stoi  ("string-to-integer"):  Character → index
//         * itos  ("integer-to-string"):  index → Character
//       This pair of maps is the standard way every char-level model tokenizes
//       its input. (Word- or subword-level models do the same thing with a
//       bigger vocabulary; the principle is unchanged.)

// -----------------------------------------------------------------------------
//  The built-in sample.
// -----------------------------------------------------------------------------
//  Deliberately small, lowercase, and highly repetitive. Repetition gives the
//  models clear statistical structure to latch onto ("t" is almost always
//  followed by "h", "the " is a common run, words are separated by spaces),
//  which makes the drop in loss and the improvement from bigram → MLP easy to
//  see even with very little training. Swap in your own file for richer text.
let builtinSample = """
the quick brown fox jumps over the lazy dog.
the lazy dog sleeps while the quick fox runs.
a quick brown dog jumps over a lazy fox.
the fox and the dog run over the hill and back.
the quick fox sees the lazy dog and runs away.
the dog and the fox are good friends in the end.
the quick brown fox likes to run in the sun.
the lazy dog likes to sleep in the shade all day.
"""

/// Load the training text. If a file path was provided on the command line
/// (parsed in `CLI.swift`), we read that UTF-8 file; otherwise we fall back to
/// the built-in sample above. A `nil` path means "no file was given."
func loadText(path: String?) -> String {
    if let path = path {
        if let contents = try? String(contentsOfFile: path, encoding: .utf8) {
            print("Loaded text from file: \(path)")
            return contents
        }
        print("Could not read '\(path)' — falling back to the built-in sample.")
    }
    print("Using the built-in sample text.")
    return builtinSample
}

// -----------------------------------------------------------------------------
//  Vocabulary: the bidirectional character <-> index mapping.
// -----------------------------------------------------------------------------

struct Vocabulary {
    /// index → Character. The array position IS the integer id.
    let itos: [Character]

    /// Character → index. The inverse of `itos`.
    let stoi: [Character: Int]

    /// How many distinct characters the model must choose among. This is the
    /// width of every probability distribution the models produce, and it sets
    /// the baseline loss: a model that knows nothing can only guess uniformly,
    /// which costs ln(size) nats of cross-entropy (see Bigram.swift).
    var size: Int { itos.count }

    /// Build the vocabulary from the characters of the training text.
    /// We sort the unique characters so the index assignment is deterministic
    /// (the same text always yields the same ids), which keeps runs reproducible.
    init(text: [Character]) {
        let unique = Array(Set(text)).sorted()
        self.itos = unique
        var map: [Character: Int] = [:]
        for (index, character) in unique.enumerated() {
            map[character] = index
        }
        self.stoi = map
    }

    /// Character → index. Force-unwraps because, by construction, every
    /// character we ever encode came from the training text and is therefore
    /// guaranteed to be in the table.
    func encode(_ character: Character) -> Int { stoi[character]! }

    /// Encode a whole sequence of characters into their integer ids.
    func encode(_ characters: [Character]) -> [Int] { characters.map { stoi[$0]! } }

    /// index → Character. The inverse direction, used when generating text.
    func decode(_ index: Int) -> Character { itos[index] }
}
