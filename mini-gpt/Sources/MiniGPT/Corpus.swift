// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX

// =============================================================================
//  Corpus.swift — data loading and character-level tokenisation.
//
//  A *char-level* language model treats every individual character as a "token".
//  This file is responsible for turning raw text into the integer tensors the
//  model consumes. Concretely the `Corpus` class:
//
//    1. Loads the raw text (from a file path, or a built-in sample).
//    2. Builds the vocabulary: the sorted set of unique characters in the text.
//    3. Encodes the entire text into a flat array of integer indices.
//    4. Splits that array into a training portion and a validation portion.
//    5. Hands out random (x, y) batches, where `y` is `x` shifted left by one
//       character — i.e. for every position, `y` holds the character that should
//       come next. This "predict the next character" objective is the whole game.
// =============================================================================

/// Identifies which portion of the data a batch should be drawn from.
enum Split {
    case train
    case val
}

/// Loads text, tokenises it at the character level, and produces training
/// batches as MLX tensors.
final class Corpus {

    /// index -> character. This *is* the vocabulary, stored in sorted order so
    /// that the mapping is identical on every run.
    let itos: [Character]

    /// character -> index. The inverse of `itos`, used for fast encoding.
    let stoi: [Character: Int]

    /// The encoded training data: a flat array of vocabulary indices.
    let trainData: [Int]

    /// The encoded validation data: a flat array of vocabulary indices.
    let valData: [Int]

    /// The number of distinct characters the model can read and produce. This is
    /// the size of the model's input and output (the logits have this many entries).
    var vocabSize: Int { itos.count }

    /// Build the corpus from a block of already-loaded text.
    ///
    /// - Parameters:
    ///   - text: the raw training text.
    ///   - trainFraction: fraction of the text used for training (rest is val).
    init(text: String, trainFraction: Double) {
        precondition(!text.isEmpty, "Training text is empty.")

        // 1. The vocabulary is the set of unique characters, sorted. Sorting
        //    makes the character <-> index mapping deterministic across runs,
        //    which matters for reproducibility.
        let uniqueCharacters = Array(Set(text)).sorted()
        self.itos = uniqueCharacters

        // 2. Build the reverse lookup: character -> integer id.
        var mapping = [Character: Int]()
        for (index, character) in uniqueCharacters.enumerated() {
            mapping[character] = index
        }
        self.stoi = mapping

        // 3. Encode the whole text as a flat list of ids. Every character is
        //    guaranteed to be in `mapping`, so the force-unwrap is safe.
        let encoded = text.map { mapping[$0]! }

        // 4. Split into train / validation. We keep the first chunk for training
        //    and hold out the tail for validation. (For real datasets you might
        //    shuffle first, but for a single document a contiguous split is fine
        //    and keeps the example simple.)
        let splitPoint = Int(Double(encoded.count) * trainFraction)
        self.trainData = Array(encoded[..<splitPoint])
        self.valData = Array(encoded[splitPoint...])
    }

    /// Encode a Swift `String` into vocabulary indices. Characters that are not
    /// part of the vocabulary are silently dropped — convenient for sanitising a
    /// user-supplied prompt that may contain unseen symbols.
    func encode(_ string: String) -> [Int] {
        string.compactMap { stoi[$0] }
    }

    /// Decode an array of vocabulary indices back into a Swift `String`.
    func decode(_ ids: [Int]) -> String {
        String(ids.map { itos[$0] })
    }

    /// Produce one random batch of inputs `x` and targets `y`.
    ///
    /// Both `x` and `y` are `[batchSize, blockSize]` tensors of `Int32`.
    ///
    /// For each of the `batchSize` rows we pick a random start position `i` in
    /// the chosen split and slice out two overlapping windows:
    /// ```
    ///   x = data[ i      ..< i + blockSize     ]   // the context
    ///   y = data[ i + 1  ..< i + blockSize + 1 ]   // each context's next char
    /// ```
    /// So `y[t]` is the character that genuinely follows `x[t]` in the source
    /// text. Training on every position at once (not just the last) is what makes
    /// Transformers so efficient to train.
    func getBatch(_ split: Split, config: Config) -> (x: MLXArray, y: MLXArray) {
        let data = (split == .train) ? trainData : valData
        let blockSize = config.blockSize

        precondition(
            data.count > blockSize + 1,
            """
            Not enough data in the \(split) split for blockSize=\(blockSize). \
            Provide a larger text file or reduce blockSize.
            """)

        // We assemble plain Swift arrays first and then wrap each one in a single
        // MLXArray. This is the most transparent way to build a batch — there is
        // no hidden indexing magic to misread.
        var xFlat = [Int]()
        var yFlat = [Int]()
        xFlat.reserveCapacity(config.batchSize * blockSize)
        yFlat.reserveCapacity(config.batchSize * blockSize)

        // The largest legal start index, so that `i + blockSize + 1` (the end of
        // the `y` window) never runs off the end of the data.
        let maxStart = data.count - blockSize - 1

        for _ in 0 ..< config.batchSize {
            let i = Int.random(in: 0 ... maxStart)
            xFlat.append(contentsOf: data[i ..< i + blockSize])
            yFlat.append(contentsOf: data[(i + 1) ..< (i + 1 + blockSize)])
        }

        // `MLXArray([Int], shape)` builds an Int32 tensor with the requested
        // shape from a flat, row-major Swift array. Integer ids are exactly what
        // the embedding layer and the cross-entropy loss expect.
        let x = MLXArray(xFlat, [config.batchSize, blockSize])
        let y = MLXArray(yFlat, [config.batchSize, blockSize])
        return (x, y)
    }

    // MARK: - Loading -----------------------------------------------------------

    /// Load the training text: from `config.dataPath` if given and readable,
    /// otherwise the built-in sample. Errors are reported on stderr so they do
    /// not pollute the generated text on stdout.
    static func loadText(config: Config) -> String {
        if let path = config.dataPath {
            if let text = try? String(contentsOfFile: path, encoding: .utf8), !text.isEmpty {
                return text
            }
            FileHandle.standardError.write(
                Data("Could not read \(path) — falling back to the built-in sample.\n".utf8))
        }
        return builtinSample
    }
}
