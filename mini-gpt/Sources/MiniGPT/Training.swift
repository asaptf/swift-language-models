// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXNN

// =============================================================================
//  Training.swift — the loss function, loss estimation, and text generation.
//
//  These are free functions (not methods) so they read like the mathematical
//  steps they represent, and so the loss function has exactly the shape MLX's
//  `valueAndGrad(model:_:)` expects: `(Model, MLXArray, MLXArray) -> MLXArray`.
// =============================================================================

// -----------------------------------------------------------------------------
// MARK: - Loss
// -----------------------------------------------------------------------------

/// Compute the average cross-entropy loss of the model's next-character
/// predictions against the true next characters.
///
/// - Parameters:
///   - model: the GPT model.
///   - x: input ids,   shape `[B, T]`.
///   - y: target ids,  shape `[B, T]` (each `y[b, t]` is the char after `x[b, t]`).
/// - Returns: a scalar `MLXArray` holding the mean loss.
///
/// Cross-entropy measures how surprised the model is by the correct answer. If
/// the model assigns high probability to the true next character, the loss is
/// low; if it assigns low probability, the loss is high. Training drives this
/// down. As a sanity check, an untrained model over a vocabulary of size `V`
/// should start near `ln(V)` (it is essentially guessing uniformly).
func lossFunction(_ model: GPT, _ x: MLXArray, _ y: MLXArray) -> MLXArray {
    // logits: [B, T, vocab] — a score for every possible next character at every
    // position.
    let logits = model(x)

    let B = logits.dim(0)
    let T = logits.dim(1)
    let vocab = logits.dim(2)

    // `crossEntropy` wants the class axis last and the targets as flat indices,
    // so we collapse the batch and time axes together: [B, T, vocab] -> [B*T, vocab]
    // and [B, T] -> [B*T]. Every (sequence, position) pair becomes one independent
    // classification example.
    let flatLogits = logits.reshaped([B * T, vocab])
    let flatTargets = y.reshaped([B * T])

    // `reduction: .mean` averages the per-example losses into a single scalar.
    return crossEntropy(logits: flatLogits, targets: flatTargets, reduction: .mean)
}

// -----------------------------------------------------------------------------
// MARK: - Loss estimation (for reporting)
// -----------------------------------------------------------------------------

/// Estimate the train and validation loss by averaging over several random
/// batches. Averaging many batches gives a far less noisy number than reading
/// the loss off a single training step.
///
/// This is a pure measurement: it never calls the optimizer, so it does not
/// change the model.
func estimateLoss(model: GPT, corpus: Corpus, config: Config) -> (train: Float, val: Float) {
    func averageLoss(_ split: Split) -> Float {
        var total: Float = 0
        for _ in 0 ..< config.evalBatches {
            let (x, y) = corpus.getBatch(split, config: config)
            // `.item(Float.self)` forces MLX to actually evaluate the lazily-built
            // graph and returns the scalar to the CPU as a Swift `Float`.
            total += lossFunction(model, x, y).item(Float.self)
        }
        return total / Float(config.evalBatches)
    }
    return (averageLoss(.train), averageLoss(.val))
}

// -----------------------------------------------------------------------------
// MARK: - Generation
// -----------------------------------------------------------------------------

/// Autoregressively generate new characters, one at a time.
///
/// Starting from `seed`, we repeatedly:
///   1. feed the last `blockSize` characters to the model,
///   2. take the logits for the final position (the prediction of what comes next),
///   3. shape them into a probability distribution (temperature + optional top-k
///      + softmax),
///   4. sample one character from that distribution and append it,
/// and loop. Each new character becomes part of the context for the next step —
/// this feedback is what "autoregressive" means.
///
/// - Parameters:
///   - model: the trained GPT model.
///   - vocabSize: number of characters in the vocabulary (length of each logit row).
///   - config: provides `blockSize`, `maxNewTokens`, `temperature`, and `topK`.
///   - seed: the priming context as vocabulary ids (must be non-empty).
/// - Returns: the seed followed by all newly generated ids.
func generate(model: GPT, vocabSize: Int, config: Config, seed: [Int]) -> [Int] {
    precondition(!seed.isEmpty, "Generation needs at least one seed character.")
    var ids = seed

    for _ in 0 ..< config.maxNewTokens {
        // 1. Crop the running context to the last `blockSize` characters — the
        //    model has no positional embedding beyond that, so it can only ever
        //    look back `blockSize` steps.
        let context = Array(ids.suffix(config.blockSize))
        let T = context.count

        // Shape the context as a [1, T] batch (a single sequence).
        let input = MLXArray(context, [1, T])

        // 2. Run the model. Output is [1, T, vocab]. We only care about the LAST
        //    position's prediction (what comes after the final character). We pull
        //    the whole tensor to the CPU as a flat, row-major Float array and then
        //    slice out the last row. (T·vocab values — tiny — so this is cheap.)
        let logits = model(input)
        let flat = logits.asArray(Float.self)
        let lastRowStart = (T - 1) * vocabSize
        let lastLogits = Array(flat[lastRowStart ..< lastRowStart + vocabSize])

        // 3. Turn logits into a sampled character. We do this small bit of math in
        //    plain Swift (in Double for numerical comfort) so every step is explicit.
        let nextId = sampleNextCharacter(
            logits: lastLogits,
            temperature: config.temperature,
            topK: config.topK)

        // 4. Append and continue.
        ids.append(nextId)
    }

    return ids
}

/// Convert a row of logits into a single sampled character id.
///
/// - Parameters:
///   - logits: one unnormalised score per vocabulary character.
///   - temperature: divides the logits before softmax. `< 1` sharpens the
///     distribution (safer, more repetitive); `> 1` flattens it (more random).
///   - topK: if set, only the `topK` highest-scoring characters are kept as
///     candidates; the rest are removed before sampling. This trims the long
///     tail of unlikely (often garbage) characters.
/// - Returns: the chosen vocabulary id.
private func sampleNextCharacter(logits: [Float], temperature: Float, topK: Int?) -> Int {
    // Work in Double for comfortable, overflow-free exp()/sum math.
    var scores = logits.map { Double($0) }

    // 1. Temperature scaling. Guard against division by zero.
    let temp = Double(max(temperature, 1e-6))
    for i in scores.indices {
        scores[i] /= temp
    }

    // 2. Optional top-k filtering: find the k-th largest score and set everything
    //    strictly below it to -infinity so it gets zero probability after softmax.
    if let k = topK, k > 0, k < scores.count {
        let kthLargest = scores.sorted(by: >)[k - 1]
        for i in scores.indices where scores[i] < kthLargest {
            scores[i] = -.infinity
        }
    }

    // 3. Numerically-stable softmax: subtract the max before exponentiating so we
    //    never call exp() on a large positive number.
    let maxScore = scores.max() ?? 0
    var expSum = 0.0
    for i in scores.indices {
        scores[i] = exp(scores[i] - maxScore)
        expSum += scores[i]
    }
    for i in scores.indices {
        scores[i] /= expSum
    }

    // 4. Sample from the resulting categorical distribution by walking the
    //    cumulative sum until it passes a uniform random draw.
    let r = Double.random(in: 0 ..< 1)
    var cumulative = 0.0
    for i in scores.indices {
        cumulative += scores[i]
        if r < cumulative {
            return i
        }
    }
    // Fallback for floating-point rounding: return the last index.
    return scores.count - 1
}
