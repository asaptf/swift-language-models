// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  Bigram.swift — a neural bigram language model trained with our autograd.
// =============================================================================
//
//  WHAT IS A BIGRAM MODEL?
//  -----------------------
//  The simplest possible language model: predict the next character using ONLY
//  the single current character. "What letter tends to follow this one?" The
//  classic way (see the sibling `ngram.swift`) is to literally count how often
//  each pair of characters occurs. Here we instead *learn* the same thing with
//  gradient descent, so the mechanics are identical to how a real network is
//  trained — just with a trivially small network.
//
//  THE MODEL
//  ---------
//  One trainable matrix `W` of shape [vocab × vocab]. Row `i` holds the model's
//  raw, unnormalized scores ("logits") for what character comes after character
//  `i`. To turn a row of logits into a probability distribution we apply the
//  SOFTMAX function:
//
//        p_k = exp(logit_k) / Σ_j exp(logit_j)
//
//  Softmax exponentiates (making everything positive) and normalizes (making
//  the values sum to 1), so the result is a valid probability distribution over
//  the next character.
//
//  THE LOSS: cross-entropy / negative log-likelihood
//  -------------------------------------------------
//  For a training pair (input i → true next character t) we want the model to
//  assign high probability to t. We penalize it by the negative log-probability
//  of the correct character:
//
//        loss = -log(p_t)
//
//  A little algebra turns this into a numerically friendlier form. Since
//  p_t = exp(logit_t) / Σ_j exp(logit_j),
//
//        loss = -( logit_t - log Σ_j exp(logit_j) )
//             = logsumexp(logits) - logit_t
//
//  Averaging this over every pair in the text gives the training objective.
//
//  THE ln(vocab) BASELINE
//  ----------------------
//  We initialize `W` to all zeros. Then every logit is 0, every exp is 1, and
//  softmax gives a perfectly UNIFORM distribution: each character has
//  probability 1/vocab. The loss is therefore
//
//        -log(1/vocab) = log(vocab)
//
//  exactly. That is the score of a model that has learned nothing and just
//  guesses uniformly — our starting line. Watching the loss fall below
//  ln(vocab) is direct, quantitative proof that the model is learning real
//  structure from the text.

// -----------------------------------------------------------------------------
//  Turning encoded text into training pairs.
// -----------------------------------------------------------------------------

/// Build the list of (current character, next character) index pairs from a
/// sequence of encoded character ids. For text "abc" → [(a,b), (b,c)].
func makeBigramPairs(_ ids: [Int]) -> [(input: Int, target: Int)] {
    guard ids.count >= 2 else { return [] }
    var pairs: [(input: Int, target: Int)] = []
    pairs.reserveCapacity(ids.count - 1)
    for t in 0..<(ids.count - 1) {
        pairs.append((input: ids[t], target: ids[t + 1]))
    }
    return pairs
}

// -----------------------------------------------------------------------------
//  The model.
// -----------------------------------------------------------------------------

final class BigramModel {
    let vocab: Int

    /// The trainable logit matrix, `W[i][k]` = score for "k follows i".
    /// Each entry is a `Value`, so gradients flow into every one of them.
    var W: [[Value]]

    /// Initialize all logits to zero. As explained in the file header, this
    /// makes the model start from the uniform distribution, so the initial loss
    /// equals exactly ln(vocab). (Zero init is fine here because the bigram
    /// objective is convex — there is no symmetry to break, unlike in the MLP.)
    init(vocab: Int) {
        self.vocab = vocab
        self.W = (0..<vocab).map { _ in
            (0..<vocab).map { _ in Value(0.0) }
        }
    }

    /// Every trainable parameter, flattened into one array. The optimizer walks
    /// this list to zero gradients and to apply updates.
    func parameters() -> [Value] {
        return W.flatMap { $0 }
    }

    /// Cross-entropy loss for ONE training pair, built as a Value graph so that
    /// calling `.backward()` on it produces gradients for the relevant row of W.
    ///
    /// Implements  loss = logsumexp(W[input]) - W[input][target].
    ///
    /// Numerical note: the standard "subtract the max logit before exp" trick
    /// for overflow safety is omitted on purpose — with zero-initialized weights
    /// and this small dataset the logits stay small, so exp never overflows. The
    /// MLP file keeps the same simplification.
    func loss(input i: Int, target t: Int) -> Value {
        let logits = W[i]

        // Σ_j exp(logit_j), accumulated as a Value so it stays in the graph.
        var sumExp = logits[0].exp()
        for k in 1..<vocab {
            sumExp = sumExp + logits[k].exp()
        }
        let logZ = sumExp.log()          // log Σ_j exp(logit_j)

        // loss = logsumexp(logits) - logit_target
        return logZ - logits[t]
    }

    /// Average cross-entropy over an entire batch of pairs, as one Value graph.
    /// (For the small built-in text we use the whole dataset as a single batch —
    /// "full-batch gradient descent" — which gives a smooth, monotonic loss
    /// curve that is easy to read.)
    func meanLoss(over pairs: [(input: Int, target: Int)]) -> Value {
        var total = loss(input: pairs[0].input, target: pairs[0].target)
        for k in 1..<pairs.count {
            total = total + loss(input: pairs[k].input, target: pairs[k].target)
        }
        return total / Double(pairs.count)
    }

    // -------------------------------------------------------------------------
    //  Training: plain stochastic gradient descent (here, full-batch).
    // -------------------------------------------------------------------------
    //  The loop is the canonical four-step training rhythm used by every neural
    //  network, large or small:
    //
    //      for each epoch:
    //          1. ZERO the parameter gradients (they accumulate, so we must
    //             clear last step's values).
    //          2. FORWARD: build the loss graph for the data.
    //          3. BACKWARD: call loss.backward() to fill every parameter's grad.
    //          4. UPDATE: nudge each parameter a small step *against* its
    //             gradient (the direction that decreases the loss):
    //                 p.data -= learningRate * p.grad
    //
    //  Note we build a FRESH loss graph every epoch. The intermediate nodes are
    //  throwaway; only the parameters in `W` persist, which is why step 1 only
    //  needs to zero the parameters.
    func train(pairs: [(input: Int, target: Int)],
               epochs: Int,
               learningRate: Double,
               printEvery: Int) {
        let params = parameters()
        let baseline = Foundation.log(Double(vocab))
        print(String(format: "Baseline (uniform guessing) loss = ln(%d) = %.4f", vocab, baseline))
        print("Training the bigram model with full-batch gradient descent...\n")

        for epoch in 0...epochs {
            // 1. Zero the gradients of the persistent parameters.
            for p in params { p.grad = 0 }

            // 2. Forward pass: average loss over all pairs.
            let lossValue = meanLoss(over: pairs)

            // 3. Backward pass: compute dLoss/dW for every entry of W.
            lossValue.backward()

            // 4. Gradient-descent update (skip on the very first iteration so we
            //    can report the pristine starting loss == ln(vocab)).
            if epoch > 0 {
                for p in params { p.data -= learningRate * p.grad }
            }

            if epoch % printEvery == 0 || epoch == epochs {
                print(String(format: "  epoch %4d   loss = %.4f", epoch, lossValue.data))
            }
        }
        print("")
    }

    // -------------------------------------------------------------------------
    //  Generation (Stage 5): sample text autoregressively.
    // -------------------------------------------------------------------------
    //  "Autoregressive" means we feed the model's own output back in as its next
    //  input: pick a character, then use it to pick the next, and so on. No
    //  gradients are involved, so we work in plain `Double`s for speed.
    //
    //  TEMPERATURE controls how adventurous the sampling is. We divide the
    //  logits by `temperature` before softmax:
    //      * temperature < 1  → sharpens the distribution toward the most likely
    //                           character (more predictable, more repetitive).
    //      * temperature = 1  → samples from the model's true distribution.
    //      * temperature > 1  → flattens the distribution (more random, more
    //                           surprising, more mistakes).
    func generate(vocabulary: Vocabulary,
                  count: Int,
                  temperature: Double,
                  start: Character) -> String {
        var currentIndex = vocabulary.encode(start)
        var result: [Character] = [start]

        for _ in 0..<count {
            // Read the current row's logits as plain numbers (no graph needed).
            let logits = W[currentIndex].map { $0.data }

            // Apply temperature and softmax to get next-character probabilities.
            let probs = softmaxWithTemperature(logits, temperature: temperature)

            // Sample one character index and feed it back in for the next step.
            let nextIndex = sampleCategorical(probs)
            result.append(vocabulary.decode(nextIndex))
            currentIndex = nextIndex
        }
        return String(result)
    }
}

// -----------------------------------------------------------------------------
//  Shared helper: temperature-scaled softmax over plain Doubles.
// -----------------------------------------------------------------------------
//  Used by both the bigram and the MLP when generating text. We subtract the
//  maximum scaled logit before exponentiating — a standard trick that prevents
//  exp() from overflowing for large logits. It does not change the result,
//  because softmax is invariant to adding/subtracting the same constant from
//  every logit.
func softmaxWithTemperature(_ logits: [Double], temperature: Double) -> [Double] {
    let scaled = logits.map { $0 / temperature }
    let maxLogit = scaled.max() ?? 0
    let exps = scaled.map { Foundation.exp($0 - maxLogit) }
    let sum = exps.reduce(0, +)
    return exps.map { $0 / sum }
}
