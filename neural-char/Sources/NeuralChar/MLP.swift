// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  MLP.swift — a multi-layer-perceptron character model (the bonus stage).
// =============================================================================
//
//  WHY GO BEYOND THE BIGRAM?
//  -------------------------
//  The bigram model sees only ONE previous character, so it can never tell
//  "th" → likely "e" from "sh" → likely nothing-in-particular; it loops on
//  "the the the" because after a space the single most likely next letter is
//  always "t". To write more word-like text we must look at MORE context.
//
//  This model follows the classic design of Bengio et al. (2003), the direct
//  ancestor of modern language models:
//
//      context of `blockSize` previous characters
//          → look each one up in an EMBEDDING table (a learned vector per char)
//          → concatenate those vectors into one input vector
//          → HIDDEN layer:  h = tanh(W1 · x + b1)      (a learned nonlinearity)
//          → OUTPUT layer:  logits = W2 · h + b2       (one score per next char)
//          → softmax + cross-entropy, exactly as in the bigram.
//
//  EMBEDDINGS.  Instead of one-hot encoding each character, we give every
//  character a short trainable vector (here `embDim` numbers). Training shapes
//  these so that characters used in similar ways end up with similar vectors —
//  the network discovers its own notion of similarity. This is the same idea as
//  word embeddings (word2vec, GloVe), just at the character level.
//
//  Everything is still built from the same `Value` autograd engine: there is no
//  new math in the backward pass, only a bigger forward graph. That is the
//  payoff of having a general autodiff engine — we compose primitives and get
//  the gradients for free.

// -----------------------------------------------------------------------------
//  Building the (context → next char) training examples.
// -----------------------------------------------------------------------------

/// Slide a window of `blockSize` characters across the text. Each example is
/// the window (the context) plus the character that follows it (the target).
///
/// The very start of the text has no real history, so we PAD it with a
/// designated start-token index (`pad`). Padding also lets us generate text
/// "from scratch" later by starting from an all-pad context. Using the newline
/// character's id as the pad is natural here, since newlines mark line starts.
func makeMLPExamples(_ ids: [Int], blockSize: Int, pad: Int)
    -> [(context: [Int], target: Int)] {
    // Prepend `blockSize` pad tokens so the first real character is predictable
    // from a (padded) context too.
    var padded = [Int](repeating: pad, count: blockSize)
    padded.append(contentsOf: ids)

    var examples: [(context: [Int], target: Int)] = []
    examples.reserveCapacity(ids.count)
    for t in blockSize..<padded.count {
        let context = Array(padded[(t - blockSize)..<t])
        examples.append((context: context, target: padded[t]))
    }
    return examples
}

// -----------------------------------------------------------------------------
//  Small helpers for creating parameter tensors of `Value`s.
// -----------------------------------------------------------------------------

/// A rows×cols grid of independent random parameters in [-scale, scale].
private func randomMatrix(_ rows: Int, _ cols: Int, scale: Double) -> [[Value]] {
    (0..<rows).map { _ in (0..<cols).map { _ in Value(randomUniform(-scale, scale)) } }
}

/// A vector of `n` random parameters in [-scale, scale].
private func randomVector(_ n: Int, scale: Double) -> [Value] {
    (0..<n).map { _ in Value(randomUniform(-scale, scale)) }
}

/// A vector of `n` zeros (used for biases — a standard, safe bias init).
private func zeroVector(_ n: Int) -> [Value] {
    (0..<n).map { _ in Value(0.0) }
}

// -----------------------------------------------------------------------------
//  The model.
// -----------------------------------------------------------------------------

final class MLPModel {
    let vocab: Int
    let blockSize: Int          // how many previous characters we condition on
    let embDim: Int             // length of each character's embedding vector
    let hidden: Int             // number of hidden units
    let pad: Int                // start-of-sequence / padding token index

    // Trainable parameters:
    var C: [[Value]]            // embedding table        [vocab][embDim]
    var W1: [[Value]]           // hidden weights          [hidden][blockSize*embDim]
    var b1: [Value]             // hidden biases           [hidden]
    var W2: [[Value]]           // output weights          [vocab][hidden]
    var b2: [Value]             // output biases           [vocab]

    init(vocab: Int, blockSize: Int, embDim: Int, hidden: Int, pad: Int) {
        self.vocab = vocab
        self.blockSize = blockSize
        self.embDim = embDim
        self.hidden = hidden
        self.pad = pad

        let inputDim = blockSize * embDim

        // Initialization matters for deep-ish nets. We scale each weight matrix
        // by roughly 1/sqrt(fan-in) so that, at the start, the pre-activations
        // have a sensible spread (not so large that tanh saturates flat, not so
        // small that every unit behaves identically). Biases start at zero.
        // Embeddings start small and random — just enough to break symmetry.
        self.C  = randomMatrix(vocab, embDim, scale: 0.5)
        self.W1 = randomMatrix(hidden, inputDim, scale: 1.0 / Double(inputDim).squareRoot())
        self.b1 = zeroVector(hidden)
        self.W2 = randomMatrix(vocab, hidden, scale: 1.0 / Double(hidden).squareRoot())
        self.b2 = zeroVector(vocab)
    }

    /// All trainable parameters flattened into a single list, so the optimizer
    /// can uniformly zero gradients and apply updates across every tensor.
    func parameters() -> [Value] {
        var ps: [Value] = []
        ps.append(contentsOf: C.flatMap { $0 })
        ps.append(contentsOf: W1.flatMap { $0 })
        ps.append(contentsOf: b1)
        ps.append(contentsOf: W2.flatMap { $0 })
        ps.append(contentsOf: b2)
        return ps
    }

    /// Total number of trainable scalars — printed so you can see how the model
    /// compares to the bigram (vocab² parameters).
    var parameterCount: Int { parameters().count }

    // -------------------------------------------------------------------------
    //  Forward pass to logits. Built as a `Value` graph so the SAME function
    //  serves both training (we call `.backward()` on the loss) and generation
    //  (we just read `.data`). One forward implementation, no duplicated math.
    // -------------------------------------------------------------------------
    func logits(context: [Int]) -> [Value] {
        // 1. EMBED: replace each context character by its embedding vector and
        //    concatenate them into a single input vector of length
        //    blockSize*embDim. (We reuse the existing embedding `Value`s, so
        //    gradients flow back into the embedding table C.)
        var x: [Value] = []
        x.reserveCapacity(blockSize * embDim)
        for charIndex in context {
            for d in 0..<embDim {
                x.append(C[charIndex][d])
            }
        }

        // 2. HIDDEN LAYER: h_j = tanh( b1_j + Σ_d W1_{j,d} · x_d ).
        //    The dot product mixes all input features; tanh adds the
        //    nonlinearity that lets the network model non-trivial patterns.
        var h: [Value] = []
        h.reserveCapacity(hidden)
        for j in 0..<hidden {
            var pre = b1[j]
            let row = W1[j]
            for d in 0..<x.count {
                pre = pre + row[d] * x[d]
            }
            h.append(pre.tanh())
        }

        // 3. OUTPUT LAYER: logit_k = b2_k + Σ_j W2_{k,j} · h_j.
        //    A plain linear layer producing one score per possible next char.
        var out: [Value] = []
        out.reserveCapacity(vocab)
        for k in 0..<vocab {
            var o = b2[k]
            let row = W2[k]
            for j in 0..<hidden {
                o = o + row[j] * h[j]
            }
            out.append(o)
        }
        return out
    }

    /// Cross-entropy loss for one example, identical in form to the bigram:
    ///     loss = logsumexp(logits) - logit_target.
    func loss(context: [Int], target: Int) -> Value {
        let lg = logits(context: context)
        var sumExp = lg[0].exp()
        for k in 1..<vocab {
            sumExp = sumExp + lg[k].exp()
        }
        let logZ = sumExp.log()
        return logZ - lg[target]
    }

    // -------------------------------------------------------------------------
    //  Training: MINI-BATCH stochastic gradient descent.
    // -------------------------------------------------------------------------
    //  Unlike the bigram (small enough for full-batch), the MLP graph is much
    //  larger, so each step we use a small RANDOM subset ("mini-batch") of the
    //  examples. This is how real networks train: a noisy-but-cheap gradient
    //  estimate per step, many steps. The four-step rhythm is unchanged —
    //  zero grads, forward, backward, update.
    //
    //  We also apply a simple LEARNING-RATE DECAY: take big steps early to make
    //  fast progress, then smaller steps later to settle into a good minimum.
    func train(examples: [(context: [Int], target: Int)],
               batchSize: Int,
               steps: Int,
               learningRate: Double,
               printEvery: Int) {
        let params = parameters()
        print("MLP parameters     : \(params.count)")
        print(String(format: "Baseline ln(%d)     = %.4f", vocab, Foundation.log(Double(vocab))))
        print("Training the MLP with mini-batch SGD...\n")

        var runningLoss = 0.0
        var runningCount = 0

        for step in 1...steps {
            // 1. Zero parameter gradients.
            for p in params { p.grad = 0 }

            // 2. Forward: average loss over a random mini-batch.
            var indices: [Int] = []
            indices.reserveCapacity(batchSize)
            for _ in 0..<batchSize {
                indices.append(Int.random(in: 0..<examples.count, using: &rng))
            }
            var total = loss(context: examples[indices[0]].context,
                             target: examples[indices[0]].target)
            for m in 1..<batchSize {
                total = total + loss(context: examples[indices[m]].context,
                                     target: examples[indices[m]].target)
            }
            let meanLoss = total / Double(batchSize)

            // 3. Backward: gradients for every parameter.
            meanLoss.backward()

            // 4. Update with a decaying learning rate (drop to 1/10 for the
            //    final 30% of training to fine-tune).
            let lr = step <= (steps * 7) / 10 ? learningRate : learningRate * 0.1
            for p in params { p.data -= lr * p.grad }

            // Progress reporting: average the (noisy) batch loss over the
            // interval so the downward trend is easy to see.
            runningLoss += meanLoss.data
            runningCount += 1
            if step % printEvery == 0 || step == steps {
                print(String(format: "  step %5d/%d   loss = %.4f",
                             step, steps, runningLoss / Double(runningCount)))
                runningLoss = 0
                runningCount = 0
            }
        }
        print("")
    }

    // -------------------------------------------------------------------------
    //  Generation: same autoregressive loop as the bigram, but the context is
    //  now the last `blockSize` characters, slid forward one step at a time.
    // -------------------------------------------------------------------------
    func generate(vocabulary: Vocabulary, count: Int, temperature: Double) -> String {
        // Start from an all-pad context (i.e. "beginning of text").
        var context = [Int](repeating: pad, count: blockSize)
        var result: [Character] = []

        for _ in 0..<count {
            // Forward to logits, read them as plain Doubles (no backprop here).
            let lg = logits(context: context).map { $0.data }
            let probs = softmaxWithTemperature(lg, temperature: temperature)
            let next = sampleCategorical(probs)
            result.append(vocabulary.decode(next))
            // Slide the window: drop the oldest char, append the new one.
            context.removeFirst()
            context.append(next)
        }
        return String(result)
    }
}
