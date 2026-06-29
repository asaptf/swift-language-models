// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

// =============================================================================
//  main.swift — the program entry point. Top-level code in a file named
//  `main.swift` runs from top to bottom when you `swift run`. The job here is to
//  wire the pieces together:
//
//      parse settings  ->  load data  ->  build model  ->  TRAIN  ->  GENERATE
//
//  MLX runs on the Apple-Silicon GPU (Metal) by default, so there is nothing to
//  configure for the device — everything below executes on the GPU.
// =============================================================================

// -----------------------------------------------------------------------------
// 1. Settings
// -----------------------------------------------------------------------------

let config = Config.fromCommandLine()

// Seed MLX's RNG so that weight initialisation (and therefore the whole run) is
// reproducible from one launch to the next.
MLXRandom.seed(config.seed)

// -----------------------------------------------------------------------------
// 2. Data
// -----------------------------------------------------------------------------

let text = Corpus.loadText(config: config)
let corpus = Corpus(text: text, trainFraction: config.trainFraction)

print("============================================================")
print(" MiniGPT — a tiny char-level Transformer trained with MLX")
print("============================================================")
print("Source              : \(config.dataPath ?? "built-in Shakespeare sample")")
print("Total characters    : \(text.count)")
print("Vocabulary size     : \(corpus.vocabSize)")
print("Train / val split   : \(corpus.trainData.count) / \(corpus.valData.count)")

// -----------------------------------------------------------------------------
// 3. Model
// -----------------------------------------------------------------------------

let model = GPT(config, vocabSize: corpus.vocabSize)

// Realise the lazily-created random weights right away. MLX is lazy by default;
// `eval` forces the parameters to actually be computed and materialised.
eval(model)

print("------------------------------------------------------------")
print("Model               : \(config.nLayer) layers, \(config.nHead) heads, "
    + "nEmbd=\(config.nEmbd), blockSize=\(config.blockSize)")
print("Trainable parameters: \(model.parameterCount())")
print("Steps               : \(config.steps)  (learning rate \(config.learningRate))")
print("------------------------------------------------------------")

// -----------------------------------------------------------------------------
// 4. Training
// -----------------------------------------------------------------------------

// AdamW: Adam with decoupled weight decay. A reliable optimizer for Transformers.
let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)

// `valueAndGrad` transforms our plain loss function into one that ALSO returns
// the gradient of the loss with respect to every trainable parameter. This is
// MLX's automatic differentiation: we never hand-derive a single derivative.
let lossAndGrad = valueAndGrad(model: model, lossFunction)

// Report the loss once before any training, as a baseline. For a vocabulary of
// size V this should sit near ln(V) — the model is still guessing uniformly.
let initial = estimateLoss(model: model, corpus: corpus, config: config)
print(String(format: "step %5d | train loss %.4f | val loss %.4f  (random baseline ≈ ln(vocab) = %.4f)",
             0, initial.train, initial.val, log(Double(corpus.vocabSize))))

let startTime = Date()

for step in 1 ... config.steps {
    // a. Draw a fresh random batch of context/next-character pairs.
    let (x, y) = corpus.getBatch(.train, config: config)

    // b. Compute the loss AND the gradients in one call.
    let (_, grads) = lossAndGrad(model, x, y)

    // c. Let the optimizer nudge every parameter a small step downhill.
    optimizer.update(model: model, gradients: grads)

    // d. Force evaluation of the updated parameters and optimizer state. This is
    //    essential: it executes the step on the GPU and frees the computation
    //    graph so memory use stays flat across thousands of steps.
    eval(model, optimizer)

    // e. Periodically estimate and print the (smoothed) train and val losses.
    if step % config.evalInterval == 0 || step == config.steps {
        let loss = estimateLoss(model: model, corpus: corpus, config: config)
        let elapsed = Date().timeIntervalSince(startTime)
        print(String(format: "step %5d | train loss %.4f | val loss %.4f | %.1fs elapsed",
                     step, loss.train, loss.val, elapsed))
    }
}

print("------------------------------------------------------------")
print(String(format: "Training finished in %.1fs.", Date().timeIntervalSince(startTime)))

// -----------------------------------------------------------------------------
// 5. Generation
// -----------------------------------------------------------------------------

// Decide what to prime the model with. If the user gave a --prompt we encode it;
// otherwise we start from a single newline (a natural "beginning of line" for the
// Shakespeare sample). If all else fails, fall back to vocabulary id 0.
let seed: [Int]
if !config.prompt.isEmpty {
    let encoded = corpus.encode(config.prompt)
    seed = encoded.isEmpty ? [0] : encoded
} else {
    let newline = corpus.encode("\n")
    seed = newline.isEmpty ? [0] : newline
}

print("------------------------------------------------------------")
print("Generating \(config.maxNewTokens) characters "
    + "(temperature \(config.temperature)"
    + (config.topK.map { ", top-k \($0)" } ?? "") + ")")
print("------------------------------------------------------------")

let generatedIds = generate(model: model, vocabSize: corpus.vocabSize, config: config, seed: seed)
print(corpus.decode(generatedIds))
print("------------------------------------------------------------")
