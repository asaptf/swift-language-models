// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  main.swift — the program entry point and stage-by-stage demonstration.
// =============================================================================
//
//  A file named `main.swift` is special in a SwiftPM executable target: its
//  top-level statements ARE the program. We run the six stages of the project
//  in order, printing a clearly labeled result after each so you can watch the
//  story unfold:
//
//      1. The scalar autograd engine computes a gradient.
//      2. That gradient is verified against a numerical estimate.
//      3. Text is loaded and turned into a character vocabulary.
//      4. A neural bigram model is trained; its loss falls below ln(vocab).
//      5. Text is generated from the trained bigram.
//      6. A larger MLP model is trained and generates more coherent text.
//
//  Run from inside the `neural-char/` folder (release mode is much faster):
//      swift run -c release NeuralChar            # built-in sample
//      swift run -c release NeuralChar yourfile.txt --steps 4000
//      ./run.sh --help                            # all command-line options
//
//  Tip: scalar autograd allocates one object per arithmetic operation, so the
//  MLP stage in particular is far quicker in release mode (-c release).

// -----------------------------------------------------------------------------
//  Parse command-line options (see CLI.swift) and apply global settings.
// -----------------------------------------------------------------------------
let opts = parseOptions(Array(CommandLine.arguments.dropFirst()))
if opts.showHelp {
    print(usageText())
    exit(0)
}
// Reseed the shared PRNG so a chosen --seed makes the whole run reproducible.
// (Must happen before any model is built or any text is generated.)
rng = SplitMix64(seed: opts.seed)

/// Print a labeled section divider so the console output is easy to scan.
func banner(_ title: String) {
    print("\n" + String(repeating: "=", count: 70))
    print("  " + title)
    print(String(repeating: "=", count: 70))
}

// =============================================================================
//  STAGE 1 — the scalar autograd engine in action.
// =============================================================================
//  We compute L = (a*b + c) * (-2) and back-propagate. The expected gradients
//  are easy to verify by hand:
//      L = -2(ab + c)  ⇒  dL/da = -2b = 6,  dL/db = -2a = -4,  dL/dc = -2.
banner("STAGE 1 — scalar autograd engine")
let a = Value(2.0)
let b = Value(-3.0)
let c = Value(10.0)
let L = (a * b + c) * Value(-2.0)
L.backward()
print("Computed L = \(L.data)   (expected -8.0)")
print(String(format: "dL/da = %.1f   (expected  6.0)", a.grad))
print(String(format: "dL/db = %.1f   (expected -4.0)", b.grad))
print(String(format: "dL/dc = %.1f   (expected -2.0)", c.grad))
print("\nEach gradient came purely from composing the per-operation backward")
print("rules — no derivative was coded by hand for this specific expression.")

// =============================================================================
//  STAGE 2 — gradient check: is the engine actually correct?
// =============================================================================
banner("STAGE 2 — gradient check (analytic vs numerical)")
// If backprop disagrees with the numerical derivative, every later stage would
// train on wrong gradients. Stop here with a non-zero exit code instead, so a
// broken engine is impossible to miss (test.sh and CI rely on this).
if !runGradientCheck() {
    FileHandle.standardError.write(Data(
        "Gradient check FAILED: the autograd engine is wrong. Stopping.\n".utf8))
    exit(1)
}

// =============================================================================
//  STAGE 3 — load data and build the character vocabulary.
// =============================================================================
banner("STAGE 3 — data & vocabulary")
let rawText = loadText(path: opts.textPath)
let chars = Array(rawText)
let vocab = Vocabulary(text: chars)
// Render the vocabulary readably (show "\n" instead of an actual newline).
let shownVocab = vocab.itos.map { ch -> String in
    switch ch {
    case "\n": return "\\n"
    case " ":  return "·"      // middle dot stands in for a space
    default:   return String(ch)
    }
}.joined(separator: " ")
print("Characters in text : \(chars.count)")
print("Vocabulary size    : \(vocab.size)")
print("Vocabulary         : \(shownVocab)   (· = space)")
let ids = vocab.encode(chars)
print("First 20 ids       : \(Array(ids.prefix(20)))")

// =============================================================================
//  STAGE 4 — train the neural bigram model.
// =============================================================================
//  Watch the loss start at exactly ln(vocab) (uniform guessing) and fall as the
//  model learns which character tends to follow which.
banner("STAGE 4 — neural bigram model (training)")
let bigram = BigramModel(vocab: vocab.size)
let bigramPairs = makeBigramPairs(ids)
print("Bigram parameters  : \(bigram.parameters().count)  (= vocab × vocab)")
print("Training pairs     : \(bigramPairs.count)\n")
bigram.train(pairs: bigramPairs,
             epochs: opts.bigramEpochs,
             learningRate: 30.0,
             printEvery: max(1, opts.bigramEpochs / 10))

// =============================================================================
//  STAGE 5 — generate text from the trained bigram.
// =============================================================================
//  The bigram only remembers ONE character of context, so expect locally
//  plausible letter pairs but little word structure (and "the the" loops at low
//  temperature). That limitation is the motivation for Stage 6.
banner("STAGE 5 — generation from the bigram")
let seedChar: Character = chars.first ?? "t"
for temperature in opts.temperatures {
    print("\n--- temperature \(temperature) ---")
    let sample = bigram.generate(vocabulary: vocab, count: opts.genCount,
                                 temperature: temperature, start: seedChar)
    print(sample)
}

// =============================================================================
//  STAGE 6 — the MLP: more context, more coherent text.
// =============================================================================
//  This model conditions on the previous `blockSize` characters via learned
//  embeddings and a tanh hidden layer. It has many more parameters and takes
//  longer to train (scalar autograd!), but it should reach a lower loss and
//  produce noticeably more word-like text than the bigram.
//
//  Skippable with --skip-mlp for a fast autograd + bigram demo.
if opts.runMLP {
    banner("STAGE 6 — MLP model (training)")
    let blockSize = 3
    let padIndex = vocab.stoi["\n"] ?? 0          // newline = "start of line" / padding
    let mlp = MLPModel(vocab: vocab.size, blockSize: blockSize, embDim: 4, hidden: 24, pad: padIndex)
    let mlpExamples = makeMLPExamples(ids, blockSize: blockSize, pad: padIndex)
    print("Context length     : \(blockSize) characters")
    print("Training examples  : \(mlpExamples.count)\n")
    mlp.train(examples: mlpExamples, batchSize: 16, steps: opts.mlpSteps,
              learningRate: 0.3, printEvery: max(1, opts.mlpSteps / 10))

    banner("STAGE 6 — generation from the MLP")
    for temperature in opts.temperatures {
        print("\n--- temperature \(temperature) ---")
        let sample = mlp.generate(vocabulary: vocab, count: opts.genCount, temperature: temperature)
        print(sample)
    }

    print("\n" + String(repeating: "=", count: 70))
    print("  Done. Compare the Stage 5 (bigram) and Stage 6 (MLP) samples above:")
    print("  the MLP, seeing more context, should read more like real words.")
    print(String(repeating: "=", count: 70))
} else {
    print("\n(Stage 6 MLP skipped via --skip-mlp.)")
}
