// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  Config.swift — the SINGLE place where every hyperparameter lives.
//
//  Keeping all of the knobs in one struct makes the project easy to read and to
//  tweak: you never have to hunt through the model code to find, say, the number
//  of attention heads. The defaults below are deliberately TINY so that the
//  model trains in a couple of minutes on an Apple-Silicon laptop while still
//  exercising every important piece of the Transformer architecture.
// =============================================================================

/// All tunable settings for the model, the training loop, and text generation.
///
/// A `Config` value is created once at start-up (see ``fromCommandLine()``),
/// then passed by value into the data pipeline, the model, and the trainer.
/// Because it is a `struct`, copies are cheap and nobody can mutate it by
/// accident half-way through training.
struct Config {

    // MARK: - Model architecture ------------------------------------------------

    /// The context length: how many previous characters the model may look at
    /// when predicting the next one. It is also the maximum sequence length the
    /// positional embedding can represent. Larger = more context but more compute
    /// (attention cost grows with the square of `blockSize`).
    var blockSize = 64

    /// The width of the model: the dimensionality of every token vector that
    /// flows through the network. Bigger = more capacity (and slower training).
    var nEmbd = 128

    /// The number of attention heads. The `nEmbd`-dimensional vectors are split
    /// into `nHead` independent sub-spaces, each of size `headDim = nEmbd/nHead`,
    /// so that different heads can specialise in different kinds of relationship
    /// (e.g. "the previous letter" vs. "the start of the word").
    var nHead = 4

    /// How many Transformer blocks are stacked on top of one another. Depth lets
    /// the model build up increasingly abstract representations of the text.
    var nLayer = 4

    // MARK: - Training ----------------------------------------------------------

    /// How many independent sequences we process in parallel per training step.
    var batchSize = 32

    /// AdamW step size. 3e-4 is a robust default for small Transformers.
    var learningRate: Float = 3e-4

    /// AdamW weight decay (a form of regularisation that gently shrinks weights).
    var weightDecay: Float = 0.01

    /// Total number of optimisation steps. CONFIGURABLE on the command line with
    /// `--steps N` (see ``fromCommandLine()``).
    var steps = 3000

    /// Every `evalInterval` steps we estimate the train/val loss and print them.
    var evalInterval = 250

    /// How many batches we average over when estimating the loss. Averaging
    /// several batches gives a much less noisy number than a single batch.
    var evalBatches = 20

    /// Fraction of the data used for training; the remainder becomes the
    /// validation split. A held-out split lets us see whether the model is
    /// generalising or merely memorising the training text.
    var trainFraction = 0.9

    /// Seed for MLX's random number generator so that runs are reproducible.
    var seed: UInt64 = 1234

    // MARK: - Data --------------------------------------------------------------

    /// Optional path to a UTF-8 text file. If `nil`, a built-in sample is used.
    var dataPath: String? = nil

    // MARK: - Generation --------------------------------------------------------

    /// How many new characters to sample after training finishes.
    var maxNewTokens = 500

    /// Sampling temperature. Values < 1 make the model more confident and
    /// repetitive; values > 1 make it more random and adventurous.
    var temperature: Float = 0.8

    /// Optional top-k filtering: before sampling, keep only the `k` most likely
    /// characters and zero out the rest. `nil` disables it (sample from the full
    /// distribution).
    var topK: Int? = nil

    /// Optional text to prime generation with. Empty means "start from a newline".
    var prompt: String = ""

    // MARK: - Derived values ----------------------------------------------------

    /// The size of each individual attention head. `nEmbd` must divide evenly by
    /// `nHead`; this is checked when the attention module is built.
    var headDim: Int { nEmbd / nHead }

    /// The hidden width of the MLP inside each block — the classic 4x expansion
    /// used by the original Transformer and by GPT.
    var mlpHidden: Int { 4 * nEmbd }

    // MARK: - Command-line parsing ----------------------------------------------

    /// Build a `Config` from the process arguments, overriding the defaults.
    ///
    /// Usage:
    /// ```
    /// swift run -c release MiniGPT [path/to/text.txt] [options]
    /// ```
    /// Options:
    /// ```
    ///   --steps N            number of training steps           (default 3000)
    ///   --lr F               learning rate                      (default 3e-4)
    ///   --seed N             RNG seed                           (default 1234)
    ///   --max-new-tokens N   characters to generate             (default 500)
    ///   --temperature F      sampling temperature               (default 0.8)
    ///   --top-k N            keep only the top-k characters     (default off)
    ///   --prompt "..."       text to prime generation with
    /// ```
    static func fromCommandLine() -> Config {
        var config = Config()
        // Drop element 0, which is the executable path itself.
        let args = Array(CommandLine.arguments.dropFirst())
        var index = 0

        // Small helper that returns the value following the current flag and
        // advances the cursor past it.
        func nextValue() -> String? {
            index += 1
            return index < args.count ? args[index] : nil
        }

        while index < args.count {
            let arg = args[index]
            switch arg {
            case "--steps":
                if let v = nextValue(), let n = Int(v) { config.steps = n }
            case "--lr":
                if let v = nextValue(), let f = Float(v) { config.learningRate = f }
            case "--seed":
                if let v = nextValue(), let n = UInt64(v) { config.seed = n }
            case "--max-new-tokens":
                if let v = nextValue(), let n = Int(v) { config.maxNewTokens = n }
            case "--temperature":
                if let v = nextValue(), let f = Float(v) { config.temperature = f }
            case "--top-k":
                if let v = nextValue(), let n = Int(v) { config.topK = n }
            case "--prompt":
                if let v = nextValue() { config.prompt = v }
            default:
                // The first non-flag argument is taken to be the data file path.
                if !arg.hasPrefix("--") && config.dataPath == nil {
                    config.dataPath = arg
                }
            }
            index += 1
        }
        return config
    }
}
