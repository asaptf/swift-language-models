// SPDX-License-Identifier: Apache-2.0

import Foundation

// =============================================================================
//  CLI.swift — a tiny command-line option parser.
// =============================================================================
//
//  The program runs a fixed sequence of teaching stages, but it is much more fun
//  to *drive* — train longer, sample hotter, skip the slow MLP for a quick taste,
//  or feed your own text. Rather than pull in an argument-parsing dependency
//  (this project has none), we hand-roll a small, readable parser here.
//
//  Supported usage:
//      NeuralChar [textfile] [options]
//
//      textfile                 a UTF-8 file to train on (else a built-in sample)
//      --file <path>            same as the positional textfile
//      --epochs <n>             bigram training epochs            (default 100)
//      --steps <n>              MLP training steps                (default 2500)
//      --skip-mlp               skip the slow Stage 6 (fast demo)
//      --temps <a,b,...>        sampling temperatures             (default 0.5,1.0)
//      --gen <n>                characters to generate per sample (default 240)
//      --seed <n>               PRNG seed for reproducibility     (default 1234567)
//      -h, --help               print this help and exit
//
//  Everything is forwarded from the `run.sh` / `examples.sh` scripts, so e.g.
//      ./examples.sh hello       →  NeuralChar --skip-mlp --epochs 40
//      ./run.sh mytext.txt --steps 4000

/// All the knobs the program understands, with sensible defaults.
struct Options {
    var textPath: String? = nil
    var bigramEpochs = 100
    var mlpSteps = 2500
    var runMLP = true
    var temperatures: [Double] = [0.5, 1.0]
    var genCount = 240
    var seed: UInt64 = 1_234_567
    var showHelp = false
}

/// The help text, printed for `--help` or on a parse error.
func usageText() -> String {
    return """
    NeuralChar — learn how a neural net trains, from scratch in pure Swift.

    USAGE:
      swift run -c release NeuralChar [textfile] [options]
      ./run.sh [textfile] [options]

    OPTIONS:
      --file <path>      train on this UTF-8 text file (default: built-in sample)
      --epochs <n>       bigram training epochs                 (default 100)
      --steps <n>        MLP training steps                     (default 2500)
      --skip-mlp         skip the slower MLP stage for a quick run
      --temps <a,b,...>  comma-separated sampling temperatures  (default 0.5,1.0)
      --gen <n>          characters generated per sample        (default 240)
      --seed <n>         PRNG seed (reproducibility)            (default 1234567)
      -h, --help         show this help and exit

    EXAMPLES:
      ./run.sh                         # full run on the built-in sample
      ./run.sh --skip-mlp --epochs 40  # fast: autograd + gradient check + bigram
      ./run.sh poems.txt --steps 4000  # train harder on your own file
      ./run.sh --temps 0.3,1.0,1.5     # compare conservative vs. wild sampling
    """
}

/// Parse process arguments into an `Options`. On a malformed flag we print the
/// reason plus the usage text and exit — friendlier than a stack trace.
///
/// We accept the arguments as a parameter (rather than reading `CommandLine`
/// directly) so the parser is easy to unit-test and reason about. `main.swift`
/// passes `Array(CommandLine.arguments.dropFirst())` — i.e. everything after the
/// executable's own path.
func parseOptions(_ args: [String]) -> Options {
    var opts = Options()
    var i = 0

    // A small helper to consume the value that must follow a flag like `--steps`.
    func nextValue(_ flag: String) -> String {
        guard i + 1 < args.count else {
            FileHandle.standardError.write(Data("error: \(flag) needs a value\n\n".utf8))
            print(usageText())
            exit(2)
        }
        i += 1
        return args[i]
    }

    func intValue(_ flag: String) -> Int {
        let raw = nextValue(flag)
        guard let n = Int(raw) else {
            FileHandle.standardError.write(Data("error: \(flag) expects an integer, got '\(raw)'\n\n".utf8))
            print(usageText())
            exit(2)
        }
        return n
    }

    while i < args.count {
        let arg = args[i]
        switch arg {
        case "-h", "--help":
            opts.showHelp = true
        case "--file":
            opts.textPath = nextValue(arg)
        case "--epochs":
            opts.bigramEpochs = max(0, intValue(arg))
        case "--steps":
            opts.mlpSteps = max(1, intValue(arg))
        case "--skip-mlp":
            opts.runMLP = false
        case "--gen":
            opts.genCount = max(1, intValue(arg))
        case "--seed":
            opts.seed = UInt64(max(0, intValue(arg)))
        case "--temps", "--temperature":
            // Accept either one value or a comma-separated list.
            let raw = nextValue(arg)
            let parsed = raw.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            if parsed.isEmpty {
                FileHandle.standardError.write(Data("error: \(arg) expects numbers like 0.5,1.0\n\n".utf8))
                print(usageText())
                exit(2)
            }
            opts.temperatures = parsed
        default:
            if arg.hasPrefix("-") {
                FileHandle.standardError.write(Data("error: unknown option '\(arg)'\n\n".utf8))
                print(usageText())
                exit(2)
            }
            // A bare token (no leading dash) is treated as the text file path.
            opts.textPath = arg
        }
        i += 1
    }
    return opts
}
