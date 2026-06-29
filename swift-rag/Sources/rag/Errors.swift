// SPDX-License-Identifier: Apache-2.0
//
// Errors.swift — one small error type shared across the project.
//
// Keeping the failure cases in a single enum makes the top-level command
// handlers easy to read: they can catch `RAGError` and print a friendly,
// actionable message instead of a raw stack trace.

import Foundation

/// Recoverable, user-facing errors. The associated `String` is always the
/// offending path or detail, so messages can point the user at the fix.
enum RAGError: Error, LocalizedError {
    /// The corpus directory does not exist (or is not a directory).
    case corpusMissing(String)
    /// The corpus directory exists but contains no usable `*.txt` chunks.
    case emptyCorpus(String)
    /// The model checkpoint file is missing. (run.sh downloads it for you.)
    case modelMissing(String)
    /// The tokenizer.bin file is missing.
    case tokenizerMissing(String)

    var errorDescription: String? {
        switch self {
        case .corpusMissing(let p):
            return "Corpus directory not found: \(p)\n" +
                   "Create it and add some .txt files, or set RAG_CORPUS."
        case .emptyCorpus(let p):
            return "No non-empty .txt documents found under: \(p)"
        case .modelMissing(let p):
            return "Model checkpoint not found: \(p)\n" +
                   "Run ./run.sh to download it, or set RAG_MODEL to a .bin file."
        case .tokenizerMissing(let p):
            return "Tokenizer not found: \(p)\n" +
                   "Run ./run.sh to download tokenizer.bin, or set RAG_TOKENIZER."
        }
    }
}
