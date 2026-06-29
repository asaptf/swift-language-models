// SPDX-License-Identifier: Apache-2.0
//
// Config.swift — THE single place where every tunable lives.
//
// The task brief asks that all settings (model/tokenizer/corpus paths, chunk
// size, overlap, top-k, generation step limit, BM25 constants) be gathered in
// one spot. That is exactly what this struct is. Everything else in the program
// reads its parameters from a `Config` value; nothing hard-codes a path or a
// magic number on its own.
//
// Each field has a sensible default. Every field can also be overridden from an
// environment variable, which is handy for scripting and for `run.sh` without
// having to edit and recompile the source. The defaults assume you run the
// program from the package directory (the directory that contains Package.swift
// and ./corpus), which is what `run.sh` does for you.

import Foundation

/// All knobs for the RAG pipeline in one immutable value.
struct Config {

    // MARK: Filesystem paths
    //
    // These are resolved relative to the current working directory unless you
    // pass an absolute path. `run.sh` always launches the binary from the
    // package root, so the relative defaults "just work".

    /// Path to the Llama-2 checkpoint (fp32 v1 *or* Q8_0 v2 — auto-detected).
    /// Override with the RAG_MODEL environment variable.
    var modelPath: String

    /// Path to the llama2.c-format `tokenizer.bin`.
    /// Override with RAG_TOKENIZER.
    var tokenizerPath: String

    /// Directory scanned (recursively) for `*.txt` corpus documents.
    /// Override with RAG_CORPUS.
    var corpusDir: String

    /// Where the BM25 inverted index is cached on disk as JSON.
    /// Override with RAG_INDEX.
    var indexPath: String

    // MARK: Chunking
    //
    // Long documents are sliced into overlapping windows so that retrieval can
    // return a focused passage instead of a whole file. See Corpus.swift.

    /// Target chunk length, measured in characters. Override with RAG_CHUNK.
    var chunkSize: Int

    /// How many characters consecutive chunks share. The overlap keeps a fact
    /// that straddles a boundary intact in at least one chunk. Override with
    /// RAG_OVERLAP.
    var chunkOverlap: Int

    // MARK: Retrieval (BM25)

    /// How many top-scoring chunks to retrieve per question. Override RAG_TOPK.
    var topK: Int

    /// BM25 term-frequency saturation constant `k1`. Typical range 1.2–2.0.
    /// Larger values let repeated terms keep mattering for longer.
    /// Override with RAG_BM25_K1.
    var bm25K1: Double

    /// BM25 length-normalization constant `b` in [0, 1]. 0 = ignore document
    /// length entirely; 1 = fully normalize by length. Override RAG_BM25_B.
    var bm25B: Double

    // MARK: Generation

    /// Upper bound on how many NEW tokens the model may generate for an answer.
    /// The effective limit is also capped by the model's context window
    /// (`seqLen`, 256 for the TinyStories checkpoints) inside LlamaEngine.
    /// Override with RAG_MAX_NEW_TOKENS.
    var maxNewTokens: Int

    // MARK: - Defaults + environment overrides

    /// Build a Config from the built-in defaults, then apply any environment
    /// variable overrides that are present. This is the only constructor the
    /// rest of the program uses.
    static func load() -> Config {
        let env = ProcessInfo.processInfo.environment

        // Small typed helpers so each override is a one-liner below. They fall
        // back to the provided default when the variable is missing or unparsable.
        func str(_ key: String, _ fallback: String) -> String {
            return env[key].flatMap { $0.isEmpty ? nil : $0 } ?? fallback
        }
        func int(_ key: String, _ fallback: Int) -> Int {
            return env[key].flatMap { Int($0) } ?? fallback
        }
        func dbl(_ key: String, _ fallback: Double) -> Double {
            return env[key].flatMap { Double($0) } ?? fallback
        }

        return Config(
            modelPath:     str("RAG_MODEL",          "models/model.bin"),
            tokenizerPath: str("RAG_TOKENIZER",      "models/tokenizer.bin"),
            corpusDir:     str("RAG_CORPUS",         "corpus"),
            indexPath:     str("RAG_INDEX",          "index.json"),
            chunkSize:     int("RAG_CHUNK",          800),
            chunkOverlap:  int("RAG_OVERLAP",        150),
            topK:          int("RAG_TOPK",           4),
            bm25K1:        dbl("RAG_BM25_K1",        1.2),
            bm25B:         dbl("RAG_BM25_B",         0.75),
            maxNewTokens:  int("RAG_MAX_NEW_TOKENS", 120)
        )
    }

    /// A short, human-readable summary printed in the CLI banner so the user can
    /// see exactly which settings are in force for this run.
    func summary() -> String {
        return """
        corpus=\(corpusDir)  index=\(indexPath)
        model=\(modelPath)  tokenizer=\(tokenizerPath)
        chunkSize=\(chunkSize)  overlap=\(chunkOverlap)  topK=\(topK)
        bm25(k1=\(bm25K1), b=\(bm25B))  maxNewTokens=\(maxNewTokens)
        """
    }
}
