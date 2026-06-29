// SPDX-License-Identifier: Apache-2.0
//
// main.swift — the command-line front end.
//
// Subcommands:
//   rag index          (re)build the BM25 index from ./corpus and save it.
//   rag chat           load the index (building it if needed) + model, then
//                      enter an interactive question/answer REPL.
//   rag ask <question> answer a single question and exit (handy for scripts).
//   rag                (no arguments) == `chat`.
//   rag help           show usage.
//
// The `index` step needs only the corpus (no model), so you can build the index
// on a machine without the weights. `chat`/`ask` additionally load the model.

import Foundation

// Pull in the C standard library for fflush()/stdout so we can stream generated
// text to the console immediately rather than waiting for a buffer to fill.
#if canImport(Glibc)
import Glibc
#elseif canImport(Darwin)
import Darwin
#endif

// MARK: - Small I/O helpers

/// Print to standard error (used for diagnostics and fatal messages).
func eprint(_ s: String) {
    FileHandle.standardError.write(Data((s + "\n").utf8))
}

/// Print `s` with no trailing newline and flush immediately (for streaming).
func printNow(_ s: String) {
    print(s, terminator: "")
    fflush(stdout)
}

/// First `max` characters of `text`, with an ellipsis if it was cut.
func snippet(_ text: String, max: Int) -> String {
    if text.count <= max { return text }
    return String(text.prefix(max)) + "…"
}

// MARK: - Index lifecycle

/// Build the index from scratch and save it to disk. Throws if the corpus is
/// missing or empty.
func buildIndex(_ config: Config) throws -> InvertedIndex {
    let signature = Corpus.signature(dir: config.corpusDir)
    let chunks = try Corpus.loadChunks(dir: config.corpusDir,
                                       chunkSize: config.chunkSize,
                                       overlap: config.chunkOverlap)
    guard !chunks.isEmpty else { throw RAGError.emptyCorpus(config.corpusDir) }

    let index = InvertedIndex.build(chunks: chunks, signature: signature,
                                    chunkSize: config.chunkSize,
                                    overlap: config.chunkOverlap)
    try index.save(to: config.indexPath)
    return index
}

/// Return a usable index: reuse the cached one if the corpus and chunking
/// parameters are unchanged, otherwise rebuild. This is the "reuse if the corpus
/// hasn't changed" behaviour the task asks for.
func ensureIndex(_ config: Config) throws -> InvertedIndex {
    let signature = Corpus.signature(dir: config.corpusDir)
    if let cached = InvertedIndex.load(from: config.indexPath),
       cached.signature == signature,
       cached.chunkSize == config.chunkSize,
       cached.overlap == config.chunkOverlap {
        eprint("Reusing cached index: \(cached.documentCount) chunks from \(config.indexPath)")
        return cached
    }
    eprint("Corpus changed or no cached index — building from \(config.corpusDir) …")
    let index = try buildIndex(config)
    eprint("Index built: \(index.documentCount) chunks, \(index.vocabularySize) terms")
    return index
}

/// Print a human-friendly report after (re)building the index.
func reportIndex(_ index: InvertedIndex, config: Config) {
    print("Index written to \(config.indexPath)")
    print("  chunks      : \(index.documentCount)")
    print("  vocabulary  : \(index.vocabularySize) distinct terms")
    print(String(format: "  avg length  : %.1f tokens/chunk", index.avgDocLength))

    // Per-source chunk counts, so you can see how each file was split.
    var perSource: [String: Int] = [:]
    for c in index.chunks { perSource[c.source, default: 0] += 1 }
    print("  documents   :")
    for source in perSource.keys.sorted() {
        print("      \(source): \(perSource[source]!) chunk(s)")
    }
}

// MARK: - Output of an answer

/// Print the sources (citations) behind an answer.
func printSources(_ answer: Answer, config: Config) {
    print("\n— sources (top \(config.topK) by BM25; \(answer.chunksInPrompt) fed to the model) —")
    if answer.sources.isEmpty {
        print("  (no chunk shared any term with the question)")
        return
    }
    for (i, hit) in answer.sources.enumerated() {
        print(String(format: "  %d. %@  [BM25 %.3f, chunk #%d @ char %d]",
                     i + 1, hit.chunk.source, hit.score,
                     hit.chunkIndex, hit.chunk.position))
        print("     \"\(snippet(hit.chunk.text, max: 110))\"")
    }
}

// MARK: - REPL + one-shot

/// Run the interactive question/answer loop until EOF or "exit"/"quit".
func runREPL(_ pipeline: RAGPipeline, config: Config, debug: Bool) {
    let e = pipeline.engine
    print("""
    ┌──────────────────────────────────────────────────────────────┐
    │  swift-rag — local BM25 retrieval + Llama-2 generation (RAG)   │
    └──────────────────────────────────────────────────────────────┘
    model      : \(e.formatName), context \(e.maxContext) tokens, vocab \(e.vocabSize)
    index      : \(pipeline.index.documentCount) chunks, \(pipeline.index.vocabularySize) terms
    settings   : topK=\(config.topK), maxNewTokens=\(config.maxNewTokens)

    Ask a question about the corpus. Type 'exit' (or Ctrl-D) to quit.
    """)

    while true {
        printNow("\n> ")
        guard let line = readLine(strippingNewline: true) else {
            print("")   // newline after a Ctrl-D
            break
        }
        let q = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if q.isEmpty { continue }
        if q == "exit" || q == "quit" { break }

        answerAndPrint(q, pipeline: pipeline, config: config, debug: debug)
    }
    print("Bye.")
}

/// Answer one question and print the answer (streamed) plus its sources.
func answerAndPrint(_ question: String, pipeline: RAGPipeline,
                    config: Config, debug: Bool) {
    // Retrieve + build the prompt first so we can optionally show it.
    let hits = pipeline.retrieve(question)
    let (prompt, used) = pipeline.buildPrompt(question: question, hits: hits)
    if debug {
        print("\n[debug] prompt (\(pipeline.engine.tokenCount(prompt)) tokens, \(used) chunk(s)):")
        print("----------------------------------------")
        print(prompt)
        print("----------------------------------------")
    }

    // Generate, streaming each piece to the console as it arrives.
    printNow("\nanswer: ")
    let text = pipeline.engine.generate(prompt: prompt,
                                        maxNewTokens: config.maxNewTokens,
                                        onPiece: { printNow($0) })
    print("")   // end the streamed line
    if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        print("(the model produced no text — the prompt may have filled the context)")
    }

    let answer = Answer(text: text, sources: hits, chunksInPrompt: used,
                        prompt: prompt, promptTokens: pipeline.engine.tokenCount(prompt))
    printSources(answer, config: config)
}

/// Print retrieval results only (no generation, no model needed). Used by the
/// `search` subcommand to inspect what BM25 returns for a query.
func printRetrieval(_ query: String, index: InvertedIndex, config: Config) {
    let hits = index.search(query, k: config.topK, k1: config.bm25K1, b: config.bm25B)
    print("query: \"\(query)\"")
    if hits.isEmpty {
        print("  (no chunk shared any term with the query)")
        return
    }
    for (i, hit) in hits.enumerated() {
        print(String(format: "  %d. %@  [BM25 %.3f, chunk #%d]",
                     i + 1, hit.chunk.source, hit.score, hit.chunkIndex))
        print("     \"\(snippet(hit.chunk.text, max: 140))\"")
    }
}

// MARK: - Usage

let usage = """
swift-rag — a fully self-contained RAG demo in Swift (BM25 + local Llama-2).

USAGE:
  rag index            Build (or rebuild) the BM25 index from the corpus.
  rag chat             Build the index if needed, load the model, and start
                       an interactive question/answer REPL.
  rag ask <question>   Answer one question and exit.
  rag search <query>   Show the top-k retrieved chunks only (no model needed).
  rag                  Same as `chat`.
  rag help             Show this message.

Configuration is read from environment variables (all optional); see Config.swift
or the README. Common ones:
  RAG_CORPUS, RAG_MODEL, RAG_TOKENIZER, RAG_INDEX,
  RAG_CHUNK, RAG_OVERLAP, RAG_TOPK, RAG_MAX_NEW_TOKENS, RAG_DEBUG=1
"""

// MARK: - Entry point

func main() -> Int32 {
    let config = Config.load()
    let debug = ProcessInfo.processInfo.environment["RAG_DEBUG"] != nil

    // arguments[0] is the executable path; the subcommand (if any) is [1].
    let args = Array(CommandLine.arguments.dropFirst())
    let command = args.first ?? "chat"   // no arguments == chat

    do {
        switch command {
        case "help", "-h", "--help":
            print(usage)
            return 0

        case "search":
            // Retrieval only — no model, fast. Great for checking the index.
            let query = args.dropFirst().joined(separator: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !query.isEmpty else {
                eprint("usage: rag search <query>")
                return 2
            }
            let index = try ensureIndex(config)
            printRetrieval(query, index: index, config: config)
            return 0

        case "index":
            // Explicit command: always rebuild and report.
            eprint("Building index from \(config.corpusDir) …")
            let index = try buildIndex(config)
            reportIndex(index, config: config)
            return 0

        case "chat":
            let index = try ensureIndex(config)
            let engine = try LlamaEngine(modelPath: config.modelPath,
                                         tokenizerPath: config.tokenizerPath)
            let pipeline = RAGPipeline(config: config, index: index, engine: engine)
            runREPL(pipeline, config: config, debug: debug)
            return 0

        case "ask":
            let question = args.dropFirst().joined(separator: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !question.isEmpty else {
                eprint("usage: rag ask <question>")
                return 2
            }
            let index = try ensureIndex(config)
            let engine = try LlamaEngine(modelPath: config.modelPath,
                                         tokenizerPath: config.tokenizerPath)
            let pipeline = RAGPipeline(config: config, index: index, engine: engine)
            answerAndPrint(question, pipeline: pipeline, config: config, debug: debug)
            return 0

        default:
            // Treat anything else as "no subcommand given" only if it's empty;
            // otherwise it's a typo — show usage and fail.
            eprint("Unknown command: \(command)\n")
            eprint(usage)
            return 2
        }
    } catch let error as RAGError {
        eprint("error: \(error.errorDescription ?? "\(error)")")
        return 1
    } catch {
        eprint("error: \(error.localizedDescription)")
        return 1
    }
}

exit(main())
