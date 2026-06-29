// SPDX-License-Identifier: Apache-2.0
//
// RAG.swift — the pipeline that ties retrieval and generation together.
//
// This is the "RAG" in the project name. For a question it:
//
//   1. RETRIEVES the top-k most relevant chunks from the BM25 index.
//   2. BUILDS A PROMPT that pastes those chunks in front of the question with a
//      short instruction to answer from them only.
//   3. GENERATES an answer by running that prompt through the local Llama-2
//      engine with greedy (deterministic) decoding.
//   4. Reports the answer together with the SOURCES it was drawn from.
//
// The one subtle part is step 2. The TinyStories models have a context window
// of only 256 tokens (prompt + answer combined). Four ~800-character chunks are
// far larger than that, so we cannot blindly paste them all in — we must budget
// the prompt to leave room for the answer, truncating the notes to fit. We still
// SHOW all retrieved chunks as sources; we just feed the model as much as fits.

import Foundation

/// The result of answering one question.
struct Answer {
    /// The model's generated text (already trimmed).
    var text: String
    /// All retrieved chunks, best first — shown to the user as citations.
    var sources: [SearchHit]
    /// How many of those chunks actually fit into the model's prompt context.
    var chunksInPrompt: Int
    /// The exact prompt sent to the model (handy with RAG_DEBUG=1).
    var prompt: String
    /// Token length of that prompt (for transparency / debugging).
    var promptTokens: Int
}

/// Orchestrates retrieval + generation for a loaded index and engine.
final class RAGPipeline {
    let config: Config
    let index: InvertedIndex
    let engine: LlamaEngine

    init(config: Config, index: InvertedIndex, engine: LlamaEngine) {
        self.config = config
        self.index = index
        self.engine = engine
    }

    // MARK: - Step 1: retrieval

    /// Top-k chunks for the question by BM25 score.
    func retrieve(_ question: String) -> [SearchHit] {
        return index.search(question, k: config.topK,
                            k1: config.bm25K1, b: config.bm25B)
    }

    // MARK: - Step 2: prompt construction (context-budget aware)

    /// Assemble the prompt from the retrieved chunks and the question, fitting
    /// it inside the model's context window with room reserved for the answer.
    ///
    /// - Returns: the prompt string and how many chunks were actually included.
    func buildPrompt(question: String, hits: [SearchHit]) -> (prompt: String, used: Int) {
        // A short, plain instruction. The TinyStories models are NOT instruction
        // tuned, so we keep the wording minimal and natural rather than ceremonial.
        let header = "Answer the question using only the notes below.\n\nNotes:\n"
        let tail = "\n\nQuestion: \(question)\nAnswer:"

        // Total context = prompt + generated. Reserve maxNewTokens for the
        // answer, plus a small safety margin, and give the rest to the notes.
        let margin = 8
        let budget = max(16, engine.maxContext - config.maxNewTokens - margin)

        // Measure the fixed skeleton (everything except the notes) first.
        let skeletonTokens = engine.tokenCount(header + tail)
        var remaining = max(0, budget - skeletonTokens)

        // Greedily add chunks (best-scoring first), truncating the last one that
        // doesn't fully fit so we use every remaining token.
        var notes = ""
        var used = 0
        for hit in hits {
            if remaining <= 0 { break }
            // A leading "- " bullet keeps multiple notes visually separated.
            let candidate = "- " + hit.chunk.text + "\n"
            let cost = engine.tokenCount(candidate)
            if cost <= remaining {
                notes += candidate
                remaining -= cost
                used += 1
            } else {
                // Truncate this chunk's text to whatever budget is left, then stop.
                let truncated = truncate(hit.chunk.text, toTokens: remaining)
                if !truncated.isEmpty {
                    notes += "- " + truncated + "\n"
                    used += 1
                }
                break
            }
        }

        let prompt = header + notes + tail
        return (prompt, used)
    }

    /// Shorten `text` so that it encodes to at most `maxTokens` tokens. Works by
    /// estimating a character cut proportionally, then nibbling further if the
    /// estimate was optimistic. Cheap and good enough for prompt fitting.
    private func truncate(_ text: String, toTokens maxTokens: Int) -> String {
        if maxTokens <= 0 { return "" }
        if engine.tokenCount(text) <= maxTokens { return text }

        let chars = Array(text)
        // Roughly 1 token per ~4 characters of English; start a little under that.
        var keep = min(chars.count, max(1, maxTokens * 4))
        var candidate = String(chars[0..<keep])
        // Reduce until it fits (accounting for the BOS token that tokenCount adds).
        while keep > 1 && engine.tokenCount(candidate) > maxTokens {
            keep = max(1, Int(Double(keep) * 0.85))
            candidate = String(chars[0..<keep])
        }
        return candidate.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Step 3 + 4: generate and cite

    /// Answer one question end to end.
    ///
    /// - Parameter onPiece: optional live-streaming callback for generated text.
    func answer(question: String, onPiece: ((String) -> Void)? = nil) -> Answer {
        let hits = retrieve(question)
        let (prompt, used) = buildPrompt(question: question, hits: hits)
        let text = engine.generate(prompt: prompt,
                                   maxNewTokens: config.maxNewTokens,
                                   onPiece: onPiece)
        return Answer(text: text.trimmingCharacters(in: .whitespacesAndNewlines),
                      sources: hits,
                      chunksInPrompt: used,
                      prompt: prompt,
                      promptTokens: engine.tokenCount(prompt))
    }
}
