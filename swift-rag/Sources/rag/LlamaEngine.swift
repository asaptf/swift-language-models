// SPDX-License-Identifier: Apache-2.0
//
// LlamaEngine.swift — a thin Foundation wrapper around the vendored, I/O-free
// inference engine in vendor/llama2.swift.
//
// The vendored engine is deliberately free of Foundation and of all I/O: the
// caller is expected to read the model + tokenizer bytes itself and hand the
// engine raw pointers. This wrapper is that caller. Its jobs are:
//
//   1. Read the files into memory with Foundation.
//   2. KEEP the model bytes alive for the whole life of the model object. This
//      is the single most important correctness rule here: `Llama2`/`QLlama2`
//      store raw pointers *into* the model buffer (they slice the weights out of
//      it, they do not copy), so if the buffer is freed or moved the model reads
//      garbage. We copy the bytes into a stable allocation we own (RawBuffer).
//   3. Auto-detect the checkpoint format (fp32 v1 vs Q8_0 v2) and build the
//      matching engine.
//   4. Offer a small, friendly `generate(...)` API that (a) never exceeds the
//      model's context window and (b) returns only the freshly generated text,
//      not the echoed prompt.

import Foundation

/// A heap region we fully own, into which we copy a file's bytes so a stable
/// pointer can outlive the temporary `Data` we read it from.
///
/// Why not keep the `Data` and use `withUnsafeBytes`? Because that pointer is
/// only valid *inside* the closure; there is no supported way to hold a `Data`'s
/// backing pointer indefinitely (the storage may be non-contiguous or may move).
/// Copying once into an allocation we control is the clean, correct approach.
final class RawBuffer {
    let base: UnsafeMutableRawPointer
    let count: Int

    init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url)
        self.count = data.count
        // 16-byte alignment comfortably satisfies the engine's 4-byte float and
        // unaligned-load access patterns.
        self.base = UnsafeMutableRawPointer.allocate(byteCount: max(count, 1),
                                                     alignment: 16)
        if count > 0 {
            data.withUnsafeBytes { src in
                base.copyMemory(from: src.baseAddress!, byteCount: count)
            }
        }
    }

    deinit { base.deallocate() }

    /// A read-only pointer to the start of the buffer (what the engine wants).
    var raw: UnsafeRawPointer { UnsafeRawPointer(base) }
}

/// High-level local LLM: load it once, then call `generate` per question.
final class LlamaEngine {

    /// We hold the concrete model in an enum (rather than `any LlamaModel`) so
    /// the call to the generic `llamaGenerate` is statically dispatched without
    /// relying on existential opening — and so the model object is kept alive.
    private enum Backend {
        case fp32(Llama2)
        case q8(QLlama2)
        var cfg: LlamaConfig {
            switch self {
            case .fp32(let m): return m.cfg
            case .q8(let m): return m.cfg
            }
        }
    }

    private let modelBuffer: RawBuffer     // pinned model bytes (must outlive backend)
    private let backend: Backend           // the live transformer
    private let tokenizer: LlamaTokenizer  // BPE encoder/decoder

    /// Human-readable checkpoint format, for the banner.
    let formatName: String

    /// The model's maximum sequence length (context window). For the TinyStories
    /// checkpoints this is 256: prompt tokens + generated tokens must fit inside
    /// it, or `forward()` would index past its key/value cache.
    var maxContext: Int { backend.cfg.seqLen }

    /// Size of the model's token vocabulary (also the tokenizer's vocab size).
    var vocabSize: Int { backend.cfg.vocabSize }

    // MARK: - Loading

    init(modelPath: String, tokenizerPath: String) throws {
        let fm = FileManager.default
        guard fm.fileExists(atPath: modelPath) else {
            throw RAGError.modelMissing(modelPath)
        }
        guard fm.fileExists(atPath: tokenizerPath) else {
            throw RAGError.tokenizerMissing(tokenizerPath)
        }

        // 1. Load and PIN the model bytes for the engine's whole lifetime.
        let buf = try RawBuffer(contentsOf: URL(fileURLWithPath: modelPath))
        // The smallest valid header is the 256-byte v2 header; anything tinier
        // is a truncated/corrupt file and we must not read past our allocation.
        guard buf.count >= 256 else { throw RAGError.modelMissing(modelPath) }
        self.modelBuffer = buf

        // 2. Auto-detect the format from the magic bytes and build the engine.
        //    QLlama2.isQuantized peeks at the first 4 bytes for the "ak42" magic.
        if QLlama2.isQuantized(buf.raw) {
            self.backend = .q8(QLlama2(modelBytes: buf.raw))
            self.formatName = "Q8_0 quantized (v2, \"ak42\")"
        } else {
            self.backend = .fp32(Llama2(modelBytes: buf.raw))
            self.formatName = "fp32 (v1)"
        }

        // 3. Load the tokenizer. Unlike the model, LlamaTokenizer COPIES the
        //    bytes into Swift Strings during init, so a temporary buffer (valid
        //    only inside withUnsafeBytes) is sufficient — we needn't pin it.
        let vocab = backend.cfg.vocabSize
        let tokData = try Data(contentsOf: URL(fileURLWithPath: tokenizerPath))
        guard !tokData.isEmpty else { throw RAGError.tokenizerMissing(tokenizerPath) }
        self.tokenizer = tokData.withUnsafeBytes { raw in
            LlamaTokenizer(tokenizerBytes: raw.baseAddress!, vocabSize: vocab)
        }
    }

    // MARK: - Tokenization helpers

    /// How many tokens the prompt encodes to (with the leading BOS, exactly as
    /// the generator will see it). RAG uses this to budget the prompt so it fits
    /// in `maxContext` with room left for the answer.
    func tokenCount(_ s: String) -> Int {
        return tokenizer.encode(s, bos: true, eos: false).count
    }

    // MARK: - Generation

    /// Greedily generate up to `maxNewTokens` new tokens continuing `prompt`,
    /// and return ONLY the newly generated text.
    ///
    /// The vendored `llamaGenerate` also re-emits the prompt's own tokens as it
    /// "force-feeds" them (just like Karpathy's run.c). Those echoed pieces are
    /// the first `promptTokens.count - 1` emit calls, so we skip exactly that
    /// many and keep the rest. We also clamp the total step count to the model's
    /// context window so `forward()` can never index past its caches.
    ///
    /// - Parameter onPiece: optional callback fired with each generated piece as
    ///   it is produced, for live streaming to the console.
    @discardableResult
    func generate(prompt: String, maxNewTokens: Int,
                  onPiece: ((String) -> Void)? = nil) -> String {
        let promptLen = tokenCount(prompt)

        // Total decode positions = prompt echo + new tokens, hard-capped by the
        // context window. If the prompt alone already fills the window there is
        // simply no room to generate (RAG truncates upstream to avoid this).
        let wanted = promptLen + max(1, maxNewTokens)
        let steps = min(wanted, maxContext)

        // Number of leading emit calls that merely replay the prompt.
        let skip = max(0, promptLen - 1)

        var generated = [UInt8]()
        var emitIndex = 0
        // This closure is non-escaping and runs synchronously inside llamaGenerate.
        let emit: ([UInt8]) -> Void = { piece in
            if emitIndex >= skip {
                generated.append(contentsOf: piece)
                if let onPiece, !piece.isEmpty {
                    // Best-effort live decode (a multi-byte char split across two
                    // pieces may briefly show U+FFFD; the returned string below is
                    // decoded from the full byte buffer and is always clean).
                    onPiece(String(decoding: piece, as: UTF8.self))
                }
            }
            emitIndex += 1
        }

        // Dispatch to whichever concrete engine we built. The generic function
        // infers its model type from the argument.
        switch backend {
        case .fp32(let m):
            llamaGenerate(m, tokenizer, prompt: prompt, steps: steps, emit: emit)
        case .q8(let m):
            llamaGenerate(m, tokenizer, prompt: prompt, steps: steps, emit: emit)
        }

        return String(decoding: generated, as: UTF8.self)
    }
}
