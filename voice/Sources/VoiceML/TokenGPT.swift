// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  TokenGPT.swift — the Transformer of Part 3, now writing codec tokens.
//
//  Part 3's MiniGPT read characters and predicted the next character. Nothing
//  in a Transformer knows what its tokens mean, so the same machine can
//  predict the next CODEC token instead: write one token at a time, decode the
//  result with the codec of Chapter 5, and you hear speech.
//
//  One clip becomes one sequence of 385 tokens:
//
//      <digit 7>  f0·b1  f0·b2  f0·b3  f0·b4  f1·b1  f1·b2 …  f95·b4
//      ─────────  ──────────────────────────  ────────────────────────
//      the label  frame 0, books 1–4           frames 1 … 95
//
//  The first token says which digit to speak; the GPT never has to predict
//  it, we give it. After that come the 96 frames, each as its four codebook
//  indices, coarse book first. Reading the sequence left to right is reading
//  the sound left to right, and within each frame from coarse to fine.
//
//  Vocabulary: one shared table of 1034 tokens.
//
//      0 … 255      book 1, code c  →  token c
//      256 … 511    book 2, code c  →  token 256 + c
//      512 … 767    book 3          →  token 512 + c
//      768 … 1023   book 4          →  token 768 + c
//      1024 … 1033  the digit labels 0–9
//
//  Code 17 of book 1 and code 17 of book 3 mean entirely different things
//  (one is a coarse sound shape, the other a fine correction), so they get
//  different tokens. When sampling, we only allow the 256 tokens of the book
//  whose turn it is: the GPT cannot put a book-3 code where book 1 belongs.
//
//  The model itself is Part 3's: token + position embeddings, a stack of
//  blocks (causal self-attention + MLP, each with LayerNorm and a residual
//  connection), a final LayerNorm, and a linear head with one score per
//  vocabulary entry. Only the sizes changed.
// =============================================================================

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// Tokens per clip after the label: 96 frames × 4 books.
public let codesPerClip = framesPerClip * numBooks   // 384
/// The first label token; digit d is token `labelBase + d`.
public let labelBase = numBooks * bookSize           // 1024

public struct TokenGPTConfig {
    public var vocab = labelBase + 10   // 1034
    /// The model reads at most this many tokens: the whole clip except its
    /// last token, which it only ever has to predict.
    public var blockSize = codesPerClip  // 384
    public var nEmbd = 192
    public var nHead = 6
    public var nLayer = 4
    public init() {}
}

// MARK: - The Transformer (as in Part 3)

/// Every position looks back at all earlier positions (never ahead) and takes
/// a weighted mix of what it finds; 6 heads do that 6 ways in parallel.
final class CausalSelfAttention: Module {
    let nHead: Int
    let queryProj: Linear
    let keyProj: Linear
    let valueProj: Linear
    let outProj: Linear

    init(_ c: TokenGPTConfig) {
        nHead = c.nHead
        queryProj = Linear(c.nEmbd, c.nEmbd, bias: false)
        keyProj = Linear(c.nEmbd, c.nEmbd, bias: false)
        valueProj = Linear(c.nEmbd, c.nEmbd, bias: false)
        outProj = Linear(c.nEmbd, c.nEmbd, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let (b, t, c) = (x.dim(0), x.dim(1), x.dim(2))
        let headDim = c / nHead
        func heads(_ y: MLXArray) -> MLXArray { y.reshaped([b, t, nHead, headDim]).transposed(0, 2, 1, 3) }
        let q = heads(queryProj(x)), k = heads(keyProj(x)), v = heads(valueProj(x))
        let scores = matmul(q, k.transposed(0, 1, 3, 2)) / Float(headDim).squareRoot() + mask
        let mixed = matmul(softmax(scores, axis: -1), v)
        return outProj(mixed.transposed(0, 2, 1, 3).reshaped([b, t, c]))
    }

    /// −∞ (in practice −10⁹) above the diagonal: position i may not see j > i.
    static func causalMask(_ t: Int) -> MLXArray {
        let i = MLXArray(0 ..< t)
        return (expandedDimensions(i, axis: 1) .< expandedDimensions(i, axis: 0)).asType(.float32) * -1e9
    }
}

/// Per-position thinking: widen 4×, GELU, narrow back.
final class MLP: Module {
    let fc: Linear
    let proj: Linear
    init(_ c: TokenGPTConfig) {
        fc = Linear(c.nEmbd, 4 * c.nEmbd)
        proj = Linear(4 * c.nEmbd, c.nEmbd)
        super.init()
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { proj(gelu(fc(x))) }
}

final class Block: Module {
    let ln1: LayerNorm
    let attn: CausalSelfAttention
    let ln2: LayerNorm
    let mlp: MLP
    init(_ c: TokenGPTConfig) {
        ln1 = LayerNorm(dimensions: c.nEmbd)
        attn = CausalSelfAttention(c)
        ln2 = LayerNorm(dimensions: c.nEmbd)
        mlp = MLP(c)
        super.init()
    }
    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let h = x + attn(ln1(x), mask: mask)
        return h + mlp(ln2(h))
    }
}

public final class TokenGPT: Module {
    let tokenEmbedding: Embedding
    let positionEmbedding: Embedding
    let blocks: [Block]
    let lnFinal: LayerNorm
    let head: Linear
    public let config: TokenGPTConfig

    public init(_ c: TokenGPTConfig = TokenGPTConfig()) {
        config = c
        tokenEmbedding = Embedding(embeddingCount: c.vocab, dimensions: c.nEmbd)
        positionEmbedding = Embedding(embeddingCount: c.blockSize, dimensions: c.nEmbd)
        blocks = (0..<c.nLayer).map { _ in Block(c) }
        lnFinal = LayerNorm(dimensions: c.nEmbd)
        head = Linear(c.nEmbd, c.vocab, bias: false)
        super.init()
    }

    /// tokens [B, T] → scores for the next token at every position [B, T, vocab]
    public func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        let t = tokens.dim(1)
        var x = tokenEmbedding(tokens) + positionEmbedding(MLXArray(0 ..< t))
        let mask = CausalSelfAttention.causalMask(t)
        for block in blocks { x = block(x, mask: mask) }
        return head(lnFinal(x))
    }

    public var parameterCount: Int {
        parameters().flattened().reduce(0) { $0 + $1.1.size }
    }
}

// MARK: - Clips as sequences

/// codes [N, 96, 4] and digits → sequences [N, 385]: label, then the codes
/// frame by frame with each book shifted into its own slice of the vocabulary.
public func makeSequences(_ codes: MLXArray, digits: [Int]) -> MLXArray {
    let n = codes.dim(0)
    let offsets = MLXArray((0..<numBooks).map { Int32($0 * bookSize) })   // 0, 256, 512, 768
    let shifted = (codes.asType(.int32) + offsets).reshaped([n, codesPerClip])
    let labels = MLXArray(digits.map { Int32(labelBase + $0) }, [n, 1])
    return concatenated([labels, shifted], axis: 1)
}

/// The inverse: generated sequences (labels dropped) [N, 384] → codes [N, 96, 4].
public func sequencesToCodes(_ tokens: MLXArray) -> MLXArray {
    let offsets = MLXArray((0..<numBooks).map { Int32($0 * bookSize) })
    return tokens.reshaped([tokens.dim(0), framesPerClip, numBooks]) - offsets
}

// MARK: - Training

/// Mean cross-entropy of predicting every token from the ones before it.
/// The input is the sequence without its last token, the target the sequence
/// without its first: position i is trained to predict token i + 1.
func sequenceLoss(_ model: TokenGPT, _ input: MLXArray, _ target: MLXArray) -> MLXArray {
    crossEntropy(logits: model(input).reshaped([-1, model.config.vocab]),
                 targets: target.reshaped([-1]), reduction: .mean)
}

/// (all tokens but the last, all tokens but the first)
func inputAndTarget(_ seqs: MLXArray) -> (MLXArray, MLXArray) {
    (seqs[0..., 0..<(seqs.dim(1) - 1)], seqs[0..., 1...])
}

/// Loss over a whole set of sequences, 100 at a time, without training.
public func averageLoss(_ model: TokenGPT, _ seqs: MLXArray) -> Float {
    var total: Float = 0
    var count = 0
    for s in stride(from: 0, to: seqs.dim(0), by: 100) {
        let part = seqs[s..<min(seqs.dim(0), s + 100)]
        let (input, target) = inputAndTarget(part)
        total += sequenceLoss(model, input, target).item(Float.self) * Float(part.dim(0))
        count += part.dim(0)
    }
    return total / Float(count)
}

public struct GPTTrainingResult {
    public let model: TokenGPT
    public let bestStep: Int
    public let bestLoss: Float
    public let stoppedAt: Int
}

/// Train a TokenGPT on `train` sequences, checking the loss on `validation`
/// every `every` steps and KEEPING THE BEST CHECKPOINT.
///
/// Why: 2400 training clips are not much for 2.2 million parameters. After a
/// while the model starts to memorise the training clips: the training loss
/// keeps falling while the validation loss — clips it never trains on —
/// turns and rises. That is overfitting. So we remember the weights from the
/// moment the validation loss was lowest, and stop once it has not improved
/// for `patience` checks in a row ("early stopping").
public func trainTokenGPT(train: MLXArray, validation: MLXArray, maxSteps: Int = 3000,
                          every: Int = 100, patience: Int = 5,
                          log: (String) -> Void = { print($0) }) -> GPTTrainingResult {
    let model = TokenGPT()
    eval(model)
    let optimizer = AdamW(learningRate: 0, weightDecay: 0.1)
    let lossAndGrad = valueAndGrad(model: model, sequenceLoss)
    let batch = 32

    var best = (step: 0, loss: Float.infinity, weights: model.parameters())
    var trainSum: Float = 0, trainCount = 0
    var step = 0
    let start = Date()
    while step < maxSteps {
        step += 1
        // Warm up over 200 steps, then a cosine down to 10% by maxSteps.
        let warm = min(1, Float(step) / 200)
        let cosine = 0.5 * (1 + cos(Float.pi * Float(step) / Float(maxSteps)))
        optimizer.learningRate = 3e-4 * warm * (0.1 + 0.9 * cosine)

        let (input, target) = inputAndTarget(train.take(MLXRandom.randInt(0 ..< train.dim(0), [batch]), axis: 0))
        let (loss, grads) = lossAndGrad(model, input, target)
        optimizer.update(model: model, gradients: grads)
        eval(model, optimizer, loss)
        trainSum += loss.item(Float.self)
        trainCount += 1

        // Validate every `every` steps, and at the last step, so even a run
        // shorter than `every` keeps a checkpoint instead of the random start.
        if step % every == 0 || step == maxSteps {
            let validationLoss = averageLoss(model, validation)
            var mark = ""
            if validationLoss < best.loss {
                // `parameters()` hands out the current arrays. MLX arrays are
                // never changed in place — the optimizer puts new ones into
                // the model — so holding on to these keeps this checkpoint.
                best = (step, validationLoss, model.parameters())
                mark = "  ← best so far"
            }
            log(String(format: "  step %4d   train %.3f   validation %.3f   (%.0f s)",
                       step, trainSum / Float(trainCount), validationLoss, Date().timeIntervalSince(start)) + mark)
            trainSum = 0
            trainCount = 0
            if step - best.step >= patience * every {
                log("  no improvement for \(patience * every) steps: stopping")
                break
            }
        }
    }
    model.update(parameters: best.weights)
    eval(model)
    return GPTTrainingResult(model: model, bestStep: best.step, bestLoss: best.loss, stoppedAt: step)
}

// MARK: - Speaking

/// Write `codesPerClip` tokens after each digit label, one at a time.
///
/// At every step the model scores all 1034 tokens; we keep only the 256 of the
/// book whose turn it is, divide by `temperature` (below 1: bolder favourites;
/// above 1: flatter, more adventurous), keep the `topK` best and draw one at
/// random in proportion to softmax of the scores.
///
/// Returns codes [N, 96, 4], ready for `Codec.decodeCodes`.
public func generateCodes(_ model: TokenGPT, digits: [Int], temperature: Float = 0.8, topK: Int = 32) -> MLXArray {
    let n = digits.count
    var seq = MLXArray(digits.map { Int32(labelBase + $0) }, [n, 1])
    for i in 0..<codesPerClip {
        let book = i % numBooks
        let slice = (book * bookSize)..<((book + 1) * bookSize)
        // Only the last position's scores matter: they predict the next token.
        let scores = model(seq)[0..., -1, slice] / temperature
        // Top-k: everything below the k-th highest score is ruled out.
        let kth = sorted(scores, axis: -1)[0..., (bookSize - topK) ..< (bookSize - topK + 1)]
        let allowed = which(scores .< kth, MLXArray(Float(-1e9)), scores)
        let next = MLXRandom.categorical(allowed).asType(.int32) + Int32(book * bookSize)
        seq = concatenated([seq, next.reshaped([n, 1])], axis: 1)
        eval(seq)
    }
    return sequencesToCodes(seq[0..., 1...])
}

// MARK: - Is it copying?

/// For each clip in `tokens` [N, 384]: the largest fraction of the 384
/// positions at which it has exactly the same token as some clip in
/// `reference` [M, 384]. 1.0 would be a perfect copy of one training clip.
///
/// A GPT that had simply memorised its training set would score near 1.0. To
/// know what "near" means, compare with real recordings it never saw: they
/// share silence, common sounds and common words with the training set too.
public func nearestOverlap(_ tokens: MLXArray, reference: MLXArray) -> [Float] {
    var result = [Float]()
    for s in stride(from: 0, to: tokens.dim(0), by: 10) {
        let part = tokens[s..<min(tokens.dim(0), s + 10)]
        // [10, 1, 384] == [1, M, 384] → [10, M, 384] → share per pair → best per clip
        let same = (expandedDimensions(part, axis: 1) .== expandedDimensions(reference, axis: 0))
        result += same.asType(.float32).mean(axis: 2).max(axis: 1).asArray(Float.self)
    }
    return result
}

// MARK: - A quick check of the plumbing

/// Codes → sequences → codes must give back the same codes, and an untrained
/// GPT asked for two digits must write 96 × 4 codes, each a valid index of
/// its own book. Says nothing about quality; that takes training (Chapter 8).
public func gptPlumbingCheck() -> (passed: Bool, detail: String) {
    MLXRandom.seed(1)
    let codes = MLXRandom.randInt(0 ..< bookSize, [3, framesPerClip, numBooks])
    let seqs = makeSequences(codes, digits: [0, 5, 9])
    let back = sequencesToCodes(seqs[0..., 1...])
    let roundTrip = seqs.shape == [3, 1 + codesPerClip] && (back .== codes.asType(.int32)).all().item(Bool.self)
    let labelsOK = seqs[0..., 0].asArray(Int32.self) == [Int32(labelBase), Int32(labelBase + 5), Int32(labelBase + 9)]

    let written = generateCodes(TokenGPT(), digits: [3, 7])
    let values = written.asArray(Int32.self)
    let shapeOK = written.shape == [2, framesPerClip, numBooks]
    let inRange = values.allSatisfy { $0 >= 0 && $0 < Int32(bookSize) }
    let passed = roundTrip && labelsOK && shapeOK && inRange
    return (passed, "codes → \(1 + codesPerClip)-token sequences → codes \(roundTrip ? "unchanged" : "CHANGED"); "
            + "an untrained GPT writes \(framesPerClip)×\(numBooks) codes, \(inRange ? "all" : "NOT all") in 0…\(bookSize - 1)")
}
