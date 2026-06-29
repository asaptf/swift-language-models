// SPDX-License-Identifier: Apache-2.0

import Foundation
import MLX
import MLXNN

// =============================================================================
//  GPT.swift — a miniature GPT-style Transformer, written from scratch.
//
//  The model is built bottom-up from four small pieces:
//
//      CausalSelfAttention  — lets each position gather information from the
//                             positions BEFORE it (never the future).
//      MLP                  — a position-wise two-layer network that "thinks"
//                             about each token independently.
//      Block                — one Transformer block: attention + MLP, each
//                             wrapped in a LayerNorm and a residual connection.
//      GPT                  — embeddings + a stack of Blocks + a final readout.
//
//  Everything is a subclass of MLXNN's `Module`. MLX discovers the trainable
//  parameters automatically by reflecting over the stored properties of each
//  module (any `MLXArray` it finds, and any nested `Module`, becomes part of the
//  parameter tree). That is why we can just store `Linear`, `Embedding`, and
//  `LayerNorm` sub-modules as ordinary properties and they "just work" with
//  `valueAndGrad` and the optimizer.
// =============================================================================

// -----------------------------------------------------------------------------
// MARK: - Multi-head causal self-attention
// -----------------------------------------------------------------------------

/// Multi-head causal self-attention — the mechanism at the core of a Transformer.
///
/// Intuition: every position emits three vectors.
///   • a **query**  ("what am I looking for?")
///   • a **key**    ("what do I offer to others?")
///   • a **value**  ("what information do I carry?")
///
/// Position `i` compares its query against the keys of all positions `j ≤ i`
/// (the *causal* restriction — it may not peek at the future). The comparison
/// scores become weights, and the output at `i` is the weighted sum of the
/// values. With multiple heads we do this several times in parallel in smaller
/// sub-spaces, letting each head learn a different kind of relationship.
///
/// We implement the attention math explicitly (matmul → scale → mask → softmax
/// → matmul) rather than calling MLX's fused `scaledDotProductAttention`, because
/// seeing every step is the whole point of this educational project.
final class CausalSelfAttention: Module {

    /// Number of attention heads.
    let nHead: Int
    /// Dimensionality of each head (`nEmbd / nHead`).
    let headDim: Int
    /// The 1/√headDim scaling applied to the attention scores (see below).
    let scale: Float

    /// The three linear projections that produce queries, keys and values from
    /// the input, plus the final output projection that mixes the heads back
    /// together. We use three separate projections (instead of one fused one)
    /// purely for readability.
    let queryProj: Linear
    let keyProj: Linear
    let valueProj: Linear
    let outProj: Linear

    init(_ config: Config) {
        // `nEmbd` must split evenly across the heads.
        precondition(
            config.nEmbd % config.nHead == 0,
            "nEmbd (\(config.nEmbd)) must be divisible by nHead (\(config.nHead)).")

        self.nHead = config.nHead
        self.headDim = config.headDim

        // Scores are scaled by 1/√headDim so that, before the softmax, their
        // variance does not grow with head size. Without this the softmax would
        // saturate (become nearly one-hot) and gradients would vanish.
        self.scale = 1.0 / Float(config.headDim).squareRoot()

        // Each projection maps the model width to itself. We disable the bias on
        // the projections, which is common practice in GPT-style models.
        self.queryProj = Linear(config.nEmbd, config.nEmbd, bias: false)
        self.keyProj = Linear(config.nEmbd, config.nEmbd, bias: false)
        self.valueProj = Linear(config.nEmbd, config.nEmbd, bias: false)
        self.outProj = Linear(config.nEmbd, config.nEmbd, bias: false)

        super.init()
    }

    /// Run attention over a batch of sequences.
    ///
    /// - Parameter x: input of shape `[B, T, C]`
    ///     (B = batch, T = sequence length, C = `nEmbd`).
    /// - Returns: output of the same shape `[B, T, C]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let B = x.dim(0)  // batch size
        let T = x.dim(1)  // sequence length (number of positions)
        let C = x.dim(2)  // embedding width (== nEmbd)

        // 1. Project the input into queries, keys and values. Each is [B, T, C].
        var q = queryProj(x)
        var k = keyProj(x)
        var v = valueProj(x)

        // 2. Split the C-dimensional vectors into `nHead` heads and move the head
        //    axis next to the batch axis so that each head can be processed as an
        //    independent attention problem.
        //
        //    [B, T, C] -> [B, T, nHead, headDim] -> [B, nHead, T, headDim]
        q = q.reshaped([B, T, nHead, headDim]).transposed(0, 2, 1, 3)
        k = k.reshaped([B, T, nHead, headDim]).transposed(0, 2, 1, 3)
        v = v.reshaped([B, T, nHead, headDim]).transposed(0, 2, 1, 3)

        // 3. Attention scores = Q · Kᵀ, computed per head over the last two axes.
        //    Transposing K's last two axes turns [B, nHead, T, headDim] into
        //    [B, nHead, headDim, T], so the matmul yields [B, nHead, T, T]:
        //    scores[b, h, i, j] = how strongly query i attends to key j.
        var scores = matmul(q, k.transposed(0, 1, 3, 2)) * scale

        // 4. Apply the causal mask so position i cannot attend to any j > i.
        //    The mask is 0 where attention is allowed and a large negative number
        //    where it is forbidden; adding it before the softmax drives those
        //    forbidden weights to ~0.
        scores = scores + CausalSelfAttention.causalMask(T)

        // 5. Softmax over the last axis (the keys) turns scores into a proper
        //    probability distribution: each query's weights over the keys sum to 1.
        let weights = softmax(scores, axis: -1)

        // 6. Weighted sum of the values: [B, nHead, T, T] · [B, nHead, T, headDim]
        //    -> [B, nHead, T, headDim]. Each position becomes a blend of the
        //    values it chose to attend to.
        var out = matmul(weights, v)

        // 7. Re-assemble the heads back into full C-dimensional vectors:
        //    [B, nHead, T, headDim] -> [B, T, nHead, headDim] -> [B, T, C].
        out = out.transposed(0, 2, 1, 3).reshaped([B, T, C])

        // 8. A final linear projection lets the model mix information across heads.
        return outProj(out)
    }

    /// Build an additive causal attention mask of shape `[T, T]`.
    ///
    /// `mask[i, j]` is `0` when position `i` is allowed to attend to position `j`
    /// (that is, when `j ≤ i`) and a large negative value when it is not
    /// (`j > i`, the future). Because the mask is *added* to the scores before
    /// the softmax, the forbidden entries become ~0 after the softmax.
    ///
    /// This mirrors the technique used inside MLX's own `MultiHeadAttention`.
    static func causalMask(_ T: Int) -> MLXArray {
        // `indices` is [0, 1, 2, ..., T-1].
        let indices = MLXArray(0 ..< T)

        // Broadcasting trick:
        //   expandedDimensions(indices, axis: 1)  -> column vector, shape [T, 1] (the row index i)
        //   expandedDimensions(indices, axis: 0)  -> row vector,    shape [1, T] (the col index j)
        //   (i < j)                               -> [T, T] Bool: true in the strict upper triangle
        // The strict upper triangle (j > i) is exactly "the future", which we forbid.
        let isFuture =
            expandedDimensions(indices, axis: 1) .< expandedDimensions(indices, axis: 0)

        // Convert the Bool mask to floats and scale: forbidden -> -1e9, allowed -> 0.
        return isFuture.asType(DType.float32) * -1e9
    }
}

// -----------------------------------------------------------------------------
// MARK: - Position-wise MLP (feed-forward network)
// -----------------------------------------------------------------------------

/// The feed-forward sub-layer applied independently at every position.
///
/// While attention *moves information between* positions, the MLP gives the
/// model room to *process* the information at each position on its own. The
/// classic recipe expands the width by 4x, applies a non-linearity (GELU), then
/// projects back down to the model width.
final class MLP: Module {

    /// Expands `nEmbd` -> `4 * nEmbd`.
    let fc: Linear
    /// Projects `4 * nEmbd` -> `nEmbd`.
    let proj: Linear

    init(_ config: Config) {
        self.fc = Linear(config.nEmbd, config.mlpHidden)
        self.proj = Linear(config.mlpHidden, config.nEmbd)
        super.init()
    }

    /// - Parameter x: `[B, T, C]`
    /// - Returns: `[B, T, C]`
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Expand, apply the GELU non-linearity, then project back down.
        // GELU is a smooth alternative to ReLU used throughout GPT models.
        proj(gelu(fc(x)))
    }
}

// -----------------------------------------------------------------------------
// MARK: - Transformer block
// -----------------------------------------------------------------------------

/// One Transformer block: communication (attention) followed by computation (MLP).
///
/// We use the **pre-norm** arrangement (LayerNorm *before* each sub-layer), which
/// is what modern GPT models use because it makes deep stacks much easier to
/// train. The two key structural ideas are visible here:
///
///   • **Residual connections** (`x = x + sublayer(x)`): the block learns a small
///     *change* to add to its input rather than replacing it wholesale. This
///     gives gradients a clean "highway" straight back to the input and is what
///     lets us stack many layers without the signal degrading.
///
///   • **Layer normalisation**: re-centres and re-scales each token vector to
///     zero mean and unit variance (then learns its own scale/shift). This keeps
///     the numbers in a healthy range and stabilises training.
final class Block: Module {

    /// LayerNorm applied before the attention sub-layer.
    let ln1: LayerNorm
    /// The multi-head causal self-attention sub-layer.
    let attn: CausalSelfAttention
    /// LayerNorm applied before the MLP sub-layer.
    let ln2: LayerNorm
    /// The position-wise feed-forward sub-layer.
    let mlp: MLP

    init(_ config: Config) {
        self.ln1 = LayerNorm(dimensions: config.nEmbd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = LayerNorm(dimensions: config.nEmbd)
        self.mlp = MLP(config)
        super.init()
    }

    /// - Parameter x: `[B, T, C]`
    /// - Returns: `[B, T, C]`
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x = x
        // Attention sub-layer with a residual connection ("communicate").
        x = x + attn(ln1(x))
        // MLP sub-layer with a residual connection ("think").
        x = x + mlp(ln2(x))
        return x
    }
}

// -----------------------------------------------------------------------------
// MARK: - The full GPT model
// -----------------------------------------------------------------------------

/// A miniature GPT: token + positional embeddings, a stack of Transformer
/// blocks, a final LayerNorm, and a linear head that produces a score (logit)
/// for every character in the vocabulary at every position.
final class GPT: Module {

    /// Looks up a learned vector for each input character id. Shape of the table:
    /// `[vocabSize, nEmbd]`.
    let tokenEmbedding: Embedding

    /// Looks up a learned vector for each *position* 0..<blockSize. This is how a
    /// Transformer — which has no inherent sense of order — finds out *where* in
    /// the sequence each token sits. Shape: `[blockSize, nEmbd]`.
    let positionEmbedding: Embedding

    /// The stack of Transformer blocks. MLX reflects into arrays of `Module`, so
    /// storing them in a plain Swift array is enough for them to be trained.
    let blocks: [Block]

    /// Final layer norm applied to the output of the last block.
    let lnFinal: LayerNorm

    /// The readout (a.k.a. "language model head"): projects each `nEmbd` vector
    /// to `vocabSize` logits — one score per possible next character.
    let head: Linear

    /// Cached so generation knows how far back the model can see.
    let blockSize: Int

    init(_ config: Config, vocabSize: Int) {
        self.blockSize = config.blockSize
        self.tokenEmbedding = Embedding(embeddingCount: vocabSize, dimensions: config.nEmbd)
        self.positionEmbedding = Embedding(
            embeddingCount: config.blockSize, dimensions: config.nEmbd)
        self.blocks = (0 ..< config.nLayer).map { _ in Block(config) }
        self.lnFinal = LayerNorm(dimensions: config.nEmbd)
        self.head = Linear(config.nEmbd, vocabSize, bias: false)
        super.init()
    }

    /// The forward pass.
    ///
    /// - Parameter idx: integer character ids of shape `[B, T]`, with `T ≤ blockSize`.
    /// - Returns: logits of shape `[B, T, vocabSize]` — for every position, an
    ///   unnormalised score for each possible *next* character.
    func callAsFunction(_ idx: MLXArray) -> MLXArray {
        let T = idx.dim(1)

        // 1. Token embeddings: [B, T] ids -> [B, T, C] vectors.
        let tokenVectors = tokenEmbedding(idx)

        // 2. Positional embeddings for positions [0, 1, ..., T-1]: [T, C].
        let positions = MLXArray(0 ..< T)
        let positionVectors = positionEmbedding(positions)

        // 3. Add them. Broadcasting aligns [T, C] across the batch dimension,
        //    so every sequence in the batch gets the same positional signal.
        //    The sum [B, T, C] now encodes BOTH "which character" and "where".
        var x = tokenVectors + positionVectors

        // 4. Pass through every Transformer block in turn.
        for block in blocks {
            x = block(x)
        }

        // 5. Final normalisation, then project to per-character logits.
        x = lnFinal(x)
        return head(x)  // [B, T, vocabSize]
    }

    /// Total number of trainable scalar parameters — handy to print so you can
    /// see just how small this model is.
    func parameterCount() -> Int {
        parameters().flattened().reduce(0) { $0 + $1.1.size }
    }
}
