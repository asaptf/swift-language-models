// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Codec.swift — a tiny neural audio codec: sound in, tokens, sound out.
//
//  A GPT predicts the next token from a vocabulary. To let one "speak", we
//  need a way to turn sound into a short sequence of tokens and back. That is
//  what a neural audio codec does (EnCodec, SoundStream and Mimi are the big
//  ones; this is the same idea, small enough to read in one sitting):
//
//      audio      [B, 6144]        8000 numbers a second
//        │ encoder: convolutions that shrink time 64×
//      latents    [B, 96, 64]      125 vectors a second, 64 numbers each
//        │ residual vector quantization (RVQ): 4 codebooks × 256 entries
//      codes      [B, 96, 4]       125 × 4 small integers a second = TOKENS
//        │ look the codes up again and add them
//      latents'   [B, 96, 64]
//        │ decoder: transposed convolutions that grow time 64×
//      audio'     [B, 6144]
//
//  Each code is one of 256 values: 8 bits. 4 codes per frame × 125 frames a
//  second = 4000 bits a second, against 128 000 for the 16-bit audio. That is
//  32× smaller, and it is the vocabulary the GPT of Chapter 8 will write in.
//
//  The encoder
//  -----------
//  Three stages, each: two residual units (look around, keep the input as a
//  shortcut), then a convolution with stride 4 that shrinks time by 4 and
//  doubles the channels. 4 × 4 × 4 = 64, so 6144 samples → 96 frames, and
//  channels grow 32 → 64 → 128 → 256 before a last convolution brings them to
//  the 64-number latent. The residual units use dilated convolutions (gaps
//  between the taps) to see further back and forth for the same cost.
//
//  The decoder mirrors it with transposed convolutions ("convolutions run
//  backwards"), which grow time by 4 per stage. A final tanh keeps the output
//  inside [−1, 1], the range of real audio.
//
//  ELU (exponential linear unit) is the activation: like ReLU for positive
//  inputs, a smooth curve towards −1 for negative ones. Audio is signed, and a
//  smooth activation tends to give smoother waveforms.
// =============================================================================

import Foundation
import MLX
import MLXNN
import VoiceDSP

/// Numbers in one latent vector.
public let codeDim = 64
/// Codebooks in the residual quantizer.
public let numBooks = 4
/// Entries per codebook: 256 → each code is one byte.
public let bookSize = 256
/// The encoder shrinks time by this factor: 6144 samples → 96 frames.
public let codecHop = 64
/// Codec frames per clip.
public let framesPerClip = clipLength / codecHop   // 96

/// x + (a small network applied to x). The shortcut lets each unit add
/// detail without having to re-learn what it was given, and lets gradients
/// flow straight through a deep stack.
final class ResUnit: Module, UnaryLayer {
    let wide: Conv1d
    let mix: Conv1d

    init(channels c: Int, dilation: Int) {
        // Kernel 3 with dilation d looks at x[t−d], x[t], x[t+d].
        wide = Conv1d(inputChannels: c, outputChannels: c, kernelSize: 3, padding: dilation, dilation: dilation)
        mix = Conv1d(inputChannels: c, outputChannels: c, kernelSize: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { x + mix(elu(wide(elu(x)))) }
}

/// Two residual units, then shrink time 4× and double the channels.
final class EncoderStage: Module, UnaryLayer {
    let near: ResUnit
    let far: ResUnit
    let down: Conv1d

    init(channels c: Int) {
        near = ResUnit(channels: c, dilation: 1)
        far = ResUnit(channels: c, dilation: 3)
        down = Conv1d(inputChannels: c, outputChannels: 2 * c, kernelSize: 8, stride: 4, padding: 2)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { down(elu(far(near(x)))) }
}

/// Grow time 4× and halve the channels, then two residual units.
final class DecoderStage: Module, UnaryLayer {
    let up: ConvTransposed1d
    let near: ResUnit
    let far: ResUnit

    init(channels c: Int) {
        up = ConvTransposed1d(inputChannels: c, outputChannels: c / 2, kernelSize: 8, stride: 4, padding: 2)
        near = ResUnit(channels: c / 2, dilation: 1)
        far = ResUnit(channels: c / 2, dilation: 3)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { far(near(up(elu(x)))) }
}

public final class Codec: Module {
    let encIn: Conv1d
    let encStages: [EncoderStage]
    let encOut: Conv1d
    /// The codebooks: book q is a table of `bookSize` vectors of `codeDim`.
    let books: [Embedding]
    let decIn: Conv1d
    let decStages: [DecoderStage]
    let decOut: Conv1d

    public override init() {
        encIn = Conv1d(inputChannels: 1, outputChannels: 32, kernelSize: 7, padding: 3)
        encStages = [EncoderStage(channels: 32), EncoderStage(channels: 64), EncoderStage(channels: 128)]
        encOut = Conv1d(inputChannels: 256, outputChannels: codeDim, kernelSize: 3, padding: 1)
        books = (0..<numBooks).map { _ in Embedding(embeddingCount: bookSize, dimensions: codeDim) }
        decIn = Conv1d(inputChannels: codeDim, outputChannels: 256, kernelSize: 7, padding: 3)
        decStages = [DecoderStage(channels: 256), DecoderStage(channels: 128), DecoderStage(channels: 64)]
        decOut = Conv1d(inputChannels: 32, outputChannels: 1, kernelSize: 7, padding: 3)
        super.init()
    }

    public var parameterCount: Int {
        parameters().flattened().reduce(0) { $0 + $1.1.size }
    }

    /// audio [B, L] → latents [B, L/64, codeDim]
    public func encode(_ audio: MLXArray) -> MLXArray {
        var x = encIn(expandedDimensions(audio, axis: -1))   // [B, L, 1]: one channel
        for stage in encStages { x = stage(x) }
        return encOut(elu(x))
    }

    /// latents [B, T, codeDim] → audio [B, 64·T]
    public func decode(_ z: MLXArray) -> MLXArray {
        var x = decIn(z)
        for stage in decStages { x = stage(x) }
        return tanh(decOut(elu(x))).squeezed(axis: -1)
    }

    // MARK: - Residual vector quantization

    /// For every row of `r` [N, D], the index of the nearest row of `w` [K, D].
    ///
    /// Squared distance |r − w|² = |r|² − 2·r·w + |w|². The middle term for all
    /// pairs at once is one matrix product, so this is fast on the GPU.
    static func nearest(_ r: MLXArray, _ w: MLXArray) -> MLXArray {
        let d = (r * r).sum(axis: 1, keepDims: true) - 2 * matmul(r, w.transposed())
            + (w * w).sum(axis: 1).expandedDimensions(axis: 0)
        return d.argMin(axis: 1)
    }

    /// Quantize latents with the first `useBooks` codebooks.
    ///
    /// Residual VQ: book 0 picks the entry nearest to the latent; book 1 picks
    /// the entry nearest to what book 0 missed (the residual); and so on. The
    /// sum of the picked entries approximates the latent better with each book,
    /// and a decoder can stop after any number of books — fewer books, fewer
    /// bits, rougher sound.
    ///
    /// Returns
    ///   quantized  [B, T, D]  the sum of the picked entries, wired for training
    ///                         with the straight-through estimator (see below);
    ///   vqLoss     scalar     pulls entries and encoder outputs together;
    ///   codes      [B, T, useBooks]  the picked indices — the tokens.
    public func quantize(_ z: MLXArray, books useBooks: Int = numBooks)
        -> (quantized: MLXArray, vqLoss: MLXArray, codes: MLXArray) {
        let (b, t, d) = (z.dim(0), z.dim(1), z.dim(2))
        let flat = z.reshaped([b * t, d])
        var residual = flat
        var total = MLXArray.zeros([b * t, d])
        var vqLoss = MLXArray(Float(0))
        var codes = [MLXArray]()
        for q in 0..<useBooks {
            let w = books[q].weight
            let index = Codec.nearest(stopGradient(residual), stopGradient(w))
            let chosen = w.take(index, axis: 0)
            // Two pulls, each blocked in one direction by stopGradient:
            //   codebook loss   — move the chosen entry towards the residual;
            //   commitment loss — move the encoder towards the chosen entry
            //                     (gently, ×0.25, so the encoder leads).
            vqLoss = vqLoss + ((stopGradient(residual) - chosen) ** 2).mean()
                + 0.25 * ((residual - stopGradient(chosen)) ** 2).mean()
            total = total + chosen
            residual = residual - stopGradient(chosen)
            codes.append(index)
        }
        // Straight-through estimator. Picking the nearest entry is a jump, so it
        // has no useful gradient. Forward, this line is just `total`; backward,
        // stopGradient hides `total − flat`, so the decoder's gradient flows
        // into the encoder as if quantization were not there.
        let straightThrough = flat + stopGradient(total - flat)
        return (straightThrough.reshaped([b, t, d]), vqLoss,
                stacked(codes, axis: 1).reshaped([b, t, useBooks]))
    }

    /// Tokens back to sound: codes [B, T, Q] → audio [B, 64·T]. With Q < 4
    /// the missing books simply add nothing.
    public func decodeCodes(_ codes: MLXArray) -> MLXArray {
        let (b, t, q) = (codes.dim(0), codes.dim(1), codes.dim(2))
        var z = MLXArray.zeros([b, t, codeDim])
        for book in 0..<q { z = z + books[book].weight.take(codes[0..., 0..., book], axis: 0) }
        return decode(z)
    }
}
