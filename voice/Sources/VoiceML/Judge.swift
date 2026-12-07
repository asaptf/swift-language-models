// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Judge.swift — a small spoken-digit recogniser: our objective "ears".
//
//  Why build a recogniser in a chapter about generating speech? Because later
//  we will produce thousands of clips — codec reconstructions, GPT samples —
//  and nobody can listen to all of them. A recogniser trained on real
//  recordings answers one honest question about each clip: "which digit does
//  this sound like?" If the codec keeps 95% of digits recognisable, it works;
//  if the GPT asked for "seven" produces something the judge hears as seven,
//  it said seven. The judge is a measuring instrument, so it must be good on
//  real speech first: 99.0% on the 300 held-out test recordings.
//
//  The network
//  -----------
//  Input: the log-mel spectrogram of a fitted clip, [B, 93 frames, 40 bands].
//  We treat it as a sequence in time with 40 channels — one per mel band — and
//  slide small filters along the time axis (1-D convolutions):
//
//      log-mel            [B, 93, 40]
//      − per-clip mean    [B, 93, 40]   (see below)
//      Conv1d k=5         [B, 93, 64]   + ReLU   — local sound patterns (~40 ms)
//      Conv1d k=5, s=2    [B, 47, 96]   + ReLU   — longer patterns, half the frames
//      Conv1d k=3, s=2    [B, 24, 128]  + ReLU   — syllable-sized patterns
//      mean over time     [B, 128]               — "which patterns occurred", not when
//      Linear             [B, 10]                — one score (logit) per digit
//
//  A convolution with kernel size k looks at k neighbouring frames at once and
//  applies the same weights at every position, so a pattern ("the hiss of an
//  s", "a vowel sliding upward") is recognised wherever it happens in the
//  clip. Stride 2 skips every other position, halving the length; deeper
//  layers therefore see longer stretches of sound. The final mean over time
//  makes the answer independent of exactly where in the 0.77 s the word sits.
//
//  Per-clip mean removal: subtracting each mel band's average over the clip
//  removes constant colouring — a microphone that is a bit bass-heavy, or a
//  louder or quieter speaker — because in the log domain a constant gain is a
//  constant shift. What remains is how the sound CHANGES, which is what tells
//  digits apart.
//
//  About 82 000 parameters in total. It trains in well under a minute.
// =============================================================================

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import VoiceDSP

public final class Judge: Module {
    let c1: Conv1d
    let c2: Conv1d
    let c3: Conv1d
    let fc: Linear
    let logMel = GPULogMel()

    public override init() {
        c1 = Conv1d(inputChannels: 40, outputChannels: 64, kernelSize: 5, padding: 2)
        c2 = Conv1d(inputChannels: 64, outputChannels: 96, kernelSize: 5, stride: 2, padding: 2)
        c3 = Conv1d(inputChannels: 96, outputChannels: 128, kernelSize: 3, stride: 2, padding: 1)
        fc = Linear(128, 10)
        super.init()
    }

    /// Audio [B, L] → digit logits [B, 10].
    public func callAsFunction(_ audio: MLXArray) -> MLXArray {
        var x = logMel(audio)
        x = x - x.mean(axis: 1, keepDims: true)
        x = relu(c1(x))
        x = relu(c2(x))
        x = relu(c3(x))
        return fc(x.mean(axis: 1))
    }

    /// Number of trainable numbers in the network.
    public var parameterCount: Int {
        parameters().flattened().reduce(0) { $0 + $1.1.size }
    }
}

// MARK: - Using the judge

/// Logits for many clips, 100 at a time so memory stays small: [N, 10].
public func judgeLogits(_ judge: Judge, _ audio: MLXArray) -> MLXArray {
    var parts = [MLXArray]()
    for start in stride(from: 0, to: audio.dim(0), by: 100) {
        let part = judge(audio[start..<min(audio.dim(0), start + 100)])
        eval(part)
        parts.append(part)
    }
    return concatenated(parts, axis: 0)
}

/// The digit the judge hears in each clip.
public func judgeDigits(_ judge: Judge, _ audio: MLXArray) -> [Int] {
    judgeLogits(judge, audio).argMax(axis: 1).asArray(Int32.self).map(Int.init)
}

/// Fraction of clips whose heard digit matches the label.
public func judgeAccuracy(_ judge: Judge, _ audio: MLXArray, labels: [Int]) -> Double {
    let heard = judgeDigits(judge, audio)
    return Double(zip(heard, labels).filter { $0 == $1 }.count) / Double(labels.count)
}

// MARK: - Training

/// Train a judge from scratch on the training clips, reporting test accuracy
/// every few epochs through `log`.
///
/// One epoch = one pass in a fresh random order, in full batches of 64; the
/// few clips left over (12 of 2700) sit that epoch out. Before each batch we apply two small random disturbances
/// ("augmentation"), so the judge cannot rely on details that are accidents
/// of one recording:
///   • a random gain between 0.5 and 1.0 — loudness must not matter;
///   • faint white noise (σ = 0.003, about −50 dB) — neither must the exact
///     background, which is also what codec output will differ in.
public func trainJudge(train: [LabelledClip], test: [LabelledClip], epochs: Int = 25,
                       log: (String) -> Void = { print($0) }) -> Judge {
    let judge = Judge()
    eval(judge)

    let audio = stackClips(train)
    let labels = MLXArray(train.map { Int32($0.digit) })
    let testAudio = stackClips(test)
    let testLabels = test.map(\.digit)

    // AdamW, the optimiser from Part 3: per-parameter adaptive step sizes plus
    // a little weight decay that keeps weights from growing without need.
    let optimizer = AdamW(learningRate: 1e-3, weightDecay: 1e-4)

    // Cross-entropy: how surprised the judge is by the right answer
    // (−log of the probability it gave to the true digit), averaged.
    func loss(_ model: Judge, _ x: MLXArray, _ y: MLXArray) -> MLXArray {
        crossEntropy(logits: model(x), targets: y, reduction: .mean)
    }
    let lossAndGrad = valueAndGrad(model: judge, loss)

    let batch = 64
    let start = Date()
    for epoch in 1...epochs {
        let order = MLXRandom.permutation(train.count)
        var total: Float = 0
        var batches = 0
        for s in stride(from: 0, through: train.count - batch, by: batch) {
            let idx = order[s..<s + batch]
            let gain = MLXRandom.uniform(low: 0.5, high: 1.0, [batch, 1])
            let noise = MLXRandom.normal([batch, clipLength]) * 0.003
            let x = audio.take(idx, axis: 0) * gain + noise

            let (l, grads) = lossAndGrad(judge, x, labels.take(idx, axis: 0))
            optimizer.update(model: judge, gradients: grads)
            eval(judge, optimizer)
            total += l.item(Float.self)
            batches += 1
        }
        if epoch == 1 || epoch % 5 == 0 || epoch == epochs {
            let acc = judgeAccuracy(judge, testAudio, labels: testLabels)
            log(String(format: "  epoch %2d   loss %.3f   test accuracy %5.1f%%   (%.0f s)",
                       epoch, total / Float(batches), 100 * acc, Date().timeIntervalSince(start)))
        }
    }
    return judge
}

// MARK: - Saving and loading

/// Save any model's parameters to a .safetensors file.
public func saveModel(_ model: Module, to url: URL) throws {
    try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: url)
}

/// Load parameters saved by `saveModel` into a freshly built model.
public func loadModel<M: Module>(_ model: M, from url: URL) throws -> M {
    let arrays = try loadArrays(url: url)
    model.update(parameters: ModuleParameters.unflattened(arrays))
    eval(model)
    return model
}
