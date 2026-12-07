// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  CodecTraining.swift — how the codec learns to sound right.
//
//  What should "the decoded audio is close to the original" mean? The obvious
//  answer, comparing samples one by one, is wrong for sound: shift a wave by
//  half a cycle and every sample is wrong, yet it sounds identical (Chapter 2:
//  the ear ignores phase). So the main loss compares SPECTROGRAMS:
//
//    • at three frame sizes — 128, 256 and 512 samples. Short frames judge
//      timing (a "t" must click at the right moment), long frames judge pitch
//      (harmonics must sit at the right frequencies); no single size does both;
//    • two ways at each size:
//        spectral convergence  ‖ |Y| − |X| ‖ / ‖ |X| ‖ — are the loud parts right?
//        log magnitude         mean |log |Y|² − log |X|²| — are the quiet parts
//                              right too? (log treats ×2 the same everywhere)
//    • plus the log-mel distance at the judge's own resolution, with the same
//      0.01 floor, so the codec is graded the way the judge will listen.
//
//  A small waveform term (mean |y − x|, ×0.1) keeps the output from drifting in
//  ways spectrograms cannot see, such as a constant offset.
//
//  Real codecs add a GAN: a second network that learns to tell real audio from
//  decoded audio, which the codec then learns to fool. That buys crispness and
//  costs a lot of training trouble. We skip it on purpose; Chapter 7 measures
//  what spectral losses alone achieve.
// =============================================================================

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import VoiceDSP

/// Multi-resolution spectral loss between decoded audio `y` and the original `x`.
public final class SpectralLoss {
    let spectra = [GPUSpectrum(n: 128, hop: 32), GPUSpectrum(n: 256, hop: 64), GPUSpectrum(n: 512, hop: 128)]
    let melWeights: MLXArray

    public init() {
        let bank = MelFilterbank(mels: 40, n: 256, sampleRate: modelSampleRate)
        melWeights = MLXArray(bank.weights, [bank.bins, 40])
    }

    public func callAsFunction(_ y: MLXArray, _ x: MLXArray) -> MLXArray {
        var total = MLXArray(Float(0))
        for s in spectra {
            // Floor the power BEFORE sqrt and log. In a silent bin the power is
            // ~0, where sqrt and log are steep: d√p/dp = 1/(2√p) and
            // d log p/dp = 1/p blow up. The prototype's first full run, with
            // no floor (and twice the learning rate, no gradient clipping),
            // turned every number into NaN between steps 750 and 1000.
            let py = s.power(y) + 1e-4
            let px = s.power(x) + 1e-4
            let my = sqrt(py), mx = sqrt(px)
            let convergence = sqrt(((my - mx) ** 2).sum() + 1e-7) / sqrt((mx ** 2).sum())
            let logMagnitude = 0.5 * abs(log(py) - log(px)).mean()   // ½ log p = log |X|
            total = total + convergence + logMagnitude
        }
        let melY = matmul(spectra[1].power(y), melWeights)
        let melX = matmul(spectra[1].power(x), melWeights)
        total = total + abs(log(melY + logFloor) - log(melX + logFloor)).mean()
        return total
    }
}

// MARK: - Training

/// Train a codec from scratch for `steps` steps of 32 clips each.
///
/// Every 250 steps it reports the losses; every 1000 steps (and at the end)
/// it decodes the test set and asks `judge` which digits it hears.
/// Returns nil if training broke down (the loss stopped being a number).
public func trainCodec(train: [LabelledClip], test: [LabelledClip], judge: Judge, steps: Int,
                       log: (String) -> Void = { print($0) }) -> Codec? {
    let codec = Codec()
    eval(codec)
    let audio = stackClips(train)
    let testAudio = stackClips(test)
    let testLabels = test.map(\.digit)
    let spectral = SpectralLoss()
    let optimizer = AdamW(learningRate: 0, weightDecay: 0)
    let batch = 32

    // The model returns several things; `valueAndGrad` differentiates the
    // first (the total loss) and passes the rest through for reporting.
    func lossFn(_ model: Codec, _ inputs: [MLXArray]) -> [MLXArray] {
        let x = inputs[0]
        let z = model.encode(x)
        let (zq, vqLoss, codes) = model.quantize(z)
        let y = model.decode(zq)
        let reconstruction = spectral(y, x) + 0.1 * abs(y - x).mean()
        return [reconstruction + vqLoss, reconstruction, vqLoss, codes,
                stopGradient(z.reshaped([-1, codeDim]))]
    }
    let lossAndGrad = valueAndGrad(model: codec, lossFn)

    var usage = [[Int]](repeating: [Int](repeating: 0, count: bookSize), count: numBooks)
    var recSum: Float = 0, vqSum: Float = 0, count = 0
    let start = Date()

    for step in 1...steps {
        // Learning rate: warm up over 300 steps, then follow a cosine down to
        // 5% of the peak. Big steps early would wreck the freshly initialised
        // codebooks; small steps late polish.
        let warm = min(1, Float(step) / 300)
        let cosine = 0.5 * (1 + cos(Float.pi * Float(step) / Float(steps)))
        optimizer.learningRate = 5e-4 * warm * (0.05 + 0.95 * cosine)

        // A random batch, each clip at a random gain: loudness is not the point.
        let idx = MLXRandom.randInt(0 ..< train.count, [batch])
        let gain = MLXRandom.uniform(low: 0.6, high: 1.0, [batch, 1])
        let x = audio.take(idx, axis: 0) * gain

        let (outputs, rawGrads) = lossAndGrad(codec, [x])
        // Gradient clipping: if all gradients together are longer than 1,
        // shrink them to length 1. One unlucky batch cannot throw the model off.
        let (grads, gradNorm) = clipGradNorm(gradients: rawGrads, maxNorm: 1.0)
        optimizer.update(model: codec, gradients: grads)
        eval(codec, optimizer, outputs[1], outputs[2], outputs[3], outputs[4], gradNorm)

        let reconstruction = outputs[1].item(Float.self)
        guard reconstruction.isFinite else {
            // Better to stop loudly than to train on NaN for half an hour.
            log("step \(step): the loss is \(reconstruction) (gradient norm \(gradNorm.item(Float.self))). Stopping.")
            return nil
        }
        recSum += reconstruction
        vqSum += outputs[2].item(Float.self)
        count += 1

        let codes = outputs[3].reshaped([-1, numBooks]).asArray(Int32.self)
        for (i, c) in codes.enumerated() { usage[i % numBooks][Int(c)] += 1 }

        // Dead-code restart, early and then every 100 steps until the last
        // quarter of training (see `restartDeadCodes`).
        if step == 20 || (step % 100 == 0 && step <= steps * 3 / 4) {
            let report = restartDeadCodes(codec, usage: usage, latents: outputs[4])
            if step == 20 || step % 1000 == 0 {
                log("  codes in use per book: " + report.map { "\($0)/\(bookSize)" }.joined(separator: "  "))
            }
            usage = [[Int]](repeating: [Int](repeating: 0, count: bookSize), count: numBooks)
        }

        if step % 250 == 0 || step == steps {
            var line = String(format: "  step %5d   reconstruction %.3f   vq %.3f   lr %.1e   (%.0f s)",
                              step, recSum / Float(count), vqSum / Float(count),
                              optimizer.learningRate, Date().timeIntervalSince(start))
            if step % 1000 == 0 || step == steps {
                let heard = judgeAccuracy(judge, reconstruct(codec, testAudio), labels: testLabels)
                line += String(format: "   judge %.1f%%", 100 * heard)
            }
            log(line)
            recSum = 0; vqSum = 0; count = 0
        }
    }
    return codec
}

/// Codebook entries that (almost) nobody picks are wasted bits. This moves
/// every entry used fewer than twice since the last check onto a randomly
/// chosen recent latent (book 0) or residual (later books), plus a little
/// noise, so it starts out where real data lives.
///
/// Returns how many entries of each book were in use.
func restartDeadCodes(_ codec: Codec, usage: [[Int]], latents: MLXArray) -> [Int] {
    var residual = latents
    var inUse = [Int]()
    for q in 0..<numBooks {
        let w = codec.books[q].weight
        let dead = (0..<bookSize).filter { usage[q][$0] < 2 }
        inUse.append(bookSize - dead.count)
        if !dead.isEmpty {
            let pick = MLXRandom.randInt(0 ..< residual.dim(0), [dead.count])
            let fresh = residual.take(pick, axis: 0) + MLXRandom.normal([dead.count, codeDim]) * 0.01
            var mask = [Float](repeating: 0, count: bookSize)
            var source = [Int32](repeating: 0, count: bookSize)
            for (j, k) in dead.enumerated() { mask[k] = 1; source[k] = Int32(j) }
            let m = MLXArray(mask, [bookSize, 1])
            let updated = w * (1 - m) + fresh.take(MLXArray(source), axis: 0) * m
            codec.books[q].update(parameters: ModuleParameters.unflattened(["weight": updated]))
        }
        // The next book quantizes what this one leaves over.
        let wq = codec.books[q].weight
        residual = residual - wq.take(Codec.nearest(residual, wq), axis: 0)
        eval(residual)
    }
    return inUse
}

// MARK: - Using a trained codec

/// Encode → quantize with `books` codebooks → decode, 100 clips at a time.
public func reconstruct(_ codec: Codec, _ audio: MLXArray, books: Int = numBooks) -> MLXArray {
    var parts = [MLXArray]()
    for s in stride(from: 0, to: audio.dim(0), by: 100) {
        let (zq, _, _) = codec.quantize(codec.encode(audio[s..<min(audio.dim(0), s + 100)]), books: books)
        let y = codec.decode(zq)
        eval(y)
        parts.append(y)
    }
    return concatenated(parts, axis: 0)
}

/// The tokens of many clips: [N, 96, 4] integers in 0..<256.
public func encodeCodes(_ codec: Codec, _ audio: MLXArray) -> MLXArray {
    var parts = [MLXArray]()
    for s in stride(from: 0, to: audio.dim(0), by: 100) {
        let (_, _, codes) = codec.quantize(codec.encode(audio[s..<min(audio.dim(0), s + 100)]))
        eval(codes)
        parts.append(codes)
    }
    return concatenated(parts, axis: 0)
}

// MARK: - A quick check of the plumbing

/// Push two random clips through an untrained codec and check the shapes,
/// the token range, and that decoding the tokens gives the same sound as
/// decoding the quantized latents directly. Returns (passed, detail).
/// It says nothing about quality; that takes training (Chapter 6).
public func codecPlumbingCheck() -> (passed: Bool, detail: String) {
    MLXRandom.seed(1)
    let codec = Codec()
    let audio = MLXRandom.uniform(low: -0.5, high: 0.5, [2, clipLength])
    let z = codec.encode(audio)
    let (quantized, _, codes) = codec.quantize(z)
    let direct = codec.decode(quantized)
    let viaTokens = codec.decodeCodes(codes)
    eval(z, codes, direct, viaTokens)

    let shapes = z.shape == [2, framesPerClip, codeDim] && codes.shape == [2, framesPerClip, numBooks]
        && viaTokens.shape == [2, clipLength]
    let tokens = codes.asArray(Int32.self)
    let inRange = tokens.allSatisfy { $0 >= 0 && $0 < Int32(bookSize) }
    let difference = abs(direct - viaTokens).max().item(Float.self)
    let passed = shapes && inRange && difference < 1e-4
    return (passed, "\(clipLength) samples → \(framesPerClip)×\(numBooks) tokens in 0…\(bookSize - 1) → \(clipLength) samples; "
            + "tokens and latents decode alike (largest difference " + String(format: "%.1e", difference) + ")")
}
