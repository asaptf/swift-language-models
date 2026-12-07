// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  NeuralCommands.swift — the `judge` and `listen` commands (Chapter 4).
//
//  Compiled only where VoiceML exists, i.e. on macOS with MLX. Like main.swift
//  it is glue: load data, call VoiceML, print results.
// =============================================================================

#if canImport(VoiceML)
import Foundation
import MLX
import MLXRandom
import VoiceDSP
import VoiceML

/// Load the dataset or stop with a helpful message.
private func loadDataset(_ folder: URL) -> (train: [LabelledClip], test: [LabelledClip]) {
    guard FileManager.default.fileExists(atPath: folder.path) else {
        fail("no recordings at \(folder.path). Run ./setup.sh to download the dataset.")
    }
    do {
        let start = Date()
        let data = try loadDigitDataset(in: folder)
        print(String(format: "loaded %d training and %d test clips, each fitted to %d samples (%.1f s)",
                     data.train.count, data.test.count, clipLength, Date().timeIntervalSince(start)))
        return data
    } catch {
        fail("\(error)")
    }
}

/// Train the judge (or load it), then grade it on the 300 test recordings.
func runJudge(data: URL, out: URL, epochs: Int, retrain: Bool) {
    let (train, test) = loadDataset(data)
    let weights = out.appendingPathComponent("judge.safetensors")

    let judge: Judge
    if !retrain, FileManager.default.fileExists(atPath: weights.path),
       let loaded = try? loadModel(Judge(), from: weights) {
        judge = loaded
        print("loaded the judge from \(weights.path)  (--retrain to train it again)")
    } else {
        MLXRandom.seed(7)   // same shuffles and noise every run
        print("training the judge: \(Judge().parameterCount) parameters, \(epochs) epochs of \(train.count) clips")
        judge = trainJudge(train: train, test: test, epochs: epochs)
        do {
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            try saveModel(judge, to: weights)
            print("saved \(weights.path)")
        } catch {
            fail("could not save the judge: \(error)")
        }
    }

    // Grade it.
    let heard = judgeDigits(judge, stackClips(test))
    let truth = test.map(\.digit)
    let correct = zip(heard, truth).filter { $0 == $1 }.count
    print()
    print(String(format: "test accuracy: %d of %d = %.1f%%", correct, test.count, 100 * Double(correct) / Double(test.count)))

    // Confusion matrix: row = the digit that was said, column = the digit heard.
    var confusion = [[Int]](repeating: [Int](repeating: 0, count: 10), count: 10)
    for (h, t) in zip(heard, truth) { confusion[t][h] += 1 }
    print()
    print("confusion matrix (rows: said, columns: heard; · = 0)")
    print("        " + (0...9).map { String(format: "%3d", $0) }.joined())
    for t in 0...9 {
        let cells = (0...9).map { h -> String in
            let v = confusion[t][h]
            return v == 0 ? "  ·" : String(format: "%3d", v)
        }
        print(String(format: "  %d  │ ", t) + cells.joined())
    }

    // Per speaker: is the judge equally good for every voice?
    print()
    print("per speaker:")
    for speaker in Set(test.map(\.speaker)).sorted() {
        let mine = test.indices.filter { test[$0].speaker == speaker }
        let ok = mine.filter { heard[$0] == truth[$0] }.count
        print("  " + speaker.padding(toLength: 10, withPad: " ", startingAt: 0) + String(format: "%2d of %2d", ok, mine.count))
    }

    // The mistakes, so you can listen to them.
    let wrong = test.indices.filter { heard[$0] != truth[$0] }
    if !wrong.isEmpty {
        print()
        print("mistakes (listen to them in data/fsdd/recordings):")
        for i in wrong {
            print("  \(test[i].digit)_\(test[i].speaker)_\(test[i].index).wav  heard as \(heard[i])")
        }
    }
}

/// Fit one recording and show the judge's top three guesses.
func runListen(_ url: URL, out: URL) {
    let weights = out.appendingPathComponent("judge.safetensors")
    guard FileManager.default.fileExists(atPath: weights.path),
          let judge = try? loadModel(Judge(), from: weights) else {
        fail("no trained judge at \(weights.path). Run ./run.sh judge first.")
    }
    let audio: Audio
    do { audio = try readWAV(url) } catch { fail("\(url.path): \(error)") }
    guard audio.sampleRate == modelSampleRate else {
        fail("\(url.lastPathComponent) is \(audio.sampleRate) Hz; the judge expects 8000 Hz. Convert it with:\n"
             + "  afconvert -f WAVE -d LEI16@8000 -c 1 \(url.lastPathComponent) out8k.wav")
    }
    let clip = MLXArray(fitClip(audio.samples), [1, clipLength])
    let probabilities = softmax(judge(clip), axis: 1)[0].asArray(Float.self)
    print("\(url.lastPathComponent): " + String(format: "%.2f s", audio.duration))
    for d in probabilities.indices.sorted(by: { probabilities[$0] > probabilities[$1] }).prefix(3) {
        let bar = String(repeating: "█", count: Int((probabilities[d] * 40).rounded()))
        print(String(format: "  %d  %5.1f%%  ", d, 100 * probabilities[d]) + bar)
    }
}
#endif
