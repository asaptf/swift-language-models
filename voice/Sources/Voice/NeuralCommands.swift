// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  NeuralCommands.swift — the neural commands: `judge` and `listen`
//  (Chapter 4), `codec` and `roundtrip` (Chapters 5–7).
//
//  Compiled only where VoiceML exists, i.e. on macOS with MLX. Like main.swift
//  it is glue: load data, call VoiceML, print results.
// =============================================================================

#if canImport(VoiceML)
import Foundation
import MLX
import MLXNN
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

/// Load the judge from out/judge.safetensors, or train and save it.
private func obtainJudge(train: [LabelledClip], test: [LabelledClip], out: URL,
                         epochs: Int = 25, retrain: Bool = false) -> Judge {
    let weights = out.appendingPathComponent("judge.safetensors")
    if !retrain, FileManager.default.fileExists(atPath: weights.path),
       let loaded = try? loadModel(Judge(), from: weights) {
        print("loaded the judge from \(weights.path)  (judge --retrain to train it again)")
        return loaded
    }
    MLXRandom.seed(7)   // same shuffles and noise every run
    print("training the judge: \(Judge().parameterCount) parameters, \(epochs) epochs of \(train.count) clips")
    let judge = trainJudge(train: train, test: test, epochs: epochs)
    save(judge, to: weights, what: "the judge")
    return judge
}

private func save(_ model: Module, to url: URL, what: String) {
    do {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try saveModel(model, to: url)
        print("saved \(url.path)")
    } catch {
        fail("could not save \(what): \(error)")
    }
}

/// Train the judge (or load it), then grade it on the 300 test recordings.
func runJudge(data: URL, out: URL, epochs: Int, retrain: Bool) {
    let (train, test) = loadDataset(data)
    let judge = obtainJudge(train: train, test: test, out: out, epochs: epochs, retrain: retrain)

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

/// A trained model from `out`, or stop and say which command makes it.
private func trained<M: Module>(_ model: M, _ file: String, out: URL, makeWith command: String) -> M {
    let weights = out.appendingPathComponent(file)
    guard FileManager.default.fileExists(atPath: weights.path),
          let loaded = try? loadModel(model, from: weights) else {
        fail("no trained model at \(weights.path). Run ./run.sh \(command) first.")
    }
    return loaded
}

/// Read an 8 kHz WAV file and fit it to one clip, or stop with a hint.
private func readClip(_ url: URL) -> (audio: Audio, clip: [Float]) {
    let audio: Audio
    do { audio = try readWAV(url) } catch { fail("\(url.path): \(error)") }
    guard audio.sampleRate == modelSampleRate else {
        fail("\(url.lastPathComponent) is \(audio.sampleRate) Hz; the models expect 8000 Hz. Convert it with:\n"
             + "  afconvert -f WAVE -d LEI16@8000 -c 1 \(url.lastPathComponent) out8k.wav")
    }
    return (audio, fitClip(audio.samples))
}

/// Fit one recording and show the judge's top three guesses.
func runListen(_ url: URL, out: URL) {
    let judge = trained(Judge(), "judge.safetensors", out: out, makeWith: "judge")
    let (audio, fitted) = readClip(url)
    let clip = MLXArray(fitted, [1, clipLength])
    let probabilities = softmax(judge(clip), axis: 1)[0].asArray(Float.self)
    print("\(url.lastPathComponent): " + String(format: "%.2f s", audio.duration))
    for d in probabilities.indices.sorted(by: { probabilities[$0] > probabilities[$1] }).prefix(3) {
        let bar = String(repeating: "█", count: Int((probabilities[d] * 40).rounded()))
        print(String(format: "  %d  %5.1f%%  ", d, 100 * probabilities[d]) + bar)
    }
}

// MARK: - The codec (Chapters 5–7)

/// Train the codec (or load it), then measure what each codebook buys.
func runCodec(data: URL, out: URL, steps: Int, retrain: Bool) {
    let (train, test) = loadDataset(data)
    let judge = obtainJudge(train: train, test: test, out: out)
    let weights = out.appendingPathComponent("codec.safetensors")

    let codec: Codec
    if !retrain, FileManager.default.fileExists(atPath: weights.path),
       let loaded = try? loadModel(Codec(), from: weights) {
        codec = loaded
        print("loaded the codec from \(weights.path)  (codec --retrain to train it again)")
    } else {
        MLXRandom.seed(7)
        print("training the codec: \(Codec().parameterCount) parameters, \(steps) steps of 32 clips")
        let minutes = max(1, (steps + 187) / 375)   // ≈ 0.16 s a step on an M-series Mac
        print("(about \(minutes) minute\(minutes == 1 ? "" : "s") on an M-series Mac; the judge listens every 1000 steps)")
        guard let fresh = trainCodec(train: train, test: test, judge: judge, steps: steps) else {
            fail("training broke down; nothing was saved.")
        }
        codec = fresh
        save(codec, to: weights, what: "the codec")
    }

    // What does each codebook buy? Decode the 300 test clips with 1, 2, 3 and
    // 4 books and ask the judge. Also measure how far the log-mel spectrogram
    // moved (mean |difference| in natural-log units: 0.69 means "off by ×2").
    let testAudio = stackClips(test)
    let labels = test.map(\.digit)
    let logMel = GPULogMel()
    let originalMel = logMel(testAudio)
    let rawBits = modelSampleRate * 16
    print()
    print("the codec on the 300 test clips (the judge hears the originals at "
          + String(format: "%.1f%%", 100 * judgeAccuracy(judge, testAudio, labels: labels)) + "):")
    print()
    print("  books   bits per second   smaller than 16-bit audio   judge hears the digit   log-mel distance")
    print("  raw     " + "\(rawBits)".padding(toLength: 18, withPad: " ", startingAt: 0) + "1×")
    var decoded = [MLXArray]()
    for books in 1...numBooks {
        let y = reconstruct(codec, testAudio, books: books)
        decoded.append(y)
        let bits = books * 8 * modelSampleRate / codecHop
        let heard = judgeAccuracy(judge, y, labels: labels)
        let distance = abs(logMel(y) - originalMel).mean().item(Float.self)
        print("  \(books)       " + "\(bits)".padding(toLength: 18, withPad: " ", startingAt: 0)
              + "\(Int((Double(rawBits) / Double(bits)).rounded()))×".padding(toLength: 28, withPad: " ", startingAt: 0)
              + String(format: "%5.1f%%                  %.2f", 100 * heard, distance))
    }

    // How evenly are the 256 entries of each book used? Entropy in bits:
    // 8.0 would mean every entry equally often (the full byte is earned);
    // much less means the book wastes part of its 8 bits.
    let codes = encodeCodes(codec, testAudio).reshaped([-1, numBooks]).asArray(Int32.self)
    print()
    print("codebook use on the test clips (entropy: 8.0 bits = every entry equally often):")
    for q in 0..<numBooks {
        var counts = [Int](repeating: 0, count: bookSize)
        for i in stride(from: q, to: codes.count, by: numBooks) { counts[Int(codes[i])] += 1 }
        let total = Double(codes.count / numBooks)
        let entropy = counts.filter { $0 > 0 }.reduce(0.0) { h, c in
            let p = Double(c) / total
            return h - p * log2(p)
        }
        print(String(format: "  book %d   %3d of %d entries used   entropy %.1f bits",
                     q + 1, counts.filter { $0 > 0 }.count, bookSize, entropy))
    }

    // One test clip of every digit, as WAV files to listen to.
    let folder = out.appendingPathComponent("codec")
    do {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for digit in 0...9 {
            guard let i = test.firstIndex(where: { $0.digit == digit }) else { continue }
            let name = "\(digit)_\(test[i].speaker)_\(test[i].index)"
            try writeWAV(Audio(samples: test[i].samples, sampleRate: modelSampleRate),
                         to: folder.appendingPathComponent("\(name).original.wav"))
            for books in 1...numBooks {
                try writeWAV(Audio(samples: decoded[books - 1][i].asArray(Float.self), sampleRate: modelSampleRate),
                             to: folder.appendingPathComponent("\(name).books\(books).wav"))
            }
        }
    } catch {
        fail("could not write the WAV files: \(error)")
    }
    print()
    print("wrote one test clip of every digit to \(folder.path):")
    print("  <name>.original.wav and <name>.books1.wav … books4.wav — listen to them in order")
}

/// Push one recording through the codec: show its tokens, decode it with
/// 1–4 books, and let the judge listen to each version.
func runRoundtrip(_ url: URL, out: URL) {
    let codec = trained(Codec(), "codec.safetensors", out: out, makeWith: "codec")
    let judge = trained(Judge(), "judge.safetensors", out: out, makeWith: "judge")
    let (audio, fitted) = readClip(url)
    let clip = MLXArray(fitted, [1, clipLength])
    let stem = url.deletingPathExtension().lastPathComponent

    let codes = encodeCodes(codec, clip)[0].asArray(Int32.self)   // 96 frames × 4 books
    print("\(url.lastPathComponent): " + String(format: "%.2f s", audio.duration)
          + " → fitted to \(clipLength) samples → \(framesPerClip) frames × \(numBooks) books = \(codes.count) tokens")
    print()
    print("the first 12 frames (8 ms each), one column per book:")
    for f in 0..<12 {
        let row = (0..<numBooks).map { String(format: "%4d", codes[f * numBooks + $0]) }.joined()
        print(String(format: "  frame %2d  ", f) + row)
    }
    print("  …")
    print()

    do {
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let original = out.appendingPathComponent("\(stem).fitted.wav")
        try writeWAV(Audio(samples: fitted, sampleRate: modelSampleRate), to: original)
        print("  fitted original   → \(original.path)   judge: \(topGuess(judge, clip))")
        for books in 1...numBooks {
            let y = reconstruct(codec, clip, books: books)
            let file = out.appendingPathComponent("\(stem).codec\(books).wav")
            try writeWAV(Audio(samples: y[0].asArray(Float.self), sampleRate: modelSampleRate), to: file)
            let bits = books * 8 * modelSampleRate / codecHop
            print("  \(books) book\(books == 1 ? " " : "s") \(String(format: "%4d", bits)) b/s → \(file.path)   judge: \(topGuess(judge, y))")
        }
    } catch {
        fail("could not write the WAV files: \(error)")
    }
    print()
    print("Compare the pictures:  ./run.sh spectrogram \(out.appendingPathComponent("\(stem).codec1.wav").path)")
}

/// "7 (93%)": the judge's favourite digit for a single clip.
private func topGuess(_ judge: Judge, _ clip: MLXArray) -> String {
    let p = softmax(judge(clip), axis: 1)[0].asArray(Float.self)
    let best = p.indices.max { p[$0] < p[$1] }!
    return "\(best) (" + String(format: "%.0f%%", 100 * p[best]) + ")"
}
#endif
