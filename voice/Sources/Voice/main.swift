// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  main.swift — the `Voice` command-line program for Part 5.
//
//      Voice selftest                    check the DSP toolkit against maths
//      Voice synth <sound|all>           make a test sound + its spectrogram
//      Voice spectrogram <file.wav>      draw any recording's spectrogram
//      Voice dataset                     look at the spoken-digit dataset
//      Voice judge                       train / evaluate the digit recogniser
//      Voice listen <file.wav>           ask the judge which digit it hears
//      Voice codec                       train / evaluate the neural audio codec
//      Voice roundtrip <file.wav>        sound → tokens → sound, with 1–4 books
//      Voice gpt                         train / evaluate the GPT over codec tokens
//      Voice speak <digits|all>          let the GPT say some digits
//
//  Everything here is glue: argument parsing and printing. The ideas live in
//  Sources/VoiceDSP (start with WAV.swift, then Spectrum.swift and Mel.swift)
//  and, for the neural chapters, Sources/VoiceML.
// =============================================================================

import Foundation
import VoiceDSP
#if canImport(VoiceML)
import MLX
import MLXRandom
import VoiceML
#endif

// -----------------------------------------------------------------------------
// Arguments: a command, positional words, and `--name value` options.
// -----------------------------------------------------------------------------

var positional = [String]()
var options = [String: String]()
do {
    var args = Array(CommandLine.arguments.dropFirst())
    while !args.isEmpty {
        let a = args.removeFirst()
        if a == "--retrain" || a == "--gpu" {
            options[String(a.dropFirst(2))] = "yes"          // flags without a value
        } else if a.hasPrefix("--") {
            options[String(a.dropFirst(2))] = args.isEmpty ? "" : args.removeFirst()
        } else {
            positional.append(a)
        }
    }
}
let command = positional.first ?? "help"
let outDir = URL(fileURLWithPath: options["out"] ?? "out", isDirectory: true)
let dataDir = URL(fileURLWithPath: options["data"] ?? "data/fsdd/recordings", isDirectory: true)

/// What the neural commands say on a machine without MLX.
let neuralUnavailable = "this command needs MLX, which needs an Apple-Silicon Mac. The DSP commands (selftest, synth, spectrogram, dataset) work here."

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

/// A numeric option that must be a positive whole number, or its default.
func positiveInt(_ name: String, default value: Int) -> Int {
    guard let text = options[name] else { return value }
    guard let n = Int(text), n > 0 else { fail("--\(name) needs a whole number above 0, not \"\(text)\"") }
    return n
}

/// A numeric option that must be a positive, finite number, or its default.
func positiveFloat(_ name: String, default value: Float) -> Float {
    guard let text = options[name] else { return value }
    guard let x = Float(text), x.isFinite, x > 0 else { fail("--\(name) needs a number above 0, not \"\(text)\"") }
    return x
}

func printHelp() {
    print("""
    Voice — Part 5: sound as tokens

    usage: ./run.sh <command> [options]

      selftest                   check the DSP toolkit against answers worked out on paper
      synth <\(TestSound.allCases.map(\.rawValue).joined(separator: "|"))|all>
                                 make a test sound, save it as WAV and draw its spectrogram
      spectrogram <file.wav>     draw the spectrogram of any WAV file (first 10 s)
      dataset                    statistics of the spoken-digit dataset
      selftest --gpu             also check the GPU features against the CPU ones   (Mac)
      judge                      train the digit recogniser, or load it, and grade it (Mac)
      listen <file.wav>          which digit does the judge hear in a recording?    (Mac)
      codec                      train the audio codec, or load it, and measure it   (Mac)
      roundtrip <file.wav>       a recording → tokens → sound again, with 1–4 books  (Mac)
      gpt                        train the GPT over codec tokens, or load it, and grade it (Mac)
      speak <digits|all>         the GPT says digits, e.g. speak 7 or speak 2024    (Mac)

    options:
      --out <dir>                where WAV, PNG and model files go (default: out)
      --data <dir>               the FSDD recordings folder (default: data/fsdd/recordings)
      --epochs <n>               judge training epochs (default: 25)
      --retrain                  train the judge / codec again even if its file exists
      --steps <n>                codec: training steps (default 8000, ~21 min); gpt: at most (default 3000)
      --count <n>                speak: clips per digit (default 1)
      --temperature <t>          speak: below 1 bolder favourites, above 1 flatter (default 0.8)

    Read docs/TEXTBOOK.md alongside — chapters 1–3 use the first four commands,
    chapter 4 the judge, chapters 5–7 the codec, chapters 8–9 the GPT.
    """)
}

// -----------------------------------------------------------------------------
// Drawing: two PNGs (linear and mel) plus a text preview in the terminal.
// -----------------------------------------------------------------------------

/// 60 dB of dynamic range, in natural-log units: 60 / 10 · ln 10 ≈ 13.8.
let displayRange: Float = 13.8

func show(_ audio: Audio, name: String) {
    var audio = audio
    if audio.duration > 10 {
        print("(showing the first 10 s of \(String(format: "%.1f", audio.duration)) s)")
        audio.samples = Array(audio.samples.prefix(audio.sampleRate * 10))
    }
    let (n, hop) = analysisSize(sampleRate: audio.sampleRate)
    let linear = powerSpectrogram(audio, n: n, hop: hop).map { log($0 + logFloor) }
    let mel = logMelSpectrogram(audio)

    print("\(name): " + String(format: "%.2f s at %d Hz, peak %.2f", audio.duration, audio.sampleRate, audio.peak))
    print("  frames of \(n) samples (\(1000 * n / audio.sampleRate) ms) every \(hop) samples → \(linear.frames) frames")
    print("  linear spectrum: \(linear.bands) bins of \(String(format: "%.1f", Double(audio.sampleRate) / Double(n))) Hz;  mel: \(mel.bands) bands")
    print()
    print(spectrogramText(mel, range: displayRange))
    print()

    do {
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let cellWidth = max(1, 720 / linear.frames)
        for (spec, suffix) in [(linear, ""), (mel, ".mel")] {
            let image = spectrogramImage(spec, range: displayRange,
                                         cellWidth: cellWidth, cellHeight: max(1, 280 / spec.bands))
            let url = outDir.appendingPathComponent("\(name)\(suffix).png")
            try image.pngData().write(to: url)
            print("  wrote \(url.path)  (\(image.width)×\(image.height))")
        }
    } catch {
        fail("could not write the pictures: \(error)")
    }
}

// -----------------------------------------------------------------------------
// Commands.
// -----------------------------------------------------------------------------

switch command {

case "selftest":
    let checks = runSelfTest()
    for c in checks { print("\(c.passed ? "✓" : "✗") \(c.name) — \(c.detail)") }
    let failed = checks.filter { !$0.passed }.count
    if failed > 0 { fail("\(failed) of \(checks.count) checks failed") }
    if options["gpu"] != nil {
        #if canImport(VoiceML)
        let onCPU = gpuFeatureMismatch(on: .cpu)
        let onGPU = gpuFeatureMismatch(on: .gpu)
        let okCPU = onCPU < 1e-5, okGPU = onGPU < 1e-2
        print("\(okCPU ? "✓" : "✗") MLX log-mel on the CPU device matches VoiceDSP — largest power difference \(String(format: "%.1e", onCPU)) of the peak (limit 1e-5)")
        print("\(okGPU ? "✓" : "✗") MLX log-mel on the GPU matches within its matmul precision — \(String(format: "%.1e", onGPU)) of the peak (limit 1e-2)")
        if !(okCPU && okGPU) { fail("the MLX features disagree with VoiceDSP") }
        let codec = codecPlumbingCheck()
        print("\(codec.passed ? "✓" : "✗") codec plumbing — \(codec.detail)")
        if !codec.passed { fail("the codec plumbing check failed") }
        let gpt = gptPlumbingCheck()
        print("\(gpt.passed ? "✓" : "✗") token GPT plumbing — \(gpt.detail)")
        if !gpt.passed { fail("the token GPT plumbing check failed") }
        print("all \(checks.count + 4) checks passed")
        #else
        fail(neuralUnavailable)
        #endif
    } else {
        print("all \(checks.count) checks passed")
    }

case "synth":
    guard positional.count >= 2 else { fail("which sound? one of: \(TestSound.allCases.map(\.rawValue).joined(separator: ", ")), all") }
    let kinds: [TestSound]
    if positional[1] == "all" { kinds = TestSound.allCases }
    else if let k = TestSound(rawValue: positional[1]) { kinds = [k] }
    else { fail("unknown sound '\(positional[1])'") }
    for kind in kinds {
        let audio = synthesize(kind)
        do {
            try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
            let url = outDir.appendingPathComponent("\(kind.rawValue).wav")
            try writeWAV(audio, to: url)
            print("── \(kind.rawValue): \(kind.summary)")
            print("  wrote \(url.path)")
        } catch {
            fail("could not write the WAV: \(error)")
        }
        show(audio, name: kind.rawValue)
        print()
    }

case "spectrogram":
    guard positional.count >= 2 else { fail("usage: spectrogram <file.wav>") }
    let url = URL(fileURLWithPath: positional[1])
    do {
        let audio = try readWAV(url)
        show(audio, name: url.deletingPathExtension().lastPathComponent)
    } catch {
        fail("\(url.path): \(error)")
    }

case "dataset":
    guard FileManager.default.fileExists(atPath: dataDir.path) else {
        fail("no recordings at \(dataDir.path). Run ./setup.sh to download the dataset.")
    }
    let clips: [DigitClip]
    do { clips = try listDigitClips(in: dataDir) } catch { fail("\(error)") }
    guard !clips.isEmpty else { fail("no <digit>_<speaker>_<index>.wav files in \(dataDir.path)") }

    var durations = [Double](), peaks = [Float](), rates = Set<Int>()
    for clip in clips {
        guard let audio = try? readWAV(clip.url) else { fail("cannot read \(clip.url.lastPathComponent)") }
        durations.append(audio.duration)
        peaks.append(audio.peak)
        rates.insert(audio.sampleRate)
    }
    func percentile<T: Comparable>(_ xs: [T], _ p: Double) -> T {
        let s = xs.sorted()
        return s[min(s.count - 1, Int(p * Double(s.count)))]
    }

    let speakers = Dictionary(grouping: clips, by: \.speaker)
    print("Free Spoken Digit Dataset — \(dataDir.path)")
    print("  clips:       \(clips.count)  (train \(clips.filter { !$0.isTest }.count), test \(clips.filter(\.isTest).count) — indices 0–4 are test)")
    print("  sample rate: \(rates.sorted().map { "\($0) Hz" }.joined(separator: ", "))")
    print("  speakers:    " + speakers.keys.sorted().map { "\($0) (\(speakers[$0]!.count))" }.joined(separator: ", "))
    print("  per digit:   " + (0...9).map { d in "\(d):\(clips.filter { $0.digit == d }.count)" }.joined(separator: " "))
    print(String(format: "  duration:    shortest %.2f s, median %.2f s, 95%% under %.2f s, longest %.2f s",
                 durations.min()!, percentile(durations, 0.5), percentile(durations, 0.95), durations.max()!))
    let window = 6144.0 / 8000
    let fits = durations.filter { $0 <= window }.count
    print(String(format: "  fit in %.3f s (6144 samples, the clip length used from Chapter 4 on): %d of %d (%.0f%%)",
                 window, fits, clips.count, 100 * Double(fits) / Double(clips.count)))
    print(String(format: "  peak level:  median %.2f, quietest clip %.2f, loudest %.2f",
                 percentile(peaks, 0.5), peaks.min()!, peaks.max()!))
    print()
    print("Try:  ./run.sh spectrogram \(clips.first { $0.digit == 7 && $0.isTest }?.url.path ?? clips[0].url.path)")

case "judge":
    #if canImport(VoiceML)
    runJudge(data: dataDir, out: outDir, epochs: positiveInt("epochs", default: 25),
             retrain: options["retrain"] != nil)
    #else
    fail(neuralUnavailable)
    #endif

case "listen":
    #if canImport(VoiceML)
    guard positional.count >= 2 else { fail("usage: listen <file.wav>") }
    runListen(URL(fileURLWithPath: positional[1]), out: outDir)
    #else
    fail(neuralUnavailable)
    #endif

case "codec":
    #if canImport(VoiceML)
    runCodec(data: dataDir, out: outDir, steps: positiveInt("steps", default: 8000),
             retrain: options["retrain"] != nil)
    #else
    fail(neuralUnavailable)
    #endif

case "roundtrip":
    #if canImport(VoiceML)
    guard positional.count >= 2 else { fail("usage: roundtrip <file.wav>") }
    runRoundtrip(URL(fileURLWithPath: positional[1]), out: outDir)
    #else
    fail(neuralUnavailable)
    #endif

case "gpt":
    #if canImport(VoiceML)
    runGPT(data: dataDir, out: outDir, maxSteps: positiveInt("steps", default: 3000),
           retrain: options["retrain"] != nil)
    #else
    fail(neuralUnavailable)
    #endif

case "speak":
    #if canImport(VoiceML)
    guard positional.count >= 2 else { fail("usage: speak <digits|all>, e.g. speak 7 or speak 2024") }
    runSpeak(positional[1], out: outDir, count: positiveInt("count", default: 1),
             temperature: positiveFloat("temperature", default: 0.8))
    #else
    fail(neuralUnavailable)
    #endif

case "help", "-h", "--help":
    printHelp()

default:
    printHelp()
    fail("unknown command '\(command)'")
}
