// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  SelfTest.swift — checks with answers we can work out on paper.
//
//  Each check feeds the toolkit a signal whose correct output follows from the
//  maths in the file headers, and compares. They need no dataset and no GPU,
//  so they run in CI on every push (see ../../../test.sh).
// =============================================================================

import Foundation

public struct Check {
    public let name: String
    public let passed: Bool
    public let detail: String
}

public func runSelfTest() -> [Check] {
    var checks = [Check]()
    func check(_ name: String, _ passed: Bool, _ detail: String) {
        checks.append(Check(name: name, passed: passed, detail: detail))
    }

    let sr = 8000, n = 256

    // 1. A WAV round trip loses only the 16-bit rounding: at most half a step
    //    (0.5/32768), plus the 32767-vs-32768 scale difference (1/32768).
    do {
        let tone = synthesize(.chord, seconds: 0.25, sampleRate: sr)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("voice-selftest-\(ProcessInfo.processInfo.processIdentifier).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        try writeWAV(tone, to: url)
        let back = try readWAV(url)
        let err = zip(tone.samples, back.samples).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        check("WAV round trip",
              back.sampleRate == sr && back.samples.count == tone.samples.count && err <= 1.5 / 32768,
              String(format: "%d samples, worst error %.1e (limit %.1e)", back.samples.count, err, 1.5 / 32768))
    } catch {
        check("WAV round trip", false, "\(error)")
    }

    // 2. A 1000 Hz sine peaks in bin 1000 / (8000/256) = 32, and with a Hann
    //    window its power there is (A·n/4)²: amplitude A = 0.5 → 32² = 1024.
    do {
        let a: Float = 0.5
        let frame = (0..<n).map { a * Float(sin(2 * Double.pi * 1000 * Double($0) / Double(sr))) }
        let p = DFT(n: n).power(frame[...])
        let peak = p.indices.max { p[$0] < p[$1] }!
        let expected = pow(a * Float(n) / 4, 2)
        check("sine lands in the right bin",
              peak == 32 && abs(p[32] - expected) / expected < 0.01,
              String(format: "peak bin %d (expected 32), power %.1f (expected %.1f)", peak, p[peak], expected))
    }

    // 3. Two tones give two separate peaks: 500 Hz → bin 16, 2000 Hz → bin 64.
    do {
        let frame = (0..<n).map { t -> Float in
            let x = Double(t) / Double(sr)
            return Float(sin(2 * .pi * 500 * x) + sin(2 * .pi * 2000 * x))
        }
        let p = DFT(n: n).power(frame[...])
        let top2 = p.indices.sorted { p[$0] > p[$1] }.prefix(2).sorted()
        check("two tones stay apart", top2 == [16, 64], "strongest bins \(top2) (expected [16, 64])")
    }

    // 4. Neighbouring mel triangles add up to 1 between the first and last
    //    centre, and every one of the 40 filters covers at least one bin.
    do {
        let bank = MelFilterbank(mels: 40, n: n, sampleRate: sr)
        var worst = 0.0
        for b in 0..<bank.bins {
            let f = Double(b) * Double(sr) / Double(n)
            guard f >= bank.centreHz.first!, f <= bank.centreHz.last! else { continue }
            let sum = (0..<bank.mels).reduce(0.0) { $0 + Double(bank.weights[b * bank.mels + $1]) }
            worst = max(worst, abs(sum - 1))
        }
        let empty = (0..<bank.mels).filter { m in (0..<bank.bins).allSatisfy { bank.weights[$0 * bank.mels + m] == 0 } }
        check("mel filters tile the spectrum", worst < 1e-5 && empty.isEmpty,
              String(format: "largest gap from 1: %.1e, empty filters: %d", worst, empty.count))
    }

    // 5. Silence sits exactly on the floor: log(0 + 0.01) everywhere.
    do {
        let silence = Audio(samples: [Float](repeating: 0, count: sr / 2), sampleRate: sr)
        let mel = logMelSpectrogram(silence)
        let expected = log(logFloor)
        let off = mel.values.reduce(Float(0)) { max($0, abs($1 - expected)) }
        check("silence sits on the floor", off < 1e-6 && mel.bands == 40,
              String(format: "%d×%d values, all %.3f (expected %.3f)", mel.frames, mel.bands, mel.values[0], expected))
    }

    // 6. A rising chirp makes the loudest mel band climb over time.
    do {
        let mel = logMelSpectrogram(synthesize(.chirp, seconds: 1, sampleRate: sr))
        let loudest = (0..<mel.frames).map { f in (0..<mel.bands).max { mel[f, $0] < mel[f, $1] }! }
        let q = mel.frames / 4
        let rising = loudest[q] < loudest[2 * q] && loudest[2 * q] < loudest[3 * q]
        check("a chirp climbs", rising,
              "loudest band at 1/4, 1/2, 3/4 of the clip: \(loudest[q]), \(loudest[2 * q]), \(loudest[3 * q])")
    }

    // 7. fitClip centres a short clip in silence, finds the loud part of a
    //    long one, and scales the peak to 0.9.
    do {
        let short = fitClip([Float](repeating: 0.1, count: 1000))
        let firstSound = short.firstIndex { $0 != 0 }!
        var long = [Float](repeating: 0.001, count: 20_000)
        for i in 12_000..<13_000 { long[i] = 0.5 }               // a burst well past the start
        let fitted = fitClip(long)
        let burst = fitted.firstIndex { abs($0) > 0.5 }!
        let ok = short.count == clipLength && firstSound == (clipLength - 1000) / 2
            && abs(short.max()! - 0.9) < 1e-6 && fitted.count == clipLength && burst > 0
            && abs(fitted.max()! - 0.9) < 1e-6
        check("clips fitted to \(clipLength) samples", ok,
              "short clip starts at \(firstSound) (expected \((clipLength - 1000) / 2)), long clip keeps the burst at \(burst)")
    }

    // 8. The PNG encoder writes the right signature and size.
    do {
        var img = RGBImage(width: 3, height: 2)
        img.set(0, 0, (255, 0, 0))
        let png = [UInt8](img.pngData())
        let w = Int(png[16]) << 24 | Int(png[17]) << 16 | Int(png[18]) << 8 | Int(png[19])
        let h = Int(png[20]) << 24 | Int(png[21]) << 16 | Int(png[22]) << 8 | Int(png[23])
        check("PNG header", png.prefix(4) == [0x89, 0x50, 0x4E, 0x47] && w == 3 && h == 2,
              "\(png.count) bytes, \(w)×\(h)")
    }

    return checks
}
