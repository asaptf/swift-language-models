// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Dataset.swift — the Free Spoken Digit Dataset (FSDD).
//
//  FSDD is 3000 short recordings of the digits 0–9 in English: 6 speakers,
//  50 recordings of each digit per speaker, mono, 8 kHz. Small enough to train
//  on a laptop in minutes, real enough that the results mean something.
//
//  Source:  https://github.com/Jakobovski/free-spoken-digit-dataset
//  Licence: Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0).
//  It is downloaded by setup.sh, not stored in this repository.
//
//  Every file is named  <digit>_<speaker>_<index>.wav,  e.g. 7_jackson_32.wav.
//  The dataset's own convention for a fair test: recordings with index 0–4 of
//  every speaker and digit are the TEST set (300 clips), the rest are for
//  training (2700). The same speakers appear in both, so a good test score
//  means "recognises new recordings of known voices", not "any voice".
// =============================================================================

import Foundation

public struct DigitClip {
    public let digit: Int
    public let speaker: String
    public let index: Int
    public let url: URL

    /// FSDD's standard split: indices 0–4 are held out for testing.
    public var isTest: Bool { index < 5 }
}

/// Find and parse every `<digit>_<speaker>_<index>.wav` file in a folder,
/// sorted by digit, speaker, index. Files with other names are ignored.
public func listDigitClips(in folder: URL) throws -> [DigitClip] {
    let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
    var clips = [DigitClip]()
    for name in names where name.hasSuffix(".wav") {
        let parts = name.dropLast(4).split(separator: "_")
        guard parts.count == 3, let digit = Int(parts[0]), (0...9).contains(digit),
              let index = Int(parts[2]) else { continue }
        clips.append(DigitClip(digit: digit, speaker: String(parts[1]), index: index,
                               url: folder.appendingPathComponent(name)))
    }
    return clips.sorted { ($0.digit, $0.speaker, $0.index) < ($1.digit, $1.speaker, $1.index) }
}

/// A recording fitted to `clipLength` samples (see Clip.swift), with its label.
public struct LabelledClip {
    public let digit: Int
    public let speaker: String
    public let index: Int
    public let samples: [Float]
}

/// Read every recording in `folder`, fit it, and split it the FSDD way.
/// Throws if a file is not at the 8 kHz the models expect.
public func loadDigitDataset(in folder: URL) throws -> (train: [LabelledClip], test: [LabelledClip]) {
    var train = [LabelledClip](), test = [LabelledClip]()
    for clip in try listDigitClips(in: folder) {
        let audio = try readWAV(clip.url)
        guard audio.sampleRate == modelSampleRate else {
            throw WAVError.unsupported("\(clip.url.lastPathComponent) is \(audio.sampleRate) Hz, expected \(modelSampleRate)")
        }
        let fitted = LabelledClip(digit: clip.digit, speaker: clip.speaker, index: clip.index,
                                  samples: fitClip(audio.samples))
        if clip.isTest { test.append(fitted) } else { train.append(fitted) }
    }
    return (train, test)
}
