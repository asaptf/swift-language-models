// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  WAV.swift — sound as a list of numbers, and the file format that stores it.
//
//  A microphone turns air pressure into a voltage. A sound card measures that
//  voltage many thousand times a second and writes each measurement down as a
//  number. That is all digital audio is:
//
//      sample rate  — how many measurements per second (8000 Hz for our digits,
//                     44100 Hz for a CD). By the Nyquist rule, a sample rate of
//                     r can only describe frequencies below r/2. 8 kHz audio
//                     keeps everything up to 4 kHz: enough for speech to be
//                     understood, not enough for it to sound rich.
//      bit depth    — how finely each measurement is rounded. 16 bits gives
//                     65 536 levels; the rounding error is ~1/65 536 of full
//                     scale, far below what we can hear.
//
//  Inside this program every sample is a Float in [-1, 1]. 0 is silence, ±1 is
//  the loudest the format can hold.
//
//  A .wav file is a RIFF container: a 12-byte header, then "chunks", each one a
//  4-letter name, a 4-byte length and the payload. Two chunks matter:
//
//      "fmt "  — how to read the numbers (format code, channels, rate, bits)
//      "data"  — the numbers themselves, little-endian, channels interleaved
//
//  Everything else (artist tags, cue points, ...) we skip by its length. The
//  reader below handles the common variants — 8/16/24/32-bit integer PCM and
//  32-bit float, mono or stereo — and mixes stereo down to mono.
// =============================================================================

import Foundation

/// A mono recording: amplitudes in [-1, 1], `sampleRate` of them per second.
public struct Audio {
    public var samples: [Float]
    public var sampleRate: Int

    public init(samples: [Float], sampleRate: Int) {
        self.samples = samples
        self.sampleRate = sampleRate
    }

    /// Length in seconds.
    public var duration: Double { Double(samples.count) / Double(sampleRate) }

    /// The loudest absolute sample. 1.0 means the recording touches full scale.
    public var peak: Float { samples.reduce(0) { max($0, abs($1)) } }
}

public enum WAVError: Error, CustomStringConvertible {
    case notWAV
    case missingChunk(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .notWAV:                return "not a RIFF/WAVE file"
        case .missingChunk(let name): return "the file has no '\(name)' chunk"
        case .unsupported(let what): return "unsupported WAV encoding: \(what)"
        }
    }
}

// The two numeric format codes we understand. (0xFFFE, "extensible", is a
// wrapper that stores one of these inside a longer fmt chunk.)
private let formatPCM = 1
private let formatFloat = 3
private let formatExtensible = 0xFFFE

/// Read a .wav file into mono Float samples.
public func readWAV(_ url: URL) throws -> Audio {
    let bytes = [UInt8](try Data(contentsOf: url))

    // Little-endian readers: the least significant byte comes first.
    func u16(_ o: Int) -> Int { Int(bytes[o]) | Int(bytes[o + 1]) << 8 }
    func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
    func tag(_ o: Int) -> String { String(decoding: bytes[o..<o + 4], as: UTF8.self) }

    guard bytes.count >= 12, tag(0) == "RIFF", tag(8) == "WAVE" else { throw WAVError.notWAV }

    // Walk the chunk list. Each chunk: name (4) + size (4) + payload (size),
    // padded to an even length.
    var format = 0, channels = 0, rate = 0, bits = 0
    var payload: Range<Int>?
    var pos = 12
    while pos + 8 <= bytes.count {
        let size = u32(pos + 4)
        let body = pos + 8
        let end = min(body + size, bytes.count)   // tolerate a truncated last chunk
        switch tag(pos) {
        case "fmt ":
            // Check the bytes actually present, not just the declared size:
            // a truncated file can promise 16 bytes and hold fewer.
            guard size >= 16, end - body >= 16 else { throw WAVError.unsupported("fmt chunk of \(end - body) bytes") }
            format = u16(body)
            channels = u16(body + 2)
            rate = u32(body + 4)
            bits = u16(body + 14)
            // "Extensible" WAVs keep the real format code in the first two
            // bytes of a sub-format GUID at offset 24.
            if format == formatExtensible && end - body >= 26 { format = u16(body + 24) }
        case "data":
            payload = body..<end
        default:
            break   // LIST, cue, fact, ... — not needed
        }
        pos = body + size + (size & 1)
    }

    guard channels > 0, rate > 0 else { throw WAVError.missingChunk("fmt ") }
    guard let payload else { throw WAVError.missingChunk("data") }

    let isInt = format == formatPCM && [8, 16, 24, 32].contains(bits)
    let isFloat = format == formatFloat && bits == 32
    guard isInt || isFloat else {
        throw WAVError.unsupported("format code \(format), \(bits) bits")
    }

    // Decode one sample that starts at byte offset `o` into [-1, 1].
    func sample(at o: Int) -> Float {
        switch (isFloat, bits) {
        case (true, _):
            return Float(bitPattern: UInt32(u32(o)))
        case (false, 8):
            // 8-bit WAV is the odd one out: unsigned, with silence at 128.
            return (Float(bytes[o]) - 128) / 128
        case (false, 16):
            return Float(Int16(bitPattern: UInt16(u16(o)))) / 32768
        case (false, 24):
            // Put the 3 bytes in the top of a 32-bit word, then shift back down
            // with sign extension.
            let raw = UInt32(bytes[o]) << 8 | UInt32(bytes[o + 1]) << 16 | UInt32(bytes[o + 2]) << 24
            return Float(Int32(bitPattern: raw) >> 8) / 8_388_608
        default:
            return Float(Int32(bitPattern: UInt32(u32(o)))) / 2_147_483_648
        }
    }

    // Samples for all channels are stored side by side ("interleaved"):
    // L R L R ... One group of them is a frame. We average each frame to mono.
    let bytesPerSample = bits / 8
    let frameSize = bytesPerSample * channels
    let frames = payload.count / frameSize
    var mono = [Float](repeating: 0, count: frames)
    for f in 0..<frames {
        let start = payload.lowerBound + f * frameSize
        var sum: Float = 0
        for c in 0..<channels { sum += sample(at: start + c * bytesPerSample) }
        mono[f] = sum / Float(channels)
    }
    return Audio(samples: mono, sampleRate: rate)
}

/// Write mono audio as a standard 16-bit PCM .wav file. Samples outside
/// [-1, 1] are clipped, which is what a real sound card would do too.
public func writeWAV(_ audio: Audio, to url: URL) throws {
    let n = audio.samples.count
    var out = [UInt8]()
    out.reserveCapacity(44 + 2 * n)

    func put16(_ v: Int) { out += [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF)] }
    func put32(_ v: Int) { put16(v & 0xFFFF); put16((v >> 16) & 0xFFFF) }
    func putTag(_ s: String) { out += Array(s.utf8) }

    // RIFF header: total size counts everything after these first 8 bytes.
    putTag("RIFF"); put32(36 + 2 * n); putTag("WAVE")

    // fmt chunk — 16 bytes for plain PCM.
    putTag("fmt "); put32(16)
    put16(formatPCM)                 // format code
    put16(1)                         // channels: mono
    put32(audio.sampleRate)          // samples per second
    put32(audio.sampleRate * 2)      // bytes per second  (rate × 2 bytes)
    put16(2)                         // bytes per frame    (1 channel × 2 bytes)
    put16(16)                        // bits per sample

    // data chunk — each sample rounded to the nearest of 65 536 levels.
    putTag("data"); put32(2 * n)
    for s in audio.samples {
        let clipped = max(-1, min(1, s))
        let level = Int((clipped * 32767).rounded())
        put16(Int(UInt16(bitPattern: Int16(level))))
    }

    try Data(out).write(to: url)
}
