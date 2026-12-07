// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Picture.swift — draw a spectrogram, as a PNG file and as terminal text.
//
//  Nothing here is about sound; it is the plumbing that lets you SEE the numbers
//  from Spectrum.swift and Mel.swift. Skip it on a first read.
//
//  Colour: each value is mapped to [0, 1] relative to the loudest value
//  (everything more than `range` below the peak is drawn black), then through a
//  dark-purple → orange → pale-yellow ramp, the usual look of spectrograms.
//
//  The PNG writer is deliberately tiny. PNG normally compresses pixels with
//  zlib, but zlib also allows "stored" blocks — data copied verbatim — so a
//  valid PNG needs only: a signature, an IHDR chunk with the size, IDAT chunks
//  with the (uncompressed) pixel rows, and an IEND chunk. Each chunk carries a
//  CRC-32 checksum, and the zlib stream ends with an Adler-32 checksum. The
//  files are larger than they could be, but every image viewer opens them and
//  it needs no library at all.
// =============================================================================

import Foundation

/// An 8-bit RGB image, rows top to bottom.
public struct RGBImage {
    public let width: Int
    public let height: Int
    public var pixels: [UInt8]   // width · height · 3

    public init(width: Int, height: Int) {
        self.width = width
        self.height = height
        self.pixels = [UInt8](repeating: 0, count: width * height * 3)
    }

    public mutating func set(_ x: Int, _ y: Int, _ rgb: (UInt8, UInt8, UInt8)) {
        let i = (y * width + x) * 3
        pixels[i] = rgb.0; pixels[i + 1] = rgb.1; pixels[i + 2] = rgb.2
    }
}

// MARK: - Colour

/// Five colour stops of a perceptually even "magma"-style ramp.
private let ramp: [(Double, Double, Double)] = [
    (0, 0, 4), (81, 18, 124), (183, 55, 121), (252, 137, 97), (252, 253, 191)
]

/// Map t ∈ [0, 1] to a colour by linear interpolation between the stops.
public func rampColour(_ t: Double) -> (UInt8, UInt8, UInt8) {
    let x = max(0, min(1, t)) * Double(ramp.count - 1)
    let i = min(Int(x), ramp.count - 2)
    let f = x - Double(i)
    func mix(_ a: Double, _ b: Double) -> UInt8 { UInt8((a + (b - a) * f).rounded()) }
    return (mix(ramp[i].0, ramp[i + 1].0), mix(ramp[i].1, ramp[i + 1].1), mix(ramp[i].2, ramp[i + 1].2))
}

/// Scale every value into [0, 1]: the peak becomes 1; the bottom becomes 0.
/// The bottom is `range` below the peak, or the quietest value if that is
/// higher (so the log floor, i.e. silence, is always drawn as black).
/// For natural-log power, a range of 13.8 is 60 dB.
private func normalise(_ values: [Float], range: Float) -> [Double] {
    let top = values.max() ?? 0
    let bottom = max(top - range, values.min() ?? 0)
    let span = max(top - bottom, 1e-6)
    return values.map { Double(max(0, ($0 - bottom) / span)) }
}

/// Render a (log-valued) spectrogram: time to the right, low frequencies at the
/// bottom. Each cell becomes a `cellWidth` × `cellHeight` block of pixels.
public func spectrogramImage(_ spec: Spectrogram, range: Float,
                             cellWidth: Int, cellHeight: Int) -> RGBImage {
    let level = normalise(spec.values, range: range)
    var img = RGBImage(width: spec.frames * cellWidth, height: spec.bands * cellHeight)
    for f in 0..<spec.frames {
        for b in 0..<spec.bands {
            let colour = rampColour(level[f * spec.bands + b])
            let y0 = (spec.bands - 1 - b) * cellHeight   // flip: band 0 at the bottom
            for dy in 0..<cellHeight {
                for dx in 0..<cellWidth { img.set(f * cellWidth + dx, y0 + dy, colour) }
            }
        }
    }
    return img
}

// MARK: - Terminal preview

/// A quick look in the terminal: one character per cell, louder → denser.
/// Neighbouring frames and bands are averaged so the picture fits in
/// `maxColumns` × `maxRows` characters.
public func spectrogramText(_ spec: Spectrogram, range: Float,
                            maxColumns: Int = 72, maxRows: Int = 20) -> String {
    let shades = Array(" .:-=+*#%@")
    let level = normalise(spec.values, range: range)
    let fStep = max(1, Int((Double(spec.frames) / Double(maxColumns)).rounded(.up)))
    let bStep = max(1, Int((Double(spec.bands) / Double(maxRows)).rounded(.up)))
    let columns = (spec.frames + fStep - 1) / fStep
    let rows = (spec.bands + bStep - 1) / bStep

    var lines = [String]()
    for r in stride(from: rows - 1, through: 0, by: -1) {
        let bands = (r * bStep)..<min((r + 1) * bStep, spec.bands)
        var row = ""
        for c in 0..<columns {
            let frames = (c * fStep)..<min((c + 1) * fStep, spec.frames)
            var sum = 0.0
            for f in frames { for b in bands { sum += level[f * spec.bands + b] } }
            let mean = sum / Double(frames.count * bands.count)
            row.append(shades[min(shades.count - 1, Int(mean * Double(shades.count)))])
        }
        // Label every 4th row with the centre frequency of its lowest band.
        let label = r % 4 == 0 ? String(format: "%5.0f Hz │", spec.bandHz[bands.lowerBound]) : "         │"
        lines.append(label + row)
    }
    // The axis runs from the start of the first frame to the start of the last.
    let seconds = Double(spec.frames - 1) * spec.secondsPerFrame
    lines.append("         └" + String(repeating: "─", count: columns))
    lines.append("          0 s" + String(repeating: " ", count: max(1, columns - 10))
                 + String(format: "%.2f s", seconds))
    return lines.joined(separator: "\n")
}

// MARK: - PNG

/// CRC-32 (the one used by PNG, zip and Ethernet), table-driven.
private let crcTable: [UInt32] = (0..<256).map { n -> UInt32 in
    var c = UInt32(n)
    for _ in 0..<8 { c = (c & 1) != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
    return c
}

private func crc32(_ bytes: [UInt8]) -> UInt32 {
    var c: UInt32 = 0xFFFF_FFFF
    for b in bytes { c = crcTable[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) }
    return c ^ 0xFFFF_FFFF
}

/// Adler-32, the checksum at the end of every zlib stream.
private func adler32(_ bytes: [UInt8]) -> UInt32 {
    var a: UInt32 = 1, b: UInt32 = 0
    for x in bytes { a = (a + UInt32(x)) % 65521; b = (b + a) % 65521 }
    return b << 16 | a
}

private func bigEndian32(_ v: UInt32) -> [UInt8] {
    [UInt8(v >> 24), UInt8((v >> 16) & 0xFF), UInt8((v >> 8) & 0xFF), UInt8(v & 0xFF)]
}

extension RGBImage {
    /// Encode as PNG (8-bit RGB, no interlace, zlib "stored" blocks).
    public func pngData() -> Data {
        // Raw scanlines: each row starts with filter type 0 ("none").
        var raw = [UInt8]()
        raw.reserveCapacity(height * (1 + width * 3))
        for y in 0..<height {
            raw.append(0)
            raw += pixels[(y * width * 3)..<((y + 1) * width * 3)]
        }

        // zlib stream: 2-byte header, stored blocks of ≤ 65 535 bytes, Adler-32.
        var z: [UInt8] = [0x78, 0x01]
        var offset = 0
        repeat {
            let len = min(65_535, raw.count - offset)
            let last: UInt8 = offset + len == raw.count ? 1 : 0
            z += [last, UInt8(len & 0xFF), UInt8(len >> 8),
                  UInt8(~len & 0xFF), UInt8((~len >> 8) & 0xFF)]
            z += raw[offset..<offset + len]
            offset += len
        } while offset < raw.count
        z += bigEndian32(adler32(raw))

        func chunk(_ type: String, _ body: [UInt8]) -> [UInt8] {
            let typed = Array(type.utf8) + body
            return bigEndian32(UInt32(body.count)) + typed + bigEndian32(crc32(typed))
        }
        var png: [UInt8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
        png += chunk("IHDR", bigEndian32(UInt32(width)) + bigEndian32(UInt32(height))
                             + [8, 2, 0, 0, 0])   // 8 bits, RGB, deflate, no filter, no interlace
        png += chunk("IDAT", z)
        png += chunk("IEND", [])
        return Data(png)
    }
}
