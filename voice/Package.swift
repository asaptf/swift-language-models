// swift-tools-version: 5.9
// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Package.swift — Swift Package Manager manifest for Part 5, "Voice".
//
//  Two targets, on purpose:
//
//    VoiceDSP — the signal-processing toolkit: reading and writing WAV files,
//               the short-time Fourier transform, the mel filterbank, and a tiny
//               PNG writer for spectrogram pictures. Pure Swift, Foundation
//               only, no dependencies — it builds and runs anywhere Swift does.
//
//    Voice    — the command-line program (`./run.sh ...`). Today it only needs
//               VoiceDSP. Later chapters add the neural parts (the digit judge,
//               the codec and the token GPT) on top of MLX, like Part 3.
//
//  Build & run from this folder with:
//      swift run -c release Voice selftest
// =============================================================================

import PackageDescription

let package = Package(
    name: "Voice",

    // macOS 14 matches Part 3, which the later chapters build on. On Linux the
    // platforms list is ignored, so the DSP chapters run there too.
    platforms: [
        .macOS(.v14)
    ],

    products: [
        .executable(name: "Voice", targets: ["Voice"])
    ],

    targets: [
        .target(
            name: "VoiceDSP",
            path: "Sources/VoiceDSP"
        ),
        .executableTarget(
            name: "Voice",
            dependencies: ["VoiceDSP"],
            path: "Sources/Voice"
        )
    ]
)
