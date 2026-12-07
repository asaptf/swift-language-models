// swift-tools-version: 5.9
// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Package.swift — Swift Package Manager manifest for Part 5, "Voice".
//
//  Three targets, on purpose:
//
//    VoiceDSP — the signal-processing toolkit: reading and writing WAV files,
//               the short-time Fourier transform, the mel filterbank, fitting
//               clips to one length, and a tiny PNG writer. Pure Swift,
//               Foundation only — it builds and runs anywhere Swift does.
//
//    VoiceML  — the neural parts (the digit judge now; the codec and the token
//               GPT later), built on MLX like Part 3. MLX runs on Apple's Metal
//               GPU, so this target exists only when building on an
//               Apple-Silicon Mac.
//
//    Voice    — the command-line program (`./run.sh ...`). Elsewhere (Linux, an
//               Intel Mac) it is built without VoiceML: the DSP chapters work,
//               and the neural commands say that they need an Apple-Silicon Mac.
//
//  A manifest is ordinary Swift, so the `#if` below is evaluated on the
//  machine that builds the package. With MLX, building needs Swift 6.0+ (the
//  MLX package requires it); without, Swift 5.9 is enough.
//
//  Build & run from this folder with:
//      swift run -c release Voice selftest
// =============================================================================

import PackageDescription

var dependencies: [Package.Dependency] = []
var targets: [Target] = [
    .target(name: "VoiceDSP", path: "Sources/VoiceDSP")
]
var programDependencies: [Target.Dependency] = ["VoiceDSP"]

#if os(macOS) && arch(arm64)
// mlx-swift — Swift bindings for MLX, Apple's array and automatic
// differentiation framework. Same pin as Part 3 (see Package.resolved).
dependencies.append(.package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.4"))
targets.append(
    .target(
        name: "VoiceML",
        dependencies: [
            "VoiceDSP",
            .product(name: "MLX", package: "mlx-swift"),            // arrays and ops
            .product(name: "MLXNN", package: "mlx-swift"),          // layers: Conv1d, Linear, ...
            .product(name: "MLXOptimizers", package: "mlx-swift"),  // AdamW
            .product(name: "MLXRandom", package: "mlx-swift")       // shuffling, noise
        ],
        path: "Sources/VoiceML"
    )
)
programDependencies.append("VoiceML")
#endif

targets.append(
    .executableTarget(name: "Voice", dependencies: programDependencies, path: "Sources/Voice")
)

let package = Package(
    name: "Voice",
    // macOS 14 matches Part 3. On Linux the platforms list is ignored.
    platforms: [.macOS(.v14)],
    products: [.executable(name: "Voice", targets: ["Voice"])],
    dependencies: dependencies,
    targets: targets
)
