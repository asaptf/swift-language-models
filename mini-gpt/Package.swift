// swift-tools-version: 5.9
// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Package.swift — Swift Package Manager manifest for the MiniGPT project.
//
//  This file tells SwiftPM:
//    1. The minimum Swift tools version we need (5.9).
//    2. Which platforms we support. MLX runs on Apple's Metal GPU, so this
//       project is Apple-Silicon only and we require a recent macOS.
//    3. Our single dependency: mlx-swift (the Swift bindings for MLX, Apple's
//       array/automatic-differentiation framework for Apple Silicon).
//    4. One executable target, "MiniGPT", that links the MLX libraries.
//
//  Build & run from the package root with:
//      swift run -c release MiniGPT
//  (Release mode matters a lot for ML throughput — see the README.)
// =============================================================================

import PackageDescription

let package = Package(
    name: "MiniGPT",

    // MLX requires Metal, which means a reasonably recent macOS on Apple
    // Silicon. macOS 14 (Sonoma) is a safe, widely available baseline.
    platforms: [
        .macOS(.v14)
    ],

    // The product is a command-line executable you launch with `swift run`.
    products: [
        .executable(name: "MiniGPT", targets: ["MiniGPT"])
    ],

    dependencies: [
        // mlx-swift bundles several libraries in one package. We pin to a
        // recent release. `from:` allows compatible newer patch/minor versions.
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.4")
    ],

    targets: [
        .executableTarget(
            name: "MiniGPT",
            dependencies: [
                // MLX           — core MLXArray type and array operations.
                .product(name: "MLX", package: "mlx-swift"),
                // MLXNN         — neural-network layers (Linear, Embedding, ...).
                .product(name: "MLXNN", package: "mlx-swift"),
                // MLXOptimizers — optimizers such as AdamW.
                .product(name: "MLXOptimizers", package: "mlx-swift"),
                // MLXRandom     — random number generation (batches, sampling).
                .product(name: "MLXRandom", package: "mlx-swift")
            ],
            path: "Sources/MiniGPT"
        )
    ]
)
