// swift-tools-version:5.7
// SPDX-License-Identifier: Apache-2.0
//
// =============================================================================
//  Package.swift — Swift Package Manager (SwiftPM) manifest for "NeuralChar".
// =============================================================================
//
//  WHAT THIS PROJECT IS
//  --------------------
//  An educational, from-scratch demonstration of *how neural-network training
//  works on the inside*. We first build a tiny reverse-mode automatic
//  differentiation engine (an "autograd", in the style of Andrej Karpathy's
//  micrograd), then we use it to train a character-level language model.
//
//  WHAT THIS FILE DOES
//  -------------------
//  The manifest tells SwiftPM how to build the project. We declare a single
//  *executable* target so the whole thing compiles and launches with one
//  command run from inside this `neural-char/` folder:
//
//      swift run                       # uses the built-in sample text
//      swift run NeuralChar input.txt  # trains on your own UTF-8 text file
//
//  Tip: scalar autograd is slow by nature (one heap object per arithmetic
//  operation), so for the full experience build in release mode:
//
//      swift run -c release NeuralChar
//
//  DESIGN CONSTRAINTS (intentional)
//  --------------------------------
//    * NO external dependencies. Everything is built on the Swift standard
//      library plus Foundation. Foundation is used only for the C math
//      functions (`exp`, `log`, `tanh`, `pow`) and for reading a text file.
//    * Cross-platform: builds and runs on both Linux and macOS. There is no
//      Apple-specific code (no Accelerate, no Metal, no MLX, no Combine).
//    * `swift-tools-version:5.7` is an old, widely-available baseline so the
//      package builds with essentially any modern Swift toolchain.

import PackageDescription

let package = Package(
    name: "NeuralChar",
    targets: [
        // An executable target compiles every `.swift` file found under
        // `Sources/NeuralChar` into one runnable program. The file that
        // contains top-level statements (here: `main.swift`) automatically
        // becomes the program's entry point.
        .executableTarget(
            name: "NeuralChar",
            path: "Sources/NeuralChar"
        )
    ]
)
