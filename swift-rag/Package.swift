// swift-tools-version:5.9
// SPDX-License-Identifier: Apache-2.0
//
// SwiftPM manifest for the educational RAG demo.
//
// We deliberately keep this to ONE executable target, with no external package
// dependencies, so the whole project is self-contained and builds identically
// on macOS and Linux with nothing but a Swift toolchain. The local LLM engine
// (Sources/rag/vendor/llama2.swift) is vendored straight into the same target,
// which is why our code can call its `internal` types directly.
//
// Tools version 5.9 keeps us in the Swift 5 language mode on purpose: the
// vendored engine traffics heavily in `Unsafe*Pointer` and global functions
// that would otherwise trip Swift 6's strict-concurrency / Sendable checks.

import PackageDescription

let package = Package(
    name: "swift-rag",
    targets: [
        // A single executable. `swift run rag <subcommand>` drives everything.
        .executableTarget(
            name: "rag",
            path: "Sources/rag"
        )
    ]
)
