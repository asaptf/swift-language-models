// SPDX-License-Identifier: Apache-2.0
//
// Corpus.swift — turning a folder of plain-text files into retrieval "chunks".
//
// RAG ("Retrieval-Augmented Generation") works on small passages, not whole
// documents. So the very first stage of the pipeline is to:
//
//   1. read every *.txt file under the corpus directory,
//   2. normalize whitespace so the text is compact and tokenizes cleanly,
//   3. slice each document into overlapping fixed-size windows ("chunks").
//
// A chunk is the atomic unit that the BM25 index ranks and that we later splice
// into the model prompt. Each chunk remembers where it came from (its source
// file and character offset) so the final answer can cite its sources.

import Foundation

/// One retrievable passage of text plus the metadata needed to cite it.
///
/// `Codable` so the whole set of chunks can be cached inside index.json and
/// reloaded without re-reading the corpus.
struct DocumentChunk: Codable {
    /// Relative path of the source file (e.g. "honey_bees.txt"). Shown to the
    /// user as the citation and used by a human to find the original passage.
    var source: String

    /// Character offset of this chunk within the (whitespace-normalized) source
    /// document. Two chunks from the same file are ordered by this value.
    var position: Int

    /// The chunk's text, already whitespace-normalized and trimmed.
    var text: String
}

/// Stateless helpers for loading and chunking a corpus. Grouped in an `enum`
/// (which can't be instantiated) purely as a namespace.
enum Corpus {

    // MARK: - Public API

    /// Read and chunk every `*.txt` document under `dir`.
    ///
    /// - Returns: all chunks from all files, in a deterministic order (files
    ///   sorted by path, chunks in document order). Determinism matters because
    ///   chunk indices are used as identifiers inside the BM25 index.
    static func loadChunks(dir: String, chunkSize: Int, overlap: Int) throws -> [DocumentChunk] {
        let files = try textFiles(in: dir)
        var all: [DocumentChunk] = []
        for url in files {
            // Read the raw bytes and decode as UTF-8. Decoding is tolerant:
            // invalid byte sequences are replaced rather than throwing, so one
            // odd file can't sink the whole run.
            let raw: String
            if let s = try? String(contentsOf: url, encoding: .utf8) {
                raw = s
            } else {
                let data = try Data(contentsOf: url)
                raw = String(decoding: data, as: UTF8.self)
            }

            let normalized = normalizeWhitespace(raw)
            // Use the path relative to the corpus dir as the citation label.
            let label = relativeLabel(of: url, under: dir)
            all.append(contentsOf: chunk(normalized, source: label,
                                         size: chunkSize, overlap: overlap))
        }
        return all
    }

    /// A cheap fingerprint of the corpus used to decide whether a cached index
    /// is still valid. It hashes each file's relative path, byte size, and
    /// modification time. If you add, remove, or edit a file, the fingerprint
    /// changes and the index is rebuilt.
    ///
    /// This is a heuristic: in the rare case where an edit preserves both size
    /// and mtime, the change would go unnoticed. A full content hash would be
    /// more robust at the cost of reading every byte twice; for a teaching demo
    /// the metadata fingerprint is the right trade-off. (Delete index.json to
    /// force a rebuild at any time.)
    static func signature(dir: String) -> String {
        let files = (try? textFiles(in: dir)) ?? []
        // FNV-1a, a tiny, fast, dependency-free non-cryptographic hash. We only
        // need it to change reliably when the corpus changes, not to be secure.
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        func mix(_ s: String) {
            for byte in s.utf8 {
                hash ^= UInt64(byte)
                hash = hash &* 0x0000_0100_0000_01b3
            }
        }
        let fm = FileManager.default
        for url in files {
            let label = relativeLabel(of: url, under: dir)
            let attrs = try? fm.attributesOfItem(atPath: url.path)
            let size = (attrs?[.size] as? Int) ?? -1
            let mtime = (attrs?[.modificationDate] as? Date)?
                .timeIntervalSince1970 ?? -1
            mix("\(label)|\(size)|\(Int(mtime))\n")
        }
        // Render as fixed-width hex so it is stable and easy to eyeball.
        return String(format: "%016llx", hash)
    }

    // MARK: - Internals

    /// Collect every `*.txt` file under `dir` (recursively), sorted by path.
    private static func textFiles(in dir: String) throws -> [URL] {
        let fm = FileManager.default
        let root = URL(fileURLWithPath: dir, isDirectory: true)

        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: dir, isDirectory: &isDir), isDir.boolValue else {
            throw RAGError.corpusMissing(dir)
        }

        // A deep enumerator walks subdirectories too, so you can organize the
        // corpus into folders if you like.
        guard let enumerator = fm.enumerator(at: root,
                                             includingPropertiesForKeys: nil) else {
            return []
        }
        var result: [URL] = []
        for case let url as URL in enumerator
        where url.pathExtension.lowercased() == "txt" {
            result.append(url)
        }
        // Sort by path for a stable, reproducible chunk ordering.
        return result.sorted { $0.path < $1.path }
    }

    /// The file's path relative to the corpus root (used as the citation label).
    private static func relativeLabel(of url: URL, under dir: String) -> String {
        let rootPath = URL(fileURLWithPath: dir, isDirectory: true).path
        let full = url.path
        if full.hasPrefix(rootPath) {
            var rel = String(full.dropFirst(rootPath.count))
            while rel.hasPrefix("/") { rel.removeFirst() }
            return rel.isEmpty ? url.lastPathComponent : rel
        }
        return url.lastPathComponent
    }

    /// Collapse every run of whitespace (spaces, tabs, newlines) into a single
    /// space and trim the ends. This keeps chunks compact, makes character
    /// offsets meaningful, and avoids feeding the model long stretches of blank
    /// lines that would waste its tiny context window.
    static func normalizeWhitespace(_ text: String) -> String {
        return text.split(whereSeparator: { $0.isWhitespace })
                   .joined(separator: " ")
    }

    /// Slice `text` into overlapping windows of (up to) `size` characters, where
    /// consecutive windows share `overlap` characters.
    ///
    /// Example with size=800, overlap=150: windows start at 0, 650, 1300, ...
    /// (step = size - overlap = 650). The overlap means a sentence sitting on a
    /// boundary still appears whole inside one of the two neighbouring chunks.
    ///
    /// We chunk over `Character`s (grapheme clusters) so multi-byte text isn't
    /// split in the middle of a character. The cut is otherwise "blind" (it does
    /// not snap to word boundaries); snapping to the nearest space would be a
    /// nice refinement, and the overlap already compensates for blind cuts.
    static func chunk(_ text: String, source: String, size: Int, overlap: Int) -> [DocumentChunk] {
        let chars = Array(text)
        let n = chars.count
        if n == 0 { return [] }

        // Guard against a non-advancing window if overlap >= size.
        let step = max(1, size - overlap)

        var chunks: [DocumentChunk] = []
        var start = 0
        while true {
            let end = min(start + size, n)
            let piece = String(chars[start..<end])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !piece.isEmpty {
                chunks.append(DocumentChunk(source: source, position: start, text: piece))
            }
            // Stop once this window reached the end of the document.
            if end >= n { break }
            start += step
        }
        return chunks
    }
}
