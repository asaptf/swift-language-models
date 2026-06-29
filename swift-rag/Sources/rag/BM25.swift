// SPDX-License-Identifier: Apache-2.0
//
// BM25.swift — the lexical search "engine". This is what the task calls
// "creating the model": building an inverted index over the corpus chunks and
// ranking them for a query with the classic BM25 formula. It is pure Swift,
// needs no embedding model, and is fully deterministic.
//
// WHY BM25 (and not vector embeddings)?
//   BM25 is the long-standing baseline for keyword search. It scores a chunk
//   for a query using three simple statistics:
//     * term frequency (tf)   — how often a query word appears in the chunk;
//     * document frequency (df) — in how many chunks the word appears at all
//       (rare words are more informative → higher weight, via IDF);
//     * document length        — longer chunks are penalized so they don't win
//       just by containing more words.
//   It is cheap, transparent, and surprisingly strong — and crucially it does
//   not depend on the quality of a tiny language model, so retrieval stays good
//   even though our generator is small.
//
// THE INVERTED INDEX
//   An inverted index maps each term -> the list of chunks that contain it (a
//   "postings list"), together with the term frequency in each. That is exactly
//   the data BM25 needs, and it lets a query touch only the chunks that share a
//   word with it instead of scanning everything.

import Foundation

// MARK: - Stored index

/// One entry in a term's postings list: "this term occurs `tf` times in the
/// chunk at index `chunk`".
struct Posting: Codable {
    var chunk: Int   // index into InvertedIndex.chunks
    var tf: Int      // term frequency within that chunk
}

/// A scored search result handed back to the caller.
struct SearchHit {
    var chunkIndex: Int
    var score: Double
    var chunk: DocumentChunk
}

/// The full inverted index plus everything BM25 needs, all `Codable` so it can
/// be cached to index.json and reloaded instead of rebuilt.
struct InvertedIndex: Codable {

    // -- Provenance / cache-validation metadata --

    /// Fingerprint of the corpus this index was built from (see Corpus.signature).
    var signature: String
    /// The chunking parameters in force when this index was built. If the user
    /// changes them, the cached index is considered stale.
    var chunkSize: Int
    var overlap: Int

    // -- The data itself --

    /// All chunks, in the order they were indexed. A chunk's position in this
    /// array IS its identifier inside the postings lists.
    var chunks: [DocumentChunk]
    /// Length (in analyzed tokens) of each chunk, parallel to `chunks`.
    var docLengths: [Int]
    /// Mean chunk length, precomputed for the BM25 length-normalization term.
    var avgDocLength: Double
    /// term -> postings list. This is the inverted index proper.
    var postings: [String: [Posting]]

    /// Number of distinct terms — handy for the "index built" report.
    var vocabularySize: Int { postings.count }
    /// Number of indexed chunks (BM25's "N", the collection size).
    var documentCount: Int { chunks.count }

    // MARK: - Building

    /// Build an index from already-chunked documents. This is the O(total
    /// tokens) pass that produces the inverted index and the length statistics.
    static func build(chunks: [DocumentChunk], signature: String,
                      chunkSize: Int, overlap: Int) -> InvertedIndex {
        var postings: [String: [Posting]] = [:]
        var docLengths: [Int] = []
        docLengths.reserveCapacity(chunks.count)

        for (i, chunk) in chunks.enumerated() {
            let terms = analyze(chunk.text)
            docLengths.append(terms.count)

            // Count how many times each term occurs in THIS chunk.
            var tf: [String: Int] = [:]
            for t in terms { tf[t, default: 0] += 1 }

            // Append one posting per distinct term to that term's list.
            for (term, count) in tf {
                postings[term, default: []].append(Posting(chunk: i, tf: count))
            }
        }

        let totalLen = docLengths.reduce(0, +)
        let avg = chunks.isEmpty ? 0 : Double(totalLen) / Double(chunks.count)

        return InvertedIndex(signature: signature, chunkSize: chunkSize,
                             overlap: overlap, chunks: chunks,
                             docLengths: docLengths, avgDocLength: avg,
                             postings: postings)
    }

    // MARK: - Searching

    /// Rank chunks for `query` and return the top `k` by BM25 score.
    ///
    /// - Parameters:
    ///   - k1: term-frequency saturation (higher = repeats matter longer).
    ///   - b:  length normalization strength in [0, 1].
    func search(_ query: String, k: Int, k1: Double, b: Double) -> [SearchHit] {
        let n = chunks.count
        if n == 0 { return [] }

        // We sum BM25 contributions over the DISTINCT query terms. Using a set
        // avoids double-counting a word the user happened to type twice.
        let queryTerms = Set(Self.analyze(query))
        if queryTerms.isEmpty { return [] }

        // Accumulate a score per chunk. Most chunks stay at 0 and are skipped.
        var scores = [Double](repeating: 0, count: n)

        let N = Double(n)
        for term in queryTerms {
            guard let list = postings[term] else { continue }   // unknown word
            let df = Double(list.count)

            // IDF (Robertson/Spärck-Jones form with +1 so it stays non-negative
            // even for very common terms): ln(1 + (N - df + 0.5)/(df + 0.5)).
            let idf = log(1.0 + (N - df + 0.5) / (df + 0.5))

            for posting in list {
                let tf = Double(posting.tf)
                let dl = Double(docLengths[posting.chunk])
                // BM25 tf component with length normalization.
                let denom = tf + k1 * (1.0 - b + b * (dl / max(avgDocLength, 1e-9)))
                scores[posting.chunk] += idf * (tf * (k1 + 1.0)) / denom
            }
        }

        // Collect the chunks that matched at least one term, rank, and trim.
        var hits: [SearchHit] = []
        for i in 0..<n where scores[i] > 0 {
            hits.append(SearchHit(chunkIndex: i, score: scores[i], chunk: chunks[i]))
        }
        // Sort by score descending; break ties by chunk index for determinism.
        hits.sort { $0.score != $1.score ? $0.score > $1.score
                                         : $0.chunkIndex < $1.chunkIndex }
        if hits.count > k { hits.removeLast(hits.count - k) }
        return hits
    }

    // MARK: - Persistence

    /// Write the index to `path` as JSON. Sorted keys make the file stable
    /// across runs (nice for diffing / debugging).
    func save(to path: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(self)
        try data.write(to: URL(fileURLWithPath: path))
    }

    /// Load a previously saved index, or return nil if the file is absent or
    /// unreadable (in which case the caller rebuilds from scratch).
    static func load(from path: String) -> InvertedIndex? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else {
            return nil
        }
        return try? JSONDecoder().decode(InvertedIndex.self, from: data)
    }

    // MARK: - Text analysis (the retrieval tokenizer)
    //
    // IMPORTANT: this is NOT the Llama BPE tokenizer. Retrieval uses its own,
    // much simpler "analyzer": lowercase the text, split it into runs of
    // letters/digits, drop very short tokens and common stopwords. Search and
    // generation tokenizing the text differently is normal and expected.

    /// Lowercase, split on non-alphanumeric boundaries, drop 1-char tokens and
    /// stopwords. Returns the term list (with repeats — callers count them).
    static func analyze(_ text: String) -> [String] {
        var terms: [String] = []
        var current = ""
        current.reserveCapacity(24)

        // Iterate over Characters so Unicode letters (accents, etc.) are kept.
        for ch in text.lowercased() {
            if ch.isLetter || ch.isNumber {
                current.append(ch)
            } else if !current.isEmpty {
                emit(&current, into: &terms)
            }
        }
        if !current.isEmpty { emit(&current, into: &terms) }
        return terms
    }

    /// Helper: filter and append the accumulated token, then reset it.
    private static func emit(_ token: inout String, into terms: inout [String]) {
        defer { token.removeAll(keepingCapacity: true) }
        // Single characters carry almost no retrieval signal.
        if token.count < 2 { return }
        if stopwords.contains(token) { return }
        terms.append(token)
    }

    /// A small English stopword list. Removing these very common, low-signal
    /// words keeps the index smaller and stops them from dominating scores.
    /// (For other languages, extend or replace this set.)
    static let stopwords: Set<String> = [
        "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
        "her", "was", "one", "our", "out", "has", "had", "his", "him", "she",
        "they", "them", "their", "this", "that", "these", "those", "with",
        "from", "into", "than", "then", "what", "when", "where", "which",
        "who", "whom", "why", "how", "its", "it", "is", "in", "on", "of",
        "to", "as", "at", "by", "an", "be", "or", "if", "so", "do", "does",
        "did", "have", "having", "been", "being", "were", "will", "would",
        "could", "should", "about", "above", "after", "again", "also", "very",
        "just", "more", "most", "some", "such", "only", "other", "over",
        "same", "too", "a", "i"
    ]
}
