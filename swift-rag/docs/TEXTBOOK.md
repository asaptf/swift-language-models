<!-- SPDX-License-Identifier: Apache-2.0 -->

# swift-rag — A Build-It-Yourself Guide to Retrieval-Augmented Generation

*A textbook companion to the swift-rag project. It explains, from the ground up, how a
Retrieval-Augmented Generation (RAG) system works — and walks through the exact Swift code
that implements one you can run on your laptop, with no Python, no cloud, and no GPU.*

---

## How to read this guide

This is written to be read **top to bottom, like a textbook**. Each chapter builds on the
previous one. You do not need prior machine-learning experience — only some comfort reading
code. Wherever a concept appears, you will find:

- 🎯 **the intuition** — what problem the piece solves, in plain language;
- 🧮 **the mechanics** — the actual computation, with a diagram;
- 💻 **the code** — the real lines from this project that implement it;
- ✅ **a check** — a question to test your understanding before moving on.

> 💡 **Callouts** like this one add intuition, history, or a "why is it like that?" aside.
>
> ⚠️ Callouts like *this* warn about a common confusion or a subtle bug.

### Table of contents

0. [Setup — running the examples](#chapter-0--setup--running-the-examples)
1. [The big picture — why retrieval *plus* generation](#chapter-1--the-big-picture)
2. [The corpus — documents into chunks](#chapter-2--the-corpus--documents-into-chunks)
3. [The inverted index — where the words are](#chapter-3--the-inverted-index)
4. [BM25 — ranking by relevance](#chapter-4--bm25--ranking-by-relevance)
5. [Retrieval — top-k for a question](#chapter-5--retrieval--top-k-for-a-question)
6. [The local language model — Llama-2 in Swift](#chapter-6--the-local-language-model)
7. [Building the prompt — fitting the context window](#chapter-7--building-the-prompt)
8. [Generation — greedy decoding](#chapter-8--generation--greedy-decoding)
9. [The whole pipeline — and citing sources](#chapter-9--the-whole-pipeline)
10. [Experiments — run it, read what happens](#chapter-10--experiments)
11. [Advanced — dense retrieval with embeddings](#chapter-11--advanced--dense-retrieval)
12. [Glossary & further reading](#chapter-12--glossary--further-reading)
- [Appendix A — a BM25 score by hand](#appendix-a--a-bm25-score-by-hand)
- [Appendix B — the llama2.swift engine API & file formats](#appendix-b--the-engine-api--file-formats)
- [Appendix C — the keep-the-buffer-alive rule](#appendix-c--the-keep-the-buffer-alive-rule)
- [Appendix D — configuration reference](#appendix-d--configuration-reference)

### Notation used throughout

| Symbol | Meaning | Default / example |
|---|---|---|
| `N` | number of chunks (the collection size) | 11 (example corpus) |
| `tf(t,D)` | **t**erm **f**requency — times term `t` appears in chunk `D` | — |
| `df(t)` | **d**ocument **f**requency — chunks that contain `t` | — |
| `\|D\|` | length of chunk `D`, in analyzed tokens | — |
| `avgdl` | average chunk length | ≈ 72 |
| `k1` | BM25 term-frequency saturation | 1.2 |
| `b` | BM25 length normalization (0–1) | 0.75 |
| `k` | how many chunks to retrieve (top-k) | 4 |
| `C` | model width (embedding dimension `dim`) | 288 (stories15M) |
| `V` | vocabulary size | 32000 |
| `seqLen` | the model's context window | 256 |

---

## Chapter 0 — Setup — running the examples

You will get far more out of this guide if you **run things as you read**. From the project
folder:

```bash
./run.sh                       # smart launcher: installs what's missing, builds, runs
./examples.sh                  # a menu of guided experiments
./examples.sh search-bees      # see retrieval work, with no model needed
```

`run.sh` makes sure everything is ready (downloading the model + tokenizer the first time and
building in release mode, via `setup.sh`) and then launches the program, forwarding any
arguments straight through:

```bash
./run.sh ask "How is lava different from magma?"
RAG_SMALL=1 ./run.sh           # use the small 15M model — fast first run
```

> ⚙️ **Why a launcher at all?** Two reasons. (1) The model weights are a separate, large
> download, not something to commit to a repo. (2) Inference is painfully slow in a debug
> build, so the script always builds `-c release`. `setup.sh` does both and is safe to run
> repeatedly.

> 💡 **First-run tip.** The default model is `stories110M` (~418 MB). For your first run use
> `RAG_SMALL=1 ./run.sh` to fetch the 15M model (~58 MB) instead — everything in this guide
> was produced with it.

Hardware: any macOS or Linux machine with a Swift toolchain. There is no GPU requirement — the
whole thing runs on the CPU.

---

## Chapter 1 — The big picture

### 1.1 The problem with a model on its own

A language model only knows what was baked into its weights during training. Ask it about
*your* documents — your notes, a manual, last week's meeting — and it cannot help. A **small**
model is worse than unhelpful: it will confidently invent an answer (a "hallucination").

We could re-train the model on our documents, but that is slow, expensive, and has to be redone
every time a document changes. There is a much cheaper idea.

### 1.2 Retrieval-Augmented Generation

**RAG** splits the job into two halves that play to different strengths:

1. **Retrieve** the passages from your own corpus that are most relevant to the question.
2. **Generate** an answer by handing those passages to the language model *inside the prompt*
   and asking it to answer using them.

The model no longer has to *remember* facts — it only has to *read* the passages it was just
given. Retrieval does the "knowing"; generation does the "phrasing".

![The swift-rag pipeline: build an index once, then reuse it to answer each question](diagrams/pipeline.svg)

*The system has two phases. **Phase 1 (build once)** turns the corpus into a searchable index.
**Phase 2 (per question)** retrieves the best chunks, stuffs them into a prompt, and lets the
model write the answer — then shows you the sources.*

### 1.3 Why this works with a tiny local model

Here is the key insight that makes this whole project possible on a laptop:

> **The quality of the *retrieved context* matters more than the size of the model.**

If retrieval puts the right paragraph in front of the model, even a small model can often
parrot the answer back. And retrieval here is **BM25** — a classic keyword-search algorithm
that needs no neural network at all. So the genuinely *useful* half of our system (search) is
rock-solid and fast, while the *generation* half is a faithful but tiny model we run locally.

> 💡 **Two engines, one program.** Everything green in the diagram is pure-Swift BM25 that we
> wrote; everything indigo is the vendored Llama-2 engine. The amber box in the middle — prompt
> building — is the bridge. Keeping these separable is what lets you swap in a bigger model
> later with zero changes to retrieval.

✅ **Check:** why is RAG cheaper than re-training the model whenever a document changes?
*(Because only the **index** must be rebuilt — a fast, pure-data operation — while the model
weights are never touched.)*

---

## Chapter 2 — The corpus — documents into chunks

A neural network and a search index both work on small, uniform pieces of text, not whole
files. So the first stage of the pipeline turns a folder of `.txt` files into **chunks**. All
of this lives in [`Corpus.swift`](../Sources/rag/Corpus.swift).

### 2.1 Why chunk at all?

Two reasons, one for each half of the system:

- **Retrieval** should return a *focused passage*, not a whole document. If a 50-page manual
  mentions "warranty" once, you want that paragraph, not the whole manual.
- **Generation** has a tiny context window (Chapter 7). It physically cannot read a whole file.

### 2.2 Overlapping windows

We slide a fixed-size window across each document. The window is `chunkSize` characters wide
(default **800**) and steps forward by `chunkSize − overlap` (default `800 − 150 = 650`), so
consecutive chunks **share** `overlap` characters.

![Overlapping windows over a document, with shared overlap regions and per-chunk metadata](diagrams/chunking.svg)

*Each chunk remembers its `source` file and its `position` (character offset). The amber
overlap regions are the trick that keeps a sentence sitting on a boundary intact in at least
one of the two neighbouring chunks.*

```swift
// Guard against a non-advancing window if overlap >= size.
let step = max(1, size - overlap)
var start = 0
while true {
    let end = min(start + size, n)
    let piece = String(chars[start..<end])
        .trimmingCharacters(in: .whitespacesAndNewlines)
    if !piece.isEmpty {
        chunks.append(DocumentChunk(source: source, position: start, text: piece))
    }
    if end >= n { break }   // this window reached the end of the document
    start += step
}
```

We chunk over `Character`s (grapheme clusters), so a multi-byte character is never split down
the middle. The cut is otherwise "blind" — it does not snap to word boundaries — and the
overlap compensates for that.

> 💡 **A `DocumentChunk` is `Codable`.** That one protocol conformance is why the entire set of
> chunks can be cached to `index.json` and reloaded without re-reading the corpus (Chapter 3).

### 2.3 Normalizing whitespace

Before chunking we collapse every run of spaces, tabs, and newlines into a single space:

```swift
static func normalizeWhitespace(_ text: String) -> String {
    return text.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
}
```

This keeps chunks compact, makes character offsets meaningful, and — crucially — avoids feeding
the model long stretches of blank lines that would waste its precious context window.

### 2.4 Detecting a changed corpus

We do not want to rebuild the index on every run. So we compute a cheap **fingerprint** of the
corpus — an FNV-1a hash over each file's relative path, byte size, and modification time:

```swift
var hash: UInt64 = 0xcbf2_9ce4_8422_2325
func mix(_ s: String) {
    for byte in s.utf8 { hash ^= UInt64(byte); hash = hash &* 0x0000_0100_0000_01b3 }
}
// … mix("\(label)|\(size)|\(Int(mtime))\n") for every .txt file …
```

If you add, remove, or edit a file, the fingerprint changes and the index is rebuilt; otherwise
the cached index is reused.

> ⚠️ **A heuristic, not a guarantee.** In the rare case where an edit preserves *both* size and
> mtime, the change would go unnoticed. A full content hash would be airtight but reads every
> byte twice. For a teaching tool the metadata fingerprint is the right trade-off — and you can
> always force a rebuild with `rag index` or by deleting `index.json`.

✅ **Check:** with `chunkSize = 800` and `overlap = 150`, at what character offsets do the
first three chunks of a long document start? *(0, 650, 1300 — each `step = 650` after the last.)*

---

## Chapter 3 — The inverted index

This chapter is what the project brief calls "creating the model": building the data structure
that makes search fast. It lives in [`BM25.swift`](../Sources/rag/BM25.swift). No embedding
model is involved — this is all classic information retrieval.

### 3.1 The analyzer (a *different* tokenizer)

Before indexing, each chunk's text is broken into **terms**: lowercase it, split on anything
that is not a letter or digit, drop one-character tokens, and drop common **stopwords**
("the", "and", "of", …).

```swift
static func analyze(_ text: String) -> [String] {
    var terms: [String] = []
    var current = ""
    for ch in text.lowercased() {
        if ch.isLetter || ch.isNumber { current.append(ch) }
        else if !current.isEmpty { emit(&current, into: &terms) }  // filters len<2 + stopwords
    }
    if !current.isEmpty { emit(&current, into: &terms) }
    return terms
}
```

> ⚠️ **This is not the Llama tokenizer.** Retrieval and generation tokenize text in completely
> different ways — the analyzer here produces whole lowercased words; the model's BPE tokenizer
> (Chapter 6) produces sub-word pieces. They serve different purposes and never interact. This
> trips up newcomers who assume there is "one tokenizer".

### 3.2 The inverted index

An **inverted index** maps each term to its **postings list**: every chunk that contains the
term, with the term-frequency in that chunk.

![Chunks on the left, the term-to-postings inverted index on the right](diagrams/inverted-index.svg)

*Reading the index: `"honey" → [#4·1, #5·1, #6·1]` means the word "honey" occurs once in each of
chunks 4, 5, and 6. The **length** of a postings list is the term's document frequency `df` —
the single most important number for weighting (Chapter 4).*

```swift
for (i, chunk) in chunks.enumerated() {
    let terms = analyze(chunk.text)
    docLengths.append(terms.count)              // |D| for this chunk

    var tf: [String: Int] = [:]                 // count each term in THIS chunk
    for t in terms { tf[t, default: 0] += 1 }

    for (term, count) in tf {                   // append one posting per distinct term
        postings[term, default: []].append(Posting(chunk: i, tf: count))
    }
}
let totalLen = docLengths.reduce(0, +)
avgDocLength = chunks.isEmpty ? 0 : Double(totalLen) / Double(chunks.count)
```

Three things come out of this single pass: the **postings** (the index proper), each chunk's
**length** `|D|`, and the corpus **average length** `avgdl` — exactly the statistics BM25 needs.

### 3.3 Why "inverted"?

A normal ("forward") index goes *document → its words*. We want the opposite: *word → its
documents*, so that a query touches only the postings of the words it actually contains, never
the whole corpus. That inversion is what makes search scale.

### 3.4 Persisting and reusing it

The whole structure is `Codable`, so saving and loading are two lines:

```swift
func save(to path: String) throws {
    let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
    try encoder.encode(self).write(to: URL(fileURLWithPath: path))
}
static func load(from path: String) -> InvertedIndex? {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return nil }
    return try? JSONDecoder().decode(InvertedIndex.self, from: data)
}
```

On startup we load `index.json` and reuse it **only if** the stored corpus fingerprint and
chunking parameters still match (Chapter 2.4); otherwise we rebuild.

✅ **Check:** the word "honey" has `df = 3` and "pollen" has `df = 1`. Which one will BM25 treat
as more informative, and why? *(Pollen — it is rarer, appearing in fewer chunks, so a match on
it is a stronger signal. Chapter 4 turns this into the IDF weight.)*

---

## Chapter 4 — BM25 — ranking by relevance

We can now find which chunks contain a query's words. But *containing* a word is not the same as
being *relevant*. **BM25** ("Best Matching 25") is the classic formula that turns the raw
statistics into a relevance score. It is the strongest widely-used method that needs no machine
learning, and it is the search engine inside this project.

### 4.1 The formula

For a query `Q` and a chunk `D`, BM25 sums a weight over each query term `t` that `D` contains:

![The BM25 formula decomposed into IDF, term-frequency saturation, and length normalization](diagrams/bm25.svg)

The diagram colour-codes the three ideas; here they are in words.

**① IDF — rare words weigh more.** A term in *few* chunks is informative; a term in *many* is
not. Inverse document frequency captures that:

```
IDF(t) = ln(1 + (N − df + 0.5) / (df + 0.5))
```

**② Term frequency, but saturating.** More occurrences help, with *diminishing returns* — the
fifth mention of "lava" adds less than the second. The knob `k1` controls how fast the curve
flattens toward its ceiling of `k1 + 1`.

**③ Length normalization.** A long chunk naturally contains more words, so it would win unfairly
on raw counts. Dividing by `(1 − b + b·|D|/avgdl)` penalizes chunks longer than average. With
`b = 0` length is ignored; with `b = 1` it is fully normalized.

### 4.2 The code

The whole ranking is one readable loop:

```swift
let queryTerms = Set(Self.analyze(query))     // distinct query terms (analyzer from Ch.3)
var scores = [Double](repeating: 0, count: n) // one score per chunk; most stay 0
let N = Double(n)

for term in queryTerms {
    guard let list = postings[term] else { continue }   // skip words not in the corpus
    let df  = Double(list.count)
    let idf = log(1.0 + (N - df + 0.5) / (df + 0.5))     // ①

    for posting in list {                                // only chunks containing the term
        let tf = Double(posting.tf)
        let dl = Double(docLengths[posting.chunk])
        let denom = tf + k1 * (1.0 - b + b * (dl / max(avgDocLength, 1e-9)))  // ③
        scores[posting.chunk] += idf * (tf * (k1 + 1.0)) / denom              // ② combined
    }
}
```

Notice the efficiency: we iterate over **query terms**, and for each only over the chunks in its
**postings list**. A chunk that shares no word with the query is never even visited.

> 💡 **Why the `+1` and the `0.5`s?** The `+ 0.5` terms are "smoothing" that keep the formula
> well-behaved for very rare or very common words. The `1 +` inside the `ln` keeps IDF
> non-negative even for a word that appears in *every* chunk — without it, such a word could get
> a negative weight and *subtract* from the score, which is rarely what you want.

### 4.3 The two knobs, intuitively

| Knob | Low value | High value | Default |
|---|---|---|---|
| `k1` (tf saturation) | repeats stop mattering quickly | repeats keep mattering | 1.2 |
| `b` (length norm) | ignore chunk length | strongly favour short chunks | 0.75 |

These defaults (`k1 = 1.2`, `b = 0.75`) are the textbook starting point and rarely need tuning.
They live in [`Config.swift`](../Sources/rag/Config.swift) and are overridable with `RAG_BM25_K1`
/ `RAG_BM25_B`.

✅ **Check:** you double a chunk's length by pasting it to itself. Every `tf` doubles, but so does
`|D|`. Does its BM25 score roughly double? *(No — that's the point of length normalization.
The bigger `|D|` inflates the denominator, largely cancelling the higher `tf`.)*

---

## Chapter 5 — Retrieval — top-k for a question

Putting Chapters 3–4 together: for a question we score every candidate chunk and keep the best
`k` (default **4**). You can watch this stage in isolation — it needs no model:

```bash
rag search "What do honey bees collect to make honey?"
```

![A bar chart of real BM25 scores: three on-topic bee chunks, then a clear gap to an off-topic chunk](diagrams/retrieval.svg)

*Real output on the example corpus. The three honey-bee passages cluster near 3.7–3.9; the
unrelated volcano chunk trails far behind at 1.9. Retrieval clearly discriminates by topic —
and remember, no language model was involved at all.*

```swift
var hits: [SearchHit] = []
for i in 0..<n where scores[i] > 0 {
    hits.append(SearchHit(chunkIndex: i, score: scores[i], chunk: chunks[i]))
}
hits.sort { $0.score != $1.score ? $0.score > $1.score : $0.chunkIndex < $1.chunkIndex }
if hits.count > k { hits.removeLast(hits.count - k) }
return hits
```

We sort by score descending and break ties by chunk index, so results are **deterministic** —
the same query always returns the same ranking.

> 💡 **The "search" subcommand is your debugging friend.** Because retrieval is independent of
> generation, you can evaluate and tune it (chunk size, `k`, the stopword list) without ever
> loading the slow model. If `search` returns the right passages, the retrieval half is done.

✅ **Check:** the query "What do honey bees collect to make honey?" loses the words "what", "do",
"to". Why didn't that hurt? *(They are stopwords — common, low-signal words the analyzer drops.
The terms that carry the meaning, "honey/bees/collect/make", are what match.)*

---

## Chapter 6 — The local language model

Retrieval found the right passages. Now we need something to *phrase* an answer from them. That
is the job of the language model — here, a **Llama-2** transformer running entirely on the CPU,
through the vendored, dependency-free engine
[`vendor/llama2.swift`](../Sources/rag/vendor/llama2.swift). We use it through its public API and
never touch its math; this chapter explains *what* that math does.

### 6.1 One token at a time

A language model does exactly one thing: **given the tokens so far, predict the next token.** A
"token" is a sub-word piece. To generate text you call the model in a loop, appending each
predicted token and asking again (Chapter 8).

### 6.2 The forward pass

![The Llama-2 forward pass: token id → embedding → transformer blocks → logits](diagrams/transformer.svg)

*One token id enters at the top; a score (a **logit**) for every possible next token comes out at
the bottom. The stack of identical Transformer blocks in the middle is where the "thinking"
happens.*

Read it as a pipeline:

```
token id → embedding [C] → (block × L) [C] → final RMSNorm [C] → classifier → logits [V]
```

Each **block** does two things, each wrapped in a residual `x = x + sublayer(x)` connection:

1. **Self-attention** lets each position look back at earlier positions and pull in relevant
   information ("communicate between positions").
2. A **feed-forward** network then processes each position on its own ("think at each position").

> 💡 **Three Llama-isms.** If you have seen a vanilla GPT, Llama-2 swaps three components:
> **RMSNorm** instead of LayerNorm (a cheaper normalization), **RoPE** rotary positional
> encodings baked into attention instead of a learned position table, and a **SwiGLU**
> feed-forward (`SiLU(w1·x) · (w3·x) → w2`) instead of a GELU MLP. The shapes and the spirit are
> identical; these are refinements.

The engine implements this faithfully from Andrej Karpathy's `llama2.c`. One decode step is
`forward(token:pos:)`, which returns a pointer to `V` logits:

```swift
func forward(token: Int, pos: Int) -> UnsafePointer<Float> {
    // … embed token → run L blocks (RMSNorm, attention+RoPE, RMSNorm, SwiGLU) …
    rmsnorm(x, x, w.rmsFinal, dim)              // final normalized hidden state
    matmul(logits, x, w.wcls, dim, cfg.vocabSize)
    return UnsafePointer(logits)                // one score per vocabulary token
}
```

> ⚠️ **Hold that thought: `x` after `rmsFinal`.** The vector `x` just before the classifier is
> the model's distilled "understanding" of the context. We do not use it here — but it is exactly
> what an *embedding* would be, and Chapter 11 builds an alternative retriever out of it.

### 6.3 The tokenizer

Text must become token ids before the model sees it, and ids must become text after. That is the
`LlamaTokenizer`, a SentencePiece-style **BPE** (byte-pair encoding) tokenizer:

```swift
let tok = LlamaTokenizer(tokenizerBytes: ptr, vocabSize: cfg.vocabSize)
let ids = tok.encode("magma rises", bos: true, eos: false)   // → [1, 2932, 8128, …]
```

BPE starts from individual characters and greedily merges the highest-scoring adjacent pair over
and over, so common sequences ("ing", "the") become single tokens while rare words fall back to
bytes. This is why the model's vocabulary is 32000 pieces, not millions of words.

### 6.4 Two checkpoint formats, auto-detected

The engine reads both `llama2.c` checkpoint formats, and our wrapper detects which one a file is:

```swift
if QLlama2.isQuantized(buf.raw) {          // "ak42" magic in the first 4 bytes
    backend = .q8(QLlama2(modelBytes: buf.raw))     // Q8_0 quantized (v2)
} else {
    backend = .fp32(Llama2(modelBytes: buf.raw))    // fp32 (v1)
}
```

So you can drop in either a full-precision or a quantized checkpoint and it just works. The
TinyStories models we download are fp32 (v1).

✅ **Check:** the classifier produces `V = 32000` logits. What does the model do with them to pick
the next token? *(Greedy decoding takes the **argmax** — the index of the single highest logit.
See Chapter 8.)*

---

## Chapter 7 — Building the prompt

We have the retrieved passages and a model that continues text. The bridge is the **prompt**: we
paste the passages in front of the question and let the model continue. This is in
[`RAG.swift`](../Sources/rag/RAG.swift).

### 7.1 The template

```
Answer the question using only the notes below.

Notes:
- <retrieved chunk 1>
- <retrieved chunk 2>

Question: <the user's question>
Answer:
```

The model will *continue* from `Answer:`. The instruction is deliberately plain — see Chapter 10
for why elaborate instructions would be wasted on this model.

### 7.2 The context window is tiny — so we budget

Here is the hard constraint. The TinyStories models have a context window of **256 tokens**, and
that window must hold the prompt **and** the generated answer. Four 800-character chunks are far
larger than 256 tokens, so we cannot paste them all in. We **budget**:

![Budgeting the 256-token window: instruction + notes (truncated) + question, with room reserved for the answer](diagrams/prompt-budget.svg)

*Reserve room for the answer (`maxNewTokens`) plus a small safety margin, give the rest to the
notes, and truncate the notes to fit. We still show you **all** top-k chunks as sources — we just
feed the model as many as fit.*

```swift
let margin = 8
let budget = max(16, engine.maxContext - config.maxNewTokens - margin)
var remaining = max(0, budget - engine.tokenCount(header + tail))   // skeleton first

var used = 0
for hit in hits {
    if remaining <= 0 { break }
    let candidate = "- " + hit.chunk.text + "\n"
    let cost = engine.tokenCount(candidate)
    if cost <= remaining {                       // whole chunk fits
        notes += candidate; remaining -= cost; used += 1
    } else {                                     // truncate the last chunk to fit, then stop
        let truncated = truncate(hit.chunk.text, toTokens: remaining)
        if !truncated.isEmpty { notes += "- " + truncated + "\n"; used += 1 }
        break
    }
}
```

> ⚠️ **The single most important safety rule in the whole project.** Total decode positions
> (prompt + generated) must never exceed `seqLen`. If they did, `forward()` would index past the
> model's internal key/value cache — out-of-bounds memory. We enforce this both here (by
> budgeting the prompt) and in the engine wrapper (by clamping the step count, Chapter 8).

> 💡 **So usually only ~1 chunk reaches the model.** That is a limit of this tiny model's window,
> *not* of retrieval — which is exactly why we still display every retrieved chunk as a source. A
> larger model with, say, an 8k window would read all four with no code change.

✅ **Check:** if `maxContext = 256`, `maxNewTokens = 120`, and `margin = 8`, how many tokens are
left for the instruction + notes + question? *(`256 − 120 − 8 = 128`.)*

---

## Chapter 8 — Generation — greedy decoding

With a prompt in hand, we generate. The engine's `llamaGenerate` runs the loop; our wrapper
[`LlamaEngine.swift`](../Sources/rag/LlamaEngine.swift) drives it and cleans up the output.

### 8.1 The loop

![The greedy generation loop, plus the emit timeline showing the echoed prompt being skipped](diagrams/generation.svg)

*Run the model, take the single highest-scoring token (**argmax**), append it, and repeat.
Greedy decoding is fully deterministic — the same prompt always gives the same answer.*

```mermaid
flowchart LR
  A["tokens so far"] --> B["forward(token, pos)"]
  B --> C["logits [V]"]
  C --> D["argmax"]
  D --> E["next token"]
  E -->|append, pos += 1| A
  D -.->|pos = steps or BOS| F["stop"]
```

### 8.2 Capping the steps (the safety rule, again)

```swift
let promptLen = tokenCount(prompt)
let steps = min(promptLen + max(1, maxNewTokens), maxContext)   // never exceed the window
```

`steps` is the total number of decode positions. Clamping it to `maxContext` guarantees we never
walk off the end of the model's caches, no matter what the caller asks for.

### 8.3 Skipping the echoed prompt

There is one subtlety. Like Karpathy's `run.c`, `llamaGenerate` **re-emits the prompt's own
tokens** as it "force-feeds" them, before it starts predicting. We only want the *new* text, so
we skip the first `promptLen − 1` emitted pieces:

```swift
let skip = max(0, promptLen - 1)
var generated = [UInt8](); var emitIndex = 0
let emit: ([UInt8]) -> Void = { piece in
    if emitIndex >= skip {                 // keep only post-prompt pieces
        generated.append(contentsOf: piece)
        if let onPiece, !piece.isEmpty { onPiece(String(decoding: piece, as: UTF8.self)) }
    }
    emitIndex += 1
}
switch backend {                            // the generic call infers the model type
case .fp32(let m): llamaGenerate(m, tokenizer, prompt: prompt, steps: steps, emit: emit)
case .q8(let m):   llamaGenerate(m, tokenizer, prompt: prompt, steps: steps, emit: emit)
}
```

The optional `onPiece` callback streams each token to the console live, so the REPL feels
responsive; the returned `String` is decoded from the full byte buffer and is always clean.

> 💡 **Why greedy, not sampling?** Greedy `argmax` is reproducible: identical prompt → identical
> answer. For question-answering that determinism is a feature. Temperature/top-k sampling (which
> the sibling [mini-gpt](../../mini-gpt) project demonstrates) is future work here.

✅ **Check:** the prompt encodes to 128 tokens and `maxNewTokens = 120`, but `maxContext = 256`.
How many new tokens can actually be generated? *(`min(128 + 120, 256) − 128 = 120` — it fits. If
the prompt were 220 tokens, only `256 − 220 = 36` would fit.)*

---

## Chapter 9 — The whole pipeline

[`RAG.swift`](../Sources/rag/RAG.swift) assembles the stages into one method, and
[`main.swift`](../Sources/rag/main.swift) wraps it in a CLI.

```swift
func answer(question: String, onPiece: ((String) -> Void)? = nil) -> Answer {
    let hits = retrieve(question)                              // Ch. 5
    let (prompt, used) = buildPrompt(question: question, hits: hits)  // Ch. 7
    let text = engine.generate(prompt: prompt,                // Ch. 8
                               maxNewTokens: config.maxNewTokens, onPiece: onPiece)
    return Answer(text: text.trimmingCharacters(in: .whitespacesAndNewlines),
                  sources: hits, chunksInPrompt: used,
                  prompt: prompt, promptTokens: engine.tokenCount(prompt))
}
```

### 9.1 Always cite the sources

An `Answer` carries not just the generated text but the `sources` (the retrieved hits) and how
many of them `chunksInPrompt` actually fit. The CLI prints them after every answer:

```
— sources (top 4 by BM25; 1 fed to the model) —
  1. honey_bees.txt  [BM25 3.745, chunk #6 @ char 1300]
     "…nectar, a sweet liquid that the bees carry home in a special stomach…"
  …
```

This is what makes a RAG answer *trustworthy*: you can trace every answer back to the exact
passages it was built from — and judge for yourself, especially when the small model phrases
things poorly.

### 9.2 The commands

| Command | Loads model? | What it does |
|---|---|---|
| `rag index` | no | (Re)build the BM25 index and report stats. |
| `rag search <q>` | no | Show the top-k retrieved chunks (Chapters 3–5). |
| `rag ask <q>` | yes | Full pipeline for one question, then exit. |
| `rag chat` / `rag` | yes | Build index if needed, then an interactive REPL. |

✅ **Check:** which two commands let you develop and test **retrieval** without ever waiting for
the model to load? *(`index` and `search` — neither touches the weights.)*

---

## Chapter 10 — Experiments

Now run it and *read* what happens. These are real outputs from `RAG_SMALL=1` (the 15M model) on
the example corpus.

### 10.1 Retrieval is the strong half

```text
$ rag search "How is lava different from magma?"
  1. volcanoes.txt  [BM25 3.980, chunk #9]   "…it is no longer called magma; it is called lava…"
  2. volcanoes.txt  [BM25 3.465, chunk #8]   "Volcanoes and How They Erupt …"
  …
```

The exact passage that answers the question ranks first. This is reliable across topics — try
`search` with your own questions.

### 10.2 Generation is the weak half — and that is the lesson

```text
$ rag ask "What do honey bees collect from flowers?"
answer:  "I'm collecting nectar from the flowers. They are so delicious!" …
— sources — 1. honey_bees.txt [BM25 5.809 …]  2. honey_bees.txt …
```

Sometimes the tiny model genuinely uses the context ("collecting nectar from the flowers" — a
correct answer!). Other times it cannot:

```text
$ rag ask "What is the difference between magma and lava?"
answer:  "Magic is like a secret…"          ← it doesn't know the word "magma"
```

Retrieval put the right paragraph in the prompt both times. The 15M model simply lacks the
vocabulary and instruction-following to exploit it. **This is the honest, central lesson of the
project**, not a bug.

> 💡 **Why is the generation weak?** Three reasons, all about model *size*, none about retrieval:
> (1) TinyStories models are minute and were trained only on simple children's stories;
> (2) they are **not instruction-tuned**, so "answer using the notes" means little to them;
> (3) the **256-token window** means only ~1 chunk reaches the model (Chapter 7).
> Swap in a larger `llama2.c`-format checkpoint and the *same pipeline* improves with zero code
> changes — that is the whole point of keeping retrieval and generation separate.

### 10.3 Things to try (predict first!)

| Experiment | Command | What to watch |
|---|---|---|
| Retrieval alone | `./examples.sh search-bees` | Right chunks on top, off-topic far behind |
| See the prompt | `RAG_DEBUG=1 rag ask "what is lava?"` | The exact notes+question sent to the model |
| Fewer/more sources | `RAG_TOPK=1 rag ask "…"` vs `RAG_TOPK=8` | Sources list grows; prompt still budgeted |
| Bigger model | `./run.sh ask "…"` (downloads 110M) | Slower, but better-formed answers |
| Your own corpus | `RAG_CORPUS=~/notes rag ask "…"` | Index rebuilds; retrieval works on your text |

### 10.4 Exercises

1. **Trust the sources.** Ask a question, then read the cited chunk yourself. Did the model's
   answer match what the source actually says? (Often the *source* is right and the *answer*
   drifts — that is why citations matter.)
2. **Break retrieval on purpose.** Add `RAG_BM25_B=1` (maximum length penalty). Do shorter
   chunks start outranking longer, more relevant ones?
3. **Watch the budget.** Run with `RAG_DEBUG=1` and a large `RAG_TOPK`. How many chunks actually
   make it into the 256-token prompt? Tie this back to Chapter 7.
4. **Change the chunking.** Set `RAG_CHUNK=400 RAG_OVERLAP=80` and rebuild. Are retrieved
   passages more focused? Does the answer change?

---

## Chapter 11 — Advanced — dense retrieval

> This chapter is **documented but not implemented** in the code, on purpose — so the vendored
> engine stays pristine. Here is exactly how you would add it, and why we didn't.

BM25 matches *words*. A **dense** retriever instead matches *meaning*: it turns each chunk and the
question into a vector ("embedding") and ranks by how close those vectors are.

![Lexical search needs the same word; dense search compares meaning via vectors](diagrams/bm25-vs-dense.svg)

*Ask "automobile" of a chunk that says "car": BM25 finds no shared word and scores zero; a dense
retriever sees two nearly-identical vectors and a high cosine similarity.*

### 11.1 You already have an embedding model

Recall the `⚠️` in Chapter 6.2: the hidden state `x` right after the final RMSNorm is the model's
distilled understanding of the text. That *is* an embedding. To build a dense retriever:

1. **Expose the hidden state.** In `forward()`, after `rmsnorm(x, x, w.rmsFinal, dim)` and
   *before* the classifier, return a copy of `x` — e.g. add a method
   `func embed(token:pos:) -> [Float]`.
2. **Embed a span** by running its tokens through the model and **mean-pooling** the per-token
   hidden states into one `C`-length vector.
3. **Index**: embed every chunk once and store the vectors.
4. **Retrieve**: embed the question and rank chunks by **cosine similarity**
   `dot(a,b) / (‖a‖·‖b‖)` instead of BM25.

### 11.2 Why we kept BM25

> ⚠️ **A tiny model makes weak embeddings.** Dense retrieval is only as good as the embedding
> model, and a 15M TinyStories model produces poor vectors. For this corpus, BM25 retrieves
> *better*. That is a genuine, useful lesson: **lexical search is a strong, cheap baseline**, and
> dense retrieval earns its keep only with a capable embedding model (and helps most with
> synonyms and paraphrase).

✅ **Check:** dense retrieval can match "car" to "automobile"; BM25 cannot. So why is BM25 still
the better choice *here*? *(Because the embeddings come from a tiny model and are unreliable;
the synonym win doesn't make up for the noise. With a strong embedding model the trade-off flips.)*

---

## Chapter 12 — Glossary & further reading

**Glossary**

- **RAG** — Retrieval-Augmented Generation: retrieve relevant text, then let a model answer from it.
- **Corpus** — your collection of source documents.
- **Chunk** — a small overlapping passage of a document; the unit of retrieval.
- **Analyzer** — the retrieval tokenizer: lowercase, split on non-letters, drop stopwords.
- **Inverted index** — map from a term to the list of chunks containing it (its postings).
- **Postings list** — for a term, the chunks that contain it (with term-frequencies).
- **tf / df** — term frequency (in one chunk) / document frequency (chunks containing the term).
- **IDF** — inverse document frequency; the rarity weight derived from `df`.
- **BM25** — the classic relevance-ranking formula combining tf, idf, and length.
- **top-k** — keeping the `k` highest-scoring results.
- **Token** — a sub-word piece, the model's atomic unit (distinct from an analyzer term).
- **BPE** — byte-pair encoding; the tokenizer that builds sub-word tokens by merging pairs.
- **Logit** — a raw, unnormalised score; the model outputs one per vocabulary token.
- **Greedy decoding** — always taking the argmax token; deterministic.
- **Context window (`seqLen`)** — the maximum tokens (prompt + answer) the model can handle.
- **Embedding** — a vector representation of a token or a span of text.
- **Cosine similarity** — the angle-based closeness of two vectors; the dense-retrieval score.
- **Hallucination** — a confident but unsupported (often wrong) model output.

**Further reading** (titles to search for — all freely available)

- Robertson & Zaragoza, *"The Probabilistic Relevance Framework: BM25 and Beyond"* — the
  definitive treatment of the formula in Chapter 4.
- Andrej Karpathy, **`llama2.c`** — the C reference this project's engine is ported from.
- Vaswani et al., *"Attention Is All You Need"* (2017) — the Transformer (Chapter 6).
- Touvron et al., *"Llama 2"* — RMSNorm, RoPE, and SwiGLU in context.
- Lewis et al., *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"* (2020) — the
  paper that named RAG.
- The sibling **[mini-gpt](../../mini-gpt)** project — *trains* a GPT from scratch; a perfect
  companion to this project, which *uses* a trained model.

---

## Appendix A — a BM25 score by hand

Let us score chunk **#6** for the term **"nectar"**, using the numbers from this project's index.

Given: `N = 11` chunks, `df("nectar") = 2` (it appears in chunks #5 and #6),
`tf("nectar", #6) = 2`, `|#6| = 84` tokens, `avgdl ≈ 72.45`, `k1 = 1.2`, `b = 0.75`.

**① IDF:**
```
IDF = ln(1 + (N − df + 0.5)/(df + 0.5))
    = ln(1 + (11 − 2 + 0.5)/(2 + 0.5))
    = ln(1 + 9.5/2.5) = ln(4.8) ≈ 1.569
```

**③ Length factor:**
```
1 − b + b·(|D|/avgdl) = 1 − 0.75 + 0.75·(84/72.45) = 0.25 + 0.870 = 1.120
```

**② tf component, combined with IDF:**
```
score = IDF · tf·(k1+1) / (tf + k1·lengthFactor)
      = 1.569 · (2 · 2.2) / (2 + 1.2·1.120)
      = 1.569 · 4.4 / 3.343 ≈ 2.06
```

One term in one chunk contributes about 2 points. Chunk #6 is slightly longer than average, so it
is nudged down a little (length factor 1.12 > 1). Scores of ~3.7–3.9 in Chapter 5 are just a
few such contributions added up: #6 scores 3.745 for the bee query because "honey" and "bees"
each add ≈ 1.87. Now you can compute any BM25 score by hand.

---

## Appendix B — the engine API & file formats

The vendored engine exposes a small, stable surface (we use exactly this and nothing else):

| Concept | Call |
|---|---|
| Load an fp32 (v1) checkpoint | `Llama2(modelBytes: UnsafeRawPointer)` |
| Detect a quantized checkpoint | `QLlama2.isQuantized(_ : UnsafeRawPointer) -> Bool` |
| Load a Q8_0 (v2) checkpoint | `QLlama2(modelBytes: UnsafeRawPointer)` |
| Build the tokenizer | `LlamaTokenizer(tokenizerBytes:vocabSize:)` |
| Encode text → ids | `tok.encode(_:bos:eos:) -> [Int]` |
| One decode step | `model.forward(token:pos:) -> UnsafePointer<Float>` |
| Greedy generation loop | `llamaGenerate(_:_:prompt:steps:emit:)` |

**Checkpoint formats** (both from `llama2.c`):

- **v1 (fp32):** a 28-byte header of seven `int32` config fields (`dim, hidden, nLayers, nHeads,
  nKVHeads, vocabSize, seqLen`), then the weights as raw `float32`. The stories models are v1.
- **v2 (Q8_0):** a 256-byte header beginning with the magic `"ak42"`, then int8 weights with
  per-group float scales. Smaller and faster; `isQuantized` spots the magic.

---

## Appendix C — the keep-the-buffer-alive rule

This is the one piece of unsafe-Swift discipline the project depends on, and it is worth
understanding because it is a common class of bug.

The engine is **I/O-free**: it does not read files. The caller hands it a raw pointer to the model
bytes, and the engine **slices its weight tensors directly out of that buffer** — it stores
pointers *into* your memory, it does not copy. Therefore:

> The model buffer must stay alive, and must not move, for the **entire lifetime** of the model
> object. If it is freed or relocated, every weight pointer dangles and the model reads garbage.

A `Data`'s storage pointer is only valid inside `withUnsafeBytes`, and `Data` may relocate its
backing. So we copy the bytes **once** into an allocation we own and keep:

```swift
final class RawBuffer {
    let base: UnsafeMutableRawPointer
    init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url)
        base = .allocate(byteCount: max(data.count, 1), alignment: 16)
        data.withUnsafeBytes { base.copyMemory(from: $0.baseAddress!, byteCount: data.count) }
    }
    deinit { base.deallocate() }
}
```

`LlamaEngine` holds the `RawBuffer` for as long as it holds the model, so the lifetime is
correct by construction.

> 💡 **The tokenizer is different.** `LlamaTokenizer` *copies* the bytes into Swift `String`s
> during init, so its input buffer can be freed immediately afterwards — only the **model**
> buffer needs pinning.

---

## Appendix D — configuration reference

Every knob lives in [`Config.swift`](../Sources/rag/Config.swift) with a default and an
environment-variable override.

| Variable | Default | Chapter | Meaning |
|---|---|---|---|
| `RAG_MODEL` | `models/model.bin` | 6 | Checkpoint path (fp32 or Q8_0, auto-detected). |
| `RAG_TOKENIZER` | `models/tokenizer.bin` | 6 | `tokenizer.bin` path. |
| `RAG_CORPUS` | `corpus` | 2 | Folder scanned (recursively) for `*.txt`. |
| `RAG_INDEX` | `index.json` | 3 | Where the index cache is stored. |
| `RAG_CHUNK` | `800` | 2 | Chunk size in characters. |
| `RAG_OVERLAP` | `150` | 2 | Overlap between consecutive chunks. |
| `RAG_TOPK` | `4` | 5 | How many chunks to retrieve. |
| `RAG_BM25_K1` | `1.2` | 4 | Term-frequency saturation. |
| `RAG_BM25_B` | `0.75` | 4 | Length normalization (0–1). |
| `RAG_MAX_NEW_TOKENS` | `120` | 7–8 | Max generated tokens (also capped by `seqLen`). |
| `RAG_DEBUG` | (unset) | 7 | Set to `1` to print the exact prompt. |

---

*That is the whole system — from a folder of text to a cited answer and back again. Retrieval
finds the facts; the model phrases them; the sources keep it honest. Now go run an experiment and
read what the scores tell you.* 🚀
