<!-- SPDX-License-Identifier: Apache-2.0 -->

# swift-rag — a tiny, fully self-contained RAG demo in Swift

This is an **educational** Retrieval-Augmented Generation (RAG) project written
in pure Swift. It is completely autonomous: **no Python, no cloud, no external
services, no network at run time** (other than the one-time model download).

- **Retrieval** is lexical **BM25** over an inverted index, implemented from
  scratch in Swift — no embedding model required.
- **Generation** runs **locally** on a Llama-2 model through the I/O-free
  `llama2.swift` engine vendored from
  [`asaptf/swift-os`](https://github.com/asaptf/swift-os) (itself a faithful
  Swift port of Andrej Karpathy's [`llama2.c`](https://github.com/karpathy/llama2.c)).

It builds and runs the same way on **macOS** and **Linux** with nothing but a
Swift toolchain.

> ⚠️ **Set expectations.** The default downloadable models are TinyStories
> checkpoints (15M–110M parameters) trained only on simple children's stories.
> They are **not** instruction-tuned and have a **256-token context window**.
> The *retrieval* half of this demo is genuinely useful; the *generation* half
> is a faithful but very small language model and will often produce
> story-like, only loosely-on-topic text. That is expected — see
> [Limitations](#honest-limitations).

> 📖 **Want to understand *how* it works?** This project ships a full **textbook**:
> **[`docs/TEXTBOOK.md`](docs/TEXTBOOK.md)** — a chapter-by-chapter guide to RAG with
> hand-drawn [diagrams](docs/diagrams), the real code, and exercises. This README is the
> quick reference; the textbook is the deep dive.

> 📚 **Companion book.** This part is Chapter 20 of *How LLMs Work — From Zero to
> Your Own Transformer* by Andrey Sapunov
> ([EN](https://www.amazon.com/dp/B0H7BPJLHC) ·
> [ES](https://www.amazon.com/dp/B0H7C1D3NT) ·
> [ES/amazon.es](https://www.amazon.es/dp/B0H7C1D3NT)) — see the
> [repository README](../README.md#the-companion-book).

---

## What is RAG, and why?

A language model only knows what was baked into its weights during training. If
you ask about *your* documents, it cannot help — and a small model will simply
make something up.

**Retrieval-Augmented Generation** fixes this by splitting the job in two:

1. **Retrieve** the passages from your own corpus that are most relevant to the
   question (here: with classic keyword search, BM25).
2. **Generate** an answer by giving those passages to the language model *inside
   the prompt*, and asking it to answer using them.

The model no longer has to *remember* facts — it just has to *read* the few
passages it was handed. Retrieval does the "knowing", generation does the
"phrasing". This is why RAG works even with a tiny local model: the quality of
the *retrieved context* matters more than the size of the model.

---

## The pipeline, stage by stage

Each stage maps to one file under [`Sources/rag/`](Sources/rag). The code is
deliberately over-commented for teaching.

### 1. Corpus → chunks ([`Corpus.swift`](Sources/rag/Corpus.swift))

Every `*.txt` file under [`corpus/`](corpus) is read, its whitespace is
normalized, and it is cut into **overlapping windows** ("chunks") of about
`chunkSize` characters (default **800**) that share `overlap` characters
(default **150**). Each chunk remembers its **source file** and **character
position** so the answer can cite where it came from.

Why chunk? Retrieval should return a *focused passage*, not a whole file, and
the language model's context window is tiny — it could not read a whole file
even if we wanted it to. The overlap keeps a fact that straddles a boundary
intact in at least one chunk.

### 2. Build the index ("creating the model") ([`BM25.swift`](Sources/rag/BM25.swift))

We build an **inverted index**: a map from each term to the list of chunks that
contain it (with per-chunk term counts). Together with each chunk's length and
the average length, this is everything **BM25** needs to score a chunk for a
query using three signals:

- **term frequency** — how often a query word appears in the chunk;
- **document frequency** — in how many chunks the word appears at all (rarer =
  more informative, via the IDF term);
- **document length** — longer chunks are penalized so they don't win just by
  being big.

The index is saved to **`index.json`** and **reused** on the next run if the
corpus and chunking parameters are unchanged (detected via a cheap fingerprint
of file paths/sizes/mtimes). No embedding model is involved at any point.

> The retrieval "analyzer" (lowercase, split on non-letters, drop stopwords) is
> **separate** from the Llama BPE tokenizer. Search and generation tokenize text
> differently — that is normal.

### 3. Retrieve ([`RAG.swift`](Sources/rag/RAG.swift))

For a question we score every chunk that shares a term with it and keep the
**top-k** (default **4**). You can preview this stage with no model loaded:

```sh
rag search "what do honey bees collect?"
```

### 4. Build the prompt ([`RAG.swift`](Sources/rag/RAG.swift))

We paste the retrieved chunks in front of the question with a short, plain
instruction:

```
Answer the question using only the notes below.

Notes:
- <retrieved chunk 1>
- <retrieved chunk 2>
...

Question: <your question>
Answer:
```

Because the TinyStories context window is only **256 tokens**, we **budget** the
prompt: we reserve room for the answer and add as many chunks as fit, truncating
the last one. (We still *show* all top-k chunks as sources; we just feed the
model as much as fits. With the 110M/15M models this is often ~1 chunk — a hard
limit of the model, not of the retrieval.)

### 5. Generate ([`LlamaEngine.swift`](Sources/rag/LlamaEngine.swift) + the vendored engine)

The prompt runs through the local Llama-2 engine with **greedy (argmax)**
decoding — fully deterministic, which is exactly what you want for QA. The
engine itself is `vendor/llama2.swift`, used **as-is through its public API**;
our wrapper's only jobs are to load the files, keep the model bytes alive (the
engine holds pointers into them), and strip the echoed prompt from the output.

### 6. Cite the sources

Finally we print the answer followed by the chunks it was drawn from (file +
BM25 score + a snippet), so every answer is traceable to the corpus.

---

## Quick start

```sh
./run.sh
```

That's it. On first run `run.sh` calls `setup.sh`, which downloads the model +
tokenizer, builds the project in release mode, and builds the index — then drops
you into the chat REPL. All three scripts are **smart and idempotent**: they check
what is already done and skip it, so they are safe to re-run.

> **First-run tip — use the small model.** The default is `stories110M` (~418 MB,
> slower on CPU). For a fast first run use the 15M model:
> ```sh
> RAG_SMALL=1 ./run.sh
> ```

The three scripts:

| Script | What it does |
| --- | --- |
| `./setup.sh` | One-time prep: checks the toolchain, downloads the model, builds, indexes. `--force` redoes everything. |
| `./run.sh` | Ensures setup, then launches the program. Forwards args: `./run.sh ask "…"`. |
| `./examples.sh` | A menu of guided demos that pair with the textbook (`./examples.sh` to list them). |

Try the guided demos — the retrieval-only ones need no model download:

```sh
./examples.sh search-bees      # see BM25 retrieval, no model needed
./examples.sh ask-lava         # full pipeline (downloads the model)
```

Then ask away:

```
> What do honey bees collect to make honey?
answer: ...
— sources (top 4 by BM25; 1 fed to the model) —
  1. honey_bees.txt  [BM25 3.745, chunk #6 @ char 1300]
     "...nectar, a sweet liquid that the bees carry home..."
  ...
> exit
```

### Without run.sh (manual)

```sh
# 1. Get the model + tokenizer somewhere (any llama2.c .bin checkpoint works):
mkdir -p models
curl -fL -o models/model.bin     https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl -fL -o models/tokenizer.bin https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin

# 2. Build:
swift build -c release

# 3. Use it:
.build/release/rag index                 # build the BM25 index
.build/release/rag search "volcanoes"    # retrieval only (no model)
.build/release/rag ask "what is lava?"   # one-shot Q&A
.build/release/rag                       # interactive REPL (== `chat`)
```

---

## Commands

| Command            | What it does                                                        |
| ------------------ | ------------------------------------------------------------------- |
| `rag index`        | (Re)build the BM25 index from the corpus and report stats.          |
| `rag chat`         | Build the index if needed, load the model, start the REPL.          |
| `rag ask <q>`      | Answer one question and exit.                                       |
| `rag search <q>`   | Show the top-k retrieved chunks only — **no model needed**.          |
| `rag` (no args)    | Same as `chat`.                                                     |
| `rag help`         | Usage.                                                              |

---

## Configuration

Everything lives in one place: [`Config.swift`](Sources/rag/Config.swift). Each
setting has a default and an environment-variable override (no recompiling
needed):

| Variable             | Default             | Meaning                                            |
| -------------------- | ------------------- | -------------------------------------------------- |
| `RAG_MODEL`          | `models/model.bin`  | Llama-2 checkpoint (fp32 v1 **or** Q8_0 v2; auto). |
| `RAG_TOKENIZER`      | `models/tokenizer.bin` | llama2.c `tokenizer.bin`.                        |
| `RAG_CORPUS`         | `corpus`            | Folder scanned (recursively) for `*.txt`.          |
| `RAG_INDEX`          | `index.json`        | Where the index cache is stored.                   |
| `RAG_CHUNK`          | `800`               | Chunk size in characters.                          |
| `RAG_OVERLAP`        | `150`               | Overlap between consecutive chunks.                |
| `RAG_TOPK`           | `4`                 | How many chunks to retrieve.                       |
| `RAG_BM25_K1`        | `1.2`               | BM25 term-frequency saturation.                    |
| `RAG_BM25_B`         | `0.75`              | BM25 length normalization (0–1).                   |
| `RAG_MAX_NEW_TOKENS` | `120`               | Max tokens to generate (also capped by context).   |
| `RAG_DEBUG`          | (unset)             | Set to `1` to print the exact prompt sent.         |

Example:

```sh
RAG_TOPK=6 RAG_MAX_NEW_TOKENS=80 RAG_DEBUG=1 .build/release/rag ask "how do volcanoes erupt?"
```

---

## Adding your own documents

Drop any UTF-8 `.txt` files into [`corpus/`](corpus) (subfolders are fine — the
scan is recursive) and re-run. The index rebuilds automatically when it notices
the corpus changed; you can also force it with `rag index` or by deleting
`index.json`. To point at a different folder entirely:

```sh
RAG_CORPUS=/path/to/my/notes .build/release/rag ask "..."
```

The three example files in `corpus/` (`honey_bees.txt`, `volcanoes.txt`,
`bicycles.txt`) are original, public-domain explanatory texts written for this
demo. They are intentionally on **distinct topics** so you can clearly see BM25
route each question to the right document.

---

## Honest limitations

This project is about **showing how RAG fits together**, not about answer
quality. The retrieval is solid; the generator is deliberately tiny.

- **Model size.** TinyStories 15M/110M models are minute by modern standards and
  were trained only on simple synthetic children's stories. Their world
  knowledge and vocabulary are very limited.
- **Not instruction-tuned.** They were never trained to "follow instructions" or
  to "answer using the notes". They will frequently drift into story-telling.
  The prompt format is kept simple precisely because elaborate instructions
  would not help.
- **256-token context.** Prompt + answer must fit in 256 tokens, so in practice
  only ~1 retrieved chunk reaches the model. The *retrieval* still surfaces all
  top-k chunks (shown as sources); the model just can't read them all.
- **Greedy decoding.** Deterministic and robust, but never "creative". Good for
  reproducible QA, by design.

If you swap in a larger llama2.c-format checkpoint with a bigger context window
(any fp32 v1 or Q8_0 v2 export works — the format is auto-detected), the same
pipeline immediately produces much better answers, with **no code changes**.

---

## Project layout

```
swift-rag/
├── Package.swift              # one executable target, zero dependencies
├── setup.sh                   # smart, idempotent: toolchain + download + build + index
├── run.sh                     # ensure setup, then launch (forwards args)
├── examples.sh                # menu of guided demos that pair with the textbook
├── corpus/                    # example .txt documents (add your own here)
├── docs/
│   ├── TEXTBOOK.md            # the full chapter-by-chapter guide to this project
│   └── diagrams/              # hand-drawn SVG infographics used by the textbook
├── Sources/rag/
│   ├── Config.swift           # ALL settings in one place
│   ├── Corpus.swift           # load + normalize + chunk the corpus
│   ├── BM25.swift             # inverted index + BM25 ranking + JSON cache
│   ├── LlamaEngine.swift      # Foundation wrapper around the vendored engine
│   ├── RAG.swift              # retrieve → build prompt → generate → cite
│   ├── Errors.swift           # shared, user-facing error type
│   ├── main.swift             # CLI (index / chat / ask / search / REPL)
│   └── vendor/
│       └── llama2.swift       # VENDORED engine (Apache-2.0) — used as-is
├── NOTICE                     # attribution for the vendored engine + models
└── index.json                # generated BM25 index cache (git-ignored)
```

---

## The inference engine (vendored)

`Sources/rag/vendor/llama2.swift` is copied **verbatim** from
`asaptf/swift-os` (`userland/lib/llama2.swift`) and is licensed **Apache-2.0**
(its SPDX header is preserved). We do not modify its numerics; we only call its
public interface:

- `Llama2(modelBytes:)` — fp32 "v1" checkpoint (28-byte header).
- `QLlama2(modelBytes:)` + `QLlama2.isQuantized(_:)` — Q8_0 "v2" checkpoint
  (256-byte header, `"ak42"` magic). We **auto-detect** which one a file is.
- `LlamaTokenizer(tokenizerBytes:vocabSize:)` — the SentencePiece-style BPE.
- `llamaGenerate(_:_:prompt:steps:emit:)` — greedy decoding, streaming pieces.

The engine is intentionally **Foundation-free and I/O-free**: the caller must
read the bytes and hand it raw pointers. Our wrapper does that, and crucially
**keeps the model buffer alive** for the engine's lifetime, because the engine
stores pointers *into* that buffer (it slices the weights out; it does not
copy). See the comments in [`LlamaEngine.swift`](Sources/rag/LlamaEngine.swift).

See [`NOTICE`](NOTICE) for the full attribution chain (Karpathy's `llama2.c` →
the swift-os port → this demo) and the model/tokenizer provenance.

---

## Optional advanced mode: dense (embedding) retrieval

> **Documented, not implemented** — on purpose, so the vendored engine stays
> pristine. Here is exactly how you would add it.

BM25 matches *words*. A "dense" retriever instead compares *meaning* by turning
each chunk and the question into a vector ("embedding") and ranking by cosine
similarity. You don't need a separate embedding model — the Llama model already
computes a hidden state that *is* an embedding. The steps:

1. **Expose the hidden state.** In `vendor/llama2.swift`, `forward()` ends with:
   ```swift
   rmsnorm(x, x, w.rmsFinal, dim)            // final normalized hidden state `x`
   matmul(logits, x, w.wcls, dim, cfg.vocabSize)
   return UnsafePointer(logits)
   ```
   Add a way to read `x` (the `dim`-length vector) **after `rmsFinal` and before
   the classifier** — e.g. a second method `func embed(token:pos:) -> [Float]`
   that runs the same body but returns a copy of `x` instead of the logits.

2. **Embed a piece of text** by running its tokens through the model and
   **averaging** the per-token hidden states into one `dim`-length vector
   (mean pooling).

3. **Index**: embed every chunk once; store the vectors.

4. **Retrieve**: embed the question, then rank chunks by **cosine similarity**
   `dot(a,b) / (‖a‖·‖b‖)` instead of BM25.

This nicely demonstrates that **hidden states are embeddings**. Be warned: with
a *tiny* model these embeddings are weak, so for this demo BM25 actually
retrieves **better** — which is itself a useful lesson about when lexical search
beats small-model dense search.

---

## Requirements & platforms

- A Swift toolchain (Swift 5.9+; tested with Swift 6.x). `swift --version`.
- macOS or Linux. The only platform-specific code is importing `Darwin` vs
  `Glibc` for `fflush` (handled with `#if canImport`).
- `curl` for the model download (only needed once; or place files manually).

## License

Apache-2.0 for this project's own code; the vendored engine is Apache-2.0; the
downloaded models/tokenizer belong to their respective authors. See
[`NOTICE`](NOTICE).
