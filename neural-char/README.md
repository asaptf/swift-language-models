# NeuralChar — how neural-network training works, from scratch in pure Swift

An educational project that shows **what happens inside a neural network when it
learns** — not by calling a framework, but by building the machinery ourselves.

We first write a tiny **automatic-differentiation engine** (an "autograd", in the
style of Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd)),
prove it computes correct gradients, and then use it to train a **character-level
language model** that generates new text one character at a time.

Everything is **pure Swift + Foundation**: no external packages, no Apple-only
frameworks (no Accelerate, Metal, or MLX). It builds and runs identically on
**Linux and macOS**.

> 📖 **Want the full story?** [`docs/TEXTBOOK.md`](docs/TEXTBOOK.md) is a complete,
> illustrated build-it-yourself guide to backpropagation — read it top to bottom
> like a textbook. This README is just the map.

> 📚 **Companion book.** This part backs Chapters 6–7 of *How LLMs Work — From
> Zero to Your Own Transformer* by Andrey Sapunov
> ([EN](https://www.amazon.com/dp/B0H7BPJLHC) ·
> [ES](https://www.amazon.com/dp/B0H7C1D3NT) ·
> [ES/amazon.es](https://www.amazon.es/dp/B0H7C1D3NT)) — see the
> [repository README](../README.md#the-companion-book).

---

## Quick start

From inside this `neural-char/` folder, the smart scripts are the easiest path
(they check your toolchain, build in **release**, and run):

```bash
./run.sh                          # full demo on the built-in sample (all six stages)
./examples.sh                     # a menu of guided experiments
./examples.sh hello               # fastest taste: gradient check + a short bigram (~1s)
./run.sh path/to/your.txt         # train on your own UTF-8 text file
./run.sh --help                   # every command-line option
```

Prefer the raw commands? They work too:

```bash
swift run -c release                          # built-in sample
swift run -c release NeuralChar your.txt --steps 4000
```

> ⚠️ **Use release mode.** Scalar autograd allocates one object per arithmetic
> operation, so the MLP stage is many times faster optimized. `./run.sh` always
> builds release for you; plain `swift run` (debug) is much slower for Stage 6.

The program runs six stages in order and prints a labeled result after each.
The whole thing finishes in a few seconds plus ~10–15 s for the MLP (in release).

### Command-line options

| Flag | Meaning | Default |
|---|---|---|
| `[textfile]` or `--file <path>` | train on your own UTF-8 text | built-in sample |
| `--epochs <n>` | bigram training epochs | 100 |
| `--steps <n>` | MLP training steps | 2500 |
| `--skip-mlp` | skip the slower MLP stage (fast demo) | off |
| `--temps <a,b,...>` | sampling temperatures | `0.5,1.0` |
| `--gen <n>` | characters generated per sample | 240 |
| `--seed <n>` | PRNG seed (reproducibility) | 1234567 |

---

## Why scalar autograd? (and why it's slow)

Real frameworks differentiate operations on big **arrays** (tensors) running on a
GPU. To keep the *ideas* visible and the code dependency-free, we differentiate
operations on single **scalars** (`Double`s) on the CPU. The math of
backpropagation is **exactly the same** — we have just traded speed for clarity.
The cost is that every `+`, `*`, `tanh`, … allocates a small heap object, so
training is orders of magnitude slower than a tensor library. That is a fine
trade for a teaching tool; it is not how you would build a production model.

---

## Project layout

| File | What it contains |
|------|------------------|
| `Sources/NeuralChar/Random.swift`    | A small seedable PRNG (`SplitMix64`) so every run is **reproducible**, plus helpers for uniform sampling and drawing from a categorical distribution. |
| `Sources/NeuralChar/Value.swift`     | **Stage 1.** The autograd engine: the `Value` type, the elementary operations and their derivatives, and the `backward()` pass. The heart of the project. |
| `Sources/NeuralChar/GradCheck.swift` | **Stage 2.** Verifies the engine by comparing its analytic gradients against numerical (finite-difference) estimates. |
| `Sources/NeuralChar/TextData.swift`  | **Stage 3.** Loads the training text and builds the character `Vocabulary` (the `char ↔ index` maps). |
| `Sources/NeuralChar/Bigram.swift`    | **Stages 4 & 5.** The neural bigram model: softmax + cross-entropy, full-batch gradient descent, and temperature-based text generation. |
| `Sources/NeuralChar/MLP.swift`       | **Stage 6.** A multi-layer perceptron: character embeddings + a `tanh` hidden layer, trained with mini-batch SGD. |
| `Sources/NeuralChar/CLI.swift`       | A tiny dependency-free command-line option parser (`--epochs`, `--steps`, `--skip-mlp`, …). |
| `Sources/NeuralChar/main.swift`      | The entry point. Parses options, then runs and prints all six stages. |
| `setup.sh` · `run.sh` · `examples.sh` | Smart shell scripts: check the toolchain, build release, and run the demo or guided experiments. |
| `docs/TEXTBOOK.md`                   | The full illustrated guide — read this to actually *learn* the material. |
| `docs/diagrams/*.svg`                | The infographics embedded in the textbook (also viewable on their own). |

> The standalone `../ngram.swift` script (one folder up) solves the *same*
> next-character task by **counting** frequencies instead of learning weights.
> Comparing it to this project is the whole point — see the bottom of this file.

---

## The six stages

### Stage 1 — A scalar reverse-mode autograd engine (`Value.swift`)

A `Value` is one node in a **computation graph**. It stores its forward number
(`data`), its gradient (`grad` = ∂loss/∂this), the child nodes that produced it,
and a closure holding the **backward rule** for the operation that created it.

As you do arithmetic, the graph records itself. Each operation knows only its own
**local derivative**:

| Operation | Forward | Local derivative |
|-----------|---------|------------------|
| `a + b`   | `a + b` | `∂/∂a = 1`, `∂/∂b = 1` |
| `a * b`   | `a * b` | `∂/∂a = b`, `∂/∂b = a` |
| `a.pow(k)`| `a^k`   | `k · a^(k-1)` |
| `a.tanh()`| `tanh a`| `1 - tanh²a` |
| `a.exp()` | `eᵃ`    | `eᵃ` |
| `a.log()` | `ln a`  | `1/a` |

Subtraction, negation, and division are *derived* from these primitives
(`a - b = a + (-b)`, `a / b = a · b⁻¹`), so they need no new backward rule —
the chain rule composes automatically. That is the whole point of an autograd.

`backward()` then:
1. **Topologically sorts** the graph (iteratively, to avoid stack overflow on
   deep graphs) so every node comes after its children.
2. Seeds the output gradient to 1 and walks the nodes in reverse, letting each
   node push its gradient into its children via the chain rule.

> Implementation note: each backward closure captures only a node's *children*
> and receives the upstream gradient as a parameter. This keeps the graph a
> cycle-free tree of strong references (no ARC retain cycles / memory leaks).

**What you'll see:** the gradients of `L = (a*b + c) * -2` print as
`dL/da = 6, dL/db = -4, dL/dc = -2`, all produced automatically.

### Stage 2 — Gradient checking (`GradCheck.swift`)

How do we know the hand-derived backward rules are right? We compare two
independent ways of getting a derivative:

* **Analytic** — what our engine computes via `backward()`.
* **Numerical** — the definition of a derivative, via central differences:
  `df/dx ≈ (f(x+ε) − f(x−ε)) / 2ε`.

We run a single expression that exercises **every** operation and print a table.

**What you'll see:** analytic and numerical gradients agree to ~1e-11, and the
stage reports `PASS`. The engine is trustworthy.

### Stage 3 — Data & vocabulary (`TextData.swift`)

Neural networks consume numbers, so we map characters to integer ids. We collect
the unique characters of the text, sort them (for reproducibility), and build two
lookup tables: `stoi` (char → index) and `itos` (index → char).

**What you'll see:** the character count, the vocabulary size, the vocabulary
itself, and the first few encoded ids.

### Stage 4 — The neural bigram model (`Bigram.swift`)

The simplest language model: predict the next character from the **single**
current character. One trainable matrix `W` of shape `[vocab × vocab]`; row `i`
holds the scores ("logits") for what follows character `i`.

* **softmax** turns a row of logits into a probability distribution.
* **cross-entropy** (`loss = logsumexp(logits) − logit_target`) measures how
  surprised the model is by the true next character.
* **gradient descent** nudges `W` to reduce that loss.

We initialize `W` to zeros, so the model starts at the **uniform distribution**
and its initial loss is *exactly* `ln(vocab)` — the score of pure guessing.
Watching the loss drop below that line is direct proof of learning.

**What you'll see (built-in sample, vocab = 29):**

```
Baseline (uniform guessing) loss = ln(29) = 3.3673
  epoch    0   loss = 3.3673
  epoch   10   loss = 1.7739
  ...
  epoch  100   loss = 1.3492
```

### Stage 5 — Generating text from the bigram (`Bigram.swift`)

Sampling is **autoregressive**: pick a character, feed it back in, pick the next,
and so on. **Temperature** rescales the logits before softmax — below 1 makes the
output more predictable, above 1 makes it more random.

**What you'll see:** locally plausible letter pairs and word fragments
(`the`, `fox`, `dog`, `lazy`, `quick`). Because the bigram remembers only one
character, it loops on `the the the` at low temperature — a vivid illustration of
its blindness to longer context, which motivates Stage 6.

### Stage 6 — The MLP: more context, more coherence (`MLP.swift`)

A multi-layer perceptron in the style of Bengio et al. (2003), the ancestor of
modern language models:

```
last `blockSize` chars → embedding lookup → concat → tanh(W1·x + b1) → W2·h + b2 → softmax
```

Each character gets a learned **embedding vector**; a hidden `tanh` layer mixes
the context; an output layer produces next-character logits. Same loss, same
autograd — just a bigger forward graph. It trains with **mini-batch SGD** (a
small random subset of examples per step) and a decaying learning rate.

**What you'll see:** a much lower loss (≈ 0.3 vs the bigram's ≈ 1.35) and clearly
more word-like text. On the built-in sample, at temperature 0.5:

```
the quick fox and the dog jumps over the lazy dog and back.
the dog jumps over the quick brown fox jumps over the quick fox and the end.
```

Real words, near-grammatical sentences — the payoff of conditioning on more
context.

---

## Tuning the demo

The knobs live in `main.swift` (and are passed into the model/training calls):

* **Bigram:** `epochs`, `learningRate` in the `bigram.train(...)` call.
* **MLP:** `blockSize` (context length), `embDim`, `hidden`, `batchSize`,
  `steps`, `learningRate` in the `MLPModel(...)` / `mlp.train(...)` calls.
* **Generation:** the `temperature` values and `count` in the `generate(...)`
  calls.
* **Reproducibility:** change the seed in `Random.swift` (`SplitMix64(seed:)`)
  to get a different—but still repeatable—run.

Bigger `hidden`, `embDim`, and `steps` lower the loss further at the cost of
runtime (remember: scalar autograd). Feeding a larger, richer text file makes the
generated samples much more interesting.

---

## How this compares to `../ngram.swift`

Both programs are character-level models that predict the next character; they
differ in **how** they obtain the next-character distribution:

| | `../ngram.swift` | this project (`neural-char/`) |
|---|---|---|
| Approach | **Count** how often each context is followed by each character | **Learn** weights by gradient descent |
| Math | Frequencies → normalize → sample | autograd → softmax → cross-entropy → SGD |
| Speed | Instant | Slower (scalar autograd) |
| Unseen context | Dead end (must stop) | Always produces a distribution |
| What it teaches | The statistical *target* a model is trying to match | *How* a model is actually trained to match it |

Reading them side by side connects "what we want the probabilities to be" with
"how a network learns those probabilities."

---

## Further reading

* Andrej Karpathy — **micrograd** (the autograd engine this Stage 1 mirrors).
* Andrej Karpathy — **makemore** (the bigram → MLP progression of Stages 4–6).
* Bengio, Ducharme, Vincent & Jauvin (2003) — *A Neural Probabilistic Language
  Model* (the design behind the Stage 6 MLP).
