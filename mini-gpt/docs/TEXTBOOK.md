# MiniGPT — A Build-It-Yourself Guide to the Transformer

*A textbook companion to the MiniGPT project. It explains, from the ground up, how a
GPT-style language model works — and walks through the exact Swift + MLX code that
implements one you can train on your laptop in under a minute.*

---

## How to read this guide

This is written to be read **top to bottom, like a textbook**. Each chapter builds on
the previous one. You do not need prior machine-learning experience — only some comfort
reading code. Wherever a concept appears, you will find:

- 🎯 **the intuition** — what problem the piece solves, in plain language;
- 🧮 **the mechanics** — the actual math/tensor operations, with a diagram;
- 💻 **the code** — the real lines from this project that implement it;
- ✅ **a check** — a question to test understanding before moving on.

> 💡 **Callouts** like this one add intuition, history, or a "why is it like that?" aside.
> ⚠️ Callouts like *this* warn about a common confusion or a subtle bug.

### Table of contents

0. [Setup — running the examples](#chapter-0--setup--running-the-examples)
1. [The big picture — language modelling as a guessing game](#chapter-1--the-big-picture)
2. [Data — turning text into tensors](#chapter-2--data--turning-text-into-tensors)
3. [Embeddings — meaning and position](#chapter-3--embeddings--meaning-and-position)
4. [Attention — the heart of the Transformer](#chapter-4--attention--the-heart-of-the-transformer)
5. [The MLP — thinking at each position](#chapter-5--the-mlp--thinking-at-each-position)
6. [The block — residuals and normalisation](#chapter-6--the-block--residuals-and-normalisation)
7. [The full model — and where the parameters live](#chapter-7--the-full-model)
8. [Training — loss, gradients, and the optimiser](#chapter-8--training)
9. [Generation — sampling new text](#chapter-9--generation)
10. [Experiments — reading the loss curve](#chapter-10--experiments)
11. [Glossary & further reading](#chapter-11--glossary--further-reading)
- [Appendix A — shape cheat-sheet](#appendix-a--shape-cheat-sheet)
- [Appendix B — the MLX API we used](#appendix-b--the-mlx-api-we-used)

### Notation used throughout

| Symbol | Meaning | Default in this project |
|---|---|---|
| `B` | batch size — sequences processed in parallel | 32 |
| `T` | time / sequence length (a.k.a. `blockSize`) | 64 |
| `C` | channels — the model width (a.k.a. `nEmbd`) | 128 |
| `V` | vocabulary size — number of distinct characters | 60 (built-in sample) |
| `h` | number of attention heads (`nHead`) | 4 |
| `d` | per-head dimension (`headDim = C / h`) | 32 |
| `L` | number of Transformer blocks (`nLayer`) | 4 |

---

## Chapter 0 — Setup — running the examples

You will get far more out of this guide if you **run things as you read**. From the
project folder:

```bash
./run.sh                          # smart launcher: installs what's missing, builds, runs
./examples.sh                     # a menu of guided experiments
./examples.sh hello               # the fastest possible end-to-end run
```

`run.sh` checks your machine, installs the bits SwiftPM cannot install itself (notably
the Metal shader toolchain), builds in release mode, compiles the GPU shader library, and
then launches the model. Everything after that is just MiniGPT with whatever flags you pass:

```bash
./run.sh --steps 1500 --temperature 0.7 --top-k 20 --prompt "MENENIUS:"
```

> ⚙️ **Why a launcher script at all?** MLX runs its kernels on the Apple GPU via a
> compiled Metal library. Xcode builds that library automatically, but the command-line
> Swift Package Manager does not. `run.sh`/`prepare_metal.sh` close that gap. The full
> story is in the project [README](../README.md).

Hardware: any Apple-Silicon Mac. The whole point of MLX is that the same array code runs
on the GPU with no CUDA, no servers, and no cloud.

---

## Chapter 1 — The big picture

### 1.1 One task to rule them all

A language model does exactly one thing:

> **Given the text so far, predict the next token.**

That is the entire objective. "Token" can mean a word, a sub-word, or — in our case — a
single **character**. Everything in this project exists to make that one prediction better.

It is surprising how much falls out of this. To predict the next character of Shakespeare
well, a model has to learn spelling, where spaces go, that lines start with capitals, that
`ROMEO:` is followed by a newline, and so on. The "predict the next character" game quietly
forces the model to absorb the structure of the text.

> 💡 **Why characters?** Word-level models need a huge vocabulary and a tokenizer.
> Character-level models have a tiny vocabulary (here, 60 symbols), need no external
> tokenizer, and make the whole pipeline transparent — perfect for learning. The trade-off
> is that the model must spend capacity learning to spell. For a teaching model that is a
> feature, not a bug: you can *watch* it learn to spell.

### 1.2 The shape of the whole thing

Here is the entire model end to end. We will spend the rest of the guide unpacking each box.

![Model architecture from input ids to logits](diagrams/architecture.svg)

*The model is a sandwich: embeddings turn ids into vectors at the top, a stack of identical
Transformer blocks refines those vectors in the middle, and a linear "head" turns them back
into one score per possible next character at the bottom.*

Read it as a pipeline of tensor shapes:

```
ids [B,T]  →  embeddings [B,T,C]  →  (block ×L) [B,T,C]  →  norm [B,T,C]  →  head [B,T,V]
```

The only shape that changes is the last one: at the very end we go from the model width `C`
to the vocabulary size `V`, producing a **logit** (an unnormalised score) for every possible
next character, at every position, for every sequence in the batch.

✅ **Check:** if `B=32`, `T=64`, and `V=60`, how many numbers are in the output tensor?
*(Answer: 32 × 64 × 60 = 122,880 logits — one prediction-distribution per position.)*

---

## Chapter 2 — Data — turning text into tensors

A neural network only understands numbers. Chapter 2 is the bridge from a string of text to
the integer tensors the model consumes. All of this lives in
[`Corpus.swift`](../Sources/MiniGPT/Corpus.swift).

### 2.1 The vocabulary

We scan the text, collect every **unique character**, and sort them. Their positions in that
sorted list become their integer ids. Sorting makes the mapping deterministic — the same text
always produces the same vocabulary, so runs are reproducible.

```swift
// Vocabulary = sorted unique characters. Index in the list = the character's id.
let uniqueCharacters = Array(Set(text)).sorted()
self.itos = uniqueCharacters                 // id  -> character
var mapping = [Character: Int]()
for (index, character) in uniqueCharacters.enumerated() {
    mapping[character] = index               // character -> id
}
```

`itos` ("id to string") and `stoi` ("string to id") are the two directions of the dictionary.
Encoding a string is then just a lookup per character, and decoding is the reverse.

### 2.2 From text to a training batch

This is the most important picture in the chapter. We pick random windows of the text. For
each window, the input `x` is `blockSize` characters and the target `y` is **the same window
shifted left by one** — so at every position, the label is literally the next character.

![From text to vocabulary to a shifted training batch](diagrams/tokenization.svg)

*Each amber arrow is one supervised example: "given everything up to here, the next character
is …". A single 64-character window therefore contains 64 training signals at once.*

```swift
for _ in 0 ..< config.batchSize {
    let i = Int.random(in: 0 ... maxStart)
    xFlat.append(contentsOf: data[i ..< i + blockSize])          // context
    yFlat.append(contentsOf: data[(i + 1) ..< (i + 1 + blockSize)]) // next-char targets
}
let x = MLXArray(xFlat, [config.batchSize, blockSize])  // [B, T] of Int32
let y = MLXArray(yFlat, [config.batchSize, blockSize])  // [B, T] of Int32
```

> 💡 **Why predict at *every* position, not just the last?** Because it is almost free and
> hugely efficient. One forward pass over a `[B,T]` batch produces `B×T` predictions and
> therefore `B×T` training signals. The causal mask (Chapter 4) is what makes this honest:
> the prediction at position `t` is only allowed to use positions `≤ t`.

### 2.3 Train / validation split

We keep the first 90% of the text for training and hold out the last 10% as a **validation
set** the model never trains on. Comparing loss on the two tells us whether the model is
genuinely learning patterns (both losses fall) or just memorising (training loss falls,
validation loss rises). We will see exactly that happen in Chapter 10.

✅ **Check:** with `blockSize = 64`, why must every window start at an index `≤ len(data) − 65`?
*(Because `y` needs one character beyond the end of `x`, so we need 65 characters available.)*

---

## Chapter 3 — Embeddings — meaning and position

The model cannot do arithmetic on a character id like `42` directly — the number is arbitrary.
So the first thing it does is replace each id with a **learned vector** of length `C`. Two
lookup tables are involved.

![Token and positional embeddings, added together](diagrams/embeddings.svg)

### 3.1 Token embeddings — *what*

A `[V, C]` table with one row per character. Looking up a token id returns its row. These rows
are parameters: training nudges them so that characters used in similar ways end up with
similar vectors.

### 3.2 Positional embeddings — *where*

Here is a subtlety that trips up many newcomers: **attention has no inherent sense of order.**
As we will see, it treats its input as a *set* of positions and computes weighted averages —
shuffling the positions would shuffle the outputs but not otherwise confuse it. Yet "the cat
sat" and "sat the cat" mean different things. So we must *inject* order explicitly.

We do this with a second `[blockSize, C]` table, indexed by **position** `0, 1, 2, …` rather
than by character. Position 0 always adds the same learned vector, position 1 another, and so on.

### 3.3 Adding them

We simply **add** the token vector and the position vector. The sum carries both *which*
character this is and *where* it sits.

```swift
let tokenVectors = tokenEmbedding(idx)              // [B, T, C]  — what
let positions = MLXArray(0 ..< T)
let positionVectors = positionEmbedding(positions)  // [T, C]     — where
var x = tokenVectors + positionVectors              // broadcast over the batch → [B, T, C]
```

> 💡 **Addition, really?** It feels almost too casual, but it works: the network has plenty of
> capacity to disentangle the two signals because they live in the same `C`-dimensional space,
> and gradient descent shapes both tables to make that easy. Larger models often use fancier
> positional schemes (rotary, ALiBi), but learned additive positions are the original GPT recipe
> and are perfect here.

✅ **Check:** the positional table has exactly `blockSize` rows. What does that imply about the
longest context the model can ever handle? *(It can never see more than `blockSize` positions —
there is no row for position 64 if `blockSize = 64`. That is why generation crops its context.)*

---

## Chapter 4 — Attention — the heart of the Transformer

This is the chapter. Everything before fed the model vectors; attention is how those vectors
**talk to each other**. The code is in
[`CausalSelfAttention`](../Sources/MiniGPT/GPT.swift).

### 4.1 The intuition: query, key, value

Imagine each position in the sequence is a little person who wants to gather relevant context
from the people before them. Each one produces three vectors:

- a **query** — *"here's what I'm looking for."*
- a **key** — *"here's what I have to offer."*
- a **value** — *"here's the information I'll hand over if you pick me."*

Position *i* compares **its query** against **everyone's key** by a dot product. A big dot
product means "this key matches what I'm looking for." Those match scores are turned into
weights that sum to 1, and the output for position *i* is the weighted average of everyone's
**values**. In one sentence:

> Attention = *look up* the things that matter to me (via query·key), then *average in* their
> content (via the values).

### 4.2 The mechanics, step by step

![The attention computation: Q,K,V → scores → mask → softmax → weighted sum of V](diagrams/attention.svg)

Walking the diagram left to right:

1. **Project** the input `x` into three different views with three learned linear layers:
   `Q = x·Wq`, `K = x·Wk`, `V = x·Wv`.
2. **Score** every query against every key: `scores = Q · Kᵀ`. For `T` positions this is a
   `[T, T]` matrix; entry `(i, j)` is how strongly position *i* attends to position *j*.
3. **Scale** by `1/√d`. Without it, dot products over `d` dimensions grow large, the softmax
   saturates into a near-one-hot spike, and gradients vanish. Dividing by `√d` keeps the
   scores in a sane range.
4. **Mask** the future (Section 4.3).
5. **Softmax** each row so the weights are non-negative and sum to 1 — a genuine
   distribution over "where to look."
6. **Mix**: multiply the weights by `V` to get the output — each position becomes a weighted
   blend of the values it chose to attend to.

```swift
var q = queryProj(x)                       // [B, T, C]
var k = keyProj(x)
var v = valueProj(x)
// (reshape into heads — see 4.4) …
var scores = matmul(q, k.transposed(0, 1, 3, 2)) * scale   // Q·Kᵀ / √d → [B, h, T, T]
scores = scores + CausalSelfAttention.causalMask(T)        // hide the future
let weights = softmax(scores, axis: -1)                    // rows sum to 1
var out = matmul(weights, v)                               // weighted sum of values
```

### 4.3 Causal masking — no peeking at the future

When the model predicts the character at position `i`, it must use **only** positions `≤ i`.
If it could see position `i+1`, predicting the next character would be trivial cheating — and
useless at generation time, when the future does not exist yet.

We enforce this by adding a mask to the scores *before* the softmax: allowed cells get `0`,
forbidden (future) cells get a huge negative number. After the softmax, `e^(−∞) ≈ 0`, so the
forbidden weights vanish.

![The causal mask as a triangular grid](diagrams/causal-mask.svg)

```swift
static func causalMask(_ T: Int) -> MLXArray {
    let indices = MLXArray(0 ..< T)
    // mask[i, j] is "true" (a future cell) when the column j is past the row i:
    let isFuture =
        expandedDimensions(indices, axis: 1) .< expandedDimensions(indices, axis: 0)
    return isFuture.asType(DType.float32) * -1e9   // future → −1e9, past/self → 0
}
```

> ⚠️ **Why `−1e9` and not literal `−∞`?** A true `−∞` works on paper, but if an entire row
> were ever masked you would compute `−∞ − (−∞) = NaN` in the softmax. A large finite negative
> is numerically safe, and in causal masking every row keeps at least its diagonal entry, so
> no row is ever fully masked anyway.

### 4.4 Multiple heads — several conversations at once

One attention pattern per layer is limiting. Instead we split the `C`-dim vectors into `h`
smaller `d`-dim pieces and run attention **independently on each piece**, then glue the
results back together. Each "head" can specialise — one might track "the previous letter,"
another "the start of the current word."

![Splitting the channels into heads and reshaping tensors](diagrams/multihead.svg)

The split is pure reshaping — no data is copied or lost, we just regroup the same numbers:

```swift
// [B, T, C] → [B, T, h, d] → [B, h, T, d]   (move the head axis next to the batch)
q = q.reshaped([B, T, nHead, headDim]).transposed(0, 2, 1, 3)
// … attention happens with a [B, h, T, d] layout, independently per head …
// then glue back: [B, h, T, d] → [B, T, h, d] → [B, T, C]
out = out.transposed(0, 2, 1, 3).reshaped([B, T, C])
return outProj(out)                          // a final linear mixes information across heads
```

> 💡 **Hand-rolled on purpose.** MLX ships a fast fused `scaledDotProductAttention`. We do not
> use it here — writing the four steps out (`matmul → scale → mask → softmax → matmul`) is the
> entire point of a teaching model. In a production model you would switch to the fused kernel.

### 4.5 A note on cost

The score matrix is `[T, T]`, so attention's compute and memory grow with **T²**. That is why
`blockSize` is the single most expensive knob, and why long-context models are hard. With
`T = 64` it is trivial.

✅ **Check:** after the softmax, what do the numbers in one row of the weight matrix sum to,
and why can't any "future" column be nonzero? *(They sum to 1 — it's a distribution; future
columns were set to `−1e9` before the softmax, so they come out ≈ 0.)*

---

## Chapter 5 — The MLP — thinking at each position

Attention **moves information between** positions. The MLP (multi-layer perceptron, also called
the feed-forward network) then **processes** the information **at each position independently**.

The recipe is the classic one: expand the width by 4×, apply a non-linearity, project back down.

```swift
final class MLP: Module {
    let fc: Linear       // 128 → 512   (expand ×4)
    let proj: Linear     // 512 → 128   (project back)
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        proj(gelu(fc(x)))      // expand → GELU non-linearity → project
    }
}
```

The non-linearity is **GELU** — a smooth cousin of ReLU. Without a non-linearity, two stacked
linear layers would collapse into a single linear layer and the network could only ever learn
straight-line relationships. The 4× hidden layer gives the model room to compute richer
features before compressing back to width `C`.

> 💡 **Where the parameters hide.** The MLP is the *biggest* part of the model by parameter
> count — see the table in Chapter 7. Attention gets the glory, but most of the "knowledge"
> capacity lives in these feed-forward layers.

✅ **Check:** why is a non-linearity between the two `Linear` layers essential?
*(Two linear maps compose into one linear map; the GELU is what lets the block represent
non-linear functions.)*

---

## Chapter 6 — The block — residuals and normalisation

A Transformer **block** stacks the two ideas — attention then MLP — but the *way* they are
wrapped is what makes deep networks trainable.

![One Transformer block as a residual stream](diagrams/block.svg)

```swift
func callAsFunction(_ x: MLXArray) -> MLXArray {
    var x = x
    x = x + attn(ln1(x))   // communicate between positions, then add back
    x = x + mlp(ln2(x))    // think at each position, then add back
    return x
}
```

### 6.1 Residual connections — the gradient highway

Notice the `x = x + …` pattern. Each sub-layer computes a **change** to add to its input, not
a wholesale replacement. Picture a straight "stream" running through the network; each
sub-layer reaches in, reads a normalised copy, and adds its contribution back.

Why it matters: during training, gradients flow backward through that straight `+` path
**undiminished**. Without residuals, the gradient signal gets multiplied down layer after layer
and effectively vanishes — you simply cannot train a deep stack. Residual connections are the
single trick that made very deep networks practical.

### 6.2 Layer normalisation — keeping numbers sane

`LayerNorm` re-centres and re-scales each position's vector to roughly zero mean and unit
variance (then applies a learned scale and shift). It keeps activations in a healthy numerical
range so that no single dimension blows up and training stays stable.

We use **pre-norm**: normalise *before* each sub-layer (`attn(ln1(x))`), not after. Pre-norm
keeps the residual stream itself un-normalised and clean, which is what lets modern GPTs stack
dozens of layers without careful tuning.

✅ **Check:** if you deleted the two `x +` and just wrote `x = attn(ln1(x))` then
`x = mlp(ln2(x))`, what would break? *(The residual highway disappears; gradients would have to
pass through every sub-layer multiplicatively, and a deep stack would train very poorly.)*

---

## Chapter 7 — The full model

Stacking it all: embeddings, `L` blocks, a final LayerNorm, and the linear head.

```swift
func callAsFunction(_ idx: MLXArray) -> MLXArray {
    let T = idx.dim(1)
    let tokenVectors = tokenEmbedding(idx)               // [B, T, C]
    let positions = MLXArray(0 ..< T)
    var x = tokenVectors + positionEmbedding(positions)  // add position → [B, T, C]
    for block in blocks { x = block(x) }                 // L Transformer blocks
    x = lnFinal(x)                                       // final LayerNorm
    return head(x)                                       // [B, T, V] logits
}
```

### 7.1 Where the 814,848 parameters live

Counting parameters by hand is a great way to *feel* a model's shape. With `C=128`, `V=60`,
`blockSize=64`, `L=4`, `h=4` (so `d=32`), `mlpHidden=512`:

| Component | Formula | Parameters |
|---|---|---:|
| Token embedding | `V × C` = 60 × 128 | 7,680 |
| Positional embedding | `blockSize × C` = 64 × 128 | 8,192 |
| **Per block:** attention `Q,K,V,O` | `4 × (C × C)` = 4 × 16,384 | 65,536 |
| **Per block:** MLP `fc` + `proj` | `(C×4C + 4C) + (4C×C + C)` | 131,712 |
| **Per block:** two LayerNorms | `2 × (2C)` | 512 |
| **One block total** | | **197,760** |
| All blocks | `4 × 197,760` | 791,040 |
| Final LayerNorm | `2 × C` | 256 |
| Output head | `C × V` = 128 × 60 | 7,680 |
| **Total** | | **814,848** |

Two takeaways: (1) the **blocks dominate** — embeddings and the head are rounding error; and
(2) within a block, the **MLP is bigger than attention** (131,712 vs 65,536). The program prints
this exact number at startup so you can confirm it.

> 💡 **Scaling intuition.** Bumping `nEmbd` from 128 to 256 roughly **quadruples** the per-block
> cost (every `C×C` and `C×4C` term scales with `C²`). Adding layers scales it linearly. This is
> why `nEmbd` and `nLayer` are the knobs that most change training time.

---

## Chapter 8 — Training

Training is a loop: make a prediction, measure how wrong it is, compute which direction to nudge
every parameter, take a small step, repeat. The loop lives in
[`main.swift`](../Sources/MiniGPT/main.swift); the loss is in
[`Training.swift`](../Sources/MiniGPT/Training.swift).

```mermaid
flowchart LR
  A["sample batch (x, y)"] --> B["lossAndGrad(model, x, y)"]
  B -->|loss| C["print train/val<br/>every N steps"]
  B -->|gradients| D["optimizer.update(model, grads)"]
  D --> E["eval(model, optimizer)"]
  E --> A
```

### 8.1 The loss — cross-entropy

The model outputs logits; we want it to put high probability on the *true* next character.
**Cross-entropy** measures the surprise of the correct answer under the model's predicted
distribution. Low loss = the model was confident and right.

```swift
let logits = model(x)                              // [B, T, V]
let flatLogits = logits.reshaped([B * T, vocab])   // treat each position as one example
let flatTargets = y.reshaped([B * T])
return crossEntropy(logits: flatLogits, targets: flatTargets, reduction: .mean)
```

> 💡 **The sanity-check baseline.** An untrained model is just guessing uniformly among `V`
> characters, so its loss should start near `ln(V)`. For `V = 60`, that is `ln 60 ≈ 4.09` — and
> indeed the program reports a step-0 loss of about 4.19. If your fresh model started at, say,
> 50, you would *know* something was wired wrong before wasting any training time.

### 8.2 Gradients for free — autodiff

We never hand-derive a single derivative. MLX's `valueAndGrad` takes our loss function and
returns a new function that yields **both** the loss **and** its gradient with respect to every
parameter:

```swift
let lossAndGrad = valueAndGrad(model: model, lossFunction)
// … later, inside the loop:
let (_, grads) = lossAndGrad(model, x, y)
```

### 8.3 The optimiser — AdamW

The gradient says which way is "uphill" for each parameter; we step a little **downhill**.
**AdamW** is a robust default that adapts the step size per-parameter using running averages of
the gradient, plus a touch of weight decay (gentle shrinkage that curbs overfitting).

```swift
let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
optimizer.update(model: model, gradients: grads)
eval(model, optimizer)
```

### 8.4 Why `eval(model, optimizer)`?

MLX is **lazy**: operations build a computation graph and run only when a result is needed.
After each update we call `eval(...)` to force the GPU to actually execute that step and to
**free the graph** so memory stays flat across thousands of iterations. Forgetting this is the
classic MLX mistake — the program slows to a crawl as an ever-growing graph piles up.

✅ **Check:** the program prints `train loss` and `val loss` separately. Early on, both fall.
What does it mean once only `train` keeps falling? *(The model has started memorising the
training data rather than learning general patterns — overfitting. See Chapter 10.)*

---

## Chapter 9 — Generation

A trained model is a next-character oracle. To produce text we call it in a loop, feeding each
new character back in — **autoregressive** generation. The code is `generate(...)` and
`sampleNextCharacter(...)` in [`Training.swift`](../Sources/MiniGPT/Training.swift).

```mermaid
flowchart LR
  A["context =<br/>last blockSize chars"] --> B["model → logits"]
  B --> C["take last position<br/>[V] scores"]
  C --> D["÷ temperature"]
  D --> E["keep top-k"]
  E --> F["softmax → probs"]
  F --> G["sample 1 char"]
  G --> H["append to context"]
  H --> A
```

### 9.1 Why not just take the most likely character?

Always taking the single highest-scoring character (greedy decoding) makes text repetitive and
dull. Instead we **sample** from the probability distribution, with two dials to control how
adventurous the sampling is.

### 9.2 Temperature

Before the softmax we divide the logits by a **temperature** `τ`:

- `τ < 1` sharpens the distribution → safer, more repetitive, more "confident."
- `τ > 1` flattens it → more random, more surprising, more typos.
- `τ → 0` approaches greedy decoding.

### 9.3 Top-k

Optionally we keep only the `k` highest-scoring characters and zero out the rest before
sampling. This trims the long tail of unlikely (often garbage) characters while still allowing
variety among the plausible ones.

```swift
// temperature
for i in scores.indices { scores[i] /= temp }
// top-k: drop everything below the k-th largest score
if let k = topK, k > 0, k < scores.count {
    let kthLargest = scores.sorted(by: >)[k - 1]
    for i in scores.indices where scores[i] < kthLargest { scores[i] = -.infinity }
}
// softmax → sample from the resulting distribution
```

### 9.4 Cropping the context

The model only has positional embeddings up to `blockSize`, so before each step we crop the
running text to its **last `blockSize` characters**. The model has a finite memory window; it
literally cannot look back further.

```swift
let context = Array(ids.suffix(config.blockSize))   // never longer than blockSize
```

✅ **Check:** you set `--temperature 0.1 --top-k 1`. What kind of output do you expect?
*(Essentially greedy, deterministic decoding — it will likely reproduce a memorised stretch of
the training text verbatim.)*

---

## Chapter 10 — Experiments

Now the fun part: run it and *read* what happens. This is a real 3000-step run on the built-in
sample (about 27 seconds on an Apple-Silicon laptop).

![Training and validation loss over 3000 steps](diagrams/loss-curve.svg)

### 10.1 What the curve is telling you

- **Training loss** crashes from ~4.19 (random guessing) toward ~0.10. The model is learning.
- **Validation loss** dips to its minimum around step 250, then **climbs back up**.

That divergence is **overfitting**. With ~815K parameters and only a few-thousand-character
corpus, the model has more than enough capacity to *memorise* the training text rather than
learn patterns that transfer to unseen text. The held-out validation split is precisely the
instrument that makes this visible — without it, the falling training loss would look like
unqualified success.

> 💡 **This is a feature of the demo, not a flaw.** A tiny corpus + a comparatively large model
> is the fastest way to *see* overfitting with your own eyes. It is one of the most important
> phenomena in all of machine learning, and here it happens in 30 seconds.

### 10.2 Things to try (and predict first!)

Before running each, predict what will happen — then check.

| Experiment | Command | What to watch |
|---|---|---|
| Stop near the val minimum | `./run.sh --steps 300` | Generation is structured but not verbatim |
| Memorise hard | `./run.sh --steps 4000 --temperature 0.4` | Near-verbatim Shakespeare; val loss high |
| Crank the chaos | `./run.sh --steps 1500 --temperature 1.3` | More typos, wilder text |
| Greedy-ish | `./run.sh --steps 1500 --top-k 1` | Repetitive, deterministic |
| The real fix for overfitting | `./run.sh path/to/big.txt` | With more data, val loss stays down |
| A bigger brain | edit `nLayer`/`nEmbd` in `Config.swift` | Lower train loss, slower steps |

### 10.3 Exercises

1. **Predict the baseline.** Before running on a new text file, estimate its vocabulary size and
   therefore the step-0 loss (`≈ ln V`). Run and check.
2. **Find the sweet spot.** For the built-in sample, at roughly which step is validation loss
   lowest? Generate text trained to *that* many steps and compare it with a 3000-step run.
3. **Kill a component.** Temporarily remove the positional embedding (don't add it). How does
   the generated text change, and why? *(Hint: re-read Chapter 3.)*
4. **Break the mask.** Change the mask so it hides *nothing*. Watch the loss plummet to near
   zero almost instantly — then explain why that "great" result is worthless.

> ⚠️ **Exercise 4 safety net:** keep a copy of `GPT.swift` before editing. The point is to see
> that a model allowed to peek at the answer "learns" nothing useful.

---

## Chapter 11 — Glossary & further reading

**Glossary**

- **Token / character** — the atomic unit the model predicts. Here, one character.
- **Vocabulary (`V`)** — the set of distinct tokens; here, the sorted unique characters.
- **Embedding** — a learned vector representing a token or a position.
- **Logit** — a raw, unnormalised score; softmax turns logits into probabilities.
- **Attention** — mixing information across positions via query·key weights over values.
- **Causal mask** — the rule that a position may only attend to itself and earlier positions.
- **Head** — one of several parallel attention computations in a smaller subspace.
- **Residual connection** — `x = x + sublayer(x)`; the gradient highway.
- **LayerNorm** — per-position normalisation that stabilises training.
- **Cross-entropy** — the loss measuring surprise of the true next token.
- **Autoregressive** — generating one token at a time, feeding outputs back as inputs.
- **Temperature / top-k** — knobs controlling randomness during sampling.
- **Overfitting** — fitting the training data so closely that performance on unseen data drops.

**Further reading** (titles to search for — all freely available)

- *"Attention Is All You Need"* (Vaswani et al., 2017) — the paper that introduced the Transformer.
- Andrej Karpathy, *"Let's build GPT from scratch"* and the *nanoGPT* / *minGPT* repositories —
  the spiritual ancestors of this project, in Python/PyTorch.
- The **MLX** and **MLX Swift** documentation — the framework this project is built on.
- *"Layer Normalization"* (Ba et al., 2016) and *"Deep Residual Learning"* (He et al., 2015) —
  the two tricks that make deep stacks trainable.

---

## Appendix A — shape cheat-sheet

The journey of a tensor through one forward pass:

```
idx                         [B, T]            integer character ids
└ token + positional embed  [B, T, C]         add the two lookup tables
  └ for each block:
      ln1(x)                [B, T, C]
      ├ q,k,v projections   [B, T, C]   each
      ├ reshape to heads    [B, h, T, d]
      ├ scores = q·kᵀ/√d    [B, h, T, T]
      ├ + causal mask       [B, h, T, T]
      ├ softmax             [B, h, T, T]   rows sum to 1
      ├ · v                 [B, h, T, d]
      ├ merge heads         [B, T, C]
      └ x = x + out         [B, T, C]      residual
      ln2(x) → mlp          [B, T, C]      4× expand, GELU, project
      x = x + mlp_out       [B, T, C]      residual
  lnFinal(x)                [B, T, C]
  head(x)                   [B, T, V]      logits — one score per next char
```

## Appendix B — the MLX API we used

A quick map from concept → MLX Swift call, so you can find your way around the framework.

| Concept | MLX Swift |
|---|---|
| Build an integer tensor from a Swift array | `MLXArray([Int], [shape])` |
| A position ramp `0…T-1` | `MLXArray(0 ..< T)` |
| Learned lookup table | `Embedding(embeddingCount:dimensions:)` |
| Affine layer `xW + b` | `Linear(in, out, bias:)` |
| Per-position normalisation | `LayerNorm(dimensions:)` |
| Smooth non-linearity | `gelu(_:)` |
| Matrix product | `matmul(_:_:)` |
| Reorder axes | `.transposed(_ axes:)`, `.reshaped(_ shape:)` |
| Row-wise distribution | `softmax(_:axis:)` |
| Comparison for the mask | `.<`, `.asType(DType.float32)` |
| Loss | `crossEntropy(logits:targets:reduction:)` |
| Gradients | `valueAndGrad(model:_:)` |
| Optimiser | `AdamW(learningRate:weightDecay:)`, `optimizer.update(model:gradients:)` |
| Force lazy computation | `eval(_:)` |
| Pull a scalar / array to the CPU | `.item(Float.self)`, `.asArray(Float.self)` |

---

*That's the whole model — from a character to a prediction and back again. Now go run an
experiment and watch the loss fall.* 🚀
