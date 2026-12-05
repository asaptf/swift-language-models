# MiniGPT — a tiny char-level Transformer in Swift + MLX

A complete, heavily-commented **mini-GPT** built from scratch with
[MLX Swift](https://github.com/ml-explore/mlx-swift) — Apple's array &
automatic-differentiation framework for Apple Silicon. It trains a real
self-attention Transformer on character-level text in **a few minutes on a
laptop**, then generates new text one character at a time.

The goal is educational: to show the whole Transformer architecture in
miniature, on a real ML framework, with every step written out explicitly.

> The parent folder also contains `../ngram.swift` — a count-based char model
> with **no** neural network. MiniGPT is the neural sequel: same task (predict
> the next character), but now with embeddings, attention, and gradient descent.

> 📚 **Companion book.** This part is the model built in Parts III and V of
> *How LLMs Work — From Zero to Your Own Transformer* by Andrey Sapunov
> ([EN](https://www.amazon.com/dp/B0H7BPJLHC) ·
> [ES](https://www.amazon.com/dp/B0H7C1D3NT) ·
> [ES/amazon.es](https://www.amazon.es/dp/B0H7C1D3NT)) — see the
> [repository README](../README.md#the-companion-book).

---

## Requirements

- **Apple Silicon Mac** (M1 or newer). MLX runs on the Metal GPU; there is no
  CPU/CUDA fallback here.
- **macOS 14+**, a **Swift 6.0+** toolchain (Xcode 16 or newer; the pinned MLX
  package needs it), and **full Xcode** with the **Metal
  Toolchain** (needed to compile the GPU shaders — see "The Metal step" below).

## Quick start

The smart launcher installs anything missing (including the Metal toolchain),
builds, compiles the shaders, and runs — all in one command:

```bash
./run.sh                         # built-in sample, default settings
./run.sh mytext.txt --steps 1500 # your own text
./run.sh --temperature 0.7 --top-k 20 --prompt "MENENIUS:"
```

Prefer guided demos? Try the menu of experiments:

```bash
./examples.sh            # list the demos
./examples.sh hello      # fastest end-to-end taste
./examples.sh overfit    # watch the model memorise (see the textbook, Ch.10)
```

<details>
<summary>Manual steps (what the scripts do under the hood)</summary>

```bash
swift build -c release   # build Swift + MLX's C++/Metal backend (first time: a few min)
./prepare_metal.sh       # ONE-TIME: compile MLX's Metal shaders next to the binary
swift run -c release MiniGPT
```

Re-run `./prepare_metal.sh` only if you delete `.build` or `swift package clean`;
the compiled `mlx.metallib` otherwise persists across runs.
</details>

## 📘 Learn how it works

This project doubles as a **textbook**. If you want to understand every piece —
embeddings, attention, the causal mask, residuals, training, sampling — read:

### → [docs/TEXTBOOK.md](docs/TEXTBOOK.md)

It is heavily illustrated with diagrams (in [docs/diagrams/](docs/diagrams/)) and
walks through the real code chapter by chapter, with exercises.

### The Metal step (why `prepare_metal.sh`?)

MLX ships its GPU kernels as Metal source and loads a compiled `mlx.metallib`
at runtime. **Xcode's** build system compiles `.metal` files automatically, but
the command-line **Swift Package Manager does not**
([mlx-swift#349](https://github.com/ml-explore/mlx-swift/issues/349)). Without
the compiled library you would hit:

```
MLX error: Failed to load the default metallib. library not found ...
```

`prepare_metal.sh` bridges that gap: it compiles MLX's base `.metal` kernels with
the Metal toolchain and drops the result next to the built binary, where MLX
finds it. On macOS 15+/Xcode 16+ the Metal Toolchain is a separate download; if
the script says it is missing, run once:

```bash
xcodebuild -downloadComponent MetalToolchain
```

### Command-line options

| Option | Default | Meaning |
|---|---|---|
| `[path]` (positional) | built-in sample | UTF-8 text file to train on |
| `--steps N` | `3000` | number of training steps |
| `--lr F` | `3e-4` | learning rate |
| `--seed N` | `1234` | RNG seed (reproducibility) |
| `--max-new-tokens N` | `500` | characters to generate |
| `--temperature F` | `0.8` | sampling randomness (`<1` safe, `>1` wild) |
| `--top-k N` | off | keep only the `N` most likely characters when sampling |
| `--prompt "..."` | newline | text to prime generation with |

---

## Where everything lives

All the code is in `Sources/MiniGPT/`:

| File | What it contains |
|---|---|
| `Config.swift` | **Every hyperparameter, in one place**, plus command-line parsing. |
| `Corpus.swift` | Data loading, the char vocabulary, encode/decode, random batches. |
| `Sample.swift` | The built-in Shakespeare text used when no file is given. |
| `GPT.swift` | The model: attention, MLP, block, and the full GPT. |
| `Training.swift` | The loss function, loss estimation, and text generation. |
| `main.swift` | Wires it all together: load → build → train → generate. |

### Hyperparameters (the defaults)

Deliberately tiny, so it trains in minutes:

```
blockSize = 64     # context length (how many chars the model can look back)
nEmbd     = 128    # model width (size of each token vector)
nHead     = 4      # attention heads
nLayer    = 4      # stacked Transformer blocks
batchSize = 32     # sequences per training step
learningRate = 3e-4
```

---

## How it works (the concepts)

The model is trained on one simple task: **given the characters so far, predict
the next character.** Everything below serves that single objective.

### 1. Tokens and embeddings

We work at the **character level**: each unique character in the text is a
"token" with an integer id. Two lookup tables turn ids into vectors:

- **Token embedding** — a learned vector for *which* character this is.
- **Positional embedding** — a learned vector for *where* in the sequence it
  sits. A Transformer processes all positions in parallel and has no built-in
  notion of order, so we must inject position explicitly.

We add the two, so each position's vector encodes both *what* and *where*.

### 2. Self-attention (the key idea)

Attention lets each position **gather information from other positions**. Every
position produces three vectors:

- a **query** — "what am I looking for?"
- a **key** — "what do I offer?"
- a **value** — "what information do I carry?"

For each position we score its query against every key (a dot product), turn
those scores into weights with a **softmax**, and output the weighted sum of the
values. So a position can pull in exactly the earlier context it finds relevant.

**Multi-head:** we do this several times in parallel in smaller sub-spaces
(`nHead` heads), letting different heads specialise (one might track the previous
letter, another the start of the word).

**Causal masking:** since we are *predicting the future*, a position must never
attend to positions *after* it — that would be cheating (and useless at
generation time, when the future doesn't exist yet). We enforce this by adding a
mask that sets all "future" attention scores to a large negative number before
the softmax, so their weights become ~0. This is the *causal* in causal
self-attention. (See `CausalSelfAttention.causalMask` in `GPT.swift`.)

We implement the attention math by hand — `matmul → scale → mask → softmax →
matmul` — rather than calling MLX's fused `scaledDotProductAttention`, precisely
so each step is visible.

### 3. The MLP (feed-forward)

Attention *moves* information between positions; the MLP then *processes* it at
each position independently. The classic recipe: expand the width ×4, apply a
**GELU** non-linearity, and project back down. This is where much of the model's
"thinking" capacity lives.

### 4. Residual connections

Each sub-layer is wrapped as `x = x + sublayer(x)`. The block learns a small
*correction* to add to its input rather than replacing it. This gives gradients
a clean "highway" straight back through the network, which is what makes it
possible to stack many layers and still train them.

### 5. Layer normalisation

Before each sub-layer we apply **LayerNorm**, which re-centres and re-scales each
token vector to zero mean / unit variance (then learns its own scale and shift).
This keeps activations in a healthy numerical range and greatly stabilises
training. We use the modern **pre-norm** placement (norm *before* the sub-layer).

### Putting a block together

```
x = x + attention(layernorm(x))   # communicate between positions
x = x + mlp(layernorm(x))         # think at each position
```

The full model is: embeddings → `nLayer` such blocks → a final LayerNorm → a
linear "head" that produces a score (logit) for every possible next character.

### 6. Training

- **Loss:** cross-entropy between the predicted next-character distribution and
  the true next character, averaged over every position in the batch. An
  untrained model starts near `ln(vocabSize)` (uniform guessing); training drives
  it down.
- **Gradients:** MLX's `valueAndGrad` gives us the loss *and* its gradient w.r.t.
  every parameter automatically — we never hand-derive a derivative.
- **Optimizer:** **AdamW** takes a small step downhill for each parameter every
  step.
- We call `eval(model, optimizer)` each step to execute the work on the GPU and
  free the computation graph (so memory stays flat).

### 7. Generation

Autoregressive, one character at a time:

1. feed the last `blockSize` characters to the model,
2. take the logits for the final position,
3. apply **temperature** (and optional **top-k**), then **softmax** to get a
   probability distribution,
4. **sample** one character, append it, and repeat.

Each new character becomes part of the context for the next prediction — that
feedback loop is what "autoregressive" means.

---

## Example output

A full default run (`swift run -c release MiniGPT`, 3000 steps) on an Apple M5
Pro — about **27 seconds** end to end:

```
Vocabulary size     : 60
Trainable parameters: 814848
step     0 | train loss 4.1870 | val loss 4.1428  (random baseline ≈ ln(vocab) = 4.0943)
step   250 | train loss 1.6267 | val loss 2.7485 | 2.8s elapsed
step   500 | train loss 0.2291 | val loss 4.2477 | 5.0s elapsed
step  1000 | train loss 0.1212 | val loss 4.9624 | 9.3s elapsed
step  2000 | train loss 0.1003 | val loss 5.3279 | 18.0s elapsed
step  3000 | train loss 0.0989 | val loss 5.5141 | 26.6s elapsed
```

The training loss plunges from ~4.19 (random guessing over 60 characters) to
~0.10. The generated text picks up the structure of the source — speaker tags,
line breaks, capitalisation, punctuation, real words, and even transitions
between passages:

```
JAQUES:
All the world's a stage,
And all the men and women merely players;
They have their exits and their entrances,
And one man in his time plays many parts...
```

### What the two losses are telling you (overfitting)

Notice the **training loss keeps falling while the validation loss bottoms out
around step ~250 and then climbs.** That gap is **overfitting**: with ~815K
parameters and only a few-thousand-character corpus, the model has more than
enough capacity to *memorise* the training text instead of learning patterns
that generalise. This is exactly why we hold out a validation split — it makes
the memorisation visible. It is normal here and is a useful lesson, not a bug.

To see the model *generalise* (validation loss that falls and stays low), give
it more to learn from or less time to memorise:

```bash
swift run -c release MiniGPT bigcorpus.txt   # a larger file (the real fix)
swift run -c release MiniGPT --steps 300     # stop near the val-loss minimum
```

---

## Going further

- Increase `nLayer`, `nEmbd`, or `--steps` for better (slower) results.
- Train on your own corpus — code, a book, logs — by passing a file path.
- Compare with `../ngram.swift` (no neural net) to feel the difference attention
  makes.
