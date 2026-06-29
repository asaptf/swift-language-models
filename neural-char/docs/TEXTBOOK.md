# NeuralChar — A Build-It-Yourself Guide to Backpropagation

*A textbook companion to the NeuralChar project. It explains, from the ground up, how a
neural network actually learns — first by building a tiny automatic-differentiation engine
by hand, then by using it to train character-level language models you can run on any
laptop, on Linux or macOS, with nothing but the Swift standard library.*

---

## How to read this guide

This is written to be read **top to bottom, like a textbook**. Each chapter builds on the
previous one. You do not need prior machine-learning experience — only some comfort reading
code and a memory of what a derivative is (we re-explain it anyway). Wherever a concept
appears you will find:

- 🎯 **the intuition** — what problem the piece solves, in plain language;
- 🧮 **the mechanics** — the actual math, with a diagram;
- 💻 **the code** — the real lines from this project that implement it;
- ✅ **a check** — a question to test understanding before moving on.

> 💡 **Callouts** like this one add intuition, history, or a "why is it like that?" aside.
> ⚠️ Callouts like *this* warn about a common confusion or a subtle bug.

This project is the middle rung of a ladder. The sibling [`../ngram.swift`](../../ngram.swift)
predicts the next character by *counting*; the sibling [`../mini-gpt`](../../mini-gpt) does it
with a *Transformer*. NeuralChar sits in between: it **learns** like the Transformer, but with
machinery simple enough to write — and fully understand — in an afternoon.

![The ladder of character-level models](diagrams/the-ladder.svg)

### Table of contents

0. [Setup — running the examples](#chapter-0--setup--running-the-examples)
1. [The big picture — counting versus learning](#chapter-1--the-big-picture--counting-versus-learning)
2. [Gradients — the compass for learning](#chapter-2--gradients--the-compass-for-learning)
3. [The autograd engine — Value and the computation graph](#chapter-3--the-autograd-engine--value-and-the-computation-graph)
4. [Backpropagation — the chain rule in reverse](#chapter-4--backpropagation--the-chain-rule-in-reverse)
5. [Gradient checking — trust, but verify](#chapter-5--gradient-checking--trust-but-verify)
6. [Data — from text to numbers](#chapter-6--data--from-text-to-numbers)
7. [Softmax and cross-entropy — the loss](#chapter-7--softmax-and-cross-entropy--the-loss)
8. [The neural bigram — training and the ln(V) baseline](#chapter-8--the-neural-bigram--training-and-the-lnv-baseline)
9. [Generation — sampling text with temperature](#chapter-9--generation--sampling-text-with-temperature)
10. [The MLP — embeddings and a hidden layer](#chapter-10--the-mlp--embeddings-and-a-hidden-layer)
11. [Experiments — reading the output](#chapter-11--experiments--reading-the-output)
12. [Glossary and further reading](#chapter-12--glossary-and-further-reading)
- [Appendix A — the Value API cheat-sheet](#appendix-a--the-value-api-cheat-sheet)
- [Appendix B — from here to a Transformer](#appendix-b--from-here-to-a-transformer)

### Notation used throughout

| Symbol | Meaning | Default in this project |
|---|---|---|
| `V` | vocabulary size — number of distinct characters | 29 (built-in sample) |
| `N` | number of training pairs / examples | 369 (bigram), 370 (MLP) |
| `L` | the scalar loss we minimise | — |
| `η` (eta) | learning rate — the size of each gradient step | 30 (bigram), 0.3 (MLP) |
| `blockSize` | how many previous characters the MLP sees | 3 |
| `embDim` | length of each character's embedding vector | 4 |
| `hidden` | number of hidden units in the MLP | 24 |
| `∂L/∂x` | partial derivative of the loss w.r.t. `x` (its **grad**) | — |

---

## Chapter 0 — Setup — running the examples

You will get far more out of this guide if you **run things as you read**. From this
`neural-char/` folder:

```bash
./run.sh                 # smart launcher: checks Swift, builds in release, runs all stages
./examples.sh            # a menu of guided experiments
./examples.sh hello      # the fastest taste — gradient check + a short bigram run
```

`run.sh` verifies you have a Swift toolchain, builds the project in **release mode** (which
matters a lot here — see the warning below), and then runs it, forwarding any arguments:

```bash
./run.sh path/to/your.txt        # train on your own UTF-8 text file
swift run -c release NeuralChar  # the exact command run.sh ends up calling
```

> ⚙️ **Why a launcher script?** Unlike the MLX-based sibling project, NeuralChar has **no
> dependencies to install** — the script's job is simply to guarantee a release build and a
> friendly error if Swift is missing. It is deliberately tiny; read it, it is no mystery.

> ⚠️ **Always build in release for the MLP.** This engine represents every single arithmetic
> operation as a heap-allocated object (that is what makes it readable). In debug mode the MLP
> stage can take minutes; in release (`-c release`) the whole program finishes in ~15 seconds.
> Scalar autograd trades speed for clarity — a great deal for learning, a terrible one for
> production.

Hardware: anything. There is no GPU code, no Metal, no Accelerate — just portable Swift that
runs identically on Linux and macOS.

✅ **Check:** why is release mode so much more important here than in a typical app?
*(Because the hot path is millions of tiny `Value` allocations and closure calls; the optimiser
elides and inlines enormous amounts of that overhead.)*

---

## Chapter 1 — The big picture — counting versus learning

### 1.1 One task

Like every language model, NeuralChar does exactly one thing:

> **Given the text so far, predict the next character.**

That is the whole objective. To predict the next character of English well, a model must
absorb spelling, where spaces go, that `q` is followed by `u`, that words repeat. The
"guess the next character" game quietly forces real structure into the model.

### 1.2 Two ways to play it

There are two fundamentally different ways to get good at this game:

- **Counting** (the n-gram model in [`../ngram.swift`](../../ngram.swift)). Literally tally how
  often each character follows each context, then sample in proportion. Exact and instant, but
  it cannot generalise: a context it never saw is a dead end, and it has no notion that two
  contexts might be *similar*.
- **Learning** (this project). Start from random or zero numbers and **adjust them to reduce a
  loss**, using gradients. Slower and approximate, but it generalises, shares structure between
  similar situations, and — crucially — is *exactly how real neural networks are trained*.

This guide is about the second way. Everything hinges on one capability: given a loss, compute
how to change every parameter to reduce it. That capability is **backpropagation**, and we are
going to build it from nothing.

### 1.3 What we will build, in order

1. A scalar **autograd engine** (`Value`) — the calculus machine.
2. A **gradient check** proving the engine is correct.
3. A **neural bigram** — the simplest learnable language model.
4. **Generation** — sampling text from a trained model.
5. An **MLP** — embeddings plus a hidden layer, for more coherent text.

✅ **Check:** the counting model can reach a *lower* loss than the bigram on the training text.
Why is that not necessarily a better model? *(Counting memorises exact contexts and dead-ends on
unseen ones; learning produces a smooth model that generalises. Low training loss ≠ good model —
a theme we will hammer in [Chapter 11](#chapter-11--experiments--reading-the-output).)*

---

## Chapter 2 — Gradients — the compass for learning

### 2.1 Learning = minimising a number

We reduce "is this model good?" to a single number, the **loss** `L`: low loss = good
predictions. Training is then just **minimising `L`** by adjusting the model's parameters.

🎯 Imagine standing on a hillside in fog, wanting to reach the valley. You can feel the **slope**
under your feet, so you step downhill, and repeat. The slope is the derivative; stepping downhill
is **gradient descent**.

### 2.2 The derivative, precisely

For a single parameter `x`, the derivative `∂L/∂x` answers: *if I nudge `x` up by a tiny amount,
how much does `L` change, and in which direction?* If `∂L/∂x = 3`, raising `x` raises `L` (bad,
if we want `L` small) — so we should **decrease** `x`. If it is `−3`, we should increase `x`.
Either way:

```
x ← x − η · (∂L/∂x)
```

Step **against** the gradient, scaled by a small **learning rate** `η`. Do this for every
parameter at once (the **gradient** is just the vector of all the partial derivatives) and you
are descending the loss surface.

> 💡 **Why not just try random changes?** A modern model has millions of parameters. Random
> search in a million dimensions is hopeless. The gradient tells you the single best direction
> to move *all* of them at once — that is the entire reason backprop matters.

### 2.3 The catch

We can write the loss as Swift code, but we need its derivative with respect to *every*
parameter. Doing that calculus by hand, for every model, would be unbearable. So we build a
machine that does it for us, automatically, for *any* expression we can write. That machine is
the next chapter.

✅ **Check:** your loss has `∂L/∂x = −0.5` and you use `η = 0.1`. Which way and how far does `x`
move? *(`x ← x − 0.1·(−0.5) = x + 0.05`: it increases by 0.05, because the negative gradient says
"going up in x lowers the loss.")*

---

## Chapter 3 — The autograd engine — Value and the computation graph

All of this chapter lives in [`Sources/NeuralChar/Value.swift`](../Sources/NeuralChar/Value.swift).

### 3.1 The idea: record, then replay backwards

Any computation, however complex, is a sequence of elementary operations (`+`, `*`, `tanh`, …).
As we compute a value *forward*, we secretly record each operation and the inputs that produced
it. That recording is a **computation graph** — a directed acyclic graph of nodes.

Once we have the final number (the loss), we walk the graph **backwards**, applying the chain
rule at each node, to get the derivative of the loss with respect to every node. Forward to
compute; backward to differentiate.

### 3.2 The node

A `Value` is one node. It stores its forward number, its gradient, the children that produced
it, and a closure holding the backward rule for the operation that created it.

```swift
final class Value {
    var data: Double          // the forward value, e.g. 3.0
    var grad: Double           // ∂L/∂(this node); starts at 0, filled in by backward()
    private var _backward: (_ outGrad: Double) -> Void   // how to push grad to children
    let children: [Value]      // the operands that produced this node
    let op: String             // a label like "+", "*", "tanh" (for debugging)

    init(_ data: Double, children: [Value] = [], op: String = "") {
        self.data = data
        self.grad = 0.0
        self.children = children
        self.op = op
        self._backward = { _ in }     // leaves have nothing to propagate into
    }
}
```

> 💡 **Why a `class` (reference type)?** The same `Value` can feed several operations (think of
> `x` in `x*x + x`). The graph must treat those as the *same* node so their gradients add up.
> Classes give shared identity; a struct would copy and silently break gradient accumulation.

> ⚠️ **The retain-cycle trap, and how we dodge it.** Notice `_backward` takes the upstream
> gradient as a *parameter* instead of reading it from the output node. That is deliberate: the
> closure then only needs to capture a node's *children*, never itself. Capturing `self` would
> make `self` strongly reference a closure that strongly references `self` — a memory leak under
> Swift's ARC. Our design keeps the graph a clean, cycle-free tree of references pointing only
> downward (parent → child).

### 3.3 The forward pass, as a graph

Here is the Stage-1 expression `L = (a·b + c)·f` with `a=2, b=−3, c=10, f=−2`, drawn as the graph
the engine builds while computing it:

![The computation graph — forward pass](diagrams/computation-graph.svg)

🧮 Each operation creates a new node, computing its number and remembering its children:

```swift
static func * (a: Value, b: Value) -> Value {
    let out = Value(a.data * b.data, children: [a, b], op: "*")
    out._backward = { outGrad in           // (filled in now, runs later, in backward)
        a.grad += b.data * outGrad
        b.grad += a.data * outGrad
    }
    return out
}
```

The forward part is just `a.data * b.data`. The interesting part — that `_backward` closure — is
the subject of the next chapter.

✅ **Check:** in `x*x`, the single node `x` is a child of the multiply node *twice*. Why must its
grad be **accumulated** with `+=` rather than assigned? *(Both inputs of the multiply are the same
node, so it receives two contributions; `+=` sums them, which is the chain rule for a shared node.)*

---

## Chapter 4 — Backpropagation — the chain rule in reverse

### 4.1 The chain rule, stated plainly

If the loss `L` depends on a node `v`, and `v` is consumed by one or more parent nodes `p`, then

```
∂L/∂v  =  Σ over parents p of   (∂L/∂p) · (∂p/∂v)
```

In words: the gradient arriving at a node is the sum, over every place the node is used, of the
parent's gradient times the **local derivative** of that parent with respect to this node. Each
operation only needs to know its *own* local derivative; the engine handles the multiplying and
summing.

### 4.2 Every operation and its local derivative

That is the whole engine. Here is the complete set of rules:

![Every operation and its local derivative](diagrams/op-derivatives.svg)

🧮 And here they are in code — each one installs a `_backward` that adds the incoming gradient,
scaled by the local derivative, into its children:

```swift
// out = a + b      ∂out/∂a = 1, ∂out/∂b = 1   → gradient flows through unchanged
out._backward = { g in a.grad += g;  b.grad += g }

// out = a * b      ∂out/∂a = b, ∂out/∂b = a   → each gets the OTHER's value
out._backward = { g in a.grad += b.data * g;  b.grad += a.data * g }

// out = a^k        ∂out/∂a = k·a^(k-1)         (the power rule)
out._backward = { g in self.grad += (k * pow(self.data, k - 1)) * g }

// out = tanh(a)    ∂out/∂a = 1 - tanh(a)^2 = 1 - out^2   (reuse the forward value)
out._backward = { g in self.grad += (1 - t * t) * g }

// out = exp(a)     ∂out/∂a = exp(a) = out      (its own derivative)
out._backward = { g in self.grad += e * g }

// out = log(a)     ∂out/∂a = 1/a
out._backward = { g in self.grad += (1.0 / self.data) * g }
```

> 💡 **Subtraction, negation and division need no new rules.** We define `-a = a*(-1)`,
> `a - b = a + (-b)`, and `a / b = a * b^(-1)`. Each reuses operations that already know how to
> differentiate themselves, and the chain rule composes the result automatically. *That* is the
> magic of an autograd: define a handful of primitives, get everything else for free.

### 4.3 Running it backward

Walking the same graph backward, every node's grad becomes the product of local derivatives along
the path back from `L`. Check the corner: `a.grad = (∂e/∂a)·(∂L/∂e) = (−3)·(−2) = 6`.

![The backward pass — gradients via the chain rule](diagrams/backprop.svg)

### 4.4 The order matters: topological sort

There is one subtlety. Before we can compute a node's contribution to its children, that node's
*own* gradient must be **final** — every parent that uses it must have already added its share.
So we must process nodes in a careful order: a node only after all of its parents.

We get that by **topologically sorting** the graph (children before parents), then walking the
list in **reverse**:

![Topological order — why backward goes in reverse](diagrams/topo-sort.svg)

💻 The whole backward pass:

```swift
func backward() {
    // 1. Topologically sort the graph with an ITERATIVE post-order DFS.
    //    (Iterative, not recursive, so a very deep graph — e.g. a long chain of
    //     additions over thousands of training examples — cannot overflow the stack.)
    var topo: [Value] = []
    var visited = Set<ObjectIdentifier>()
    var stack: [(node: Value, nextChild: Int)] = [(self, 0)]
    visited.insert(ObjectIdentifier(self))
    while let top = stack.last {
        if top.nextChild < top.node.children.count {
            stack[stack.count - 1].nextChild += 1
            let child = top.node.children[top.nextChild]
            if !visited.contains(ObjectIdentifier(child)) {
                visited.insert(ObjectIdentifier(child))
                stack.append((child, 0))
            }
        } else {
            topo.append(top.node)          // all children done → emit (post-order)
            stack.removeLast()
        }
    }

    // 2. Seed the output's gradient to 1 (∂L/∂L = 1) and propagate in reverse.
    self.grad = 1.0
    for node in topo.reversed() {
        node._backward(node.grad)          // node.grad is now complete; push to children
    }
}
```

> ⚠️ **Zero your gradients first.** `backward()` *accumulates* into `.grad` and assumes it starts
> at 0. Fresh intermediate nodes do (they are built each step). Long-lived parameters do **not** —
> the training loop must reset `p.grad = 0` before each backward, or gradients from consecutive
> steps pile up. Forgetting this is the single most common autograd bug.

✅ **Check:** why iterate `topo.reversed()` and not `topo` directly? *(`topo` lists children before
parents; reversing visits parents first, so by the time we reach a node every consumer has already
deposited its gradient and `node.grad` is final.)*

---

## Chapter 5 — Gradient checking — trust, but verify

The backward rules above are hand-derived calculus. One wrong sign would silently poison every
gradient and the model would "just not learn" for mysterious reasons. So before trusting the
engine we verify it numerically — code in
[`Sources/NeuralChar/GradCheck.swift`](../Sources/NeuralChar/GradCheck.swift).

🧮 There are two independent ways to get a derivative:

- **Analytic** — what our engine computes via `backward()`.
- **Numerical** — the definition of a derivative, via a **central difference**:

```
∂f/∂x  ≈  ( f(x + ε) − f(x − ε) ) / (2ε)
```

If the two agree across an expression that exercises *every* operation, the engine is correct.

```swift
// One expression touching +, −, ·, /, pow, tanh, exp, log:
private func testExpression(_ x: [Value]) -> Value {
    let a = x[0], b = x[1], c = x[2]
    let s = a * b + c
    let t = s.tanh()
    let u = t + 2.0
    let v = u.pow(2.0)
    let w = v / (a * a + 1.0)
    return w.exp().log() - b
}
```

The program builds it once with live `Value`s and calls `backward()` (analytic), then rebuilds it
with each input nudged ±ε (numerical), and compares. The real output:

```
var           analytic       numerical        |diff|
a          -1.44418254     -1.44418254      4.46e-11
b          -0.99678244     -0.99678244      6.16e-11
c           0.00160878      0.00160878      3.91e-11

RESULT: PASS — analytic and numerical gradients agree (tolerance 1e-05). ✅
```

Agreement to ~1e-11 means the chain-rule plumbing is right. This same trick — "gradient checking"
— is how the authors of real frameworks test their autodiff.

> 💡 **Why central, not one-sided?** The one-sided estimate `(f(x+ε) − f(x))/ε` has error
> proportional to `ε`; the central difference's error is proportional to `ε²`, so with `ε ≈ 1e-6`
> it is enormously more accurate — accurate enough to catch subtle mistakes.

✅ **Check:** if you flipped a sign in the `tanh` rule (say `1 + out²`), what would this stage do?
*(The analytic and numerical columns would diverge far beyond tolerance and it would print FAIL —
catching the bug before any training time is wasted.)*

---

## Chapter 6 — Data — from text to numbers

A network only understands numbers, so we map characters to integer ids. Code in
[`Sources/NeuralChar/TextData.swift`](../Sources/NeuralChar/TextData.swift).

We scan the text, collect the **unique characters**, sort them (so the mapping is deterministic
and runs reproduce), and use each character's position as its id. Two dictionaries give both
directions:

```swift
struct Vocabulary {
    let itos: [Character]          // id → character (the sorted unique chars)
    let stoi: [Character: Int]     // character → id
    var size: Int { itos.count }

    init(text: [Character]) {
        let unique = Array(Set(text)).sorted()
        self.itos = unique
        var map: [Character: Int] = [:]
        for (i, ch) in unique.enumerated() { map[ch] = i }
        self.stoi = map
    }
    func encode(_ c: Character) -> Int { stoi[c]! }
    func decode(_ i: Int) -> Character { itos[i] }
}
```

On the built-in sample this prints:

```
Characters in text : 370
Vocabulary size    : 29
Vocabulary         : \n · . a b c d e f g h i j k l m n o p q r s t u v w x y z   (· = space)
```

`V = 29`. That number sets the **baseline loss** of [Chapter 8](#chapter-8--the-neural-bigram--training-and-the-lnv-baseline)
and the width of every probability distribution the models produce.

✅ **Check:** why sort the unique characters before assigning ids? *(So the same text always yields
the same id for the same character — runs are then byte-for-byte reproducible, which makes
debugging and comparison sane.)*

---

## Chapter 7 — Softmax and cross-entropy — the loss

To turn raw scores into a probability distribution and measure how wrong it is, we need two more
ideas. They are shared by both models (bigram and MLP) and live in
[`Sources/NeuralChar/Bigram.swift`](../Sources/NeuralChar/Bigram.swift).

### 7.1 Softmax — scores to probabilities

The model emits one raw score (**logit**) per possible next character. **Softmax** turns a vector
of logits into a probability distribution: exponentiate (everything becomes positive), then divide
by the sum (everything sums to 1).

```
p_k = exp(logit_k) / Σ_j exp(logit_j)
```

### 7.2 Cross-entropy — measuring surprise

We want high probability on the *true* next character `t`. **Cross-entropy** is the negative log
of that probability — the model's "surprise" at the correct answer. A little algebra gives the
form the code uses:

```
loss = −log(p_t) = logsumexp(logits) − logit_t
```

![From logits to loss: softmax + cross-entropy](diagrams/softmax-crossentropy.svg)

💻 Built as a `Value` graph so `backward()` flows gradients into the logits:

```swift
func loss(input i: Int, target t: Int) -> Value {
    let logits = W[i]
    var sumExp = logits[0].exp()
    for k in 1..<vocab { sumExp = sumExp + logits[k].exp() }
    let logZ = sumExp.log()        // log Σ exp(logit)
    return logZ - logits[t]        // logsumexp − logit_target
}
```

> ⚠️ **Numerical stability, and why we skip it here.** Production softmax subtracts `max(logits)`
> before `exp` to avoid overflow. We omit that in the *training* graph because, with these tiny
> models and small logits, `exp` never overflows — keeping the code minimal. We *do* apply the
> trick in the generation path (`softmaxWithTemperature`), where logits can be larger.

✅ **Check:** if all logits are equal, what is `p_k`, and what is the loss? *(All probabilities
equal `1/V`; the loss is `−log(1/V) = ln V`. Hold onto that — it is the next chapter's starting
line.)*

---

## Chapter 8 — The neural bigram — training and the ln(V) baseline

### 8.1 The model: one matrix

The simplest learnable model: predict the next character from the **single** current one. The
parameters are one matrix `W` of shape `[V × V]`; row `i` holds the logits for what follows
character `i`.

![The neural bigram: one matrix row per character](diagrams/bigram.svg)

```swift
final class BigramModel {
    var W: [[Value]]                       // [V][V] trainable logits
    init(vocab: Int) {
        // Zero-initialise: every row starts uniform, so the loss starts at exactly ln(V).
        W = (0..<vocab).map { _ in (0..<vocab).map { _ in Value(0.0) } }
    }
}
```

> 💡 **The ln(V) baseline.** Because we start `W` at all zeros, every logit is 0, softmax is
> perfectly uniform (`1/V` each), and the loss begins at exactly `ln V`. For `V = 29` that is
> `ln 29 ≈ 3.367`. Watching the loss fall below that line is direct, quantitative proof the model
> is learning real structure — not a vibe, a number. (Zero-init is safe *here* because the bigram
> objective is convex; the MLP in Chapter 10 will need random init to break symmetry.)

### 8.2 The training loop

Training is the canonical four-step rhythm, repeated:

```mermaid
flowchart LR
  A["zero all parameter grads"] --> B["forward: build the<br/>mean-loss Value graph"]
  B --> C["backward():<br/>fill every W grad"]
  C --> D["update: W −= η · grad"]
  D --> A
```

We use **full-batch** gradient descent — the loss is averaged over *all* pairs each step — which
gives a smooth, monotonic curve on this small dataset:

```swift
let params = parameters()
for epoch in 0...epochs {
    for p in params { p.grad = 0 }          // 1. zero grads (params persist across steps!)
    let lossValue = meanLoss(over: pairs)   // 2. forward
    lossValue.backward()                    // 3. backward
    if epoch > 0 {                          // 4. update (skip once, to print the pristine ln(V))
        for p in params { p.data -= learningRate * p.grad }
    }
}
```

The real run, dropping from the baseline:

```
Baseline (uniform guessing) loss = ln(29) = 3.3673
  epoch    0   loss = 3.3673      ← exactly ln(V)
  epoch   10   loss = 1.7739
  epoch   50   loss = 1.3936
  epoch  100   loss = 1.3492
```

With `V = 29`, the bigram has `V² = 841` parameters, all learned from the `ln(V)` starting line.

✅ **Check:** the loss flattens around 1.35, well above 0. Why can't a bigram drive it to 0?
*(One character of context is genuinely ambiguous — many letters can follow "e". 1.35 nats is
roughly the true conditional entropy of the text given a single previous character; no bigram can
beat that.)*

---

## Chapter 9 — Generation — sampling text with temperature

A trained model is a next-character oracle. To produce text we call it in a loop, feeding each new
character back in — **autoregressive** generation.

```mermaid
flowchart LR
  A["current character"] --> B["logits = W[current]"]
  B --> C["÷ temperature"]
  C --> D["softmax → probs"]
  D --> E["sample 1 character"]
  E --> F["append to output"]
  F --> A
```

### 9.1 Temperature

Before softmax we divide the logits by a **temperature** `τ`. It reshapes the same distribution:

![Temperature: one dial on the same distribution](diagrams/temperature.svg)

- `τ < 1` sharpens toward the top choice → safer, more repetitive.
- `τ = 1` samples from the model's true distribution.
- `τ > 1` flattens → more random, more surprising, more typos.

```swift
func softmaxWithTemperature(_ logits: [Double], temperature: Double) -> [Double] {
    let scaled = logits.map { $0 / temperature }
    let maxLogit = scaled.max() ?? 0           // subtract max for numerical safety
    let exps = scaled.map { exp($0 - maxLogit) }
    let sum = exps.reduce(0, +)
    return exps.map { $0 / sum }
}
```

### 9.2 What the bigram produces

```
--- temperature 0.5 ---
therun qundog fog fox the wn qundog the landove ... the the the la s ick og an the the fog dog ...
```

Recognisable fragments — `the`, `fox`, `dog`, `lazy`, `quick`, `brown` — but it loops on
`the the the`. That is the bigram's one-character memory laid bare: after a space, `t` is the most
likely letter; after `t`, `h`; after `h`, `e`; after `e`, a space — an endless `the `. The cure is
*more context*, which is the MLP.

✅ **Check:** you generate with `τ = 0.1`. What do you expect, and why? *(Near-greedy, nearly
deterministic output — it will lock onto the single most likely next character each step and
repeat heavily, because a tiny temperature makes the top choice's probability ≈ 1.)*

---

## Chapter 10 — The MLP — embeddings and a hidden layer

To write more than letter-pairs, the model must see more than one character. The MLP — the design
of Bengio et al. (2003), the ancestor of modern language models — conditions on the previous
`blockSize` characters. Code in [`Sources/NeuralChar/MLP.swift`](../Sources/NeuralChar/MLP.swift).

![The MLP — embeddings → hidden layer → logits](diagrams/mlp-architecture.svg)

### 10.1 The pieces

- **Embeddings.** Each character gets a learned vector of length `embDim` (a row of table `C`).
  Training shapes these so characters used alike end up alike — the network invents its own notion
  of similarity. This is exactly the idea behind word embeddings, at the character level.
- **Hidden layer.** Concatenate the context's embeddings into one vector `x`, then compute
  `h = tanh(W1·x + b1)`. The `tanh` is the **nonlinearity**; without it, stacked linear layers
  collapse into a single linear map and the model could only draw straight lines.
- **Output layer.** `logits = W2·h + b2`, then the same softmax + cross-entropy as before.

```swift
func logits(context: [Int]) -> [Value] {
    var x: [Value] = []                              // 1. embed + concatenate
    for charIndex in context { for d in 0..<embDim { x.append(C[charIndex][d]) } }

    var h: [Value] = []                              // 2. hidden: tanh(W1·x + b1)
    for j in 0..<hidden {
        var pre = b1[j]
        for d in 0..<x.count { pre = pre + W1[j][d] * x[d] }
        h.append(pre.tanh())
    }

    var out: [Value] = []                            // 3. logits: W2·h + b2
    for k in 0..<vocab {
        var o = b2[k]
        for j in 0..<hidden { o = o + W2[k][j] * h[j] }
        out.append(o)
    }
    return out
}
```

> 💡 **No new calculus.** The MLP is a much bigger forward graph than the bigram, but it is built
> from the *same* `Value` operations — so `backward()` differentiates it with zero extra code. That
> is the entire payoff of having a general autograd engine.

### 10.2 Why mini-batches and random init

The MLP graph is large, so each step we train on a small **random mini-batch** of examples — a
noisy but cheap gradient estimate, the standard practice for real networks. And unlike the bigram,
we **randomly** initialise the weights: if every hidden unit started identical, they would receive
identical gradients and stay identical forever. Random init **breaks the symmetry**.

```swift
for step in 1...steps {
    for p in params { p.grad = 0 }
    // average loss over batchSize random examples …
    meanLoss.backward()
    let lr = step <= (steps * 7) / 10 ? learningRate : learningRate * 0.1   // simple decay
    for p in params { p.data -= lr * p.grad }
}
```

### 10.3 The payoff

`1153` parameters (`C: 116, W1: 288, b1: 24, W2: 696, b2: 29`). The loss reaches far below the
bigram's:

![Loss falling from the ln(V) baseline](diagrams/loss-curves.svg)

```
  step   250/2500   loss = 2.1301
  step  1250/2500   loss = 0.4184
  step  2500/2500   loss = 0.2957
```

And the text becomes strikingly coherent:

```
--- temperature 0.5 ---
the quick fox and the dog jumps over the lazy dog and back.
the dog jumps over the quick brown fox jumps over the quick fox and the end.
```

Real words, near-grammatical sentences. Three characters of context — and the same engine — make
all the difference.

✅ **Check:** why does the MLP need random weight init while the zero-initialised bigram trained
fine? *(The bigram objective is convex with no symmetry between parameters; the MLP's hidden units
are interchangeable, so identical initial values give identical gradients and the units never
differentiate. Random init breaks that tie.)*

---

## Chapter 11 — Experiments — reading the output

Run it and *read* what happens. Each experiment below has a matching entry in `./examples.sh`.

| Experiment | Command | What to watch |
|---|---|---|
| Fastest taste | `./examples.sh hello` | Gradient check PASS, then a short bigram run |
| Full run | `./run.sh` | Bigram → ~1.35; MLP → ~0.30; compare the two text samples |
| Your own text | `./run.sh path/to/big.txt` | Bigger `V` → higher `ln(V)` baseline; richer samples |
| Hotter sampling | edit the `temperature` list in `main.swift` | More variety and more typos at `τ > 1` |
| A bigger brain | raise `hidden`/`embDim`/`steps` in `main.swift` | Lower loss, more coherent text, slower run |

### Exercises (predict first, then run)

1. **Predict the baseline.** Before running on a new file, estimate its vocabulary size and
   therefore the bigram's step-0 loss (`≈ ln V`). Run and confirm it starts exactly there.
2. **Break a gradient.** Flip a sign in one `_backward` rule in `Value.swift`. Watch Stage 2 catch
   it (FAIL), then watch training stall. Restore it.
3. **Starve the MLP of context.** Set `blockSize = 1`. How close does the MLP get to the bigram,
   and why should it? *(With one character of context it is essentially a non-linear bigram.)*
4. **Raise the temperature to 2.0** for the MLP and explain the new failure mode in terms of the
   temperature diagram.
5. **Count the parameters by hand** for `hidden = 32, embDim = 6, blockSize = 4, V = 29`, then add
   a `print(parameters().count)` to check. *(C: V·6, W1: 32·24, b1: 32, W2: V·32, b2: V.)*

> 💡 **A note on overfitting.** This corpus is tiny, so a big enough MLP will start *memorising* it
> rather than learning general patterns. The MLX sibling project,
> [`../mini-gpt`](../../mini-gpt), adds a held-out validation split that makes overfitting visible
> as a diverging curve — a great next read once you are comfortable here.

---

## Chapter 12 — Glossary and further reading

**Glossary**

- **Autograd / autodiff** — automatic computation of derivatives by recording a graph and replaying
  it backward.
- **Computation graph** — the DAG of `Value` nodes recorded during the forward pass.
- **Gradient (`grad`)** — `∂L/∂x`; how the loss changes as a parameter changes. The compass for
  learning.
- **Backpropagation** — applying the chain rule in reverse-topological order to fill every grad.
- **Local derivative** — an operation's own derivative w.r.t. its inputs (e.g. `∂(a·b)/∂a = b`).
- **Logit** — a raw, unnormalised score; softmax turns logits into probabilities.
- **Softmax** — exponentiate-and-normalise; maps logits to a probability distribution.
- **Cross-entropy / negative log-likelihood** — the loss measuring surprise at the true next char.
- **SGD** — stochastic gradient descent; stepping parameters against the gradient.
- **Learning rate (`η`)** — the size of each step.
- **Embedding** — a learned vector representing a character (or word).
- **Epoch / step** — one update over the whole dataset (epoch) or one mini-batch (step).
- **Temperature** — a knob dividing logits before softmax to control sampling randomness.
- **Autoregressive** — generating one character at a time, feeding outputs back as inputs.

**Further reading** (all freely available)

- Andrej Karpathy — **micrograd**: the scalar autograd engine this project's `Value` mirrors.
- Andrej Karpathy — **makemore** and *"The spelled-out intro to language modeling"*: the
  bigram → MLP progression of Chapters 8–10, in Python.
- Bengio, Ducharme, Vincent & Jauvin (2003) — *A Neural Probabilistic Language Model*: the design
  behind the Stage-6 MLP.
- The sibling **[`../mini-gpt`](../../mini-gpt)** project and its `docs/TEXTBOOK.md`: the same task,
  taken all the way to a Transformer.

---

## Appendix A — the Value API cheat-sheet

Everything the engine exposes, in one place.

| You write | You get | Local derivative used in backward |
|---|---|---|
| `Value(3.0)` | a leaf node (input / parameter) | — |
| `a + b`, `a + 2.0` | sum node | `∂/∂a = 1`, `∂/∂b = 1` |
| `a - b`, `-a` | difference (via `+` and `×−1`) | composed |
| `a * b`, `2.0 * a` | product node | `∂/∂a = b`, `∂/∂b = a` |
| `a / b` | quotient (via `×` and `pow`) | composed |
| `a.pow(k)` | `aᵏ` | `k·aᵏ⁻¹` |
| `a.tanh()` | `tanh a` | `1 − out²` |
| `a.exp()` | `eᵃ` | `out` |
| `a.log()` | `ln a` | `1/a` |
| `out.backward()` | fills `.grad` on every node in `out`'s graph | runs the rules above in reverse-topo order |
| `node.data`, `node.grad` | read the forward value / the gradient | — |

> ⚠️ Call `backward()` on a **scalar** output only, and zero your persistent parameters' `.grad`
> before each call.

## Appendix B — from here to a Transformer

You have now built, by hand, the exact mechanism — record a graph, replay it backward — that powers
PyTorch, TensorFlow, JAX, and MLX. The differences in a "real" framework are about *scale and speed*,
not about the idea:

- **Tensors, not scalars.** Real engines attach one `grad` to a whole array and run operations on a
  GPU, instead of one `Value` per number on a CPU. Same chain rule, far fewer objects.
- **More layers, attention.** Swap the MLP's fixed-window hidden layer for **self-attention** and
  you get a Transformer — see [`../mini-gpt`](../../mini-gpt), which trains a small GPT on the very
  same character-prediction task using MLX.
- **Better optimisers.** We used plain SGD; real training uses Adam/AdamW, which adapt the step size
  per parameter.

The leap from this MLP to a Transformer is real, but it is a leap in *architecture*, sitting on top
of the identical autograd foundation you just wrote. That is the whole point of this project: once
you have built backprop yourself, nothing above it is magic.

---

*That's the whole machine — from a single derivative to a model that writes words. Now go run an
experiment and watch the loss fall.* 🚀
