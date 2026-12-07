# Voice — Sound as Tokens

*A textbook companion to Part 5. Parts 1–4 taught a machine to continue text. This
part teaches it to speak: we turn recordings of spoken digits into a short sequence
of tokens, train a GPT on those tokens, and decode what it writes back into sound.
Everything is built from scratch in Swift, one chapter at a time.*

> 🚧 **Work in progress.** This edition covers **Chapters 0–9**, the whole pipeline:
> how sound is stored, how a spectrogram is computed, why the mel scale and the
> logarithm matter, a digit recogniser that grades everything we generate, a neural
> audio codec that turns sound into tokens and back, and a GPT that writes those tokens.
> An appendix on real speech systems follows in the next update; see
> [What comes next](#what-comes-next).

---

## How to read this guide

Read it **top to bottom, like a textbook**; each chapter builds on the previous one.
No prior signal-processing experience is assumed, only some comfort reading code.
Wherever a concept appears, you will find:

- 🎯 **the intuition** — what problem the piece solves, in plain language;
- 🧮 **the mechanics** — the actual maths, with a diagram or a picture;
- 💻 **the code** — the real lines from this project that implement it;
- ✅ **a check** — a question to test understanding before moving on.

> 💡 **Callouts** like this one add intuition, history, or a "why is it like that?" aside.
> ⚠️ Callouts like *this* warn about a common confusion or a subtle bug.

### Table of contents

0. [Setup — running the examples](#chapter-0--setup--running-the-examples)
1. [Sound is a list of numbers](#chapter-1--sound-is-a-list-of-numbers)
2. [The spectrum — which pitches, when](#chapter-2--the-spectrum--which-pitches-when)
3. [Mel and log — listening like a human](#chapter-3--mel-and-log--listening-like-a-human)
4. [The judge — an objective listener](#chapter-4--the-judge--an-objective-listener)
5. [The codec — sound in, tokens out](#chapter-5--the-codec--sound-in-tokens-out)
6. [Teaching the codec to listen](#chapter-6--teaching-the-codec-to-listen)
7. [What the tokens keep](#chapter-7--what-the-tokens-keep)
8. [A GPT that writes sound](#chapter-8--a-gpt-that-writes-sound)
9. [Listening to the GPT](#chapter-9--listening-to-the-gpt)
- [What comes next](#what-comes-next)
- [Glossary](#glossary)
- [Appendix A — the VoiceDSP API](#appendix-a--the-voicedsp-api)
- [Appendix B — the VoiceML API](#appendix-b--the-voiceml-api)
- [Appendix C — from toy to real systems](#appendix-c--from-toy-to-real-systems)

### Notation used throughout

| Symbol | Meaning | Value in this project |
|---|---|---|
| `sr` | sample rate — measurements per second | 8000 Hz |
| `L` | number of samples in a clip | 6144 (0.768 s) from Chapter 4 on |
| `n` | frame size — samples per DFT frame | 256 (32 ms) |
| `hop` | step between the starts of two frames | 64 (8 ms) |
| `F` | number of frames, `(L − n) / hop + 1` | 93 for `L = 6144` |
| `K` | number of frequency bins, `n / 2 + 1` | 129, each 31.25 Hz wide |
| `M` | number of mel bands | 40 |
| `B` | batch size — clips processed together | 64 in training |

---

## Chapter 0 — Setup — running the examples

You will get far more out of this guide if you **run things as you read**. From this
folder (`voice/`):

```bash
./run.sh selftest        # builds on first use, then checks the toolkit
./examples.sh            # a menu of guided examples, in textbook order
./run.sh synth chirp     # make a test sound and draw its spectrogram
./run.sh dataset         # statistics of the spoken-digit dataset
./run.sh judge           # train and grade the digit recogniser (Mac, Chapter 4)
```

The first `./run.sh` runs `./setup.sh`, which builds the program and downloads the
**Free Spoken Digit Dataset** (about 25 MB) into `data/fsdd/`. If you only want the
test sounds, `./setup.sh --no-data` skips the download.

Everything the program writes (WAV files you can play, PNG pictures you can open) goes
into `out/`. On a Mac, `open out/chirp.png` and `afplay out/chirp.wav` let you look
and listen side by side.

> 💡 Chapters 0–3 are **pure Swift with no dependencies**. They run on macOS and on
> Linux alike. The neural chapters, from Chapter 4 on, need an Apple-Silicon Mac for
> MLX, as Part 3 does; on a Mac the first `./run.sh` also compiles MLX and its Metal
> shaders, which takes a few minutes once.

The self-test is the quickest way to see that everything works. Each line is a fact
from this textbook, checked against the code. `./run.sh selftest` runs the first
eight anywhere; `--gpu` adds the last four on a Mac (the last two check the plumbing
of the codec of Chapter 5 and the GPT of Chapter 8):

```
$ ./run.sh selftest --gpu
✓ WAV round trip — 2000 samples, worst error 2.9e-05 (limit 4.6e-05)
✓ sine lands in the right bin — peak bin 32 (expected 32), power 1024.0 (expected 1024.0)
✓ two tones stay apart — strongest bins [16, 64] (expected [16, 64])
✓ mel filters tile the spectrum — largest gap from 1: 3.0e-08, empty filters: 0
✓ silence sits on the floor — 59×40 values, all -4.605 (expected -4.605)
✓ a chirp climbs — loudest band at 1/4, 1/2, 3/4 of the clip: 18, 26, 32
✓ clips fitted to 6144 samples — short clip starts at 2572 (expected 2572), long clip keeps the burst at 5088
✓ PNG header — 88 bytes, 3×2
✓ MLX log-mel on the CPU device matches VoiceDSP — largest power difference 9.0e-07 of the peak (limit 1e-5)
✓ MLX log-mel on the GPU matches within its matmul precision — 2.6e-03 of the peak (limit 1e-2)
✓ codec plumbing — 6144 samples → 96×4 tokens in 0…255 → 6144 samples; tokens and latents decode alike (largest difference 8.6e-07)
✓ token GPT plumbing — codes → 385-token sequences → codes unchanged; an untrained GPT writes 96×4 codes, all in 0…255
all 12 checks passed
```

By the end of Chapter 9 you will be able to explain every number in that output.

### Where the code lives

| File | What it holds | Chapter |
|---|---|---|
| `Sources/VoiceDSP/WAV.swift` | the `Audio` type, reading and writing `.wav` files | 1 |
| `Sources/VoiceDSP/Dataset.swift` | finding and splitting the spoken-digit recordings | 1 |
| `Sources/VoiceDSP/Synth.swift` | test sounds whose spectrum we know in advance | 2 |
| `Sources/VoiceDSP/Spectrum.swift` | the Hann window, the DFT tables, the spectrogram | 2 |
| `Sources/VoiceDSP/Mel.swift` | the mel scale, the filterbank, log-mel features | 3 |
| `Sources/VoiceDSP/Clip.swift` | fitting every clip to one length and loudness | 4 |
| `Sources/VoiceDSP/Picture.swift` | drawing spectrograms (PNG and terminal text) | — |
| `Sources/VoiceDSP/SelfTest.swift` | the checks above | all |
| `Sources/VoiceML/GPUFeatures.swift` | the same log-mel features, batched on the GPU (MLX) | 4 |
| `Sources/VoiceML/Judge.swift` | the digit recogniser: network, training, saving | 4 |
| `Sources/VoiceML/Codec.swift` | the codec: encoder, residual VQ, decoder | 5 |
| `Sources/VoiceML/CodecTraining.swift` | the spectral loss, codec training, dead-code restarts | 6–7 |
| `Sources/VoiceML/TokenGPT.swift` | the GPT over codec tokens: sequences, training, speaking, the copy check | 8–9 |
| `Sources/Voice/main.swift` | the command-line program: argument parsing and printing | — |
| `Sources/Voice/NeuralCommands.swift` | the `judge`, `listen`, `codec`, `roundtrip`, `gpt` and `speak` commands | 4–9 |

---

## Chapter 1 — Sound is a list of numbers

🎯 A language model reads tokens. Before we can give it speech, we have to know what a
recording *is* to a computer. The answer is disappointingly simple: a long list of
numbers, each one a measurement of air pressure.

![Sampling, quantization and the WAV file layout](diagrams/sound-to-numbers.svg)

### 1.1 Sampling

🧮 A microphone turns air pressure into a voltage that wobbles up and down with the
sound. A sound card measures that voltage at a fixed rate and writes each
measurement down. The rate is the **sample rate**, `sr`:

| Where | Sample rate | Highest frequency it can hold |
|---|---|---|
| telephone, our digits | 8 000 Hz | 4 000 Hz |
| wideband speech | 16 000 Hz | 8 000 Hz |
| CD audio | 44 100 Hz | 22 050 Hz |

The right-hand column is the **Nyquist limit**: with `sr` measurements per second you
can only describe frequencies below `sr / 2`. Intuitively, to see a wave go up *and*
down you need at least two dots per cycle. Anything faster than `sr / 2` does not
vanish; it shows up disguised as a lower frequency ("aliasing"), which is why sound
cards filter it out before sampling.

8 kHz keeps everything up to 4 kHz. That is enough to understand speech: the
information that tells "five" from "nine" lives mostly below 3.5 kHz. It is not
enough to sound rich, which is why phone calls sound like phone calls. For us it is a
gift: fewer numbers per second means smaller models and faster training.

### 1.2 Quantization

Each measurement is rounded to one of a fixed number of levels. A 16-bit WAV file has
2¹⁶ = 65 536 levels; the rounding error is at most half a level, about 1/65 536 of
full scale, far below anything you can hear.

Inside this program every sample is a `Float` between −1 and 1: 0 is silence, ±1 is
the loudest the file can hold.

💻 The whole idea fits in one small type:

```swift
public struct Audio {
    public var samples: [Float]
    public var sampleRate: Int
    public var duration: Double { Double(samples.count) / Double(sampleRate) }
}
```

### 1.3 The WAV file

A `.wav` file is a RIFF container: a 12-byte header (`"RIFF"`, a length, `"WAVE"`),
then a list of **chunks**. Each chunk is a 4-letter name, a 4-byte length and that many
bytes of payload. Two chunks matter:

- `"fmt "` says how to read the numbers: format code (1 = integer PCM, 3 = float),
  number of channels, sample rate, bits per sample;
- `"data"` holds the samples themselves, little-endian, channels interleaved
  (`L R L R …` for stereo).

Anything else (artist tags, cue points) can be skipped by its length. That makes the
reader in `WAV.swift` a short loop:

```swift
var pos = 12
while pos + 8 <= bytes.count {
    let size = u32(pos + 4)
    let body = pos + 8
    switch tag(pos) {
    case "fmt ":
        format = u16(body); channels = u16(body + 2)
        rate = u32(body + 4); bits = u16(body + 14)
    case "data":
        payload = body..<min(body + size, bytes.count)
    default:
        break   // LIST, cue, fact, ... — not needed
    }
    pos = body + size + (size & 1)   // chunks are padded to an even length
}
```

and decoding one 16-bit sample is a single line: two bytes become a signed integer,
which we divide by 32 768.

```swift
return Float(Int16(bitPattern: UInt16(u16(o)))) / 32768
```

The reader also handles 8-, 24- and 32-bit integers and 32-bit floats, and averages
stereo down to mono. The writer always produces the most common kind: 16-bit, mono.

> ⚠️ 8-bit WAV is the odd one out: its samples are *unsigned*, with silence at 128,
> not 0. Forget that and every 8-bit file plays as a loud buzz.

✅ *Check:* the self-test writes a chord to a WAV file and reads it back. The worst
error is 2.9 × 10⁻⁵, and the limit is 1.5 / 32 768 ≈ 4.6 × 10⁻⁵. Where do the 1.5
steps come from? (Half a step of rounding, plus one step because the writer scales by
32 767 and the reader divides by 32 768.)

### 1.4 The dataset

Our speech comes from the **Free Spoken Digit Dataset** (FSDD): people saying the
digits 0–9 in English. `setup.sh` downloads one fixed version of it, so everyone works
with the same 3000 recordings. Look at it before training anything:

```
$ ./run.sh dataset
Free Spoken Digit Dataset — data/fsdd/recordings
  clips:       3000  (train 2700, test 300 — indices 0–4 are test)
  sample rate: 8000 Hz
  speakers:    george (500), jackson (500), lucas (500), nicolas (500), theo (500), yweweler (500)
  per digit:   0:300 1:300 2:300 3:300 4:300 5:300 6:300 7:300 8:300 9:300
  duration:    shortest 0.14 s, median 0.42 s, 95% under 0.66 s, longest 2.28 s
  fit in 0.768 s (6144 samples, the clip length used from Chapter 4 on): 2927 of 3000 (98%)
  peak level:  median 0.27, quietest clip 0.01, loudest 1.00
```

Three things to notice:

- **The split is by recording, not by speaker.** Files are named
  `<digit>_<speaker>_<index>.wav`; by the dataset's own convention, indices 0–4 are the
  test set. The same six voices appear in training and testing, so a good test score
  will mean "recognises *new recordings* of *known* voices". That is a fair, modest
  claim, and we will keep it modest.
- **The clips are short.** A digit takes under half a second. Later we cut or pad
  every clip to exactly 6144 samples (0.768 s), which keeps 98% of them whole.
- **The loudness varies a lot**, from a peak of 0.01 to 1.00. Our models must not
  care how loud someone spoke; we will normalise.

> 💡 FSDD is licensed **CC BY-SA 4.0**, a different licence from this repository's
> Apache 2.0. That is why it is downloaded instead of committed, and why
> `data/fsdd/SOURCE.txt` records where it came from.

### 1.5 Your own voice

Any WAV file works with `./run.sh spectrogram`. On a Mac, record a voice memo, then
convert it to the same format as the dataset:

```bash
afconvert -f WAVE -d LEI16@8000 -c 1 memo.m4a me.wav   # 16-bit, 8 kHz, mono
./run.sh spectrogram me.wav
```

✅ *Check:* a 0.768-second clip at 8 kHz has how many samples? How many bytes does it
take in a 16-bit mono WAV file, header included? (6144 samples; 44 + 2 × 6144 = 12 332
bytes.)

---

## Chapter 2 — The spectrum — which pitches, when

🎯 Plot the waveform of "seven" and you see about 5000 wiggles. Two recordings of the
same word by the same person look nothing alike sample by sample: the wiggles shift,
stretch and flip. What stays the same is *which frequencies* are present and *how they
change over time*. That is what we measure next.

![From a waveform to a log-mel spectrogram](diagrams/stft-to-logmel.svg)

### 2.1 The DFT in one sentence

🧮 To ask "how much of frequency *k* is in this frame of *n* samples?", multiply the
frame point by point with a cosine and a sine that complete *k* full cycles across the
frame, and add up the products:

```
re[k] =  Σₜ x[t] · cos(2π·k·t / n)
im[k] = −Σₜ x[t] · sin(2π·k·t / n)          t = 0 … n−1
power[k] = re[k]² + im[k]²
```

If the frame contains that frequency, the products line up, mostly positive, and the
sum is large. If not, positives and negatives cancel and the sum is near zero. This is
the **Discrete Fourier Transform** (DFT).

Why both a cosine and a sine? A wave can start at any point of its cycle: its
**phase**. A cosine alone would miss a sine-shaped wave entirely (their products cancel
out). The pair catches the frequency whatever its phase, and `re² + im²` throws the
phase away, keeping only "how much". For recognising words that is exactly right; in
the codec chapters we will see that throwing phase away has a price.

Which frequency does bin *k* measure? *k* cycles per frame of *n* samples is
*k* · `sr` / *n* hertz. With `sr` = 8000 and *n* = 256 that is **31.25 Hz per bin**.
Only bins 0 … *n*/2 carry information (129 of them); above *n*/2 the pattern mirrors
itself, which is the Nyquist limit again, seen from the other side.

✅ *Check:* which bin should a 1000 Hz tone light up? (1000 / 31.25 = 32. The
self-test checks exactly this.)

### 2.2 It is just a matrix product

Write all the cosines into a table `C[t, k]` and all the sines into `S[t, k]`. For one
frame `x` (a row of *n* numbers) the DFT is then `re = x · C` and `im = x · S`. Stack
`F` frames as the rows of a matrix `X`, and the whole spectrogram is two matrix
products: `X · C` and `X · S`.

💻 `DFT.init` builds the two tables once:

```swift
for t in 0..<n {
    for k in 0..<bins {
        let angle = 2 * Double.pi * Double((t * k) % n) / Double(n)
        c[t * bins + k] = w[t] * Float(cos(angle))
        s[t * bins + k] = -w[t] * Float(sin(angle))
    }
}
```

and `power(_:)` runs the row-times-matrix product. With `t` in the outer loop it walks
the tables in memory order, which is what makes plain Swift fast enough:

```swift
for (t, x) in frame.enumerated() where x != 0 {
    let row = t * bins
    for k in 0..<bins {
        re[k] += x * cosTable[row + k]
        im[k] += x * sinTable[row + k]
    }
}
return (0..<bins).map { re[$0] * re[$0] + im[$0] * im[$0] }
```

> 💡 Real libraries use the **FFT** (Fast Fourier Transform), which gets the same
> numbers in O(*n* log *n*) instead of O(*n*²). We use the slow, obvious form on
> purpose. Drawing the spectrogram of a one-second clip still takes only a few
> hundredths of a second, and in Chapter 4 the very same tables become two matrix
> multiplies on the GPU, batched over many clips at once.

> ⚠️ The `(t * k) % n` is not decoration. `cos(2π·t·k/n)` is periodic, so reducing
> `t·k` modulo `n` gives the same angle with a much smaller number, which keeps
> floating-point rounding small for large tables.

### 2.3 Windows and leakage

Cutting a frame out of a longer sound creates hard edges where the sound is chopped
off. A DFT sees those edges as extra frequencies and smears energy into every bin;
this is called **spectral leakage**. The cure is to fade each frame in and out before
the DFT, by multiplying it with a smooth bump. We use the **Hann window**:

```
w[t] = 0.5 − 0.5 · cos(2π·t / n)          0 at the edges, 1 in the middle
```

Rather than multiplying every frame by `w` and then by the tables, we fold the window
into the tables once: that is the `w[t] *` in `DFT.init` above.

The window has a cost: it makes a pure tone show up a few bins wide instead of in a
single bin, and it lowers the peak. For a sine of amplitude *A* that sits exactly on
bin *k*, the sum of the windowed products is *A*/2 times the sum of the window, which
is *n*/2. So the peak is

```
power[k] = (A · n / 4)²        A = 0.5, n = 256  →  32² = 1024
```

That is the `power 1024.0 (expected 1024.0)` in the self-test.

### 2.4 Short frames, many of them: the spectrogram

Speech changes quickly: a vowel lasts a tenth of a second, a "t" a hundredth. So we do
not take one DFT of the whole clip; we take many over short, overlapping frames. This
is the **short-time Fourier transform** (STFT):

- a frame of *n* = 256 samples (32 ms): long enough to resolve the harmonics of a
  voice, short enough that a vowel barely changes inside it;
- a new frame every *hop* = 64 samples (8 ms), so consecutive frames overlap by 75%
  and nothing falls between them;
- `F = (L − n) / hop + 1` frames: 93 for a 6144-sample clip, 125 per second.

```swift
let frames = (x.count - n) / hop + 1
for f in 0..<frames {
    values += dft.power(x[f * hop ..< f * hop + n])
}
```

Put the power spectra of all frames side by side and you have a **spectrogram**: time
runs to the right, frequency runs up, loudness is colour.

> 💡 **Time against frequency.** A longer frame separates frequencies more finely
> (31.25 Hz bins at *n* = 256, 15.6 Hz at *n* = 512) but blurs *when* things happen.
> A shorter frame does the opposite. No choice of *n* wins both; 20–40 ms is the usual
> compromise for speech. `analysisSize(sampleRate:)` picks about 32 ms for any sample
> rate.

### 2.5 Reading spectrograms

The program draws two pictures for every sound: `out/<name>.png` with the linear
spectrum (129 bins) and `out/<name>.mel.png` with 40 mel bands (Chapter 3). In both,
silence is black and the loudest point is pale yellow; anything 60 dB below the peak is
drawn black too.

Start with sounds we built ourselves, because we know what they *should* look like
(`./examples.sh sine`, `chord`, `chirp`, `vowel`):

**A chord** (440 + 554 + 659 Hz): three horizontal lines, one per note. Each is a few
bins thick: that is the window from §2.3.

![Spectrogram of an A major chord](images/chord.png)

**A chirp** sliding from 100 to 3500 Hz: a straight diagonal, because the frequency
rises at a constant rate.

![Spectrogram of a linear chirp](images/chirp.png)

**A cartoon vowel.** Speech is often described by the **source-filter model**. The
vocal cords buzz at a pitch *f₀* (around 120 Hz for a low voice) and produce every
multiple of it at once: the **harmonics**. The throat and mouth then act as a filter
that boosts a few regions, the **formants**. Different vowels are different formant
positions; "ah" has them near 700, 1220 and 2600 Hz. `synth vowel` builds exactly
that, and the picture shows it: evenly spaced stripes, bright in two or three bands.

![Spectrogram of a synthetic vowel: harmonics every 120 Hz, brightest at the formants](images/vowel.png)

**A real "seven"** (FSDD recording `7_george_0`). Read it left to right: a faint haze
at the top at the very start, which is the hiss of *s* (noise, no harmonics); then the
first *e*, with harmonic stripes and two bright formant bands; a short dip for the *v*;
then *e-n*, fading out.

![Spectrogram of a spoken "seven"](images/seven.png)

*Spectrogram of FSDD recording 7_george_0 (CC BY-SA 4.0).*

✅ *Check:* in the vowel picture, how many bins apart are neighbouring stripes? (The
harmonics are 120 Hz apart, and a bin is 31.25 Hz, so about 3.8 bins.)

---

## Chapter 3 — Mel and log — listening like a human

🎯 The linear spectrogram spends its 129 bins evenly from 0 to 4000 Hz. Our ears do not.
We hear the difference between 100 and 200 Hz at once, but 3100 and 3200 Hz sound
almost the same. A model that listens like us can spend its attention where the
information is, on fewer numbers.

### 3.1 The mel scale

Pitch perception is roughly linear up to about 700 Hz and logarithmic above. The
**mel scale** is a formula that captures this:

```
mel(f) = 2595 · log₁₀(1 + f / 700)
```

| Hz | 100 | 500 | 700 | 1000 | 2000 | 3000 | 4000 |
|---|---|---|---|---|---|---|---|
| mel | 150 | 607 | 781 | 1000 | 1521 | 1876 | 2146 |

From 0 to 1000 Hz you climb 1000 mels; from 3000 to 4000 Hz, only 270. Equal steps in
mel sound like equal steps in pitch.

### 3.2 The filterbank

A **mel filterbank** pools the linear spectrum into a few bands that are evenly spaced
in mel. We use 40 triangular filters. Their edges are 42 points spaced evenly in mel
from 0 Hz to 4000 Hz; filter *m* rises from edge *m* to edge *m*+1 and falls to edge
*m*+2. In hertz that makes them **narrow at the bottom and wide at the top**: the first
filter is 68 Hz wide (centred at 33 Hz), the last 417 Hz wide (centred at 3787 Hz).

💻 The weight of linear bin *b* in mel band *m*:

```swift
let lo = edges[m], mid = edges[m + 1], hi = edges[m + 2]
var v = 0.0
if f > lo && f <= mid { v = (f - lo) / (mid - lo) }        // rising side
else if f > mid && f < hi { v = (hi - f) / (hi - mid) }    // falling side
w[b * mels + m] = Float(v)
```

Neighbouring triangles cross at half height. Between the first and the last centre,
the falling side of one filter and the rising side of the next always add up to
exactly 1, so no part of the spectrum is counted twice or forgotten. The self-test
checks this (`largest gap from 1: 3.0e-08`).

Applying the filterbank is one more matrix product: `[F, 129] · [129, 40] → [F, 40]`.

> ⚠️ With too many mel bands or too short a frame, the lowest triangles get narrower
> than one DFT bin and can fall *between* bins, leaving bands that are always zero.
> 40 bands at *n* = 256 and 8 kHz is safe: the narrowest filter is 68 Hz and a bin is
> 31.25 Hz. The self-test reports `empty filters: 0`.

Compare the chirp in hertz (above) with the chirp in mel. The same sound, drawn on the
mel scale, is no longer straight: the low end is stretched and the top is squeezed,
because that is how we hear it.

![The same chirp on the mel scale: a curve that flattens at the top](images/chirp.mel.png)

### 3.3 The logarithm, and the floor

🧮 Power in speech spans many orders of magnitude: a vowel can be ten thousand times
stronger than the hiss between words. Loudness is perceived on a log scale too, which
is why decibels exist. So we take the logarithm of every mel value. It squeezes the
range into numbers a neural network can handle, and it makes "twice as loud" the same
step everywhere.

`log(0)` is −∞, so we add a small **floor** first:

```swift
public let logFloor: Float = 1e-2

public func logMelSpectrogram(_ audio: Audio, mels: Int = 40) -> Spectrogram {
    let (n, hop) = analysisSize(sampleRate: audio.sampleRate)
    let power = powerSpectrogram(audio, n: n, hop: hop)
    let bank = MelFilterbank(mels: mels, n: n, sampleRate: audio.sampleRate)
    return bank.apply(power).map { log($0 + logFloor) }
}
```

The floor is not only there to avoid −∞; **it decides what counts as silence**. With a
floor of 0.01, digital silence (exactly 0) lands on log 0.01 ≈ −4.6, and so does quiet
background hiss, because hiss adds far less than 0.01 to a band. Without that, a model
could tell clips apart by the *kind of silence* in them: the clean zeros of padding
against the faint noise of a real room.

> ⚠️ This is not hypothetical. In the prototype of this part the floor was 10⁻⁶, and
> the digit recogniser of Chapter 4 scored a disappointing 65.3% on real test
> recordings: it had partly learned to read the silence. With the floor raised to 0.01
> it scored 98.7% (and 99.0% in the final version of Chapter 4).

Here is "seven" again, as the model will see it: 40 log-mel bands instead of 129
linear bins. The harmonic stripes have mostly merged into the formant bands, which is
the information that tells words apart.

![Log-mel spectrogram of a spoken "seven"](images/seven.mel.png)

*Log-mel spectrogram of FSDD recording 7_george_0 (CC BY-SA 4.0).*

### 3.4 What we kept and what we threw away

A 0.768-second clip is 6144 numbers. Its log-mel spectrogram is 93 × 40 = 3720
numbers, and it is far more *regular*: two recordings of "seven" give similar
pictures, while their waveforms do not match at all. That is what makes it the right
input for a recogniser.

But two things are gone for good:

- **phase**, discarded by `re² + im²` (§2.1);
- **fine frequency detail**, merged by the wide mel triangles at the top.

So a log-mel spectrogram cannot be turned back into the exact sound. That will shape
the rest of this part. The recogniser in Chapter 4 can *listen* with log-mel features,
but the codec in Chapters 5–7 must produce actual samples, so it works on the waveform
itself and uses spectrograms only to *judge* how close its output sounds.

✅ *Check:* the self-test feeds 0.5 s of silence through `logMelSpectrogram`. Why does
it get 59 frames, and why is every value −4.605? (4000 samples: (4000 − 256) / 64 + 1
= 59 frames, rounded down. All the power is 0, so each value is log(0 + 0.01) =
−4.605.)

---

## Chapter 4 — The judge — an objective listener

🎯 From the next chapter on we will *make* sound: a codec that compresses and rebuilds
recordings, then a GPT that writes new ones. That produces thousands of clips, and
nobody can listen to all of them, let alone listen to them the same way twice. So
before we generate anything, we build a measuring instrument: a small recogniser,
trained on real recordings, that answers one question about any clip: *which digit
does this sound like?*

If the codec keeps 95% of digits recognisable, it works. If the GPT is asked for
"seven" and the judge hears seven, it said seven. A measuring instrument must be
trustworthy first, so this chapter ends with the judge's own exam: 300 recordings it
never saw during training.

> 💡 This chapter and everything after it use **MLX**, Apple's array framework, as Part 3
> does. They need an Apple-Silicon Mac. On Linux, `./run.sh judge` says so politely and
> the DSP commands keep working.

### 4.1 One length, one loudness

Networks train on **batches**: a stack of examples processed together, which only
works if every example has the same shape. Our recordings run from 0.14 s to 2.28 s,
so each one is fitted to exactly 6144 samples (0.768 s):

- **too long** → keep the loudest window of that length: the spoken digit, not the
  silence or the breath before it;
- **too short** → put it in the middle and fill both sides with silence.

Then the loudness. Peaks in the dataset run from 0.01 to 1.00, so every clip is scaled
until its peak is 0.9. "How loud did the speaker talk" is then no longer a clue a model
could latch onto; the digit itself has to be.

💻 `fitClip` in `VoiceDSP/Clip.swift` tries every window start in steps of 64 samples
and keeps the one with the most energy (the sum of squared samples):

```swift
for start in stride(from: 0, through: x.count - length, by: 64) {
    var energy: Float = 0
    for i in stride(from: start, to: start + length, by: 4) { energy += x[i] * x[i] }
    if energy > bestEnergy { bestEnergy = energy; best = start }
}
y = Array(x[best..<best + length])
```

Summing every 4th sample is plenty to compare windows and four times cheaper.
`loadDigitDataset(in:)` reads all 3000 files, fits each one and splits them the FSDD
way. It takes well under a second.

### 4.2 The features, now on the GPU

The judge listens with exactly the log-mel features of Chapter 3. But VoiceDSP computes
them one clip at a time in plain loops; for training we want a whole batch at once,
on the GPU. Chapter 2 already wrote the DFT as two matrix products, so the GPU version
in `VoiceML/GPUFeatures.swift` is a direct translation. It even reuses the very same
tables: `DFT(n:)` and `MelFilterbank` are built by VoiceDSP and uploaded once.

```
audio    [B, 6144]
frames   [B, 93, 256]     gather: frame f is samples f·64 ..< f·64 + 256
re, im   [B, 93, 129]     frames · C,  frames · S      (Hann window folded in)
power    [B, 93, 129]     re² + im²
mel      [B, 93, 40]      power · melWeights
logmel   [B, 93, 40]      log(mel + 0.01)
```

The only new trick is the framing. Instead of a loop, `take` gathers all frames in
one operation from an index matrix whose row *f* lists the positions f·64, f·64 + 1, …:

```swift
var index = [Int32](repeating: 0, count: count * n)
for f in 0..<count { for t in 0..<n { index[f * n + t] = Int32(f * hop + t) } }
return x.take(MLXArray(index, [count, n]), axis: 1)
```

and the rest is three matrix multiplies:

```swift
let fr = frames(x)
let re = matmul(fr, cosTable), im = matmul(fr, sinTable)
return log(matmul(re * re + im * im, melWeights) + logFloor)
```

Two implementations of the same maths should agree, and `./run.sh selftest --gpu`
checks that they do. The check compares mel *power* rather than its logarithm, relative
to the loudest value of each clip, because in a quiet band the power is the tiny
leftover of large sums that mostly cancel, and `log` magnifies any difference there.

```
✓ MLX log-mel on the CPU device matches VoiceDSP — largest power difference 9.0e-07 of the peak (limit 1e-5)
✓ MLX log-mel on the GPU matches within its matmul precision — 2.6e-03 of the peak (limit 1e-2)
```

> ⚠️ **The same maths is not always the same numbers.** On MLX's CPU device the two
> agree to float32 precision, about 10⁻⁶. On the GPU the difference is a thousand times
> larger. Measuring it while writing this chapter showed why: up to about 256 rows, the
> GPU's float32 matrix multiply matches the CPU to ~5 × 10⁻⁷; at 372 rows (our four test
> clips × 93 frames) and above, it takes a faster path whose relative error is about
> 10⁻³. For a recogniser that is irrelevant. It is still worth knowing that a GPU result
> can move in the third digit when nothing but the batch size changed.

### 4.3 The network

![The judge: log-mel features, three 1-D convolutions, a mean over time and ten scores](diagrams/judge.svg)

🧮 The input is a log-mel spectrogram, `[B, 93 frames, 40 bands]`. We read it as a
sequence in time with 40 **channels**, one per mel band, and slide small filters along
the time axis. That is a **1-D convolution**: a filter of kernel size *k* looks at *k*
neighbouring frames at once (all 40 bands of each), multiplies them by its weights and
adds them up, producing one number per output channel. The same weights are used at
every position, so a pattern (the hiss of an *s*, a vowel sliding upward) is
recognised wherever in the clip it occurs.

| Layer | Output | What it sees |
|---|---|---|
| log-mel − per-clip mean | `[B, 93, 40]` | one 32 ms frame |
| Conv1d, k = 5, + ReLU | `[B, 93, 64]` | 5 frames: about 40 ms of sound |
| Conv1d, k = 5, stride 2, + ReLU | `[B, 47, 96]` | longer patterns, half as many positions |
| Conv1d, k = 3, stride 2, + ReLU | `[B, 24, 128]` | syllable-sized patterns |
| mean over time | `[B, 128]` | "which patterns occurred", not when |
| Linear | `[B, 10]` | one score (**logit**) per digit |

**Stride 2** moves the filter two frames at a time, halving the length. Each deeper
layer therefore covers a longer stretch of the original sound with the same small
kernel. **ReLU** (`max(0, x)`) between layers is what lets a stack of linear filters
learn something more than one big linear filter could. The **mean over time** at the
end makes the answer independent of exactly where in the 0.77 s the word sits.

💻 The whole forward pass:

```swift
public func callAsFunction(_ audio: MLXArray) -> MLXArray {
    var x = logMel(audio)
    x = x - x.mean(axis: 1, keepDims: true)
    x = relu(c1(x))
    x = relu(c2(x))
    x = relu(c3(x))
    return fc(x.mean(axis: 1))
}
```

The second line is **per-clip mean removal**: from each mel band we subtract its average
over the clip. In the log domain a constant gain is a constant shift
(log(*g*·*p*) = log *g* + log *p*), so this removes a microphone that is a little
bass-heavy, or a speaker who leans in. What remains is how the sound *changes*, which
is what tells digits apart.

Where the 81 962 parameters live:

| Layer | Weights | Biases | Total |
|---|---|---|---|
| Conv1d 40 → 64, k = 5 | 40 × 64 × 5 = 12 800 | 64 | 12 864 |
| Conv1d 64 → 96, k = 5 | 64 × 96 × 5 = 30 720 | 96 | 30 816 |
| Conv1d 96 → 128, k = 3 | 96 × 128 × 3 = 36 864 | 128 | 36 992 |
| Linear 128 → 10 | 1 280 | 10 | 1 290 |
| | | | **81 962** |

That is a tenth of Part 3's MiniGPT, and plenty: the task is ten classes, and the
features have already done much of the work.

### 4.4 Training

The recipe is the one from Part 3:

- **cross-entropy** loss: −log of the probability the judge gave the right digit,
  averaged over the batch. It is 2.3 (= log 10) for a judge that guesses uniformly, and
  0 for one that is sure and right;
- gradients from `valueAndGrad`, and the **AdamW** optimiser (learning rate 10⁻³, weight
  decay 10⁻⁴);
- **batches** of 64 clips, in a fresh random order every **epoch** (one pass over all
  2700 training clips), 25 epochs.

One thing is new: **augmentation**. Before each batch, every clip gets two small random
disturbances, so the judge cannot rely on details that are accidents of one recording:

```swift
let gain = MLXRandom.uniform(low: 0.5, high: 1.0, [batch, 1])
let noise = MLXRandom.normal([batch, clipLength]) * 0.003
let x = audio.take(idx, axis: 0) * gain + noise
```

- a random **gain** between 0.5 and 1.0: loudness must not matter;
- faint white **noise** (σ = 0.003, about 50 dB below the peak): neither must the exact
  background. Codec output will differ from the original in precisely such faint
  details, and we want the judge to grade the *digit*, not the hiss.

`./run.sh judge` trains it, saves it to `out/judge.safetensors` and reuses it next time
(`--retrain` forces a new run). The random generator is seeded, so every run prints the
same numbers:

```
training the judge: 81962 parameters, 25 epochs of 2700 clips
  epoch  1   loss 1.357   test accuracy  75.3%   (0 s)
  epoch  5   loss 0.074   test accuracy  96.7%   (1 s)
  epoch 10   loss 0.024   test accuracy  98.0%   (1 s)
  epoch 15   loss 0.021   test accuracy  97.0%   (1 s)
  epoch 20   loss 0.009   test accuracy  99.0%   (2 s)
  epoch 25   loss 0.007   test accuracy  99.0%   (2 s)
```

Two seconds. After a single epoch it is already right three times out of four.

> 💡 Test accuracy wobbles (98.0% → 97.0% → 99.0%) while the loss keeps falling. With
> 300 test clips, one percentage point is three recordings; a wobble of that size is
> noise, not a trend. Read accuracy on a small test set with error bars in mind.

### 4.5 The judge's exam

After training, `judge` grades itself on the 300 held-out recordings:

```
test accuracy: 297 of 300 = 99.0%

confusion matrix (rows: said, columns: heard; · = 0)
          0  1  2  3  4  5  6  7  8  9
  0  │  29  ·  1  ·  ·  ·  ·  ·  ·  ·
  1  │   · 30  ·  ·  ·  ·  ·  ·  ·  ·
  2  │   ·  · 30  ·  ·  ·  ·  ·  ·  ·
  3  │   ·  ·  · 30  ·  ·  ·  ·  ·  ·
  4  │   ·  ·  ·  · 30  ·  ·  ·  ·  ·
  5  │   ·  ·  ·  ·  · 30  ·  ·  ·  ·
  6  │   ·  ·  ·  ·  ·  · 28  1  1  ·
  7  │   ·  ·  ·  ·  ·  ·  · 30  ·  ·
  8  │   ·  ·  ·  ·  ·  ·  ·  · 30  ·
  9  │   ·  ·  ·  ·  ·  ·  ·  ·  · 30

per speaker:
  george    50 of 50
  jackson   49 of 50
  lucas     49 of 50
  nicolas   49 of 50
  theo      50 of 50
  yweweler  50 of 50

mistakes (listen to them in data/fsdd/recordings):
  0_lucas_3.wav  heard as 2
  6_jackson_1.wav  heard as 7
  6_nicolas_0.wav  heard as 8
```

A **confusion matrix** shows not just how often the judge is wrong but *how*: row =
what was said, column = what was heard, so every number off the diagonal is a mistake.
Two of the three involve "six", whose *s-k-s* is mostly hiss, and the mistakes are
spread over three different speakers, so no voice is a blind spot.

Listen to the mistakes yourself (`afplay data/fsdd/recordings/6_jackson_1.wav`). Then
ask the judge about any recording with `listen`, which prints its three most likely
digits:

```
$ ./run.sh listen data/fsdd/recordings/6_jackson_1.wav
6_jackson_1.wav: 0.64 s
  7   89.7%  ████████████████████████████████████
  6   10.2%  ████
  4    0.1%
```

The probabilities come from the ten scores through **softmax**: e^score, normalised to
sum to 1.

> ⚠️ **A judge always answers.** Ask it about the synthetic vowel from Chapter 2, which
> is no digit at all (`./run.sh listen out/vowel.wav`), and it still names one, just
> without conviction: 23% "six", 13% "eight", 13% "seven". Low confidence is the only
> sign that the question made no sense.

### 4.6 What the judge can and cannot tell us

From now on, "the judge hears the right digit in 95% of clips" will be our main
number. It is worth being precise about what that number means:

- It measures **intelligibility of the digit**, not sound quality. A clip can sound
  muffled, metallic or robotic and still score 100%.
- It knows **six voices**, the same six in training and test. A brand-new speaker is
  outside its experience.
- It is a network, so it can be fooled: a sound designed to push its scores can be
  "heard" as a digit by the judge and as noise by us.

So the judge replaces neither ears nor a proper listening test. What it gives us is
cheap, repeatable and fair across thousands of clips, which is exactly what we need
to compare codec settings and to check a generator.

✅ *Check:* why does the judge subtract each band's mean, and why do we add noise and
random gain during training? (In the log domain a fixed gain or microphone colouring is
a constant offset per band, so subtracting the mean removes it. Gain and noise
augmentation teach the judge that loudness and faint background are not part of a digit,
which matters most when it grades codec output that differs from the original in
exactly those details.)

---

## Chapter 5 — The codec — sound in, tokens out

🎯 A GPT reads and writes **tokens**: small integers from a fixed vocabulary. Text
comes with natural ones: characters in Part 3, word pieces in real models. Sound does
not. It is 8000 real numbers a second, and a GPT that had to predict each one would
need a sequence of 6144 steps for a single digit and would have to get every one of
them almost exactly right.

A **neural audio codec** fixes that. It is two networks with a vocabulary between
them: an **encoder** that squeezes sound into a short sequence of tokens, and a
**decoder** that turns tokens back into sound. EnCodec, SoundStream and Mimi, the
codecs behind today's speaking models, all work this way. Ours is the same idea, small
enough to read in one sitting:

![The codec: audio is squeezed 64× in time, rounded to four codebooks, and rebuilt by the decoder](diagrams/codec.svg)

```
audio      [B, 6144]       8000 numbers a second
  │ encoder: convolutions that shrink time 64×
latents    [B, 96, 64]     125 vectors a second, 64 numbers each
  │ residual vector quantization: 4 codebooks × 256 entries
codes      [B, 96, 4]      125 × 4 integers a second, each 0…255 = the TOKENS
  │ look the entries up again and add them
latents'   [B, 96, 64]
  │ decoder: transposed convolutions that grow time 64×
audio'     [B, 6144]
```

This chapter builds the pieces. Chapter 6 trains them; Chapter 7 measures what came
out.

### 5.1 The encoder: shrinking time

The encoder's job is to summarise every 64 samples (8 ms) as one vector of 64 numbers,
a **latent**. It does that in three **stages**, each of which shrinks time by 4:
4 × 4 × 4 = 64, so 6144 samples become 96 frames.

🧮 The tool is the 1-D convolution from Chapter 4, now sliding along *samples* rather
than spectrogram frames. Two settings matter here:

- **stride 4**: the filter moves four samples at a time, so the output is four times
  shorter. With kernel size 8 each output still sees a little of its neighbours, so no
  sample falls between the cracks.
- **dilation**: a kernel of size 3 with dilation *d* looks at `x[t − d]`, `x[t]`,
  `x[t + d]`, with gaps between the taps. It sees further for the same cost.

Before each shrink, two **residual units** look around and refine what they see:

```swift
// ResUnit: x + (a small network applied to x)
func callAsFunction(_ x: MLXArray) -> MLXArray { x + mix(elu(wide(elu(x)))) }
```

`wide` is the dilated convolution (dilation 1 in the first unit, 3 in the second) and
`mix` a kernel-1 convolution that recombines channels. The `x +` is a **shortcut**:
each unit only has to learn a *correction* to its input, and gradients can flow
straight through a deep stack: the residual connections of Part 3's Transformer. The activation is **ELU**, which is ReLU for positive inputs and a smooth
curve towards −1 for negative ones; audio is signed, and smooth activations tend to give
smoother waveforms.

Each stage quarters the length while it doubles the channels: positions per second go
8000 → 2000 → 500 → 125, and each position describes more. A last convolution then
brings 256 channels down to the 64-number latent:

| Step | Output shape | Numbers per second |
|---|---|---|
| audio | `[B, 6144]` | 8000 |
| Conv1d 1 → 32, k = 7 | `[B, 6144, 32]` | 256 000 |
| stage 1: 2 res units, Conv1d 32 → 64, k = 8, stride 4 | `[B, 1536, 64]` | 128 000 |
| stage 2: 2 res units, Conv1d 64 → 128, k = 8, stride 4 | `[B, 384, 128]` | 64 000 |
| stage 3: 2 res units, Conv1d 128 → 256, k = 8, stride 4 | `[B, 96, 256]` | 32 000 |
| Conv1d 256 → 64, k = 3 | `[B, 96, 64]` | **8000** |

The latents still carry 8000 real numbers a second, as many as the audio. The encoder
has not compressed anything yet; it has *rearranged* the sound into a form where
compressing is easy. The next step does the squeezing.

### 5.2 Vector quantization: rounding to a codebook

🎯 Chapter 1 quantized single samples: round each one to the nearest of 65 536 levels.
**Vector quantization** does the same to whole vectors. A **codebook** is a table of
256 vectors (its **entries**); each latent is replaced by the entry closest to it, and
we write down only the entry's **index**, an integer from 0 to 255: one byte, one
**token**.

🧮 "Closest" means the smallest squared distance, which expands into three terms:

  |r − w|² = |r|² − 2 r·w + |w|²

The middle term for *every* pair of latent and entry is a single matrix product, so the
whole search is one matmul on the GPU:

```swift
static func nearest(_ r: MLXArray, _ w: MLXArray) -> MLXArray {
    let d = (r * r).sum(axis: 1, keepDims: true) - 2 * matmul(r, w.transposed())
        + (w * w).sum(axis: 1).expandedDimensions(axis: 0)
    return d.argMin(axis: 1)
}
```

For 32 clips × 96 frames that is a `[3072, 256]` table of distances, and `argMin` picks
the closest entry in every row.

The codebook is *learned*. Its entries start random and move during training towards
the places where latents actually fall (Chapter 6 shows how). The encoder learns at the
same time to put latents where entries are. After training, the 256 entries are a
vocabulary of 8-millisecond sound shapes.

### 5.3 Residual VQ: four books, each fixing the last one's error

One codebook of 256 entries is a coarse vocabulary: every 8 ms of every digit has to be
one of 256 sounds. We could use a bigger book, but 65 536 entries would be slow to
search and most of them would hardly ever be used. **Residual vector quantization**
(RVQ) gets the precision of a huge book from several small ones:

![Residual vector quantization: each book quantizes what the previous books missed](diagrams/rvq.svg)

- book 1 picks the entry nearest to the latent *z*;
- book 2 picks the entry nearest to what book 1 **missed**, the residual *z* − *e*₁;
- book 3 the entry nearest to *z* − *e*₁ − *e*₂, and book 4 the next residual.

The quantized latent is the sum *e*₁ + *e*₂ + *e*₃ + *e*₄, and each book makes it closer
to *z*. Four books of 256 can describe 256⁴ ≈ 4 billion different vectors per frame,
while each search is over just 256 entries.

```swift
for q in 0..<useBooks {
    let w = books[q].weight
    let index = Codec.nearest(stopGradient(residual), stopGradient(w))
    let chosen = w.take(index, axis: 0)
    …
    total = total + chosen
    residual = residual - stopGradient(chosen)
    codes.append(index)
}
```

(The lines left out are the training losses of Chapter 6.) RVQ has a property we will
use in Chapter 7: the books are ordered from coarse to fine, so a decoder can **stop
after any number of books**. One book gives a rough sketch of the sound; each further
book adds detail. Fewer books, fewer bits, rougher sound.

### 5.4 The decoder: growing time back

The decoder mirrors the encoder. A kernel-7 convolution lifts the 64-number latent to 256
channels; then three stages each grow time by 4 and halve the channels, and a last
convolution brings 32 channels down to 1:

```swift
// DecoderStage: grow time 4×, halve the channels, then two residual units
func callAsFunction(_ x: MLXArray) -> MLXArray { far(near(up(elu(x)))) }
```

`up` is a **transposed convolution**, informally "a convolution run backwards". A normal
convolution with stride 4 reads 8 inputs and writes 1 output, then moves 4 inputs on. A
transposed one reads 1 input and *writes* 8 outputs, weighted by its kernel, then moves
4 outputs on; where the writes of neighbouring inputs overlap, they add up. So each
latent paints a short stroke, every point of that stroke paints a stroke four times
finer, and so on until there is one number per sample.

The very last operation is `tanh`, which squashes any number into (−1, 1), the range of
real audio. The decoder cannot produce a sample that would clip.

### 5.5 Bits per second

Each code is one of 256 values: 8 bits. Four codes per frame, 125 frames a second:

| | Numbers per second | Bits per second | Smaller than the audio |
|---|---|---|---|
| audio, 16-bit at 8 kHz | 8000 samples | 128 000 | 1× |
| codec, 4 books | 500 tokens | 4000 | 32× |
| codec, 1 book | 125 tokens | 1000 | 128× |

For the GPT of Chapter 8 the important column is the first: a 0.77-second digit becomes
96 × 4 = **384 tokens** instead of 6144 samples, and each token is a choice among 256,
exactly the kind of thing a GPT predicts well.

> 💡 For comparison, a phone call (the G.711 standard) uses 64 000 bits a second for the
> same 8 kHz audio, and the Opus codec makes speech sound fine at 6000 to 12 000.
> Real neural codecs work at 24 kHz and still get by with about 1000 to 6000 bits a second.
> Our 4000 bits a second for 8 kHz audio is not impressive as compression; it is a
> vocabulary for a language model, and it is small enough to train in minutes.

Where the 1 264 833 parameters live:

| Part | Parameters |
|---|---|
| encoder: input conv, 3 stages, output conv | 566 912 |
| codebooks: 4 × 256 × 64 | 65 536 |
| decoder: input conv, 3 stages, output conv | 632 385 |
| | **1 264 833** |

That is 15 times the judge and about one and a half times Part 3's MiniGPT (814 848). Most of it sits in the
deepest stages, where channels are widest: a convolution from *c* to *c* channels costs
*c*² weights per tap.

💻 All of it is `VoiceML/Codec.swift`: `encode` (audio → latents), `quantize` (latents →
quantized latents, VQ loss and codes), `decode` (latents → audio), and
`decodeCodes`, which turns tokens straight into sound and is what the GPT will use.

✅ *Check:* the encoder's output has as many numbers per second as the audio. Where
does the compression actually happen, and why can a decoder stop after two books?
(In the quantizer: each 64-number latent is replaced by four bytes. RVQ orders the books
from coarse to fine, each one correcting what the previous ones missed, so the sum of
the first two entries is already an approximation of the latent, just a rougher one.)

---

## Chapter 6 — Teaching the codec to listen

🎯 Training the codec means answering one question millions of times: *does the decoded
sound match the original?* This chapter is about asking that question well, about
getting gradients through a step that rounds, and about the ways this kind of training
falls over and how to keep it standing.

![How the codec learns: the forward path, the gradient skipping the quantizer, and the loss](diagrams/codec-training.svg)

### 6.1 What "sounds the same" means

The obvious loss compares the two waveforms sample by sample. For sound it is the wrong
question. Shift a wave by half a cycle and every sample is wrong, yet it sounds the same: our
ears are largely deaf to phase, which is why Chapter 2 could throw it away with
`re² + im²`. A codec trained on samples alone spends its effort on phase details nobody
hears and ends up muffled.

So the main loss compares **spectrograms**, and it does so in three ways at once.

**At three frame sizes**: 128, 256 and 512 samples (16, 32 and 64 ms), each with a hop
of a quarter frame. Chapter 2 traded time for frequency: short frames see *when*
precisely and *which pitch* vaguely, long frames the other way round. A *t* must click
at the right moment, a vowel's harmonics must sit at the right frequencies, and no single
frame size checks both. This is a **multi-resolution** spectral loss.

**Two distances at each size**, between the decoded magnitudes |*Y*| and the original
|*X*|:

- **spectral convergence**, ‖ |*Y*| − |*X*| ‖ / ‖ |*X*| ‖: the error relative to the
  original's size. It is dominated by the loudest bins, so it asks *are the loud parts
  right?*
- **log magnitude**, the mean of | log |*Y*| − log |*X*| |. A logarithm treats "twice as
  loud" the same in every bin, so it asks *are the quiet parts right too?* That is where
  the hiss of *s* and *f* lives.

**One more at the judge's resolution**: the distance between log-mel spectrograms with
the same 0.01 floor as Chapter 3. The codec is graded the way it will later be judged.

Last, a small **waveform** term, 0.1 × mean |*y* − *x*|, keeps the output from drifting
in ways spectrograms cannot see, such as a slow constant offset.

💻 `SpectralLoss` in `VoiceML/CodecTraining.swift`, using the `GPUSpectrum` of
Chapter 4:

```swift
for s in spectra {   // n = 128, 256, 512
    let py = s.power(y) + 1e-4
    let px = s.power(x) + 1e-4
    let my = sqrt(py), mx = sqrt(px)
    let convergence = sqrt(((my - mx) ** 2).sum() + 1e-7) / sqrt((mx ** 2).sum())
    let logMagnitude = 0.5 * abs(log(py) - log(px)).mean()   // ½ log p = log |X|
    total = total + convergence + logMagnitude
}
```

The `+ 1e-4` matters a great deal; section 6.4 tells why.

> 💡 Real codecs add one more judge: a **discriminator**, a second network trained to
> tell real recordings from decoded ones, which the codec then learns to fool (a GAN).
> It buys crispness, at the price of training two networks that fight each other. We
> leave it out on purpose. Chapter 7 shows what spectral losses alone achieve, and where
> they fall short.

### 6.2 Gradients through a rounding step

🎯 Training needs the gradient of the loss with respect to every weight, the encoder's
included. But between the encoder and the decoder sits the quantizer, and "pick the
nearest entry" is a jump: move a latent a little and the choice either stays the same
(gradient zero) or switches to another entry (no gradient at all). The chain rule stops
there.

The standard fix is a cheerful cheat, the **straight-through estimator**: on the way
forward use the quantized latent, on the way back pretend the quantizer was not there
and hand the decoder's gradient straight to the encoder. In MLX it is one line:

```swift
let straightThrough = flat + stopGradient(total - flat)
```

Forward, `flat + (total − flat)` is just `total`, the sum of the chosen entries.
Backward, `stopGradient` hides the bracket, so the expression looks like `flat`, the
encoder's output, and its gradient passes through unchanged. It is not the true
gradient (there is none); it is a useful direction, and it works because the chosen
entry is close to the latent, so "how should the quantized latent move" is a fair guess
for "how should the latent move".

That leaves the codebooks themselves, which the straight-through path skips. Two extra
losses pull the chosen entry and the encoder's output towards each other, each blocked
in one direction by `stopGradient`:

```swift
vqLoss = vqLoss + ((stopGradient(residual) - chosen) ** 2).mean()   // codebook loss
    + 0.25 * ((residual - stopGradient(chosen)) ** 2).mean()        // commitment loss
```

- the **codebook loss** moves each chosen entry towards the residual it was picked for:
  entries drift to where the data is;
- the **commitment loss** moves the encoder's output towards its chosen entry, gently
  (× 0.25), so the encoder does not wander away from the vocabulary but still leads.

### 6.3 Dead codes

A codebook entry that is never chosen gets no codebook loss, so it never moves, so it is
never chosen. It is **dead**: a wasted value of the 256, and one less word in the
vocabulary. Random initial entries are mostly far from where the latents end up:
after the first 20 steps of training, book 1 has used only 32 of its 256 entries.

The fix is blunt. Count how often each entry was chosen; every 100 steps, take every
entry used fewer than twice and move it onto a randomly chosen recent latent (for book 1)
or residual (for books 2–4), plus a little noise. It then starts where real data lives
and has a fair chance of being picked:

```swift
let dead = (0..<bookSize).filter { usage[q][$0] < 2 }
…
let pick = MLXRandom.randInt(0 ..< residual.dim(0), [dead.count])
let fresh = residual.take(pick, axis: 0) + MLXRandom.normal([dead.count, codeDim]) * 0.01
```

The restarts stop after three quarters of training, so the codebooks can settle before
the end.

### 6.4 Keeping it stable: a NaN story

The first full training run of the prototype behind this chapter went well for 750 steps.
At step 1000 the log said:

```
codec step  1000  spectral nan  vq nan  lr 9.6e-04  (159s)  judge on test reconstructions 10.0%
```

**NaN**, "not a number", is what floating point produces for things like 0/0 or ∞ − ∞.
Once one weight is NaN, every number it touches becomes NaN, and a step later the whole
network is. The judge's 10% is chance: the codec was producing nothing.

The likely culprit was the loss. In a silent bin the power *p* is nearly 0, and that is where
square roots and logarithms are steep: d√*p*/d*p* = 1 / (2√*p*) and d log *p* / d*p* = 1/*p*
both grow without limit as *p* → 0. A batch with a few perfectly silent bins can produce
a gradient so large that one update throws the weights into overflow. Four changes, all
in the code of this chapter, made training stable:

1. **A floor on the power** before `sqrt` and `log`: `power + 1e-4`. The slopes can no
   longer exceed 1/(2·0.01) = 50 and 10⁴. Anything quieter than the floor, about 90 dB
   below the loudest bins of a word, now counts as the same silence, which the ear
   agrees with.
2. **Gradient clipping**: if all gradients together, as one long vector, are longer than
   1, shrink them to length 1. One unlucky batch can no longer throw the model far.
3. **A gentler learning rate**: 5 × 10⁻⁴ instead of 10⁻³, reached through a 300-step
   **warm-up** and then lowered along a cosine to 5% of the peak by the end. Fresh
   codebooks are fragile early on; small steps at the end polish.
4. **A guard**: if the loss is ever not a finite number, stop and say so, rather than
   train on NaN for half an hour.

```swift
let (grads, gradNorm) = clipGradNorm(gradients: rawGrads, maxNorm: 1.0)
optimizer.update(model: codec, gradients: grads)
…
guard reconstruction.isFinite else { … return nil }
```

We changed all four at once, so we cannot say which one alone would have been enough;
together they have not failed since.

> ⚠️ **NaN is quiet.** Training does not crash; it keeps running and keeps printing,
> just "nan" instead of numbers, and the time is lost. If a loss can go NaN, check for
> it every step.

### 6.5 Running it

`./run.sh codec` trains the codec (it first trains the judge if there is none), saves it
to `out/codec.safetensors` and reuses it next time; `--retrain` forces a new run. Each
step is a batch of 32 random training clips, each at a random gain between 0.6 and 1.
8000 steps take about 21 minutes:

```
training the codec: 1264833 parameters, 8000 steps of 32 clips
(about 21 minutes on an M-series Mac; the judge listens every 1000 steps)
  codes in use per book: 32/256  73/256  112/256  150/256
  step   250   reconstruction 5.524   vq 3.279   lr 4.2e-04   (44 s)
  step   500   reconstruction 4.155   vq 0.284   lr 5.0e-04   (87 s)
  codes in use per book: 256/256  254/256  252/256  254/256
  step  1000   reconstruction 3.550   vq 0.376   lr 4.8e-04   (174 s)   judge 32.3%
  step  2000   reconstruction 3.052   vq 0.617   lr 4.3e-04   (343 s)   judge 42.7%
  step  3000   reconstruction 2.819   vq 0.625   lr 3.5e-04   (504 s)   judge 66.0%
  step  4000   reconstruction 2.670   vq 0.727   lr 2.6e-04   (659 s)   judge 79.7%
  step  5000   reconstruction 2.477   vq 0.835   lr 1.7e-04   (810 s)   judge 91.3%
  step  6000   reconstruction 2.308   vq 0.863   lr 9.5e-05   (962 s)   judge 93.3%
  step  7000   reconstruction 2.231   vq 0.902   lr 4.3e-05   (1120 s)   judge 94.3%
  step  8000   reconstruction 2.199   vq 0.908   lr 2.5e-05   (1277 s)   judge 95.7%
```

(The program prints a line every 250 steps; this is every 1000th.) Things to notice:

- **The dead-code restarts work.** At step 20 the four books use 32, 73, 112 and 150
  of their entries; by step 1000 nearly all 256, and from step 3000 all of them.
- **The reconstruction loss falls from 5.5 to 2.2**, though not smoothly: between
  logs it sometimes rises a little (3.55 → 3.57 around step 1250), because every batch
  is a different random 32 clips.
- **The VQ loss rises** after the first few hundred steps. It is the squared distance
  between latents and their chosen entries, and as the encoder learns to say more it
  spreads its latents out, so the distances grow with them. The VQ loss is a pull that
  keeps the two together, not a score. Watch the reconstruction and the judge.
- **The judge is the number that matters**, and it moves late: 43% at step 2000, then
  80%, 91%, 93%, 94%, 96%. The spectral loss had been improving all along, but the judge
  climbs fastest while the loss goes from about 3.0 down to 2.5.

Your numbers will differ a little: the random generator is seeded, but the GPU does not
promise bit-identical results from run to run.

> ⚠️ **Half the steps is not half the result.** A first version of this chapter trained
> for 4000 steps. That run ended with the judge at **74.0%**, while the 8000-step run had
> already reached 79.7% by its step 4000 and then kept going to 95.7%. The cause is the
> cosine schedule: it always ends near zero, so a run of 4000 steps spends its second
> half on small steps and learns less in total, even over the same 4000 steps. And
> because the judge's score is steep in the loss (2.65 → 74%, 2.20 → 96%), a modest
> difference in loss becomes a large one in intelligibility. `./run.sh codec --steps 4000`
> reproduces the shorter run in about eleven minutes, if you want to hear the difference.

---

## Chapter 7 — What the tokens keep

🎯 A codec makes two promises: the tokens are small, and the sound that comes back is
still the sound that went in. Chapter 5 settled the first. This chapter tests the
second, with the judge from Chapter 4, with numbers about the codebooks, and with your
ears.

### 7.1 What each codebook buys

After training, `./run.sh codec` decodes the 300 test recordings, which the codec never
saw, using only the first 1, 2, 3 or all 4 books, and lets the judge listen:

```
the codec on the 300 test clips (the judge hears the originals at 99.0%):

  books   bits per second   smaller than 16-bit audio   judge hears the digit   log-mel distance
  raw     128000            1×
  1       1000              128×                         51.3%                  0.67
  2       2000              64×                          82.3%                  0.44
  3       3000              43×                          94.3%                  0.35
  4       4000              32×                          95.7%                  0.32
```

The **log-mel distance** is the mean absolute difference between the log-mel
spectrograms of the original and the decoded clip, in natural-log units: 0.69 would
mean "off by a factor of two" in every band, on average.

Each book is 1000 bits a second, but they are not worth the same:

- **Book 1 alone** keeps the digit recognisable half the time. It carries the coarse
  shape of each 8 ms: how loud, voiced or hissed, where the lowest harmonics are.
- **Book 2** adds the most: +31 points. **Book 3** adds another 12.
- **Book 4** adds only 1.4 points. By then the judge hears almost everything it can; the
  last book still brings the spectrogram closer (0.35 → 0.32), which is detail of the
  voice rather than of the digit.

That is the coarse-to-fine order of RVQ from Chapter 5, now measured. With 4 books the
judge hears the right digit in 287 of 300 clips, against 297 of 300 for the originals:
the codec costs about ten recordings in three hundred.

### 7.2 Are the books used well?

A book of 256 entries can carry 8 bits per frame, but only if its entries are used
evenly. If one entry were picked half the time, the choice would be far more
predictable, and a predictable choice carries less information. **Entropy** measures
how much a choice really carries, in bits:

  H = − Σ p(k) · log₂ p(k)

where p(k) is how often entry *k* is chosen. It is 8.0 when all 256 entries are equally
likely and 0 when the same entry is always chosen.

```
codebook use on the test clips (entropy: 8.0 bits = every entry equally often):
  book 1   256 of 256 entries used   entropy 5.4 bits
  book 2   256 of 256 entries used   entropy 5.5 bits
  book 3   256 of 256 entries used   entropy 5.1 bits
  book 4   255 of 256 entries used   entropy 5.0 bits
```

Every entry is used (thanks to the restarts), but not evenly: about 5.3 bits of the 8.
That is what a uniform choice among 2⁵·³ ≈ 40 entries would carry. Part of the reason
is in the data: a fitted clip is often padded with silence, every silent frame looks
the same, and so the same few entries are chosen again and again (you will see this in
the next section). Added up, the four books carry at most about 21 bits a frame, some 2600 bits a
second of real information in a 4000-bit stream (at most, because the books are not
independent of each other).

For the GPT of Chapter 8 that is good news. Uneven tokens are partly *predictable*
tokens, and predicting is all a GPT does.

### 7.3 Listen

The numbers say the digits survive. What they do not say is how the result *sounds*.
`./run.sh codec` writes one test clip of every digit to `out/codec/`: the original, and
the decoded versions with 1 to 4 books. Play them in order:

```bash
cd out/codec && for f in 7_*; do echo $f; afplay $f; done
```

To push any recording through the codec, `roundtrip` shows its tokens and the judge's
verdict on each version:

```
$ ./run.sh roundtrip data/fsdd/recordings/7_george_0.wav
7_george_0.wav: 0.64 s → fitted to 6144 samples → 96 frames × 4 books = 384 tokens

the first 12 frames (8 ms each), one column per book:
  frame  0    42 130 210 132
  frame  1   149 130 210 132
  frame  2   149  37 210 132
  frame  3   149  37 210 132
  frame  4   149  37 210 132
  frame  5   149 130 210 132
  frame  6   149 130 246 217
  frame  7    54 130 210 132
  frame  8    32 253 128 132
  frame  9   111 190  46  83
  frame 10    16 190   0  81
  frame 11   160 190 246 149
  …

  fitted original   → out/7_george_0.fitted.wav   judge: 7 (100%)
  1 book  1000 b/s → out/7_george_0.codec1.wav   judge: 7 (100%)
  2 books 2000 b/s → out/7_george_0.codec2.wav   judge: 7 (100%)
  3 books 3000 b/s → out/7_george_0.codec3.wav   judge: 7 (100%)
  4 books 4000 b/s → out/7_george_0.codec4.wav   judge: 7 (100%)
```

Each row is 8 ms of sound, and each column one book: four bytes that the decoder turns
back into 64 samples. This is what the GPT of Chapter 8 will read and write, 96 rows per
digit.

The first rows are silence. The recording is 0.64 s long, so fitting it to 0.768 s put
64 ms of padding on each side: 8 frames. Silence has its own words, almost always the
same four (149 130 210 132), and from frame 8 on, where the *s* of "seven" begins, the
tokens start to change every frame. A clear "seven" like this one survives even a single
book; the clips that need all four are the mumbled and the quiet ones.

> 💡 Try `roundtrip` on `6_jackson_1.wav`, one of the judge's three mistakes from
> Chapter 4. The judge hears the fitted original as 7 (90%), but every decoded version,
> even the 1-book one, as 6 (98–100%). Whatever detail misled the judge, the codec did
> not keep it. A reminder that the judge's number measures the judge as well as the
> codec: a few of the 287 might be lucky, and a few of the 13 unlucky.

The spectrograms show what the judge's single number hides. The fitted original:

![Spectrogram of "seven" by george, fitted to 0.768 s](images/seven.fitted.png)

After a round trip with **1 book** (1000 bits a second):

![The same "seven" decoded from book 1 only](images/seven.codec1.png)

and with **all 4 books** (4000 bits a second):

![The same "seven" decoded from all four books](images/seven.codec4.png)

With one book the low harmonics of the two vowels survive, as bright stripes at the
bottom, but everything above about 1 kHz has turned into a grey haze: the formants that
tell an *e* from an *a* are mostly gone. Four books bring the formants back, the two
bright patches in the middle of each vowel. But look at the upper half: where the
original has crisp, evenly spaced harmonic stripes, the codec has rough blobs. The
energy is in the right place; the fine structure is not.

That is the typical sound of a codec trained on spectral losses alone: intelligible, a
little hoarse and buzzy, and it is the price of phase that Chapter 2 announced. The
losses of Chapter 6 compare magnitudes and never phase (only the small waveform term
sees it), so the decoder has to invent the phase of every harmonic itself. Where
neighbouring frames disagree about it, the harmonic does not continue as one clean
tone, and its stripe smears into a blob. A blob with the right total energy scores
almost as well as a crisp stripe, so the losses barely complain.

### 7.4 What a real codec does better

Our codec is the textbook skeleton of EnCodec, SoundStream and Mimi. Real ones differ
mainly in scale and in one ingredient:

- **a discriminator** (or several), trained to tell decoded audio from real audio. The
  codec learns to fool it, which removes exactly the muffled, smeared quality that
  spectral losses tolerate.
- **24 kHz or more** instead of 8 kHz, millions of hours of varied audio instead of 2700
  clips of six speakers, and days of training instead of minutes.
- **more books, used flexibly**: EnCodec trains with up to 32 and drops a random
  number of the later ones during training, so one model works at many bitrates.
- **fewer frames**: Mimi uses 12.5 frames a second instead of our 125, so a language
  model on top needs ten times fewer steps per second of speech, and it trains its first
  book to carry the *meaning* of speech rather than just its sound.

[Appendix C](#appendix-c--from-toy-to-real-systems) comes back to those systems. For us, the codec
has done its job: a spoken digit is now 384 tokens from a vocabulary of 256, and those
tokens still say the digit.

✅ *Check:* book 4 costs as many bits as book 1 but raises the judge's score by only 1.4
points. Why might a codec keep it anyway? (The judge measures only whether the *digit*
survives. Book 4 still brings the spectrogram closer to the original, 0.35 → 0.32, which
is detail of the voice: who is speaking and how it sounds. A listener, unlike the judge,
cares about that.)

---

## Chapter 8 — A GPT that writes sound

🎯 Part 3 built a GPT that reads characters and predicts the next one. Nothing inside
a Transformer knows what its tokens *mean*: they are rows of an embedding table,
nothing more. So the same machine can predict the next **codec token** instead. Write
384 of them, decode them with the codec of Chapter 5, and you hear speech.

This chapter turns the codec's output into sequences a GPT can learn and trains one.
Chapter 9 lets it speak.

### 8.1 A spoken digit as a sentence

![A spoken digit as a sentence of tokens: the label, then 96 frames of four codebook tokens](diagrams/token-sequence.svg)

The codec gives each clip a grid of codes, 96 frames × 4 books. A GPT reads a line, so
we read the grid frame by frame, and inside each frame book by book, coarse to fine.
In front of it all goes one **label token** that says which digit this is:

```
<digit 7>  f0·b1  f0·b2  f0·b3  f0·b4  f1·b1  f1·b2  …  f95·b4      1 + 96 × 4 = 385 tokens
```

The label is what lets us *ask* for a digit later: give the GPT `<digit 7>` and it
continues with the tokens of a seven. It is always given and never predicted.

**One vocabulary, five slices.** Code 17 of book 1 (a coarse sound shape) and code 17
of book 3 (a fine correction) have nothing in common, so they must not share a token.
Each book gets its own slice of one shared vocabulary of 1034 tokens:

| Tokens | Meaning |
|---|---|
| 0 … 255 | book 1, code *c* → token *c* |
| 256 … 511 | book 2, code *c* → token 256 + *c* |
| 512 … 767 | book 3, code *c* → token 512 + *c* |
| 768 … 1023 | book 4, code *c* → token 768 + *c* |
| 1024 … 1033 | the labels: digit *d* → token 1024 + *d* |

💻 In `VoiceML/TokenGPT.swift` the whole layout is three lines:

```swift
let offsets = MLXArray((0..<numBooks).map { Int32($0 * bookSize) })   // 0, 256, 512, 768
let shifted = (codes.asType(.int32) + offsets).reshaped([n, codesPerClip])
let labels = MLXArray(digits.map { Int32(labelBase + $0) }, [n, 1])
return concatenated([labels, shifted], axis: 1)
```

Adding `offsets` (shape `[4]`) to codes of shape `[N, 96, 4]` shifts every book into
its slice at once, by broadcasting; `reshaped` then reads the grid row by row, which is
frame by frame.

Compare with Part 3: there a training example was 64 characters cut from anywhere in a
text; here it is one whole clip, always from its label to its last token. Every
sequence has the same length, 385, so there is no cutting at all.

### 8.2 The same Transformer

The model is Part 3's MiniGPT, line for line: token and position embeddings, a stack of
blocks (causal self-attention and an MLP, each behind a LayerNorm and a residual
connection), a final LayerNorm and a linear head with one score per vocabulary entry.
Only the sizes changed:

| | MiniGPT (Part 3) | TokenGPT (here) |
|---|---|---|
| vocabulary | 60 characters | 1034 tokens |
| context (`blockSize`) | 64 | 384 |
| width (`nEmbd`) | 128 | 192 |
| heads | 4 | 6 |
| blocks | 4 | 4 |
| parameters | 814 848 | 2 247 552 |

The context has to hold a whole clip: to write the last token, the model may want to
look back at the label, 384 positions earlier.

Where the 2 247 552 parameters live:

| Part | Formula | Parameters |
|---|---|---|
| token embedding | 1034 × 192 | 198 528 |
| position embedding | 384 × 192 | 73 728 |
| 4 blocks | 4 × (attention 4 × 192² + MLP 2 × 192 × 768 + 768 + 192 + 2 LayerNorms 4 × 192) | 1 776 384 |
| final LayerNorm | 2 × 192 | 384 |
| head | 192 × 1034 | 198 528 |
| | | **2 247 552** |

### 8.3 Training, and when to stop

Training is next-token prediction, exactly as in Part 3. The input is the sequence
without its last token, the target the sequence without its first, so position *i*
learns to predict token *i* + 1, and the loss is the cross-entropy averaged over all
384 predictions:

```swift
func sequenceLoss(_ model: TokenGPT, _ input: MLXArray, _ target: MLXArray) -> MLXArray {
    crossEntropy(logits: model(input).reshaped([-1, model.config.vocab]),
                 targets: target.reshaped([-1]), reduction: .mean)
}
```

AdamW, learning rate 3 × 10⁻⁴ with a 200-step warm-up and a cosine, weight decay 0.1,
batches of 32 clips.

**Three sets, not two.** 2700 training clips sound like a lot, but they are 2700
*examples* for a model with 2.2 million parameters, and a GPT that sees the same clips
again and again starts to memorise them. To see when that happens we need clips the
GPT never trains on. So the training recordings are split once more:

| Set | Recordings | Used for |
|---|---|---|
| training | 2400 (indices 10–49 of every speaker and digit) | learning |
| validation | 300 (indices 5–9) | deciding when to stop |
| test | 300 (indices 0–4) | the final grade, once |

Why not use the test set to decide when to stop? Because then the test set would have
helped choose the model, and its score would no longer be an honest grade on unseen
data. The validation set takes that role, and the test set is touched once, at the end.

`./run.sh gpt` trains it (the codec must exist), checking the validation loss every
100 steps:

```
training the GPT: 2247552 parameters, up to 3000 steps of 32 clips
  step  100   train 4.304   validation 3.137   (12 s)  ← best so far
  step  200   train 2.836   validation 2.688   (24 s)  ← best so far
  step  300   train 2.624   validation 2.575   (36 s)  ← best so far
  step  500   train 2.445   validation 2.461   (60 s)  ← best so far
  step  700   train 2.334   validation 2.424   (83 s)  ← best so far
  step  800   train 2.290   validation 2.418   (94 s)  ← best so far
  step  900   train 2.273   validation 2.416   (105 s)  ← best so far
  step 1000   train 2.250   validation 2.423   (116 s)
  step 1100   train 2.188   validation 2.423   (127 s)
  step 1200   train 2.177   validation 2.436   (138 s)
  step 1300   train 2.113   validation 2.447   (149 s)
  step 1400   train 2.059   validation 2.458   (160 s)
  no improvement for 500 steps: stopping
kept the weights from step 900 (validation loss 2.416), stopped at step 1400
```

(Steps 400 and 600 are left out.) Up to step 900 both losses fall together. After that
the training loss keeps falling, 2.27 → 2.06, while the validation loss turns and rises:
the GPT is getting better at the clips it trains on and *worse* at clips it has not seen.
That is **overfitting**, the same divergence Part 3 showed for text in its Chapter 10,
and here it comes after about 12 passes over the data (900 steps × 32 clips ÷ 2400).
Part 3 left it to you to find the sweet spot (`--steps 300`); here the program finds it
itself, with two simple tools:

- **best checkpoint**: whenever the validation loss reaches a new low, remember the
  weights; at the end, put those back;
- **early stopping**: if the validation loss has not improved for 500 steps, stop. More
  training would only memorise more.

```swift
if validationLoss < best.loss {
    best = (step, validationLoss, model.parameters())
}
…
if step - best.step >= patience * every { break }
…
model.update(parameters: best.weights)
```

`model.parameters()` returns the arrays the model holds right now. MLX never changes an
array in place (the optimiser puts *new* arrays into the model), so keeping these
references keeps the checkpoint, with no copying.

The prototype behind this chapter trained for a fixed 4000 steps and ended with a
held-out loss of 2.92, far past its best of 2.43 at step 1000. The early-stopped model is
not only better but also about three times quicker to train: under three minutes.

**What a loss of 2.4 means.** On the 300 test clips the kept model scores 2.438. The
loss is −log of the probability given to the right token, so e^2.438 ≈ 11: on average
the GPT is as unsure as if it were choosing fairly among 11 tokens, out of the 256 its
book allows. That is far from certain, and it should be: many different next tokens
sound fine, and which one a speaker produces is partly chance.

✅ *Check:* why does the training loss keep falling after step 900 while the validation
loss rises, and why does the program keep the step-900 weights rather than the last
ones? (After step 900 the model improves mainly by memorising details of its 2400
training clips, which does not carry over to new clips. We want the model that is best on
clips it has not seen, which is exactly what the validation loss measures.)

---

## Chapter 9 — Listening to the GPT

🎯 A trained GPT is a machine for scoring next tokens. To make it speak we ask it for a
digit and let it write, one token at a time. Then we ask the judge which digit it hears,
and check that the GPT is not simply replaying clips it memorised.

### 9.1 Writing 384 tokens

![How the GPT speaks: score, keep the book whose turn it is, temperature, top-k, draw, append; 384 times](diagrams/speaking.svg)

We start each sequence with nothing but its label, then repeat 384 times:

1. run the model on the sequence so far and take the scores at the **last** position:
   they predict the next token;
2. keep only the 256 scores of the book whose turn it is (book 1, 2, 3, 4, 1, 2, …). The
   GPT has learnt this pattern and almost never puts weight on the wrong slice, but
   "almost" is not good enough: a book-3 token in a book-1 place would decode to garbage;
3. divide by the **temperature**: below 1 the favourites pull further ahead, above 1 the
   scores flatten out;
4. **top-k**: keep the 32 highest scores and rule out the rest, so we never draw from
   the long tail of unlikely tokens;
5. turn the scores into probabilities with softmax, draw one token, append it.

```swift
for i in 0..<codesPerClip {
    let book = i % numBooks
    let slice = (book * bookSize)..<((book + 1) * bookSize)
    let scores = model(seq)[0..., -1, slice] / temperature
    let kth = sorted(scores, axis: -1)[0..., (bookSize - topK) ..< (bookSize - topK + 1)]
    let allowed = which(scores .< kth, MLXArray(Float(-1e9)), scores)
    let next = MLXRandom.categorical(allowed).asType(.int32) + Int32(book * bookSize)
    seq = concatenated([seq, next.reshaped([n, 1])], axis: 1)
}
```

Temperature and top-k are the same tools as in Part 3. After the loop, subtracting the
book offsets gives back a `[N, 96, 4]` grid of codes, and `codec.decodeCodes` turns it
into sound.

`./run.sh speak 7` writes one "seven" in about a second; `./run.sh speak 2024` writes
four digits, and `--count 5` five versions of each. Every clip is new: the draws are
random.

> 💡 The loop runs the whole model on the whole sequence every time, 384 times, although
> only the last position is new. Real systems keep the attention keys and values of
> earlier positions (a **KV cache**) and compute just one new position per step. It makes
> generation many times faster and changes nothing in the result. We leave it out to
> keep the model exactly Part 3's; 100 clips at once take about 50 seconds.

### 9.2 Did it say the digit?

After training, `./run.sh gpt` asks for 10 clips of every digit at three temperatures
and lets the judge listen. As a yardstick, the first row is the 300 real test
recordings after a round trip through the codec, the best the GPT could hope for, since
it can only write codec tokens:

```
                         judge hears the digit asked for   same tokens as the nearest training clip
  real test clips         95.7%                            mean 0.47   most 0.78
  temperature 0.6         51.0%                            mean 0.56   most 0.74
  temperature 0.8         73.0%                            mean 0.51   most 0.71
  temperature 1.0         69.0%                            mean 0.43   most 0.70
```

At temperature 0.8 the judge hears the digit we asked for in **73 of 100** clips; chance
would be 10. A model with 2.2 million parameters, trained for under three minutes on 2400
recordings, has learnt to say ten words from nothing but token statistics. (The prototype behind this chapter got 79%. With 100 clips, one run to
another can easily differ by five points either way.)

Digit by digit, at temperature 0.8:

```
  0   3 of 10   also heard: 3 3 3 5 3 3 2
  1   10 of 10
  2   7 of 10   also heard: 3 3 7
  3   8 of 10   also heard: 4 5
  4   9 of 10   also heard: 0
  5   6 of 10   also heard: 9 0 9 0
  6   7 of 10   also heard: 8 8 8
  7   7 of 10   also heard: 6 8 6
  8   7 of 10   also heard: 3 6 6
  9   9 of 10   also heard: 7
```

"One" comes out every time. "Zero" is the weak spot: seven times out of ten the judge
hears something else, mostly "three" (both have a long *ee* sound). Listen for yourself in
`out/generated/`, where each file is named after the digit asked for and the one heard,
such as `0_2_heard3.wav`.

Here is one of the sevens, next to the codec's reconstruction of a real one:

![Spectrogram of a "seven" written by the GPT](images/seven.generated.png)

![Spectrogram of a real "seven" after the codec, for comparison](images/seven.codec4.png)

The GPT's seven has the right shape: a broadband hiss for the *s* (energy all the way up),
a short gap, then a voiced "-even". It is rougher than the real one, with no clear
harmonic stripes at all. The GPT makes the codec's blurriness worse: every one of its 384
draws is a little off, and the errors pile up.

### 9.3 The temperature surprise

You might expect a lower temperature to be safer: the GPT sticks to its favourites, so
surely it says the right digit more often? The table says the opposite. At 0.6 the judge
hears the asked-for digit in only half the clips.

Listening to the 0.6 clips shows why. They are not quieter or emptier than the others.
They are *generic*: asked for a zero, the GPT says something the judge hears as "two";
asked for a five, a seven or a nine, sometimes "one". The likely reason: at every step the most
likely next token is the one that fits *most* clips, and with a low temperature those
common choices win almost every draw. Step after step, the clip drifts towards the average of all digits,
and the label at the start loses its grip.

At 1.0 the opposite happens: the draws are bolder, and sometimes one bad token sends a
clip somewhere strange. Between the two, 0.8 is the best of the three, so it is the
default for `speak`. Try `./run.sh speak 0 --count 5 --temperature 0.6` and `… 1.2` to
hear both ends.

### 9.4 Is it just replaying the training set?

A GPT with 2.2 million parameters could, in principle, memorise many of its 2400
training clips, and then "speaking" would be playback. So for every generated clip we
find the training clip it agrees with most, position by position: the share of the 384
positions where the two have exactly the same token.

```swift
// [10, 1, 384] == [1, 2400, 384] → [10, 2400, 384] → share per pair → best per clip
let same = (expandedDimensions(part, axis: 1) .== expandedDimensions(reference, axis: 0))
result += same.asType(.float32).mean(axis: 2).max(axis: 1).asArray(Float.self)
```

What is a high score? Even unrelated recordings share a lot: silence is always the
same few tokens, and two "sevens" by the same speaker sound alike. So we measure real
recordings the GPT never saw, the 300 test clips, the same way. They agree with their
nearest training clip on **47%** of positions on average, and at most 78%.

The generated clips agree on 51% on average at temperature 0.8, and at most 71%: well
inside the range of real, new recordings, and below their maximum. A copied clip would
score close to 100%. The GPT recombines what it learnt rather than replaying it.

As you would expect, the score moves with the temperature: at 0.6 the GPT stays closer
to well-worn paths (56% on average), at 1.0 it wanders further (43%).

### 9.5 What we built

Starting from a list of 8000 numbers a second, Part 5 has built:

- the **features** (Chapters 1–3): spectrograms and log-mel, the way a recogniser hears;
- the **judge** (Chapter 4): a recogniser that grades everything else, 99.0% on real
  recordings;
- the **codec** (Chapters 5–7): 4000 bits a second of tokens that keep 95.7% of digits
  recognisable;
- the **GPT** (Chapters 8–9): Part 3's Transformer, unchanged but for its sizes, that
  writes those tokens and says the digit you ask for nearly three times out of four.

Real speaking systems are this pipeline, scaled up by many orders of magnitude and with
better parts: codecs with discriminators and semantic first books, GPTs with billions of
parameters, and labels that are whole sentences of text instead of one digit.
[Appendix C](#appendix-c--from-toy-to-real-systems) sketches how they get there.

✅ *Check:* why do we compare the generated clips' token overlap with that of real test
recordings, rather than judging the number on its own? (Overlap with the training set is
never zero, even for brand-new recordings: silence, common sounds and familiar voices
repeat. Only next to the overlap of genuinely new recordings does a number like 0.51 say
"new" rather than "copied".)

---

## What comes next

This is the end of Part 5 and of the course.
[Appendix C](#appendix-c--from-toy-to-real-systems) maps what we built onto real speech
systems: EnCodec, SoundStream and Mimi, discriminators, semantic tokens, and
text-to-speech models.

If you want to keep going with this code, each of these is a small step from what is
here:

- **Quantizer dropout** (Appendix C.3): train the codec with a random number of books
  per batch, then compare the 1-book row of Chapter 7's table.
- **The delay pattern** (Appendix C.5): lay the books out shifted, give the GPT four
  output heads, and write a clip in 99 steps instead of 384.
- **A KV cache** (Chapter 9.1): generation recomputes every earlier position at each
  step; keep their keys and values instead and time the difference.
- **Your own voice** (Chapter 1.5): record a digit, convert it, then try
  `./run.sh listen me.wav` and `./run.sh roundtrip me.wav`. Does the judge still hear
  you after the codec?

---

## Glossary

| Term | Meaning |
|---|---|
| **acoustic token** | a token that describes how something sounds: voice, room, detail; all of ours are acoustic |
| **AdamW** | the optimiser used throughout: a step size per weight from running averages of its gradients, plus weight decay |
| **aliasing** | a frequency above `sr / 2` showing up disguised as a lower one |
| **augmentation** | random, harmless changes to training examples (here gain and faint noise) |
| **autoregressive** | writing a sequence one token at a time, each conditioned on everything written so far |
| **batch** | a stack of same-shaped examples processed together |
| **best checkpoint** | the weights from the moment the validation loss was lowest, kept and restored at the end |
| **bin** | one output of the DFT; bin *k* measures *k* · `sr` / *n* Hz |
| **bitrate** | bits per second; 4 books × 8 bits × 125 frames = 4000 for our codec |
| **causal** | looking only at the past: a GPT's attention, and a streaming codec's convolutions |
| **channel** | one of the parallel streams of numbers a convolution reads or writes at every position |
| **codebook** | a learned table of vectors (here 256 of 64 numbers); a latent is replaced by its nearest entry |
| **codebook loss** | pulls each chosen codebook entry towards the latent it was chosen for |
| **codec** | an encoder and a decoder with a compact representation in between; ours is neural |
| **commitment loss** | pulls the encoder's output towards its chosen codebook entry (× 0.25) |
| **confusion matrix** | counts of (said, heard) pairs; everything off the diagonal is a mistake |
| **convolution (1-D)** | the same small filter applied at every position along time |
| **cosine schedule** | a learning rate that falls from its peak along half a cosine curve towards a small final value |
| **cross-entropy** | −log of the probability a model gave the right answer |
| **dead code** | a codebook entry that is (almost) never chosen, so it never learns; restarted from real latents |
| **delay pattern** | codebooks laid out shifted by one step each, so one model writes all books of a frame in parallel |
| **DFT** | Discrete Fourier Transform: correlating a frame with cosines and sines |
| **dilation** | gaps between a convolution's taps, so it sees further for the same cost |
| **discriminator** | in a GAN, a network trained to tell real recordings from generated ones |
| **early stopping** | ending training once the validation loss has not improved for a while |
| **ELU** | exponential linear unit: *x* for *x* > 0, a smooth curve towards −1 below |
| **embedding** | a learned vector per token (or per position), looked up from a table |
| **entropy** | the average number of bits a choice really carries; 8.0 for 256 equally likely codes |
| **epoch** | one pass over all training examples |
| **FFT** | a fast algorithm for the DFT, same result, O(*n* log *n*) |
| **formant** | a frequency region boosted by the shape of the throat and mouth |
| **frame** | a short slice of samples (here 256) analysed as one unit |
| **GAN** | generative adversarial network: a generator trained to fool a discriminator |
| **GPT** | a Transformer that only looks back, trained to predict the next token |
| **gradient clipping** | shrinking the gradient vector to a maximum length before each update |
| **harmonic** | a multiple of the pitch *f₀*; voiced sounds contain all of them |
| **hop** | how far the next frame starts after the previous one (here 64) |
| **judge** | our digit recogniser, used as an objective measure of intelligibility |
| **KV cache** | keeping earlier positions' attention keys and values so generation computes one new position per step |
| **label token** | the first token of a sequence, saying which digit to speak; given, never predicted |
| **latent** | the encoder's summary of a stretch of sound, here 64 numbers per 8 ms |
| **LayerNorm** | rescaling each position's vector to mean 0 and variance 1, then a learned scale and shift |
| **leakage** | energy smeared across bins by the hard edges of a frame |
| **learning rate** | how far each update moves the weights along the gradient |
| **log floor** | the constant added before the logarithm; it defines silence |
| **log-mel distance** | the mean absolute difference between two log-mel spectrograms |
| **logit** | a raw score per class; softmax turns the scores into probabilities |
| **mel** | a pitch scale on which equal steps sound equally far apart |
| **mel filterbank** | triangular filters, evenly spaced in mel, that pool DFT bins into bands |
| **multi-resolution spectral loss** | comparing spectrograms at several frame sizes, so both timing and pitch count |
| **NaN** | "not a number", the result of 0/0 or ∞ − ∞; it spreads to everything it touches |
| **non-autoregressive** | writing many tokens at once, in parallel, rather than one after another |
| **Nyquist limit** | the highest frequency a sample rate can describe, `sr / 2` |
| **overfitting** | getting better on the training examples while getting worse on new ones: memorising |
| **phase** | where in its cycle a wave starts; discarded by `re² + im²` |
| **quantization** | rounding each measurement to one of a fixed set of levels |
| **quantizer dropout** | training a codec with a random number of books per batch, so one model works at many bitrates |
| **ReLU** | rectified linear unit: max(0, *x*) |
| **residual unit** | *x* + (a small network applied to *x*): it learns a correction, and gradients pass straight through |
| **RVQ** | residual vector quantization: each codebook quantizes what the previous ones missed |
| **sample rate** | how many measurements are taken per second |
| **self-attention** | each position mixing in information from other positions, weighted by how well their keys match its query |
| **semantic token** | a token that follows what is said (the sounds of speech) more than the voice saying it |
| **softmax** | e^score for each class, divided by the sum, so the results add up to 1 |
| **source-filter model** | speech as a source (the buzz of the vocal cords, or breath noise) shaped by a filter (the throat and mouth) |
| **spectral convergence** | ‖ \|*Y*\| − \|*X*\| ‖ / ‖ \|*X*\| ‖: are the loud parts of the spectrum right? |
| **spectrogram** | power spectra of consecutive frames, side by side |
| **STFT** | short-time Fourier transform: the DFT of many overlapping frames |
| **straight-through estimator** | using the quantized value forward but passing gradients as if quantization were not there |
| **streaming** | processing sound as it arrives, with only a short delay; needs causal layers |
| **stride** | how many positions a convolution moves between outputs; 2 halves the length |
| **temperature** | dividing the scores before softmax: below 1 favourites win more often, above 1 draws get bolder |
| **token** | a small integer from a fixed vocabulary; here one codebook index, 0…255 |
| **top-k** | drawing only from the *k* highest-scoring tokens |
| **Transformer** | a stack of blocks, each self-attention then an MLP, with LayerNorms and residual connections |
| **transposed convolution** | a convolution run backwards: each input writes a kernel-shaped stroke of outputs; stride grows time |
| **validation set** | examples held back from training to decide when to stop; the test set stays untouched |
| **vector quantization** | replacing a vector by the nearest entry of a codebook and keeping only its index |
| **warm-up** | starting training with a small learning rate that grows over the first steps |
| **waveform** | the sound itself: the list of samples over time |
| **weight decay** | shrinking every weight slightly at each step, so large weights must earn their size |
| **window** | a smooth bump (here Hann) that fades a frame in and out |

---

## Appendix A — the VoiceDSP API

Everything in `Sources/VoiceDSP` is plain Swift with no dependencies.

| Call | Returns | Notes |
|---|---|---|
| `readWAV(url)` | `Audio` | 8/16/24/32-bit PCM or 32-bit float, any channels → mono |
| `writeWAV(audio, to: url)` | — | 16-bit mono PCM, clips to [−1, 1] |
| `synthesize(.chirp, seconds:, sampleRate:)` | `Audio` | also `.sine`, `.chord`, `.vowel` |
| `listDigitClips(in: folder)` | `[DigitClip]` | parses `<digit>_<speaker>_<index>.wav`; `.isTest` for indices 0–4 |
| `hannWindow(n)` | `[Float]` | periodic Hann window |
| `DFT(n:)` | tables `cosTable`, `sinTable` `[n, n/2+1]` | window folded in; `.power(frame)` |
| `powerSpectrogram(audio, n:, hop:)` | `Spectrogram` `[F, n/2+1]` | zero-pads clips shorter than one frame |
| `analysisSize(sampleRate:)` | `(n, hop)` | ≈ 32 ms frames, 75% overlap |
| `MelFilterbank(mels:, n:, sampleRate:)` | weights `[n/2+1, M]` | `.apply(spectrogram)` → `[F, M]` |
| `logMelSpectrogram(audio, mels: 40)` | `Spectrogram` `[F, M]` | `log(mel power + 0.01)` |
| `spectrogramImage(spec, range:, cellWidth:, cellHeight:)` | `RGBImage` | `.pngData()` to save |
| `spectrogramText(spec, range:)` | `String` | the terminal preview |
| `fitClip(samples, length: 6144, peak: 0.9)` | `[Float]` | loudest window or centred padding, then peak scaling |
| `loadDigitDataset(in: folder)` | `(train, test)` of `[LabelledClip]` | fitted clips, FSDD split |
| `runSelfTest()` | `[Check]` | the eight plain-Swift checks of Chapter 0 |

---

## Appendix B — the VoiceML API

`Sources/VoiceML` is built only on macOS, on top of MLX.

| Call | Returns | Notes |
|---|---|---|
| `GPUSpectrum(n:, hop:)` | `.frames(x)` `[B, F, n]`, `.power(x)` `[B, F, n/2+1]` | VoiceDSP's DFT tables on the GPU |
| `GPULogMel()` | callable: `[B, L]` → `[B, F, 40]` | same features as `logMelSpectrogram` |
| `stackClips(clips)` | `MLXArray` `[N, 6144]` | fitted clips as one array |
| `gpuFeatureMismatch(on: .cpu / .gpu)` | `Float` | the `selftest --gpu` check |
| `Judge()` | callable: `[B, 6144]` → logits `[B, 10]` | 81 962 parameters |
| `trainJudge(train:, test:, epochs: 25)` | `Judge` | AdamW, batches of 64, gain + noise augmentation |
| `judgeDigits(judge, audio)` / `judgeAccuracy(judge, audio, labels:)` | `[Int]` / `Double` | in chunks of 100 clips |
| `saveModel(model, to:)` / `loadModel(Judge(), from:)` | — / `Judge` | `.safetensors` files |
| `Codec()` | `.encode` `[B, L]` → `[B, L/64, 64]`, `.decode` back | 1 264 833 parameters; `codeDim` 64, `numBooks` 4, `bookSize` 256 |
| `codec.quantize(z, books: 4)` | `(quantized, vqLoss, codes)` | residual VQ with the straight-through estimator; codes `[B, T, books]` |
| `codec.decodeCodes(codes)` | audio `[B, 64·T]` | tokens straight to sound; fewer than 4 books is fine |
| `SpectralLoss()` | callable: `(y, x)` → scalar | 3 frame sizes + log-mel distance, power floored at 10⁻⁴ |
| `trainCodec(train:, test:, judge:, steps:)` | `Codec?` | nil if the loss stops being a number |
| `reconstruct(codec, audio, books: 4)` | `[N, L]` | encode → quantize → decode, 100 clips at a time |
| `encodeCodes(codec, audio)` | `[N, 96, 4]` | the tokens of many clips |
| `codecPlumbingCheck()` | `(passed, detail)` | the codec line of `selftest --gpu`: shapes, token range, tokens decode like latents |
| `TokenGPT()` | callable: tokens `[B, T]` → scores `[B, T, 1034]` | Part 3's GPT: 4 blocks, 6 heads, width 192; 2 247 552 parameters |
| `makeSequences(codes, digits:)` / `sequencesToCodes(tokens)` | `[N, 385]` / `[N, 96, 4]` | label + codes, each book in its own vocabulary slice, and back |
| `trainTokenGPT(train:, validation:, maxSteps: 3000)` | `GPTTrainingResult` | `.model` (best checkpoint), `.bestStep`, `.bestLoss`, `.stoppedAt` |
| `averageLoss(gpt, seqs)` | `Float` | next-token cross-entropy, 100 sequences at a time |
| `generateCodes(gpt, digits:, temperature: 0.8, topK: 32)` | codes `[N, 96, 4]` | one book's slice at a time; decode with `codec.decodeCodes` |
| `nearestOverlap(tokens, reference:)` | `[Float]` | per clip, the largest share of positions equal to one reference clip |
| `gptPlumbingCheck()` | `(passed, detail)` | the GPT line of `selftest --gpu`: sequences round-trip, generated codes in range |

---

## Appendix C — from toy to real systems

Everything Part 5 built has a full-size counterpart. This appendix follows the same
pipeline (codec, tokens, a language model on top) and names what changes at scale.
The numbers come from the papers listed at the end. Use them to get your bearings, not
as a benchmark: each system comes in several sizes and settings.

### C.1 The size of the gap

| | Part 5 | SoundStream (2021) | EnCodec (2022) | Mimi (2024) |
|---|---|---|---|---|
| sample rate | 8 kHz | 24 kHz | 24 kHz | 24 kHz |
| frames per second | 125 | 75 | 75 | 12.5 |
| books × entries | 4 × 256 | a variable number × 1024 | up to 32 × 1024 | 8 × 2048 |
| bits per second | 4000 | 3000 – 18 000 | 1500 – 24 000 | 1100 |
| trained with | spectral and waveform losses | + discriminators | + discriminators | + discriminators, + a semantic first book |
| streaming | no | yes | yes | yes |

The bitrates follow from Chapter 5's formula, frames × books × bits per token. EnCodec
at 6 kbit/s uses 8 books: 75 × 8 × 10 = 6000, since 1024 entries take 10 bits. Mimi's
1.1 kbit/s is 12.5 × 8 × 11, since 2048 entries take 11 bits.

"Streaming" means the codec can encode and decode as the sound arrives. Our
convolutions look a few samples into the future on both sides, which is fine for
clips that already exist but would add delay in a live conversation. Real codecs use
*causal* convolutions, which only look back, like a GPT's attention.

### C.2 The discriminator

Chapter 7 heard what spectral losses leave behind: digits survive, but the sound is
muffled and smeared. A spectral loss compares averages, and an average of several
plausible sounds is itself not a plausible sound.

Real codecs add a second network, the **discriminator**, trained at the same time as the
codec to tell real recordings from decoded ones. The codec gets an extra loss whenever
it is caught, so it learns to produce sound that *passes for* real, not merely sound
that is close on average. This is a GAN (generative adversarial network), the same
trick that HiFi-GAN used to make neural vocoders sound natural. Two details recur:

- **several discriminators, several resolutions.** SoundStream uses discriminators that
  look at the waveform and one that looks at the STFT. EnCodec uses a multi-scale STFT
  discriminator: the same network idea at several frame sizes, just like our
  multi-resolution spectral loss in Chapter 6.
- **feature matching.** Besides "real or not", the codec is pulled towards making the
  discriminator's *internal* features for decoded audio match those for the real
  recording. That is a learned spectral loss: the discriminator decides which
  differences matter.

EnCodec also adds a **loss balancer**. Instead of hand-tuning a weight for every loss,
as we did with 0.1 × waveform L1, it rescales each loss's gradient so that its weight
says what *share* of the update it gets, whatever its raw size.

✅ *Check:* what would our training loop need for a discriminator? (A second network,
its own optimiser, and alternating steps: one to teach the discriminator on real and
decoded clips, one to update the codec with the discriminator frozen.)

### C.3 One codec, many bitrates

Our codec was always trained with all 4 books. Chapter 7 decoded with fewer books, but
the decoder met that case only at test time. SoundStream introduced **quantizer
dropout**: during training, each batch uses a random number of books, so the decoder
learns to work with any prefix of them. One model then serves every bitrate from 3 to
18 kbit/s, with little loss against models trained for a single bitrate. EnCodec trains
the same way.

EnCodec goes one step further: a small Transformer reads the tokens and predicts the
next one, and an arithmetic coder spends fewer bits on tokens it predicted well. That
is Chapter 7's entropy turned into savings, and it is our GPT's job seen from another
side: a model that predicts tokens well is also a compressor.

### C.4 Semantic and acoustic tokens

Our tokens are **acoustic**: they describe the sound, and the judge needed two books to
recover most digits. A language model on acoustic tokens spends much of its effort on
the voice and the room rather than on what is said.

**AudioLM** (2022) splits the job between two kinds of tokens. *Semantic* tokens come
from w2v-BERT, a speech model trained without labels, clustered into a vocabulary; they
follow the sounds of the language more than the voice. *Acoustic* tokens come
from SoundStream. Generation runs in three stages: semantic tokens first (what is said),
then the first SoundStream books conditioned on them (the voice), then the remaining
books (the fine detail).

**Mimi** (2024), the codec behind the Moshi dialogue model, folds both into one codec.
Its first book is trained to match WavLM, another self-supervised speech model, so book
1 carries the content and books 2–8 carry the acoustic detail. "Semantic" here means
close to the sounds of speech, not to meaning in the dictionary sense. Mimi also runs
at 12.5 frames a second: a second of speech is 12.5 × 8 = 100 tokens, against our
125 × 4 = 500.

✅ *Check:* how many Mimi tokens would one of our 0.768-second clips take? (0.768 × 12.5
≈ 9.6 frames, so about 10 frames × 8 books = 80 tokens, against our 384.)

### C.5 Writing many books at once

Our GPT writes the books one after another, frame by frame: 4 tokens per frame, 384
steps for 96 frames. That **flattening** is exact but expensive: EnCodec's 32 books at 75
frames a second would be 2400 steps for every second of sound. Real systems use one of
three shortcuts.

- **First book, then the rest** (VALL-E, 2023). An autoregressive Transformer writes book
  1 token by token. A second, *non-autoregressive* model then fills in books 2–8 one
  whole book at a time, every frame at once, each conditioned on the books below it.
- **The delay pattern** (MusicGen, 2023). One Transformer predicts all 4 books at every
  step, but book *k* is shifted *k* − 1 steps later, so the token for book *k* of frame *t*
  is written one step after book *k* − 1 of the same frame. The number of steps is the
  number of frames plus 3.
- **A small model inside the big one** (Moshi, 2024). A large Transformer steps once
  per frame, 12.5 times a second, and a small one writes that frame's 8 books one by one.

✅ *Check:* how many steps would our 96 frames take with the delay pattern? (96 + 3 = 99
steps instead of 384; each step predicts up to 4 tokens with 4 output heads.)

### C.6 From a digit to a sentence

Our label token is a one-token prompt: "say a 7". A text-to-speech model replaces it
with the text itself, usually as phonemes. **VALL-E** adds a second prompt: the codec
tokens of a 3-second recording of some speaker. It then continues those tokens in the
same voice and room, for a speaker it never trained on. This is "zero-shot" voice
cloning, learned from 60 000 hours of speech, and it is also why such models raise
real concerns about impersonation.

**Moshi** goes from speaking to conversing. It models two streams of Mimi tokens at once,
its own voice and the user's, so it can listen while it talks, plus a stream of text
tokens for what it says. A longer tour of these systems, from cascades of separate
recognition, language and speech models to end-to-end speech-to-speech models, is in
[How Modern Voice-to-Voice AI Models Work](https://hackernoon.com/how-modern-voice-to-voice-ai-models-work).

The ladder from Part 5 to those systems has no hidden rung. A codec turns sound into
tokens, a Transformer that does not care what its tokens mean learns to continue them,
and a prompt says what to continue. The rest is scale, better losses and smarter ways
to lay the books out.

### C.7 Further reading

- A. van den Oord, O. Vinyals, K. Kavukcuoglu. *Neural Discrete Representation
  Learning* (VQ-VAE), 2017. [arXiv:1711.00937](https://arxiv.org/abs/1711.00937)
- J. Kong, J. Kim, J. Bae. *HiFi-GAN*, 2020. [arXiv:2010.05646](https://arxiv.org/abs/2010.05646)
- N. Zeghidour et al. *SoundStream: An End-to-End Neural Audio Codec*, 2021.
  [arXiv:2107.03312](https://arxiv.org/abs/2107.03312)
- A. Défossez et al. *High Fidelity Neural Audio Compression* (EnCodec), 2022.
  [arXiv:2210.13438](https://arxiv.org/abs/2210.13438)
- Z. Borsos et al. *AudioLM: a Language Modeling Approach to Audio Generation*, 2022.
  [arXiv:2209.03143](https://arxiv.org/abs/2209.03143)
- C. Wang et al. *Neural Codec Language Models are Zero-Shot Text to Speech
  Synthesizers* (VALL-E), 2023. [arXiv:2301.02111](https://arxiv.org/abs/2301.02111)
- J. Copet et al. *Simple and Controllable Music Generation* (MusicGen), 2023.
  [arXiv:2306.05284](https://arxiv.org/abs/2306.05284)
- A. Défossez et al. *Moshi: a speech-text foundation model for real-time dialogue*
  (Moshi and Mimi), 2024. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037)
