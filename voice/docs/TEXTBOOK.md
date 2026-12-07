# Voice — Sound as Tokens

*A textbook companion to Part 5. Parts 1–4 taught a machine to continue text. This
part teaches it to speak: we turn recordings of spoken digits into a short sequence
of tokens, train a GPT on those tokens, and decode what it writes back into sound.
Everything is built from scratch in Swift, one chapter at a time.*

> 🚧 **Work in progress.** This edition covers **Chapters 0–4**: how sound is stored,
> how a spectrogram is computed, why the mel scale and the logarithm matter, and a
> small digit recogniser that will grade everything we generate. The codec and the
> token GPT follow in the next updates; see [What comes next](#what-comes-next).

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
- [What comes next](#what-comes-next)
- [Glossary](#glossary)
- [Appendix A — the VoiceDSP API](#appendix-a--the-voicedsp-api)
- [Appendix B — the VoiceML API](#appendix-b--the-voiceml-api)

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
eight anywhere; `--gpu` adds the last two on a Mac:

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
all 10 checks passed
```

By the end of Chapter 4 you will be able to explain every number in that output.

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
| `Sources/Voice/main.swift` | the command-line program: argument parsing and printing | — |
| `Sources/Voice/NeuralCommands.swift` | the `judge` and `listen` commands | 4 |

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

## What comes next

The next updates of this part build on these features, in this order:

| Chapter | What we build | What it shows |
|---|---|---|
| 5–7 | a **neural audio codec** with residual vector quantization | squeezing 8000 numbers a second into 4 kbit/s of tokens, and back |
| 8–9 | a **GPT over codec tokens** | the Transformer from Part 3, now writing speech one token at a time |

In the prototype behind this part, the judge heard the right digit in 95.7% of test
recordings after a round trip through the codec (98.7% for the originals), and the GPT
said the digit it was asked for 79% of the time.

---

## Glossary

| Term | Meaning |
|---|---|
| **aliasing** | a frequency above `sr / 2` showing up disguised as a lower one |
| **augmentation** | random, harmless changes to training examples (here gain and faint noise) |
| **batch** | a stack of same-shaped examples processed together |
| **bin** | one output of the DFT; bin *k* measures *k* · `sr` / *n* Hz |
| **confusion matrix** | counts of (said, heard) pairs; everything off the diagonal is a mistake |
| **convolution (1-D)** | the same small filter applied at every position along time |
| **cross-entropy** | −log of the probability a model gave the right answer |
| **DFT** | Discrete Fourier Transform: correlating a frame with cosines and sines |
| **epoch** | one pass over all training examples |
| **FFT** | a fast algorithm for the DFT, same result, O(*n* log *n*) |
| **formant** | a frequency region boosted by the shape of the throat and mouth |
| **frame** | a short slice of samples (here 256) analysed as one unit |
| **harmonic** | a multiple of the pitch *f₀*; voiced sounds contain all of them |
| **hop** | how far the next frame starts after the previous one (here 64) |
| **judge** | our digit recogniser, used as an objective measure of intelligibility |
| **leakage** | energy smeared across bins by the hard edges of a frame |
| **logit** | a raw score per class; softmax turns the scores into probabilities |
| **log floor** | the constant added before the logarithm; it defines silence |
| **mel** | a pitch scale on which equal steps sound equally far apart |
| **mel filterbank** | triangular filters, evenly spaced in mel, that pool DFT bins into bands |
| **Nyquist limit** | the highest frequency a sample rate can describe, `sr / 2` |
| **phase** | where in its cycle a wave starts; discarded by `re² + im²` |
| **quantization** | rounding each measurement to one of a fixed set of levels |
| **sample rate** | how many measurements are taken per second |
| **softmax** | e^score for each class, divided by the sum, so the results add up to 1 |
| **spectrogram** | power spectra of consecutive frames, side by side |
| **STFT** | short-time Fourier transform: the DFT of many overlapping frames |
| **stride** | how many positions a convolution moves between outputs; 2 halves the length |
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
