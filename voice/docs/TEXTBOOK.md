# Voice — Sound as Tokens

*A textbook companion to Part 5. Parts 1–4 taught a machine to continue text. This
part teaches it to speak: we turn recordings of spoken digits into a short sequence
of tokens, train a GPT on those tokens, and decode what it writes back into sound.
Everything is built from scratch in Swift, one chapter at a time.*

> 🚧 **Work in progress.** This edition covers the foundations, **Chapters 0–3**:
> how sound is stored, how a spectrogram is computed and why the mel scale and the
> logarithm matter. The judge, the codec and the token GPT follow in the next
> updates; see [What comes next](#what-comes-next).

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
- [What comes next](#what-comes-next)
- [Glossary](#glossary)
- [Appendix A — the VoiceDSP API](#appendix-a--the-voicedsp-api)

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

---

## Chapter 0 — Setup — running the examples

You will get far more out of this guide if you **run things as you read**. From this
folder (`voice/`):

```bash
./run.sh selftest        # builds on first use, then checks the toolkit
./examples.sh            # a menu of guided examples, in textbook order
./run.sh synth chirp     # make a test sound and draw its spectrogram
./run.sh dataset         # statistics of the spoken-digit dataset
```

The first `./run.sh` runs `./setup.sh`, which builds the program and downloads the
**Free Spoken Digit Dataset** (about 25 MB) into `data/fsdd/`. If you only want the
test sounds, `./setup.sh --no-data` skips the download.

Everything the program writes (WAV files you can play, PNG pictures you can open) goes
into `out/`. On a Mac, `open out/chirp.png` and `afplay out/chirp.wav` let you look
and listen side by side.

> 💡 Chapters 0–3 are **pure Swift with no dependencies**. They run on macOS and on
> Linux alike. Only the neural chapters, from Chapter 4 on, will need an Apple-Silicon
> Mac for MLX, as Part 3 does.

The self-test is the quickest way to see that everything works. Each line is a fact
from this textbook, checked against the code:

```
✓ WAV round trip — 2000 samples, worst error 2.9e-05 (limit 4.6e-05)
✓ sine lands in the right bin — peak bin 32 (expected 32), power 1024.0 (expected 1024.0)
✓ two tones stay apart — strongest bins [16, 64] (expected [16, 64])
✓ mel filters tile the spectrum — largest gap from 1: 3.0e-08, empty filters: 0
✓ silence sits on the floor — 59×40 values, all -4.605 (expected -4.605)
✓ a chirp climbs — loudest band at 1/4, 1/2, 3/4 of the clip: 18, 26, 32
✓ PNG header — 88 bytes, 3×2
all 7 checks passed
```

By the end of Chapter 3 you will be able to predict every number in that output.

### Where the code lives

| File | What it holds | Chapter |
|---|---|---|
| `Sources/VoiceDSP/WAV.swift` | the `Audio` type, reading and writing `.wav` files | 1 |
| `Sources/VoiceDSP/Dataset.swift` | finding and splitting the spoken-digit recordings | 1 |
| `Sources/VoiceDSP/Synth.swift` | test sounds whose spectrum we know in advance | 2 |
| `Sources/VoiceDSP/Spectrum.swift` | the Hann window, the DFT tables, the spectrogram | 2 |
| `Sources/VoiceDSP/Mel.swift` | the mel scale, the filterbank, log-mel features | 3 |
| `Sources/VoiceDSP/Picture.swift` | drawing spectrograms (PNG and terminal text) | — |
| `Sources/VoiceDSP/SelfTest.swift` | the checks above | all |
| `Sources/Voice/main.swift` | the command-line program: argument parsing and printing | — |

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
> hundredths of a second, and in Chapter 5 the very same tables become two matrix
> multiplies on the GPU, inside a training loop that needs gradients.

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
> it scored 98.7%.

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

## What comes next

The next updates of this part build on these features, in this order:

| Chapter | What we build | What it shows |
|---|---|---|
| 4 | a small convolutional **digit recogniser** on log-mel features | an objective "listener" that we will use to grade every sound we generate |
| 5–7 | a **neural audio codec** with residual vector quantization | squeezing 8000 numbers a second into 4 kbit/s of tokens, and back |
| 8–9 | a **GPT over codec tokens** | the Transformer from Part 3, now writing speech one token at a time |

In the prototype behind this part, the recogniser hears 98.7% of real test recordings
correctly and 95.7% after a round trip through the codec, and the GPT says the digit
it is asked for 79% of the time.

---

## Glossary

| Term | Meaning |
|---|---|
| **aliasing** | a frequency above `sr / 2` showing up disguised as a lower one |
| **bin** | one output of the DFT; bin *k* measures *k* · `sr` / *n* Hz |
| **DFT** | Discrete Fourier Transform: correlating a frame with cosines and sines |
| **FFT** | a fast algorithm for the DFT, same result, O(*n* log *n*) |
| **formant** | a frequency region boosted by the shape of the throat and mouth |
| **frame** | a short slice of samples (here 256) analysed as one unit |
| **harmonic** | a multiple of the pitch *f₀*; voiced sounds contain all of them |
| **hop** | how far the next frame starts after the previous one (here 64) |
| **leakage** | energy smeared across bins by the hard edges of a frame |
| **log floor** | the constant added before the logarithm; it defines silence |
| **mel** | a pitch scale on which equal steps sound equally far apart |
| **mel filterbank** | triangular filters, evenly spaced in mel, that pool DFT bins into bands |
| **Nyquist limit** | the highest frequency a sample rate can describe, `sr / 2` |
| **phase** | where in its cycle a wave starts; discarded by `re² + im²` |
| **quantization** | rounding each measurement to one of a fixed set of levels |
| **sample rate** | how many measurements are taken per second |
| **spectrogram** | power spectra of consecutive frames, side by side |
| **STFT** | short-time Fourier transform: the DFT of many overlapping frames |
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
| `runSelfTest()` | `[Check]` | the seven checks of Chapter 0 |
