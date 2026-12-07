# Voice — sound as tokens

Part 5 of the course. Parts 1–4 teach a machine to continue text; this part teaches
it to speak. The finished part turns recordings of spoken digits into short sequences
of tokens with a small neural codec, trains a GPT on those tokens, and decodes what it
writes back into sound.

> 🚧 **In progress.** What is here today: pure-Swift signal processing (WAV files,
> the short-time Fourier transform, mel filterbank and log-mel features, spectrogram
> pictures, the spoken-digit dataset), a small digit recogniser on MLX (the "judge"
> that grades everything we generate), a neural audio codec that turns each digit
> into 384 tokens and back, and a GPT that writes those tokens and says the digit you
> ask for. An appendix on real speech systems comes next.

Read **[docs/TEXTBOOK.md](docs/TEXTBOOK.md)**, Chapters 0–9, alongside the code.

## Quick start

```bash
./run.sh selftest             # build on first use, then check the toolkit
./examples.sh                 # guided examples, in textbook order
./run.sh synth chirp          # a test sound + its spectrogram, in ./out
./run.sh dataset              # statistics of the spoken-digit dataset
./run.sh spectrogram me.wav   # any WAV file of your own
./run.sh judge                # train + grade the digit recogniser: 99.0% (Mac)
./run.sh listen me.wav        # which digit does it hear? (Mac)
./run.sh codec                # train the codec (~21 min) + measure it: 95.7% at 4 kbit/s (Mac)
./run.sh roundtrip me.wav     # sound → tokens → sound, with 1–4 codebooks (Mac)
./run.sh gpt                  # train the GPT over codec tokens (~3 min) + grade it (Mac)
./run.sh speak 2024           # the GPT says digits; WAV files in ./out/speak (Mac)
```

The first run calls `./setup.sh`, which builds the program and downloads the dataset
(~25 MB). On a Mac it also compiles MLX and its Metal shaders, which takes a few
minutes once. `./setup.sh --no-data` skips the download; `selftest` and `synth` do not
need it.

![Spectrogram of a spoken "seven"](docs/images/seven.png)

## Requirements

- A Swift 5.9+ toolchain. Chapters 0–3 are **pure Swift with no dependencies**, so
  they run on macOS and Linux.
- The neural chapters (4 on) use MLX, like Part 3: an **Apple-Silicon Mac**, macOS 14+,
  Swift 6.0+ (Xcode 16+) with the Metal Toolchain (`setup.sh` installs the toolchain if it is missing).
  On Linux or an Intel Mac the package builds without MLX and the neural commands
  say so.

## Layout

```
voice/
├── Sources/VoiceDSP/    ← the toolkit: WAV, Spectrum, Mel, Clip, Synth, Dataset, Picture, SelfTest
├── Sources/VoiceML/     ← the neural parts on MLX (macOS only): GPU features, the judge, the codec, the GPT
├── Sources/Voice/       ← the command-line program
├── docs/TEXTBOOK.md     ← the textbook for this part
├── setup.sh · run.sh · examples.sh · prepare_metal.sh
├── data/                ← the downloaded dataset (not in git)
└── out/                 ← WAV, PNG and model files the program writes (not in git)
```

## The dataset

The [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)
(FSDD): 3000 recordings of the digits 0–9 by six speakers, 8 kHz mono. It is licensed
**CC BY-SA 4.0** and is not part of this repository: `setup.sh` downloads a pinned
commit of it into `data/fsdd/`. The six `seven.*` spectrograms in `docs/images/` (of recording `7_george_0`, and
one of a "seven" written by the models trained on FSDD) are derived from FSDD and are shared under the same CC BY-SA 4.0
licence.
