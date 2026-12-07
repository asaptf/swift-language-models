# Voice — sound as tokens

Part 5 of the course. Parts 1–4 teach a machine to continue text; this part teaches
it to speak. The finished part turns recordings of spoken digits into short sequences
of tokens with a small neural codec, trains a GPT on those tokens, and decodes what it
writes back into sound.

> 🚧 **In progress.** What is here today is the foundation: pure-Swift signal
> processing. Reading and writing WAV files, the short-time Fourier transform, the mel
> filterbank and log-mel features, spectrogram pictures, and the spoken-digit dataset.
> The digit recogniser, the codec and the token GPT come next.

Read **[docs/TEXTBOOK.md](docs/TEXTBOOK.md)**, Chapters 0–3, alongside the code.

## Quick start

```bash
./run.sh selftest             # build on first use, then check the toolkit
./examples.sh                 # guided examples, in textbook order
./run.sh synth chirp          # a test sound + its spectrogram, in ./out
./run.sh dataset              # statistics of the spoken-digit dataset
./run.sh spectrogram me.wav   # any WAV file of your own
```

The first run calls `./setup.sh`, which builds the program and downloads the dataset
(~25 MB). `./setup.sh --no-data` skips the download; `selftest` and `synth` do not
need it.

![Spectrogram of a spoken "seven"](docs/images/seven.png)

## Requirements

- A Swift 5.9+ toolchain. The current chapters are **pure Swift with no
  dependencies**, so they run on macOS and Linux.
- The neural chapters still to come will use MLX, like Part 3, and so will need an
  Apple-Silicon Mac.

## Layout

```
voice/
├── Sources/VoiceDSP/    ← the toolkit: WAV, Spectrum, Mel, Synth, Dataset, Picture, SelfTest
├── Sources/Voice/       ← the command-line program
├── docs/TEXTBOOK.md     ← the textbook for this part
├── setup.sh · run.sh · examples.sh
├── data/                ← the downloaded dataset (not in git)
└── out/                 ← WAV and PNG files the program writes (not in git)
```

## The dataset

The [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)
(FSDD): 3000 recordings of the digits 0–9 by six speakers, 8 kHz mono. It is licensed
**CC BY-SA 4.0** and is not part of this repository: `setup.sh` downloads a pinned
commit of it into `data/fsdd/`. The two spectrograms of recording `7_george_0` in
`docs/images/` are derived from FSDD and are shared under the same CC BY-SA 4.0
licence.
