#!/bin/bash
# =============================================================================
#  run.sh — run the Voice program, building it first if needed.
#
#     ./run.sh selftest                     # check the DSP toolkit
#     ./run.sh synth chirp                  # make a test sound + spectrogram
#     ./run.sh spectrogram my_recording.wav # draw your own recording
#     ./run.sh dataset                      # look at the spoken-digit dataset
#     ./run.sh judge                        # train + grade the digit recogniser (Mac)
#     ./run.sh listen my_recording.wav      # which digit does it hear? (Mac)
#
#  Pictures and sounds go to ./out. See docs/TEXTBOOK.md, or ./examples.sh.
# =============================================================================
set -euo pipefail

# Arguments that name an existing file become absolute paths before we change
# directory, so `voice/run.sh spectrogram ~/rec.wav` works from anywhere.
ARGS=()
for arg in "$@"; do
    if [ -f "$arg" ]; then
        ARGS+=("$(cd "$(dirname "$arg")" && pwd)/$(basename "$arg")")
    else
        ARGS+=("$arg")
    fi
done

cd "$(dirname "${BASH_SOURCE[0]}")"

# First run: full setup (build, Metal shaders on a Mac, dataset). Later runs:
# a quiet incremental build, which is instant when nothing changed.
NEEDS_METAL=0
[ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] && [ ! -f ".build/release/mlx.metallib" ] && NEEDS_METAL=1
if [ ! -x ".build/release/Voice" ] || [ "$NEEDS_METAL" -eq 1 ]; then
    ./setup.sh
else
    swift build -c release >/dev/null 2>&1 || ./setup.sh
fi

exec ./.build/release/Voice ${ARGS[@]+"${ARGS[@]}"}
