#!/bin/bash
# =============================================================================
#  run.sh — the one command to build + run NeuralChar.
#
#  It guarantees a release build exists (running setup.sh the first time, or if
#  an incremental build fails) and then launches the program, forwarding any
#  arguments straight through. Examples:
#
#     ./run.sh                                # built-in sample, all six stages
#     ./run.sh mytext.txt --steps 4000        # train on your own file, longer
#     ./run.sh --skip-mlp --epochs 40         # fast: autograd + bigram only
#     ./run.sh --temps 0.3,1.0,1.5            # compare sampling temperatures
#     ./run.sh --help                         # list every option
#
#  See all options in CLI.swift, or read docs/TEXTBOOK.md.
# =============================================================================
set -euo pipefail

# Arguments that name an existing file are turned into absolute paths before we
# change directory, so `neural-char/run.sh mytext.txt` reads the file from where you
# ran the command, not from inside neural-char/. Everything else passes through as is.
ARGS=()
for arg in "$@"; do
    if [ -f "$arg" ]; then
        ARGS+=("$(cd "$(dirname "$arg")" && pwd)/$(basename "$arg")")
    else
        ARGS+=("$arg")
    fi
done

cd "$(dirname "${BASH_SOURCE[0]}")"

# Fast path when already built: an incremental release build is near-instant if
# nothing changed. If the binary is missing or the quick build fails, fall back
# to the full, self-checking setup.
if [ ! -x ".build/release/NeuralChar" ]; then
    ./setup.sh
else
    swift build -c release >/dev/null 2>&1 || ./setup.sh
fi

# Hand off to the built binary, forwarding all arguments.
exec ./.build/release/NeuralChar ${ARGS[@]+"${ARGS[@]}"}
