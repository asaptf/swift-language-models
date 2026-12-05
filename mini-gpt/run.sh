#!/bin/bash
# =============================================================================
#  run.sh — the one command to train + generate.
#
#  It guarantees the project is ready (installing dependencies and compiling the
#  Metal shaders the first time, via setup.sh) and then launches MiniGPT,
#  forwarding any arguments straight through. Examples:
#
#     ./run.sh                                   # built-in sample, default settings
#     ./run.sh mytext.txt --steps 1500           # train on your own file
#     ./run.sh --temperature 0.7 --top-k 20 --prompt "MENENIUS:"
#
#  See all flags in Config.swift, or read docs/TEXTBOOK.md.
# =============================================================================
set -euo pipefail

# Arguments that name an existing file are turned into absolute paths before we
# change directory, so `mini-gpt/run.sh mytext.txt` reads the file from where you
# ran the command, not from inside mini-gpt/. Everything else passes through as is.
ARGS=()
for arg in "$@"; do
    if [ -f "$arg" ]; then
        ARGS+=("$(cd "$(dirname "$arg")" && pwd)/$(basename "$arg")")
    else
        ARGS+=("$arg")
    fi
done

cd "$(dirname "${BASH_SOURCE[0]}")"

# Fast path when already set up: just do an incremental build (instant if
# nothing changed). If anything is missing or the quick build fails, fall back
# to the full, self-installing setup.
if [ ! -x ".build/release/MiniGPT" ] || [ ! -f ".build/release/mlx.metallib" ]; then
    ./setup.sh
else
    swift build -c release >/dev/null 2>&1 || ./setup.sh
fi

# Hand off to the built binary (the colocated mlx.metallib is found next to it).
exec ./.build/release/MiniGPT ${ARGS[@]+"${ARGS[@]}"}
