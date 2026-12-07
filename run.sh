#!/usr/bin/env bash
# =============================================================================
#  run.sh — one entry point for the whole "Swift language models from scratch"
#           textbook.
#
#  This repository is a five-part course. Each part is a self-contained project
#  that teaches the next step up the ladder of language modelling, from counting
#  letters by hand to retrieval-augmented generation:
#
#     1. ngram     — counting n-gram model        (one Swift script, no package)
#     2. neural    — pure-Swift autograd + neural char-LM   (no dependencies)
#     3. gpt        — a tiny GPT Transformer on MLX/Metal    (Apple Silicon)
#     4. rag        — retrieval-augmented generation over a corpus
#     5. voice      — sound as tokens: spectrograms, then a codec and a GPT
#
#  Each part already has its own way to run (see its README), but remembering
#  five different commands is a chore. This dispatcher gives you ONE command:
#
#       ./run.sh <part> [arguments...]
#
#  and forwards everything after <part> straight to that part. Examples:
#
#       ./run.sh ngram                       # n-gram on the built-in sample
#       ./run.sh ngram mytext.txt            # n-gram on your own UTF-8 file
#       ./run.sh neural                      # neural char-LM, built-in sample
#       ./run.sh neural mytext.txt           # neural char-LM on your file
#       ./run.sh gpt --steps 1500            # train MiniGPT for 1500 steps
#       ./run.sh rag ask "what is lava?"     # one-shot RAG question
#
#  Parts are addressable by number (1-5) or by any of their names, so
#  `./run.sh 1` and `./run.sh ngram` are the same thing.
# =============================================================================
set -euo pipefail

# Resolve the directory this script lives in, so the relative paths below work
# no matter what your current working directory is when you call ./run.sh.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
Usage: ./run.sh <part> [arguments...]

Parts (pick by number or any name):
  1, ngram                 Counting n-gram model        — swift ngram.swift
  2, neural, neural-char   Pure-Swift autograd char-LM  — neural-char/
  3, gpt, mini-gpt         MiniGPT Transformer (MLX)    — mini-gpt/
  4, rag, swift-rag        Retrieval-augmented gen.     — swift-rag/
  5, voice                 Sound as tokens (in progress) — voice/

Anything after <part> is passed straight through to that part. Examples:
  ./run.sh ngram mytext.txt
  ./run.sh neural mytext.txt
  ./run.sh gpt --temperature 0.7 --prompt "MENENIUS:"
  ./run.sh rag search "honey bees"
  ./run.sh voice synth chirp

Run a part with --help (where supported) to see its own flags.
EOF
}

# The first argument selects the part; everything else is forwarded. We default
# to an empty string so `./run.sh` with no arguments prints help instead of
# tripping over `set -u`.
part="${1:-}"
shift || true   # drop the part name; "|| true" guards the no-arg case.

# Arguments that name an existing file are turned into absolute paths before we
# change directory, so `./run.sh neural mytext.txt` reads the file from where
# you ran the command, not from inside the part's folder. Everything else
# passes through as is. (Part 1 does not change directory, so it needs none.)
ARGS=()
for arg in "$@"; do
    if [ -f "$arg" ]; then
        ARGS+=("$(cd "$(dirname "$arg")" && pwd)/$(basename "$arg")")
    else
        ARGS+=("$arg")
    fi
done

case "$part" in
    1|ngram)
        # Part 1 is a single self-contained script — no package to build.
        exec swift "$ROOT/ngram.swift" "$@"
        ;;
    2|neural|neural-char)
        # Part 2 is a SwiftPM package. Release mode is much faster for the
        # later training stages, so we use it. Passing the target name lets us
        # forward an optional input-file argument after it.
        cd "$ROOT/neural-char"
        exec swift run -c release NeuralChar ${ARGS[@]+"${ARGS[@]}"}
        ;;
    3|gpt|mini-gpt|minigpt)
        # Part 3 has its own run.sh that handles MLX/Metal setup on first run.
        cd "$ROOT/mini-gpt"
        exec ./run.sh ${ARGS[@]+"${ARGS[@]}"}
        ;;
    4|rag|swift-rag)
        # Part 4 has its own run.sh that downloads the model + builds the index.
        cd "$ROOT/swift-rag"
        exec ./run.sh "$@"
        ;;
    5|voice)
        # Part 5 has its own run.sh that builds and downloads the dataset.
        cd "$ROOT/voice"
        exec ./run.sh ${ARGS[@]+"${ARGS[@]}"}
        ;;
    ""|-h|--help|help)
        usage
        ;;
    *)
        echo "run.sh: unknown part '$part'" >&2
        echo >&2
        usage >&2
        exit 1
        ;;
esac
