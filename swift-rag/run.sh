#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
#  run.sh — the one command to ask questions.
#
#  It guarantees the project is ready (downloading the model + tokenizer and
#  building, via setup.sh, the first time) and then launches swift-rag,
#  forwarding any arguments straight through. Examples:
#
#     ./run.sh                               # interactive chat REPL
#     ./run.sh ask "How is lava made?"       # one-shot question
#     ./run.sh search "honey bees"           # retrieval only (no model download)
#     RAG_SMALL=1 ./run.sh                   # use the fast 15M model
#
#  See all flags in Config.swift, or read docs/TEXTBOOK.md.
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# `search`, `index` and `help` never load the language model (see main.swift),
# so they must not trigger the 58–418 MB download either. For them we only make
# sure the binary is built — the same thing examples.sh does for its search demos.
case "${1:-}" in
    search|index|help|-h|--help)
        if [ -x ".build/release/rag" ]; then
            # Quiet incremental build; if it fails, rebuild loudly to show why.
            swift build -c release >/dev/null 2>&1 || swift build -c release
        else
            echo "building swift-rag (release, first time; no model download needed)…" >&2
            swift build -c release
        fi
        exec ./.build/release/rag "$@"
        ;;
esac

# Fast path when already set up: an incremental build is near-instant if nothing
# changed. If the binary or the model files are missing — or the quick build
# fails — fall back to the full, self-installing setup.
if [ ! -x ".build/release/rag" ] \
   || [ ! -s "${RAG_MODEL:-models/model.bin}" ] \
   || [ ! -s "${RAG_TOKENIZER:-models/tokenizer.bin}" ]; then
    ./setup.sh
else
    swift build -c release >/dev/null 2>&1 || ./setup.sh
fi

# Hand off to the built binary. With no arguments this is the chat REPL.
exec ./.build/release/rag "$@"
