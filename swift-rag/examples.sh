#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
#  examples.sh — a menu of guided experiments.
#
#  Each example runs swift-rag with a curated set of flags and prints a short
#  note on what to watch for. They pair with docs/TEXTBOOK.md (especially
#  Chapter 5 on retrieval and Chapter 10 on experiments).
#
#  Usage:
#     ./examples.sh                       # show the menu
#     ./examples.sh search-bees           # run a named example
#     ./examples.sh custom "my question"  # ask your own
#
#  Note: the `search-*` and `index` demos need NO model, so they build only and
#  skip the (large) download. The `ask-*`, `debug`, `topk`, and `chat` demos go
#  through ./run.sh, which downloads the model the first time.
#  Tip: prefix any command with RAG_SMALL=1 to use the fast 15M model.
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    B='\033[1m'; C='\033[36m'; D='\033[2m'; X='\033[0m'
else
    B=''; C=''; D=''; X=''
fi

BIN=./.build/release/rag
RUN=./run.sh
note() { printf "\n${B}● %s${X}\n  ${D}%s${X}\n\n" "$1" "$2"; }

# Build (release) without downloading the model — for the retrieval-only demos.
ensure_build() {
    if [ ! -x "$BIN" ]; then
        printf "${D}building (release, first time)…${X}\n"
        swift build -c release
    else
        swift build -c release >/dev/null 2>&1 || swift build -c release
    fi
}

menu() {
    printf "${B}swift-rag — guided examples${X}\n"
    printf "${D}usage: ./examples.sh <name>${X}\n\n"
    printf "  ${C}search-bees${X}   retrieval only — top chunks for a bee question (no model)\n"
    printf "  ${C}search-lava${X}   retrieval only — finds the exact magma/lava passage\n"
    printf "  ${C}index${X}         (re)build the BM25 index and print its stats (no model)\n"
    printf "  ${C}ask-bees${X}      full Q&A — the model often answers this one well\n"
    printf "  ${C}ask-lava${X}      full Q&A — shows the tiny model's limits (textbook Ch.10)\n"
    printf "  ${C}debug${X}         full Q&A with RAG_DEBUG=1 — see the exact prompt sent\n"
    printf "  ${C}topk${X}          full Q&A with RAG_TOPK=8 — more sources, same budget\n"
    printf "  ${C}chat${X}          interactive question/answer REPL\n"
    printf "  ${C}custom${X}        ask your own:  ./examples.sh custom \"your question\"\n\n"
    printf "${D}Every example just calls ./run.sh (or the binary) with flags — see docs/TEXTBOOK.md.${X}\n"
}

cmd="${1:-menu}"
case "$cmd" in
    search-bees)
        note "search-bees — retrieval only (no model needed)" \
             "Watch the honey_bees chunks dominate; an off-topic chunk trails far behind. (Ch.5)"
        ensure_build
        "$BIN" search "What do honey bees collect to make honey?" ;;
    search-lava)
        note "search-lava — retrieval only (no model needed)" \
             "The exact 'magma → lava' passage ranks #1, purely by keyword scoring. (Ch.4–5)"
        ensure_build
        "$BIN" search "How is lava different from magma?" ;;
    index)
        note "index — (re)build the BM25 index (no model needed)" \
             "Reports chunk count, vocabulary size, and per-document chunking. (Ch.3)"
        ensure_build
        "$BIN" index ;;
    ask-bees)
        note "ask-bees — full retrieve → generate → cite" \
             "The 15M model often parrots the retrieved fact (e.g. 'nectar from the flowers')."
        $RUN ask "What do honey bees collect from flowers?" ;;
    ask-lava)
        note "ask-lava — full pipeline, honest limits" \
             "Retrieval nails the source, but the tiny model may garble it. The lesson of Ch.10."
        $RUN ask "What is the difference between magma and lava?" ;;
    debug)
        note "debug — see the exact prompt (RAG_DEBUG=1)" \
             "Prints instruction + retrieved notes + question, then the answer. (Ch.7)"
        RAG_DEBUG=1 $RUN ask "How do volcanoes erupt?" ;;
    topk)
        note "topk — retrieve more sources (RAG_TOPK=8)" \
             "The sources list grows to 8, but the 256-token prompt is still budgeted. (Ch.7)"
        RAG_TOPK=8 $RUN ask "Why does a bicycle have gears?" ;;
    chat)
        note "chat — interactive REPL" \
             "Ask anything about the corpus; type 'exit' to quit."
        $RUN chat ;;
    custom)
        shift
        q="${*:-}"
        [ -n "$q" ] || { echo "usage: ./examples.sh custom \"your question\""; exit 1; }
        note "custom — your own question" \
             "Asking: $q"
        $RUN ask "$q" ;;
    menu|help|-h|--help)
        menu ;;
    *)
        printf "Unknown example: %s\n\n" "$cmd"; menu; exit 1 ;;
esac
