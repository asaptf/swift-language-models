#!/bin/bash
# =============================================================================
#  examples.sh — a menu of guided experiments.
#
#  Each example runs MiniGPT with a curated set of flags and prints a short note
#  on what to watch for. They pair with docs/TEXTBOOK.md (especially Chapter 10).
#
#  Usage:
#     ./examples.sh                 # show the menu
#     ./examples.sh hello           # run a named example
#     ./examples.sh custom my.txt   # train on your own text file
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    B='\033[1m'; C='\033[36m'; D='\033[2m'; X='\033[0m'
else
    B=''; C=''; D=''; X=''
fi

RUN=./run.sh
note() { printf "\n${B}● %s${X}\n  ${D}%s${X}\n\n" "$1" "$2"; }

menu() {
    printf "${B}MiniGPT — guided examples${X}\n"
    printf "${D}usage: ./examples.sh <name>${X}\n\n"
    printf "  ${C}hello${X}       fastest taste — 100 steps, see the loss start to fall\n"
    printf "  ${C}train${X}       full default run — 3000 steps, clean structured text\n"
    printf "  ${C}sweet-spot${X}  stop near the validation minimum (300 steps) — generalises\n"
    printf "  ${C}overfit${X}     memorise the corpus (4000 steps) — near-verbatim output\n"
    printf "  ${C}creative${X}    high temperature (1.1) — adventurous, more typos\n"
    printf "  ${C}greedy${X}      almost no randomness (top-k 1) — deterministic, repetitive\n"
    printf "  ${C}prompt${X}      prime generation with seed text\n"
    printf "  ${C}custom${X}      train on your own file:  ./examples.sh custom my.txt\n\n"
    printf "${D}Tip: every example just calls ./run.sh with flags — see docs/TEXTBOOK.md Ch.10.${X}\n"
}

cmd="${1:-menu}"
case "$cmd" in
    hello)
        note "hello — fastest taste (100 steps)" \
             "Watch train loss drop from ~4 (random) toward ~2 in a couple of seconds."
        $RUN --steps 100 --max-new-tokens 150 --top-k 15 ;;
    train)
        note "train — full default run (3000 steps, ~30s)" \
             "Train loss → ~0.1. Output gains speaker tags, line breaks, real words."
        $RUN --steps 3000 --top-k 20 ;;
    sweet-spot)
        note "sweet-spot — stop near the validation minimum (300 steps)" \
             "Structured but NOT memorised: the model is still generalising. (Textbook Ch.10)"
        $RUN --steps 300 --top-k 20 ;;
    overfit)
        note "overfit — memorise the tiny corpus (4000 steps)" \
             "Train loss → ~0 while validation loss climbs; text becomes near-verbatim."
        $RUN --steps 4000 --temperature 0.5 --top-k 20 ;;
    creative)
        note "creative — high temperature (1.1)" \
             "Flatter sampling distribution: more adventurous and more misspellings."
        $RUN --steps 1500 --temperature 1.1 --top-k 40 ;;
    greedy)
        note "greedy — almost no randomness (top-k 1)" \
             "Picks the single most likely next char each step: deterministic, repetitive."
        $RUN --steps 1500 --top-k 1 ;;
    prompt)
        note "prompt — prime the model with seed text" \
             "Generation continues from the prompt you provide."
        $RUN --steps 1500 --top-k 20 --prompt "MENENIUS:" ;;
    custom)
        shift
        file="${1:-}"
        [ -n "$file" ] || { echo "usage: ./examples.sh custom <file.txt> [extra flags]"; exit 1; }
        shift || true
        note "custom — train on your own text file" \
             "Training on: $file  (pass extra flags after the filename)"
        $RUN "$file" --steps 1500 --top-k 20 "$@" ;;
    menu|help|-h|--help)
        menu ;;
    *)
        printf "Unknown example: %s\n\n" "$cmd"; menu; exit 1 ;;
esac
