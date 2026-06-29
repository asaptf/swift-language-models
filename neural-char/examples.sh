#!/bin/bash
# =============================================================================
#  examples.sh — a menu of guided experiments.
#
#  Each example runs NeuralChar with a curated set of flags and prints a short
#  note on what to watch for. They pair with docs/TEXTBOOK.md (especially
#  Chapter 11, "Experiments").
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
    printf "${B}NeuralChar — guided examples${X}\n"
    printf "${D}usage: ./examples.sh <name>${X}\n\n"
    printf "  ${C}hello${X}       fastest taste — gradient check + a short bigram (no MLP, ~1s)\n"
    printf "  ${C}bigram${X}      full bigram only — watch loss fall from ln(V) toward ~1.35\n"
    printf "  ${C}full${X}        the complete run — bigram then MLP, compare the two samples\n"
    printf "  ${C}mlp${X}         train the MLP harder (4000 steps) — more coherent text\n"
    printf "  ${C}creative${X}    hot sampling (temps 1.0, 1.5) — more variety, more typos\n"
    printf "  ${C}careful${X}     cool sampling (temps 0.3, 0.6) — safe and repetitive\n"
    printf "  ${C}seed${X}        a different but reproducible run (--seed 42)\n"
    printf "  ${C}custom${X}      train on your own file:  ./examples.sh custom my.txt\n\n"
    printf "${D}Tip: every example just calls ./run.sh with flags — see ./run.sh --help.${X}\n"
}

cmd="${1:-menu}"
case "$cmd" in
    hello)
        note "hello — fastest taste (no MLP)" \
             "Stage 2 prints PASS, then the bigram loss starts falling from ln(29)=3.367."
        $RUN --skip-mlp --epochs 40 --temps 0.8 --gen 120 ;;
    bigram)
        note "bigram — full bigram, no MLP" \
             "Loss falls from exactly ln(V) toward ~1.35; text shows letter-pairs and 'the the' loops."
        $RUN --skip-mlp --epochs 100 ;;
    full)
        note "full — the complete run (bigram + MLP, ~15s in release)" \
             "Bigram → ~1.35, MLP → ~0.30. The MLP's text reads far more like real words."
        $RUN ;;
    mlp)
        note "mlp — train the MLP harder (4000 steps)" \
             "Lower loss and crisper sentences than the default 2500-step run."
        $RUN --steps 4000 ;;
    creative)
        note "creative — hot sampling (temperatures 1.0 and 1.5)" \
             "Flatter distribution: more adventurous, more invented words."
        $RUN --temps 1.0,1.5 ;;
    careful)
        note "careful — cool sampling (temperatures 0.3 and 0.6)" \
             "Sharper distribution: safer, more repetitive, near-greedy at 0.3."
        $RUN --temps 0.3,0.6 ;;
    seed)
        note "seed — a different but reproducible run" \
             "Same code, new random stream (--seed 42): different init and samples, still repeatable."
        $RUN --seed 42 ;;
    custom)
        shift
        file="${1:-}"
        [ -n "$file" ] || { echo "usage: ./examples.sh custom <file.txt> [extra flags]"; exit 1; }
        shift || true
        note "custom — train on your own text file" \
             "Training on: $file  (pass extra flags after the filename, e.g. --steps 4000)"
        $RUN "$file" "$@" ;;
    menu|help|-h|--help)
        menu ;;
    *)
        printf "Unknown example: %s\n\n" "$cmd"; menu; exit 1 ;;
esac
