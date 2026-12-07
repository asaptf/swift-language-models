#!/usr/bin/env bash
# =============================================================================
#  test.sh — a quick "does every part of the textbook still work?" smoke test.
#
#  This is NOT a unit-test suite. It is a fast confidence check that each of the
#  five parts still COMPILES (and, for the cheap ones, RUNS) after you have been
#  editing the code. It is the thing to run before you commit, or after pulling.
#
#  What it checks, part by part:
#     1. ngram   — compiles AND runs to completion on the built-in sample
#                  (it is a single script and finishes in a second or two).
#     2. neural  — compiles in release mode, then runs the autograd demo, the
#                  GRADIENT CHECK (the program exits non-zero if backprop is
#                  wrong) and a 2-epoch bigram. The slow MLP stage is skipped.
#     3. gpt      — compiles in release mode. Skipped automatically off
#                   Apple-Silicon macOS, because MLX/Metal is required there.
#     4. rag      — compiles in release mode, then checks BM25 retrieval: a bee
#                   question must rank a bee chunk first, and a query with no
#                   known words must return nothing. Retrieval needs no model,
#                   so nothing is downloaded.
#     5. voice    — compiles in release mode, then runs its selftest: WAV round
#                   trip, a sine in the right DFT bin, mel filters that add up
#                   to one, and so on. No dataset needed. Where MLX's Metal
#                   shaders have been prepared (voice/setup.sh on a Mac), it
#                   also checks that the MLX features match the plain-Swift ones
#                   and that the codec's and the GPT's plumbing fits (shapes, tokens).
#
#  Nothing here downloads large files or trains anything, so it is safe to run
#  often. It keeps going after a failure and prints a summary at the end, so one
#  broken part does not hide the status of the others.
#
#  Usage:
#       ./test.sh
# =============================================================================
set -uo pipefail   # NOTE: no -e — we want to run every check and tally results.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Tallies, filled in as we go and printed in the summary at the end.
PASS=()
FAIL=()
SKIP=()

# run_check <label> <command...>
#   Runs a check, streams a header, and records pass/fail. We capture the
#   command's output and only dump it when the check FAILS, so a green run
#   stays quiet and readable while a red run shows you exactly what broke.
run_check() {
    local label="$1"; shift
    echo "──────────────────────────────────────────────────────────────"
    echo "▶ $label"
    echo "    \$ $*"
    local log
    log="$("$@" 2>&1)" && {
        echo "  ✓ PASS"
        PASS+=("$label")
    } || {
        echo "  ✗ FAIL"
        echo "$log" | sed 's/^/      /'
        FAIL+=("$label")
    }
}

# output_matches <regex> <command...>
#   Runs the command; succeeds only if it exits 0 AND prints a line matching
#   <regex>. Used for the few behaviour checks where "it exited 0" is not enough.
output_matches() {
    local pattern="$1"; shift
    local out
    out="$("$@" 2>&1)" || { echo "$out"; return 1; }
    echo "$out"
    grep -Eq -- "$pattern" <<<"$out" || { echo "expected a line matching: $pattern"; return 1; }
}

# rag_search <query>
#   rag reads ./corpus and ./index.json relative to its own folder, hence the cd.
rag_search() { (cd "$ROOT/swift-rag" && ./.build/release/rag search "$1"); }

# --- Part 1: ngram — compile and actually run on the built-in sample. --------
run_check "1. ngram (build + run)" swift "$ROOT/ngram.swift"

# --- Part 2: neural — release build only. ------------------------------------
run_check "2. neural (build)" swift build --package-path "$ROOT/neural-char" -c release
run_check "2. neural (gradient check + short bigram run)" \
    "$ROOT/neural-char/.build/release/NeuralChar" --skip-mlp --epochs 2 --gen 20

# --- Part 3: gpt — release build, but only where MLX/Metal can work. ---------
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    run_check "3. gpt (build)" swift build --package-path "$ROOT/mini-gpt" -c release
else
    echo "──────────────────────────────────────────────────────────────"
    echo "▶ 3. gpt (build)"
    echo "  ⊘ SKIP — needs Apple-Silicon macOS for MLX/Metal"
    SKIP+=("3. gpt (build) — non-Apple-Silicon host")
fi

# --- Part 4: rag — release build only (no model download). -------------------
run_check "4. rag (build)" swift build --package-path "$ROOT/swift-rag" -c release
run_check "4. rag (a bee question ranks a bee chunk first)" \
    output_matches '^  1\. honey_bees\.txt' rag_search "What do honey bees collect?"
run_check "4. rag (unknown words retrieve nothing)" \
    output_matches 'no chunk shared any term' rag_search "xylophone quasar"

# --- Part 5: voice — release build + DSP selftest (no dataset). ------------
run_check "5. voice (build)" swift build --package-path "$ROOT/voice" -c release
run_check "5. voice (DSP selftest)" \
    output_matches '^all [0-9]+ checks passed' "$ROOT/voice/.build/release/Voice" selftest
if [ -f "$ROOT/voice/.build/release/mlx.metallib" ]; then
    run_check "5. voice (MLX features + codec and GPT plumbing)" \
        output_matches '^all [0-9]+ checks passed' "$ROOT/voice/.build/release/Voice" selftest --gpu
else
    echo "──────────────────────────────────────────────────────────────"
    echo "▶ 5. voice (MLX features + codec and GPT plumbing)"
    echo "  ⊘ SKIP — no Metal shader library (run voice/setup.sh on an Apple-Silicon Mac)"
    SKIP+=("5. voice (MLX features) — Metal shaders not prepared")
fi

# --- Summary. ----------------------------------------------------------------
echo
echo "════════════════════════ summary ════════════════════════════"
echo "  passed:  ${#PASS[@]}"
echo "  failed:  ${#FAIL[@]}"
echo "  skipped: ${#SKIP[@]}"
for s in "${SKIP[@]:-}"; do [ -n "$s" ] && echo "    ⊘ $s"; done
for f in "${FAIL[@]:-}"; do [ -n "$f" ] && echo "    ✗ $f"; done

# Exit non-zero if anything failed, so CI / && chains can react.
[ "${#FAIL[@]}" -eq 0 ]
