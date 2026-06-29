#!/usr/bin/env bash
# =============================================================================
#  test.sh — a quick "does every part of the textbook still work?" smoke test.
#
#  This is NOT a unit-test suite. It is a fast confidence check that each of the
#  four parts still COMPILES (and, for the cheap ones, RUNS) after you have been
#  editing the code. It is the thing to run before you commit, or after pulling.
#
#  What it checks, part by part:
#     1. ngram   — compiles AND runs to completion on the built-in sample
#                  (it is a single script and finishes in a second or two).
#     2. neural  — compiles in release mode (running it trains a model, which
#                  is too slow for a smoke test, so we stop at "it builds").
#     3. gpt      — compiles in release mode. Skipped automatically off
#                   Apple-Silicon macOS, because MLX/Metal is required there.
#     4. rag      — compiles in release mode (running it downloads a ~400 MB
#                   model, which we deliberately do NOT do here).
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

# --- Part 1: ngram — compile and actually run on the built-in sample. --------
run_check "1. ngram (build + run)" swift "$ROOT/ngram.swift"

# --- Part 2: neural — release build only. ------------------------------------
run_check "2. neural (build)" swift build --package-path "$ROOT/neural-char" -c release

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
