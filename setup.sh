#!/usr/bin/env bash
# =============================================================================
#  setup.sh — get this machine ready to work through the whole textbook.
#
#  This is the "warm-up" you run once after cloning. It is SAFE to run as often
#  as you like: every step checks first and skips what is already done. It will:
#
#     1. verify you have a Swift toolchain (and tell you how to get one if not),
#     2. report each part's platform readiness (Part 3 needs Apple Silicon),
#     3. pre-build the pure-Swift parts (2 and 4, and 5 off the Mac) in release mode so your first
#        `./run.sh` is instant, and
#     4. only if you pass --gpt (Apple-Silicon Mac), hand off to
#        mini-gpt/setup.sh, which installs MLX and compiles the Metal shaders
#        Part 3 needs. Without --gpt, Part 3 sets itself up the first time you
#        run `./run.sh gpt`.
#
#  What it deliberately does NOT do: download swift-rag's language model. That
#  is a 58–418 MB download triggered the first time you actually run Part 4
#  (`./run.sh rag`), so a plain setup stays fast and offline-friendly. The same
#  goes for Part 5's spoken-digit dataset (~25 MB), fetched by voice/setup.sh.
#
#  Usage:
#     ./setup.sh          # toolchain check + pre-build Parts 1, 2, 4 (+5 on Linux) (fast)
#     ./setup.sh --gpt    # also run the (slower) Part 3 MLX/Metal setup
# =============================================================================
set -uo pipefail   # no -e: we want to attempt every part and summarize at the end.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Whether to run Part 3's heavier MLX/Metal setup. It is opt-in (--gpt): it can
# take minutes and download Apple's Metal Toolchain, and `./run.sh gpt` does it
# on demand anyway. SKIP_GPT=1 is still honoured (it wins over --gpt).
WANT_GPT=no
[ "${1:-}" = "--gpt" ] && WANT_GPT=yes
[ "${SKIP_GPT:-0}" = "1" ] && WANT_GPT=no
FAILED=0   # set to 1 when a part we actually attempted fails.

# Pretty output, but only when attached to a terminal and NO_COLOR is unset.
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    B='\033[1m'; G='\033[32m'; Y='\033[33m'; R='\033[31m'; D='\033[2m'; X='\033[0m'
else
    B=''; G=''; Y=''; R=''; D=''; X=''
fi
say()  { printf "%b\n" "$*"; }
ok()   { printf "%b\n" "  ${G}✓${X} $*"; }
warn() { printf "%b\n" "  ${Y}!${X} $*"; }
err()  { printf "%b\n" "  ${R}✗${X} $*"; }

DONE=()    # human-readable list of what we prepared, for the summary.
TODO=()    # things the user must do themselves (e.g. install a toolchain).

# ---------------------------------------------------------------------------
# 1. The Swift toolchain — the one hard prerequisite for every part.
# ---------------------------------------------------------------------------
say "${B}==> Checking the Swift toolchain${X}"
if command -v swift >/dev/null 2>&1; then
    ok "swift found — $(swift --version 2>/dev/null | head -1)"
else
    err "swift not found on your PATH."
    warn "Install it from https://www.swift.org/install/ (macOS: install Xcode"
    warn "or the Swift toolchain; Linux: use swiftly or the official tarball),"
    warn "then re-run ./setup.sh."
    # Without a toolchain nothing else can proceed, so stop here.
    exit 1
fi

# Detect the platform once; Part 3 depends on it.
OS="$(uname -s)"; ARCH="$(uname -m)"
IS_APPLE_SILICON=0
[ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ] && IS_APPLE_SILICON=1

# build_part <label> <package-path>
#   Resolve + release-build one SwiftPM package, reporting success/failure.
build_part() {
    local label="$1" path="$2"
    say "${B}==> Pre-building ${label}${X}  ${D}($path)${X}"
    if swift build --package-path "$ROOT/$path" -c release; then
        ok "$label is built and ready"
        DONE+=("$label")
    else
        err "$label failed to build (see the output above)"
        TODO+=("$label — fix the build error printed above")
        FAILED=1
    fi
}

# ---------------------------------------------------------------------------
# 2. Part 1 — ngram.swift. Nothing to build: it is a single script compiled on
#    the fly each run. If swift exists, Part 1 is ready.
# ---------------------------------------------------------------------------
say "${B}==> Part 1 · ngram${X}  ${D}(ngram.swift)${X}"
ok "ready — run with: ./run.sh ngram"
DONE+=("1 · ngram (script, nothing to build)")

# ---------------------------------------------------------------------------
# 3. Part 2 — neural-char. Pure Swift, zero dependencies. Pre-build it.
# ---------------------------------------------------------------------------
build_part "2 · neural-char" "neural-char"

# ---------------------------------------------------------------------------
# 4. Part 4 — swift-rag. Pure Swift, zero dependencies. Pre-build the binary
#    now; the model download happens later, on first `./run.sh rag`.
# ---------------------------------------------------------------------------
build_part "4 · swift-rag" "swift-rag"

# ---------------------------------------------------------------------------
# 4b. Part 5 — voice. Off Apple Silicon it is pure Swift (the DSP chapters):
#     pre-build it. On an Apple-Silicon Mac it also compiles MLX and its Metal shaders for the neural
#     chapters, which takes minutes, so — like Part 3 — it sets itself up on
#     the first `./run.sh voice` (which also downloads its ~25 MB dataset).
# ---------------------------------------------------------------------------
if [ "$IS_APPLE_SILICON" -ne 1 ]; then
    build_part "5 · voice" "voice"
elif [ -x "$ROOT/voice/.build/release/Voice" ] && [ -f "$ROOT/voice/.build/release/mlx.metallib" ]; then
    say "${B}==> Part 5 · voice${X}  ${D}(voice/)${X}"
    ok "already set up — run with: ./run.sh voice"
    DONE+=("5 · voice (MLX + Metal ready)")
else
    say "${B}==> Part 5 · voice${X}  ${D}(voice/)${X}"
    warn "not set up yet — it sets itself up on the first ./run.sh voice"
    TODO+=("5 · voice — run ./run.sh voice selftest to set it up")
fi

# ---------------------------------------------------------------------------
# 5. Part 3 — mini-gpt. Needs Apple Silicon + MLX + the Metal toolchain. Its own
#    setup.sh installs all of that; we just decide whether to invoke it.
# ---------------------------------------------------------------------------
say "${B}==> Part 3 · mini-gpt${X}  ${D}(mini-gpt/)${X}"
if [ "$IS_APPLE_SILICON" -ne 1 ]; then
    warn "skipped — needs an Apple-Silicon Mac for MLX/Metal (you are on $OS/$ARCH)."
    TODO+=("3 · mini-gpt — needs Apple-Silicon macOS; not available here")
elif [ "$WANT_GPT" = "no" ] \
     && [ -x "$ROOT/mini-gpt/.build/release/MiniGPT" ] \
     && [ -f "$ROOT/mini-gpt/.build/release/mlx.metallib" ]; then
    # Same readiness check mini-gpt/run.sh uses.
    ok "already set up — run with: ./run.sh gpt"
    DONE+=("3 · mini-gpt (MLX + Metal ready)")
elif [ "$WANT_GPT" = "no" ]; then
    warn "not set up yet — it sets itself up on the first ./run.sh gpt"
    warn "(or prepare it now with ./setup.sh --gpt; it can take a few minutes)."
    TODO+=("3 · mini-gpt — run ./run.sh gpt (or ./setup.sh --gpt) to set it up")
else
    say "    This installs MLX and compiles Metal shaders; the first time it can"
    say "    take a few minutes and may download Apple's Metal Toolchain."
    if ( cd "$ROOT/mini-gpt" && ./setup.sh ); then
        ok "3 · mini-gpt is built and ready"
        DONE+=("3 · mini-gpt (MLX + Metal ready)")
    else
        err "mini-gpt setup did not complete (see the output above)"
        TODO+=("3 · mini-gpt — re-run ./run.sh gpt and follow its instructions")
        FAILED=1
    fi
fi

# ---------------------------------------------------------------------------
# Summary.
# ---------------------------------------------------------------------------
say ""
say "${B}════════════════════════ setup summary ════════════════════════${X}"
say "  ${G}ready:${X}"
for d in "${DONE[@]:-}"; do [ -n "$d" ] && say "    ✓ $d"; done
if [ "${#TODO[@]}" -gt 0 ] && [ -n "${TODO[0]:-}" ]; then
    say "  ${Y}still to do:${X}"
    for t in "${TODO[@]:-}"; do [ -n "$t" ] && say "    ! $t"; done
fi
say ""
say "Next: try ${B}./run.sh ngram${X}, or read ${B}README.md${X} for the full tour."

# Exit non-zero only if a part we attempted actually failed (so CI can react),
# but not merely because Part 3 was skipped or is unavailable on this platform.
exit "$FAILED"
