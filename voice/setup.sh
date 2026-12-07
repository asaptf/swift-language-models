#!/bin/bash
# =============================================================================
#  setup.sh — get this machine ready for Part 5 (Voice).
#
#  Safe to run again and again: each step checks first and skips work that is
#  already done. It will:
#     1. check for a Swift toolchain,
#     2. on an Apple-Silicon Mac, make sure a Metal shader compiler is
#        available (the neural chapters run on MLX, like Part 3),
#     3. build the Voice program in release mode,
#     4. on a Mac, compile MLX's Metal shaders next to the program,
#     5. download the Free Spoken Digit Dataset (~25 MB, 3000 WAV files) into
#        data/fsdd/recordings — unless it is already there.
#
#  Off Apple Silicon steps 2 and 4 are skipped: the DSP chapters are pure Swift.
#
#  The dataset is not stored in this repository. It is pinned to one commit of
#  https://github.com/Jakobovski/free-spoken-digit-dataset so everyone trains on
#  exactly the same recordings. Licence: CC BY-SA 4.0 (see data/fsdd/SOURCE.txt
#  after the download).
#
#  Usage:
#     ./setup.sh             # build + download what is missing
#     ./setup.sh --no-data   # build only (the test sounds and selftest need no data)
#     ./setup.sh --force     # rebuild and download again even if present
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

FORCE=0; DATA=1
for arg in "$@"; do
    case "$arg" in
        --force)   FORCE=1 ;;
        --no-data) DATA=0 ;;
        *) echo "unknown option: $arg  (use --force or --no-data)" >&2; exit 1 ;;
    esac
done

FSDD_COMMIT="26eb9aaf76e81b692f806f9140c2d2777410d7a1"
FSDD_URL="https://github.com/Jakobovski/free-spoken-digit-dataset/archive/$FSDD_COMMIT.tar.gz"
FSDD_DIR="data/fsdd"
FSDD_COUNT=3000

# ---- pretty output (disabled when not a terminal or NO_COLOR is set) --------
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    B='\033[1m'; G='\033[32m'; Y='\033[33m'; R='\033[31m'; D='\033[2m'; X='\033[0m'
else
    B=''; G=''; Y=''; R=''; D=''; X=''
fi
step() { printf "${B}▶ %s${X}\n" "$1"; }
ok()   { printf "  ${G}✓${X} %s\n" "$1"; }
warn() { printf "  ${Y}!${X} %s\n" "$1"; }
die()  { printf "${R}✗ %s${X}\n" "$1" >&2; exit 1; }

# ---- 1. toolchain -----------------------------------------------------------
step "Checking the Swift toolchain"
command -v swift >/dev/null 2>&1 || die "Swift not found. On macOS: xcode-select --install; elsewhere see swift.org/install"
ok "$(swift --version 2>/dev/null | head -1)"

# IS_MAC means "an Apple-Silicon Mac": the only machine where the package
# includes MLX (see Package.swift).
IS_MAC=0
if [ "$(uname -s)" = "Darwin" ]; then
    if [ "$(uname -m)" = "arm64" ]; then
        IS_MAC=1
    else
        warn "This is an Intel Mac: MLX needs Apple Silicon, so only the DSP commands will work."
    fi
fi

# ---- 2. Metal shader compiler (macOS) ---------------------------------------
# MLX's GPU kernels are compiled with Apple's 'metal' tool, which the Command
# Line Tools do not ship. Same logic as mini-gpt/setup.sh.
metal_ok() { xcrun -sdk macosx metal --version >/dev/null 2>&1; }
if [ "$IS_MAC" -eq 1 ]; then
    step "Checking the Metal shader compiler"
    if ! metal_ok && [ -d "/Applications/Xcode.app/Contents/Developer" ]; then
        export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
        warn "Using Xcode toolchain at $DEVELOPER_DIR"
    fi
    if ! metal_ok && [ -d "/Applications/Xcode.app" ] && command -v xcodebuild >/dev/null 2>&1; then
        step "Installing the Metal Toolchain component (~700 MB, one-time)"
        xcodebuild -downloadComponent MetalToolchain || true
    fi
    metal_ok || die "No working Metal compiler.
    Install full Xcode from the App Store, then run:
        sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
        xcodebuild -downloadComponent MetalToolchain
    and re-run ./setup.sh"
    ok "Metal compiler: $(xcrun -sdk macosx metal --version 2>/dev/null | head -1)"
fi

# ---- 3. build ---------------------------------------------------------------
step "Building Voice (release)"
[ "$FORCE" -eq 1 ] && rm -rf .build/release/Voice
if [ "$IS_MAC" -eq 1 ] && [ ! -x .build/release/Voice ]; then
    printf "  ${D}(the first build compiles MLX's C++/Metal backend — a few minutes)${X}\n"
fi
swift build -c release
ok "Built .build/release/Voice"

# ---- 4. Metal shader library (macOS) -----------------------------------------
# SwiftPM on the command line does not compile MLX's .metal files.
if [ "$IS_MAC" -eq 1 ]; then
    step "Preparing the Metal shader library"
    if [ "$FORCE" -eq 1 ] || [ ! -f ".build/release/mlx.metallib" ]; then
        ./prepare_metal.sh
    else
        ok "mlx.metallib already present"
    fi
fi

# ---- 5. dataset -------------------------------------------------------------
count_clips() { find "$FSDD_DIR/recordings" -name '*.wav' 2>/dev/null | wc -l | tr -d ' '; }

if [ "$DATA" -eq 0 ]; then
    warn "Skipping the dataset (--no-data). 'selftest' and 'synth' work without it."
else
    step "Free Spoken Digit Dataset"
    if [ "$FORCE" -eq 0 ] && [ "$(count_clips)" = "$FSDD_COUNT" ]; then
        ok "Already present: $FSDD_COUNT recordings in $FSDD_DIR/recordings"
    else
        command -v curl >/dev/null 2>&1 || die "curl is needed to download the dataset"
        printf "  ${D}downloading %s${X}\n" "$FSDD_URL"
        TMP="$(mktemp -d)"
        trap 'rm -rf "$TMP"' EXIT
        curl -fL --retry 3 --progress-bar -o "$TMP/fsdd.tar.gz" "$FSDD_URL" \
            || die "download failed — check your connection and run ./setup.sh again"
        tar -xzf "$TMP/fsdd.tar.gz" -C "$TMP"
        SRC="$(find "$TMP" -maxdepth 2 -type d -name recordings | head -1)"
        [ -n "$SRC" ] || die "the archive has no recordings/ folder"
        rm -rf "$FSDD_DIR"
        mkdir -p "$FSDD_DIR"
        mv "$SRC" "$FSDD_DIR/recordings"
        cat > "$FSDD_DIR/SOURCE.txt" <<SOURCE
Free Spoken Digit Dataset (FSDD)
https://github.com/Jakobovski/free-spoken-digit-dataset
commit $FSDD_COMMIT

Licence: Creative Commons Attribution-ShareAlike 4.0 International
https://creativecommons.org/licenses/by-sa/4.0/

Downloaded by voice/setup.sh. Not part of this repository and not covered by
its Apache-2.0 licence.
SOURCE
        [ "$(count_clips)" = "$FSDD_COUNT" ] \
            || die "expected $FSDD_COUNT recordings, found $(count_clips)"
        ok "$FSDD_COUNT recordings in $FSDD_DIR/recordings  (CC BY-SA 4.0, see $FSDD_DIR/SOURCE.txt)"
    fi
fi

printf "\n${G}${B}All set.${X}  Try ${B}./run.sh selftest${X}, ${B}./run.sh synth chirp${X}, or ${B}./examples.sh${X} for a guided tour.\n"
