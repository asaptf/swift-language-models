#!/bin/bash
# =============================================================================
#  setup.sh — get this machine ready for Part 5 (Voice).
#
#  Safe to run again and again: each step checks first and skips work that is
#  already done. It will:
#     1. check for a Swift toolchain,
#     2. build the Voice program in release mode,
#     3. download the Free Spoken Digit Dataset (~25 MB, 3000 WAV files) into
#        data/fsdd/recordings — unless it is already there.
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

# ---- 2. build ---------------------------------------------------------------
step "Building Voice (release)"
[ "$FORCE" -eq 1 ] && rm -rf .build/release/Voice
swift build -c release
ok "Built .build/release/Voice"

# ---- 3. dataset -------------------------------------------------------------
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
