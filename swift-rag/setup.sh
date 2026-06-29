#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
#  setup.sh — get this machine ready to run swift-rag, installing what's missing.
#
#  It is SAFE to run repeatedly: every step checks first and skips work already
#  done. It will:
#     1. verify a Swift toolchain (and curl) are available,
#     2. download the model checkpoint + tokenizer if they are not present,
#     3. build swift-rag in release mode (inference is far too slow in debug),
#     4. build the BM25 index from ./corpus if it does not exist yet.
#
#  Usage:
#     ./setup.sh                 # set up everything that isn't ready yet
#     ./setup.sh --force         # re-download (if missing), rebuild, re-index
#     RAG_SMALL=1 ./setup.sh     # use the small 15M model (fast first run)
#
#  Model selection / overrides (see also Config.swift and the README):
#     RAG_SMALL=1                use stories15M (~58 MB) instead of stories110M
#     MODEL_URL / TOKENIZER_URL  override the download sources
#     RAG_MODEL / RAG_TOKENIZER  override the local file paths
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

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

# ---- configuration ----------------------------------------------------------
# Default model: stories110M (~418 MB), the checkpoint the project specifies.
# Set RAG_SMALL=1 for the much smaller/faster stories15M (~58 MB).
if [ "${RAG_SMALL:-0}" = "1" ]; then
    DEFAULT_MODEL_URL="https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin"
else
    DEFAULT_MODEL_URL="https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin"
fi
MODEL_URL="${MODEL_URL:-$DEFAULT_MODEL_URL}"
TOKENIZER_URL="${TOKENIZER_URL:-https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin}"
# Local paths align with the program's own defaults; export so the binary agrees.
export RAG_MODEL="${RAG_MODEL:-models/model.bin}"
export RAG_TOKENIZER="${RAG_TOKENIZER:-models/tokenizer.bin}"

# download <url> <dest> <human-name>
download() {
    local url="$1" dest="$2" what="$3"
    if [ "$FORCE" -eq 0 ] && [ -f "$dest" ] && [ -s "$dest" ]; then
        ok "$what already present: $dest ($(du -h "$dest" | cut -f1))"
        return 0
    fi
    printf "  ${D}downloading %s${X}\n    from %s\n    to   %s\n" "$what" "$url" "$dest"
    mkdir -p "$(dirname "$dest")"
    # --fail: stop on HTTP errors; --location: follow redirects (HuggingFace uses them).
    curl --fail --location --retry 3 --progress-bar -o "$dest.partial" "$url" \
        || die "download failed for $what. Check your connection, or place the file at $dest."
    mv "$dest.partial" "$dest"
    ok "$what ready: $dest ($(du -h "$dest" | cut -f1))"
}

# ---- 1. toolchain -----------------------------------------------------------
step "Checking the toolchain"
command -v swift >/dev/null 2>&1 || die "Swift not found.
    macOS:  install Xcode or the Command Line Tools (xcode-select --install)
    Linux:  install a Swift toolchain from https://www.swift.org/install/"
ok "Swift: $(swift --version 2>/dev/null | head -1)"

if ! command -v curl >/dev/null 2>&1; then
    warn "curl not found — needed only to download the model."
    warn "Install it (e.g. 'sudo apt-get install curl'), or place the files manually:"
    warn "    $RAG_MODEL  and  $RAG_TOKENIZER"
fi

# ---- 2. model + tokenizer ---------------------------------------------------
step "Fetching the model + tokenizer"
if [ "${RAG_SMALL:-0}" = "1" ]; then
    printf "  ${D}(RAG_SMALL=1 → small 15M model)${X}\n"
else
    printf "  ${D}(stories110M, ~418 MB; set RAG_SMALL=1 for the fast 15M model)${X}\n"
fi
download "$MODEL_URL"     "$RAG_MODEL"     "model checkpoint"
download "$TOKENIZER_URL" "$RAG_TOKENIZER" "tokenizer"

# ---- 3. build ---------------------------------------------------------------
step "Building swift-rag (release)"
if [ "$FORCE" -eq 1 ] || [ ! -x ".build/release/rag" ]; then
    printf "  ${D}(first release build pulls + compiles dependencies — a moment)${X}\n"
fi
swift build -c release
ok "Built .build/release/rag"

# ---- 4. index ---------------------------------------------------------------
step "Building the BM25 index"
INDEX_PATH="${RAG_INDEX:-index.json}"
if [ "$FORCE" -eq 1 ] || [ ! -f "$INDEX_PATH" ]; then
    ./.build/release/rag index
else
    ok "Index already present: $INDEX_PATH (rebuilt automatically if the corpus changes)"
fi

printf "\n${G}${B}All set.${X}  Run ${B}./run.sh${X} for the chat REPL, or ${B}./examples.sh${X} for guided demos.\n"
