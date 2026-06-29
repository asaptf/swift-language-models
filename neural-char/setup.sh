#!/bin/bash
# =============================================================================
#  setup.sh — get this machine ready to run NeuralChar.
#
#  NeuralChar has NO external dependencies (pure Swift standard library), so
#  there is nothing to download or install beyond a Swift toolchain. This script
#  therefore just:
#     1. checks that `swift` is on your PATH (with a platform-specific hint if not),
#     2. builds the project in release mode (which matters a lot — scalar
#        autograd is many times faster optimised; see docs/TEXTBOOK.md, Ch.0).
#
#  It is SAFE to run repeatedly: the build is incremental and near-instant when
#  nothing changed. Works on macOS and Linux alike.
#
#  Usage:
#     ./setup.sh            # check toolchain + build release
#     ./setup.sh --force    # clean and rebuild from scratch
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

# ---- 1. Swift toolchain -----------------------------------------------------
step "Checking for a Swift toolchain"
if ! command -v swift >/dev/null 2>&1; then
    case "$(uname -s)" in
        Darwin)
            die "Swift not found. Install Apple's Command Line Tools, which include Swift:
        xcode-select --install
    then re-run ./setup.sh" ;;
        Linux)
            die "Swift not found. Install it from https://www.swift.org/install/linux/
    (the 'swiftly' installer is the easiest path), then re-run ./setup.sh" ;;
        *)
            die "Swift not found. See https://www.swift.org/install/ then re-run ./setup.sh" ;;
    esac
fi
ok "Swift toolchain: $(swift --version 2>/dev/null | head -1)"

# ---- 2. build ---------------------------------------------------------------
if [ "$FORCE" -eq 1 ]; then
    step "Cleaning previous build (--force)"
    swift package clean
    ok "Cleaned"
fi

step "Building NeuralChar (release)"
if [ ! -x ".build/release/NeuralChar" ]; then
    printf "  ${D}(first release build optimises the whole project — a few seconds)${X}\n"
fi
swift build -c release
ok "Built .build/release/NeuralChar"

printf "\n${G}${B}All set.${X}  Run ${B}./run.sh${X} for the full demo, or ${B}./examples.sh${X} for guided experiments.\n"
