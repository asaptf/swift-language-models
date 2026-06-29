#!/bin/bash
# =============================================================================
#  setup.sh — get this machine ready to run MiniGPT, installing what's missing.
#
#  It is SAFE to run repeatedly: every step checks first and skips work that is
#  already done. It will:
#     1. verify you are on an Apple-Silicon Mac with a Swift toolchain,
#     2. make sure a Metal shader compiler is available — downloading Apple's
#        Metal Toolchain component automatically if needed,
#     3. build MiniGPT in release mode,
#     4. compile MLX's Metal shaders into the GPU library MiniGPT needs.
#
#  Usage:
#     ./setup.sh            # set up everything that isn't ready yet
#     ./setup.sh --force    # rebuild + recompile shaders even if present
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

# ---- 1. platform ------------------------------------------------------------
step "Checking platform"
[ "$(uname -s)" = "Darwin" ] || die "MiniGPT needs macOS (MLX runs on Apple's Metal GPU)."
[ "$(uname -m)" = "arm64" ]  || die "MiniGPT needs an Apple-Silicon Mac (arm64). Intel is not supported by MLX."
ok "Apple Silicon macOS"

command -v swift >/dev/null 2>&1 || die "Swift not found. Install the Command Line Tools:  xcode-select --install"
ok "Swift toolchain: $(swift --version 2>/dev/null | head -1)"

# ---- 2. Metal shader compiler ----------------------------------------------
# MLX's GPU kernels are compiled with Apple's 'metal' tool. The Command Line
# Tools do NOT ship it; a full Xcode (plus, on recent macOS, a downloadable
# Metal Toolchain component) does.
metal_ok() { xcrun -sdk macosx metal --version >/dev/null 2>&1; }

step "Checking the Metal shader compiler"
if ! metal_ok; then
    # The CLT is probably selected; point at a full Xcode if one is installed.
    if [ -d "/Applications/Xcode.app/Contents/Developer" ]; then
        export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
        warn "Using Xcode toolchain at $DEVELOPER_DIR"
    fi
fi

if ! metal_ok; then
    # Xcode is present but the Metal Toolchain component may be missing
    # (this is a separate ~700 MB download on macOS 15+/Xcode 16+).
    if [ -d "/Applications/Xcode.app" ] && command -v xcodebuild >/dev/null 2>&1; then
        step "Installing the Metal Toolchain component (~700 MB, one-time)"
        warn "This is an Apple download and may take a few minutes…"
        xcodebuild -downloadComponent MetalToolchain || true
    fi
fi

if ! metal_ok; then
    die "No working Metal compiler.
    Install full Xcode from the App Store, then run:
        sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
        xcodebuild -downloadComponent MetalToolchain
    and re-run ./setup.sh"
fi
ok "Metal compiler: $(xcrun -sdk macosx metal --version 2>/dev/null | head -1)"

# ---- 3. build ---------------------------------------------------------------
step "Building MiniGPT (release)"
if [ "$FORCE" -eq 1 ] || [ ! -x ".build/release/MiniGPT" ]; then
    printf "  ${D}(first build compiles MLX's C++/Metal backend — a few minutes)${X}\n"
    swift build -c release
    ok "Built .build/release/MiniGPT"
else
    swift build -c release   # incremental; near-instant if nothing changed
    ok "Up to date"
fi

# ---- 4. Metal shader library ------------------------------------------------
# SwiftPM (command line) does not compile MLX's .metal files, so we do it here.
step "Preparing the Metal shader library"
if [ "$FORCE" -eq 1 ] || [ ! -f ".build/release/mlx.metallib" ]; then
    ./prepare_metal.sh
else
    ok "mlx.metallib already present"
fi

printf "\n${G}${B}All set.${X}  Run ${B}./run.sh${X} to train + generate, or ${B}./examples.sh${X} for guided demos.\n"
