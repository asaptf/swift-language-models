#!/bin/bash
# =============================================================================
#  prepare_metal.sh — make MLX's Metal shader library available to `swift run`.
#
#  WHY THIS EXISTS
#  ---------------
#  MLX ships its GPU kernels as Metal (`.metal`) source files. At runtime MLX
#  loads a compiled shader library called `default.metallib` / `mlx.metallib`.
#  Xcode's build system compiles `.metal` files automatically — but the
#  command-line Swift Package Manager (`swift build` / `swift run`) does NOT.
#  (See https://github.com/ml-explore/mlx-swift/issues/349.) Without the
#  compiled library you get:
#
#      MLX error: Failed to load the default metallib. library not found ...
#
#  This script compiles MLX's handful of base `.metal` kernels with the Metal
#  toolchain and copies the result next to the built `MiniGPT` binary, where MLX
#  looks for a colocated `mlx.metallib`. Run it ONCE after `swift build`; the
#  file then persists across `swift run` invocations.
#
#  USAGE
#  -----
#      swift build -c release        # build the Swift/C++ code
#      ./prepare_metal.sh            # compile + install the Metal library
#      swift run -c release MiniGPT  # now it runs on the GPU
#
#  REQUIREMENTS
#  ------------
#  Full Xcode with the Metal Toolchain. On macOS 15+/Xcode 16+ the Metal
#  Toolchain is a separate download; if this script reports it is missing, run:
#
#      xcodebuild -downloadComponent MetalToolchain
# =============================================================================

set -euo pipefail

# Resolve the project root (the directory this script lives in).
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# The Metal language version. 3.1 is the minimum that provides the native
# `bfloat` type that MLX's headers require. Override with METAL_STD=... if needed.
METAL_STD="${METAL_STD:-metal3.1}"

# -----------------------------------------------------------------------------
# 1. Make sure we have a Metal compiler. The command-line tools do not ship one;
#    point DEVELOPER_DIR at a full Xcode install if `metal` is not found.
# -----------------------------------------------------------------------------
if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    # Try a standard Xcode location.
    if [ -d "/Applications/Xcode.app/Contents/Developer" ]; then
        export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
    fi
fi

if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    echo "error: the Metal compiler ('metal') is not available." >&2
    echo "       Install full Xcode, then (on macOS 15+/Xcode 16+) the toolchain:" >&2
    echo "           xcodebuild -downloadComponent MetalToolchain" >&2
    echo "       and set DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer" >&2
    exit 1
fi

# -----------------------------------------------------------------------------
# 2. Locate MLX's base Metal kernels inside the resolved package checkout.
# -----------------------------------------------------------------------------
METAL_DIR="$(find .build/checkouts -type d -path '*Cmlx/mlx-generated/metal' 2>/dev/null | head -1)"
if [ -z "$METAL_DIR" ]; then
    echo "error: could not find MLX metal sources under .build/checkouts." >&2
    echo "       Run 'swift build -c release' first so the package is resolved." >&2
    exit 1
fi
echo "Metal sources: $METAL_DIR"

# -----------------------------------------------------------------------------
# 3. Compile each .metal kernel to an intermediate .air, then link them all into
#    a single default.metallib.
# -----------------------------------------------------------------------------
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "Compiling Metal kernels (-std=$METAL_STD) ..."
for metal_file in "$METAL_DIR"/*.metal; do
    name="$(basename "${metal_file%.metal}")"
    xcrun -sdk macosx metal -std="$METAL_STD" -I "$METAL_DIR" -c "$metal_file" -o "$WORK/$name.air"
done

echo "Linking metallib ..."
xcrun -sdk macosx metallib "$WORK"/*.air -o "$WORK/mlx.metallib"

# -----------------------------------------------------------------------------
# 4. Install the metallib next to whichever build products exist. MLX searches
#    for an `mlx.metallib` colocated with the running executable.
# -----------------------------------------------------------------------------
installed=0
for build_dir in .build/release .build/debug; do
    if [ -d "$build_dir" ]; then
        cp "$WORK/mlx.metallib" "$build_dir/mlx.metallib"
        echo "Installed: $build_dir/mlx.metallib"
        installed=1
    fi
done

if [ "$installed" -eq 0 ]; then
    echo "error: no .build/release or .build/debug directory found." >&2
    echo "       Run 'swift build -c release' (or 'swift build') first." >&2
    exit 1
fi

echo "Done. You can now run:  swift run -c release MiniGPT"
