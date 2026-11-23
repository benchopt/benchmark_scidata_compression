#!/usr/bin/env bash
# Build hpez into $1/bin (benchopt passes the conda env prefix).
# Needs git and gcc >= 6.
set -euo pipefail
# Linux-only build: skip elsewhere (benchopt then lists the solver as missing).
if [ "$(uname)" != Linux ]; then echo "Skipping $(basename "$0"): Linux only." >&2; exit 0; fi
PREFIX="${1:-$CONDA_PREFIX}"
SRC="$(mktemp -d)"
trap 'rm -rf "$SRC"' EXIT

# Link against conda's zstd: HPEZ's bundled one is a shared lib that its
# `install` target would copy over the env's own libzstd.so.
"${CONDA_EXE:-conda}" install -y -p "$PREFIX" -c conda-forge \
    cmake pkg-config zstd

git clone --depth 1 https://github.com/JLiu-1/HPEZ-QoZ2.0 "$SRC"
# -include cstdint/array: gcc >= 13 no longer pulls them in transitively.
PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig" cmake -S "$SRC" -B "$SRC/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_CXX_FLAGS="-include cstdint -include array"
cmake --build "$SRC/build" -j --target hpez
# Copy only the binary (its build RPATH points at $PREFIX/lib), not HPEZ's
# headers and cmake files.
install -m 755 "$SRC/build/test/hpez" "$PREFIX/bin/hpez"
