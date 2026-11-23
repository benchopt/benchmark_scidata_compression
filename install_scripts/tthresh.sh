#!/usr/bin/env bash
# Build tthresh into $1/bin (benchopt passes the conda env prefix).
set -euo pipefail
# Linux-only build: skip elsewhere (benchopt then lists the solver as missing).
if [ "$(uname)" != Linux ]; then echo "Skipping $(basename "$0"): Linux only." >&2; exit 0; fi
PREFIX="${1:-$CONDA_PREFIX}"
SRC="$(mktemp -d)"
trap 'rm -rf "$SRC"' EXIT

git clone --depth 1 https://github.com/rballester/tthresh "$SRC"
mkdir -p "$PREFIX/bin"
"${CXX:-/usr/bin/g++}" -O2 -std=c++11 -fopenmp -I"$SRC/external" \
    "$SRC"/src/*.cpp -o "$PREFIX/bin/tthresh"
