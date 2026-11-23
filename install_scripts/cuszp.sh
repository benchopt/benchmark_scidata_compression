#!/usr/bin/env bash
# Build cuSZp's shared library into $1/lib (benchopt passes the conda env prefix).
# nvcc comes from conda-forge, at torch's CUDA version. Set CUDAARCHS to
# target other GPUs (default: V100, A100, H100).
set -euo pipefail
# Linux-only build: skip elsewhere (benchopt then lists the solver as missing).
if [ "$(uname)" != Linux ]; then echo "Skipping $(basename "$0"): Linux only." >&2; exit 0; fi
PREFIX="${1:-$CONDA_PREFIX}"
SRC="$(mktemp -d)"
trap 'rm -rf "$SRC"' EXIT

CUDA_VER="$("$PREFIX/bin/python" -c 'import torch; print(torch.version.cuda)')"
"${CONDA_EXE:-conda}" install -y -p "$PREFIX" -c conda-forge \
    cmake "cuda-nvcc=$CUDA_VER" "cuda-cudart-dev=$CUDA_VER"

git clone --depth 1 https://github.com/szcompressor/cuSZp "$SRC"
cmake -S "$SRC" -B "$SRC/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$PREFIX/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDAARCHS:-70;80;90}" \
    -DCMAKE_INSTALL_RPATH="$PREFIX/lib" \
    -DcuSZp_BUILD_EXAMPLES=OFF
cmake --build "$SRC/build" -j --target cuSZp_shared
install -m 755 "$(find "$SRC/build" -name 'libcuSZp.so*' -type f | head -1)" \
    "$PREFIX/lib/libcuSZp.so"
