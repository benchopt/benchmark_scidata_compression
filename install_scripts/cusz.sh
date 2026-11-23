#!/usr/bin/env bash
# Build and pip-install cuSZ's `psz` Python binding (CuPy-based) into $1.
# nvcc comes from conda-forge, at torch's CUDA version. Set CUDAARCHS to
# target other GPUs (default: V100, A100, H100).
set -euo pipefail
# Linux-only build: skip elsewhere (benchopt then lists the solver as missing).
if [ "$(uname)" != Linux ]; then echo "Skipping $(basename "$0"): Linux only." >&2; exit 0; fi
PREFIX="${1:-$CONDA_PREFIX}"
PY="$PREFIX/bin/python"
# Kept: the installed extension's RPATH points at libcusz.so in its build tree.
# An existing clone is reused (e.g. rsync'd in when the cluster can't reach
# GitHub); delete it to update cuSZ.
SRC="$PREFIX/share/cusz-src"

CUDA_VER="$("$PY" -c 'import torch; print(torch.version.cuda)')"
# The core also needs NVML, cuRAND and CUPTI, which cuda-nvcc does not bring.
"${CONDA_EXE:-conda}" install -y -p "$PREFIX" -c conda-forge \
    cmake "cuda-version=$CUDA_VER" cuda-nvcc cuda-cudart-dev cuda-nvml-dev \
    libcurand-dev cuda-cupti-dev
"$PY" -m pip install "cupy-cuda${CUDA_VER%%.*}x" nanobind scikit-build-core

[ -d "$SRC/.git" ] ||
    git clone --depth 1 --recursive https://github.com/szcompressor/cuSZ "$SRC"
CUDAARCHS="${CUDAARCHS:-70;80;90}" CUDACXX="$PREFIX/bin/nvcc" \
    "$PY" -m pip install --no-build-isolation \
    -C cmake.define.PSZ_BUILD_EXAMPLES=OFF -C cmake.define.BUILD_TESTING=OFF \
    "$SRC/py_ext"
