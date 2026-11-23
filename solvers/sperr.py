from concurrent.futures import ThreadPoolExecutor
import math
import os
import struct

import imagecodecs
import numpy as np

from benchmark_utils.compressor import Compressor, work_shape


def _to_sperr_volume(X):
    """X as the 2-D image or 3-D volume SPERR encodes, and its shape.

    SPERR aborts on a length-1 axis, so ``work_shape`` squeezes them; 1-D
    (and scalar) data is zero-padded at the tail into a near-square image.
    """
    shape = work_shape(X.shape, max_ndim=3)
    if len(shape) == 1:
        side = max(2, math.ceil(math.sqrt(shape[0])))
        shape = (side, side)
    dtype = np.float64 if X.dtype == np.float64 else np.float32
    flat = np.ascontiguousarray(X, dtype=dtype).reshape(-1)
    return np.pad(flat, (0, math.prod(shape) - flat.size)).reshape(shape)


# Per-slab element budget for 3-D encoding. SPERR buffers its input and
# wavelet coefficients as doubles (~16-24 B/element), so encoding a large
# volume in one call OOMs; slabs cap that peak at ~1-2 GB.
_SLAB_ELEMS = 1 << 26
# Slabs are independent streams, so they are coded in parallel (imagecodecs
# releases the GIL): same bytes as serial, but peak RAM scales with the number
# of slabs in flight.
# sched_getaffinity honours SLURM CPU binding; missing on macOS.
_THREADS = (len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity") else os.cpu_count())


def _slab_depths(work_shape):
    """Axis-0 depths of the slabs encoded separately (one for a 2-D image)."""
    if len(work_shape) == 2:
        return [work_shape[0]]
    per = max(2, _SLAB_ELEMS // (work_shape[1] * work_shape[2]))
    depths = []
    remaining = work_shape[0]
    while remaining:
        d = min(per, remaining)
        if remaining - d == 1:  # SPERR aborts on a length-1 axis
            d += 1
        depths.append(d)
        remaining -= d
    return depths


def _split(work):
    return np.split(work, np.cumsum(_slab_depths(work.shape))[:-1])


class Solver(Compressor):
    name = "SPERR"

    requirements = ["pip::imagecodecs"]

    parameters = {
        "pwe": [1e-3],
    }

    def compress(self, tensor):
        work = _to_sperr_volume(tensor)
        level = float(self.pwe) * float(tensor.max() - tensor.min())

        def encode(slab):
            stream = imagecodecs.sperr_encode(
                slab, level=level, mode="pwe", header=True
            )
            return struct.pack("<q", len(stream)) + bytes(stream)

        meta = {
            "shape": tuple(tensor.shape),
            "dtype": tensor.dtype,
            "work_shape": work.shape,
        }
        with ThreadPoolExecutor(_THREADS) as ex:
            return b"".join(ex.map(encode, _split(work))), meta

    @staticmethod
    def decompress(stream, meta):
        shape, dtype = meta["shape"], meta["dtype"]
        work_dtype = np.float64 if dtype == np.float64 else np.float32
        out = np.empty(meta["work_shape"], dtype=work_dtype)
        views = _split(out)
        chunks, offset = [], 0
        for _ in views:
            (length,) = struct.unpack_from("<q", stream, offset)
            chunks.append(stream[offset + 8:offset + 8 + length])
            offset += 8 + length

        def decode(view, chunk):
            view[...] = imagecodecs.sperr_decode(
                chunk, shape=view.shape, dtype=work_dtype, header=True
            )

        with ThreadPoolExecutor(_THREADS) as ex:
            list(ex.map(decode, views, chunks))
        # Crop the 1-D padding, if any.
        n = math.prod(shape)
        return out.reshape(-1)[:n].reshape(shape).astype(dtype, copy=False)
