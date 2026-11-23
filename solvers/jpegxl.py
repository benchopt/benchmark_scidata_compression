import math
import os

import imagecodecs
import numpy as np

from benchmark_utils.compressor import Compressor, work_shape

# Lossless JPEG XL takes at most 16-bit integer samples.
_MAX_LEVEL = (1 << 16) - 1
# imagecodecs defaults to 1 thread; the bitstream is identical for any count.
# sched_getaffinity honours SLURM CPU binding; missing on macOS.
_THREADS = (len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity") else os.cpu_count())


def _quant(tensor, pwe):
    """(lo, step, n_levels) of the uniform quantizer bounding
    |x - x'| <= eps."""
    lo, hi = float(tensor.min()), float(tensor.max())
    step = 2.0 * float(pwe) * (hi - lo)
    if hi == lo:  # constant field: every value maps to 0
        return lo, 1.0, 0
    if step <= 0.0:  # pwe=0: lossless, no finite grid
        return lo, step, math.inf
    return lo, step, math.ceil((hi - lo) / step)


class Solver(Compressor):
    """Uniform pre-quantization to a pwe-bounded integer grid, then lossless
    JPEG XL on the integer codes."""

    name = "JPEG-XL"

    requirements = ["pip::imagecodecs"]

    test_config = {"dataset": {"ndim": 2}}

    parameters = {
        "pwe": [1e-3],
    }

    def skip(self, tensor):
        if len(work_shape(tensor.shape)) != 2:
            return True, "JPEG-XL only encodes 2-D images."
        if not np.isfinite(tensor).all():
            return True, "JPEG-XL pre-quantization needs finite data."
        if _quant(tensor, self.pwe)[2] > _MAX_LEVEL:
            return True, (
                f"pwe={self.pwe} needs more than 16-bit codes, the lossless "
                f"JPEG XL limit."
            )
        return False, None

    def compress(self, tensor):
        lo, step, n_levels = _quant(tensor, self.pwe)
        rows, cols = work_shape(tensor.shape)
        codes = np.rint((tensor.reshape(rows, cols) - lo) / step)
        codes = codes.astype(np.uint16)

        bits = max(9, n_levels.bit_length())  # libjxl: uint16 needs >= 9
        stream = imagecodecs.jpegxl_encode(
            codes, lossless=True, bitspersample=bits, numthreads=_THREADS
        )
        meta = {
            "shape": tuple(tensor.shape),
            "dtype": tensor.dtype,
            "lo": lo,
            "step": step,
        }
        return stream, meta

    @staticmethod
    def decompress(stream, meta):
        codes = imagecodecs.jpegxl_decode(stream, numthreads=_THREADS)
        out = meta["lo"] + codes * meta["step"]
        return out.reshape(meta["shape"]).astype(meta["dtype"], copy=False)
