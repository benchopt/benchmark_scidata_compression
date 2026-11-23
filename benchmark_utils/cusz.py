import functools
import importlib.util

from benchopt.helpers.requires_gpu import gpu_available
import numpy as np
import torch

from .compressor import Compressor, work_shape

"""cuSZ family (solvers/cusz.py, solvers/cusz_hi.py): one psz pipeline each."""

# Failing the import is how benchopt knows to run install_scripts/cusz.sh.
# Only check that psz is there: importing it loads libnvidia-ml.so.1, which
# only exists on GPU nodes, and benchopt also imports solvers elsewhere.
if importlib.util.find_spec("psz") is None:
    raise ImportError("psz not found; run `benchopt install -s cuSZ`.")


@functools.cache
def _psz():
    """(cupy, psz), imported on first use."""
    import cupy as cp
    import psz

    # Route cupy allocations through torch's caching allocator, so the
    # objective's VRAM peak (torch.cuda.max_memory_allocated) sees them.
    # ponytail: buffers cuSZ cudaMallocs inside its C++ core are still unseen;
    # poll NVML per-process memory in `_measure` if that gap matters.
    cp.cuda.set_allocator(
        cp.cuda.memory.PythonFunctionAllocator(
            lambda size, device: torch.cuda.caching_allocator_alloc(
                size, device
            ),
            lambda ptr, device: torch.cuda.caching_allocator_delete(ptr),
        ).malloc
    )
    return cp, psz


class CuSZ(Compressor):
    """Subclasses set ``name`` and ``pipeline`` (cuSZ CLI ``--pipeline``)."""

    pipeline = None
    f32_only = False  # spline predictors take float32: float64 is cast down

    install_cmd = "shell"
    install_script = "cusz.sh"

    parameters = {
        "pwe": [1e-3],
    }

    def skip(self, tensor):
        if not gpu_available(self):
            return True, "needs a GPU"
        if not np.isfinite(tensor).all():
            return True, f"{self.name} does not support NaN/inf."
        if tensor.size == 0 or tensor.max() == tensor.min():
            return True, (
                f"{self.name} needs a non-constant array (error bound 0)."
            )
        return False, None

    def compress(self, tensor):
        cp, psz = _psz()
        f64 = tensor.dtype == np.float64 and not self.f32_only
        work_dtype = np.float64 if f64 else np.float32
        x = cp.asarray(
            np.ascontiguousarray(tensor, dtype=work_dtype).reshape(
                work_shape(tensor.shape, max_ndim=3)
            )
        )
        pipeline = psz.Pipeline(self.pipeline)
        # A 2-stage compressor silently drops a third (lossless) pass.
        init = (psz.compress_init if pipeline.codec2 == psz.Codec.CodecNull
                else psz.compress_init_3stage)
        with init(x.shape, x.dtype) as c:
            eb = float(self.pwe) * c.compress_extrema(x).rng
            c.compress_process(pipeline, x, eb)
            # The archive starts with its header: it is self-describing.
            _, archive = c.compress_archive()
        meta = {"shape": tuple(tensor.shape), "dtype": tensor.dtype}
        return archive.get().tobytes(), meta

    @staticmethod
    def decompress(stream, meta):
        cp, psz = _psz()
        archive = cp.asarray(np.frombuffer(stream, dtype=np.uint8))
        with psz.decompress_init(psz.header_from_archive(archive)) as dc:
            out = dc.decompress_process(archive)
        out = out.get().reshape(meta["shape"])
        return out.astype(meta["dtype"], copy=False)
