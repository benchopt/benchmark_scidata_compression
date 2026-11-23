import ctypes
from pathlib import Path
import sys

from benchopt.helpers.requires_gpu import gpu_available
import numpy as np
import torch

from benchmark_utils.compressor import Compressor, work_shape

# Failing the import is how benchopt knows to run install_scripts/cuszp.sh.
_LIB = Path(sys.prefix) / "lib" / "libcuSZp.so"
if not _LIB.exists():
    raise ImportError(f"{_LIB} not found; run `benchopt install -s cuSZp`.")


class _Uint3(ctypes.Structure):
    _fields_ = [(axis, ctypes.c_uint) for axis in "xyz"]


# cuSZp.h: cuSZp_{compress,decompress}(data, cmp, nbEle, cmpSize(*), eb, dim,
# dims, type, mode, stream).
_lib = ctypes.CDLL(str(_LIB))
_lib.cuSZp_compress.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t), ctypes.c_float, ctypes.c_int, _Uint3,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
]
_lib.cuSZp_decompress.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
    ctypes.c_size_t, ctypes.c_float, ctypes.c_int, _Uint3,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
]
_MODES = {"fixed": 0, "plain": 1, "outlier": 2}


def _work_dims(shape):
    """(dim, (x, y, z)) for cuSZp, x fastest."""
    dims = work_shape(shape, max_ndim=3)
    return len(dims), (*dims[::-1], 1, 1)[:3]


def _args(meta):
    dim, dims = _work_dims(meta["shape"])
    f64 = meta["dtype"] == np.float64
    return dict(
        eb=ctypes.c_float(meta["eb"]), dim=dim, dims=_Uint3(*dims),
        type=int(f64), mode=_MODES[meta["mode"]],
    ), (torch.float64 if f64 else torch.float32)


class Solver(Compressor):
    name = "cuSZp"

    install_cmd = "shell"
    install_script = "cuszp.sh"

    parameters = {
        "pwe": [1e-3],
        "mode": ["outlier"],  # fixed | plain | outlier
    }

    def skip(self, tensor):
        if not gpu_available(self):
            return True, "needs a GPU"
        if not np.isfinite(tensor).all():
            return True, "cuSZp does not support NaN/inf."
        if tensor.size == 0 or tensor.max() == tensor.min():
            return True, "cuSZp needs a non-constant array (error bound 0)."
        return False, None

    def compress(self, tensor):
        meta = {
            "shape": tuple(tensor.shape),
            "dtype": tensor.dtype,
            "mode": self.mode,
            # Value-range relative bound, as the cuSZp CLI's `-eb rel`.
            "eb": float(self.pwe) * float(tensor.max() - tensor.min()),
        }
        a, tdtype = _args(meta)
        x = torch.from_numpy(np.ascontiguousarray(tensor)).to("cuda", tdtype)
        # Output buffer as large as the input, like the upstream CLI/examples.
        cmp = torch.empty(x.nbytes, dtype=torch.uint8, device="cuda")
        size = ctypes.c_size_t(0)
        _lib.cuSZp_compress(
            x.data_ptr(), cmp.data_ptr(), x.numel(), ctypes.byref(size),
            a["eb"], a["dim"], a["dims"], a["type"], a["mode"], None,
        )
        return cmp[: size.value].cpu().numpy().tobytes(), meta

    @staticmethod
    def decompress(stream, meta):
        a, tdtype = _args(meta)
        n = int(np.prod(meta["shape"]))
        cmp = torch.frombuffer(bytearray(stream), dtype=torch.uint8).cuda()
        out = torch.empty(n, dtype=tdtype, device="cuda")
        _lib.cuSZp_decompress(
            out.data_ptr(), cmp.data_ptr(), n, len(stream),
            a["eb"], a["dim"], a["dims"], a["type"], a["mode"], None,
        )
        return out.cpu().numpy().reshape(meta["shape"]).astype(
            meta["dtype"], copy=False
        )
