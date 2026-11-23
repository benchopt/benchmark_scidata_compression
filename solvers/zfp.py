import numpy as np
import zfpy

from benchmark_utils.compressor import Compressor, work_shape

_ZFP_DTYPES = (np.float32, np.float64, np.int32, np.int64)


def _to_zfp_array(X):
    """Return a C-contiguous, ZFP-compatible (1-4 D, supported dtype) array."""
    if X.dtype.type not in _ZFP_DTYPES:
        X = X.astype(np.float32)

    shape = work_shape(X.shape, max_ndim=4, squeeze=False)
    return np.ascontiguousarray(X).reshape(shape)


class Solver(Compressor):

    name = "ZFP"

    requirements = ["pip::zfpy==1.0.1"]

    parameters = {
        "pwe": [1e-3],
    }

    def compress(self, tensor):
        X = tensor
        tolerance = float(self.pwe) * float(X.max() - X.min())
        X = _to_zfp_array(X)
        stream = zfpy.compress_numpy(X, tolerance=tolerance)
        meta = {
            "shape": tuple(tensor.shape),
            "dtype": tensor.dtype
        }
        return stream, meta

    @staticmethod
    def decompress(stream, meta):
        arr = zfpy.decompress_numpy(stream)
        return arr.reshape(meta["shape"]).astype(meta["dtype"], copy=False)
