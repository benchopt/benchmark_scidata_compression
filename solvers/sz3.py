import numpy as np
from pysz import sz, szConfig, szErrorBoundMode

from benchmark_utils.compressor import Compressor, work_shape


def _work_shape(shape):
    """SZ3 takes 1-4D."""
    return work_shape(shape, max_ndim=4, squeeze=False)


def _to_sz3_array(X):
    """Return a C-contiguous array SZ3 accepts (float32/float64, 1-4D)."""
    if X.dtype not in (np.float32, np.float64):
        X = X.astype(np.float32)
    return np.ascontiguousarray(X).reshape(_work_shape(X.shape))


class Solver(Compressor):
    name = "SZ3"

    requirements = ["pip::pysz"]

    parameters = {
        "pwe": [1e-3],
    }

    def compress(self, tensor):
        X = _to_sz3_array(tensor)
        config = szConfig(X.shape)
        config.errorBoundMode = szErrorBoundMode.REL
        config.relErrorBound = float(self.pwe)
        stream, _ = sz.compress(X, config)
        meta = {
            "shape": tuple(tensor.shape),
            "dtype": tensor.dtype,
        }
        return stream.tobytes(), meta

    @staticmethod
    def decompress(stream, meta):
        shape, dtype = meta["shape"], meta["dtype"]
        work_dtype = np.float64 if dtype == np.float64 else np.float32
        arr, _ = sz.decompress(
            np.frombuffer(stream, dtype=np.uint8), work_dtype,
            _work_shape(shape),
        )
        return arr.reshape(shape).astype(dtype, copy=False)
