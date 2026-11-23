import subprocess
import tempfile
from pathlib import Path

import numpy as np

from benchmark_utils.compressor import Compressor, find_binary, work_shape

# Failing the import is how benchopt knows to run install_scripts/tthresh.sh.
if find_binary("tthresh") is None:
    raise ImportError(
        "tthresh binary not found; run `benchopt install -s TTHRESH`."
    )


def _run(cmd):
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd)} failed:\n{proc.stdout}{proc.stderr}"
        )


class Solver(Compressor):
    name = "TTHRESH"

    install_cmd = "shell"
    install_script = "tthresh.sh"

    parameters = {
        "eps": [1e-3],  # target relative L2 error ||x - x'|| / ||x||
    }

    def skip(self, tensor):
        if len([s for s in tensor.shape if s != 1]) < 3:
            return True, "tthresh needs 3-D or higher input."
        return False, None

    def compress(self, tensor):
        work_dtype = np.float64 if tensor.dtype == np.float64 else np.float32
        work = np.ascontiguousarray(tensor, dtype=work_dtype)
        dims = work_shape(tensor.shape, min_ndim=3)
        with tempfile.TemporaryDirectory() as tmp:
            raw, cmp = Path(tmp) / "in.dat", Path(tmp) / "out.tthresh"
            work.reshape(-1).tofile(raw)
            _run(
                [
                    find_binary("tthresh"),
                    "-i",
                    str(raw),
                    "-c",
                    str(cmp),
                    "-t",
                    "double" if work_dtype == np.float64 else "float",
                    "-s",
                    *[str(d) for d in reversed(dims)],
                    "-e",
                    np.format_float_positional(float(self.eps)),
                ]
            )
            stream = cmp.read_bytes()
        meta = {"shape": tuple(tensor.shape), "dtype": tensor.dtype}
        return stream, meta

    @staticmethod
    def decompress(stream, meta):
        shape, dtype = meta["shape"], meta["dtype"]
        work_dtype = np.float64 if dtype == np.float64 else np.float32
        with tempfile.TemporaryDirectory() as tmp:
            cmp, out = Path(tmp) / "in.tthresh", Path(tmp) / "out.dat"
            cmp.write_bytes(stream)
            _run([find_binary("tthresh"), "-c", str(cmp), "-o", str(out)])
            arr = np.fromfile(out, dtype=work_dtype)
        return arr.reshape(shape).astype(dtype, copy=False)
