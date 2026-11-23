import subprocess
import tempfile
from pathlib import Path

import numpy as np

from benchmark_utils.compressor import Compressor, find_binary, work_shape

# Failing the import is how benchopt knows to run install_scripts/hpez.sh.
if find_binary("hpez") is None:
    raise ImportError(
        "hpez binary not found; run `benchopt install -s HPEZ`."
    )


def _run(binary, args, work_dtype, dims):
    # hpez wants the dims reversed: `-3 nx ny nz` means data[nz][ny][nx].
    cmd = [binary, "-d" if work_dtype == np.float64 else "-f"]
    cmd += [f"-{len(dims)}"] + [str(d) for d in reversed(dims)] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # hpez also exits 0 on usage errors; reading the missing output catches it.
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd)} failed:\n{proc.stdout}{proc.stderr}"
        )


class Solver(Compressor):

    name = "HPEZ"

    install_cmd = "shell"
    install_script = "hpez.sh"

    parameters = {
        "pwe": [1e-3],
        # 0: plain SZ3.1, 1: QoZ 1.1, 2/3: partial HPEZ, 4: full HPEZ
        "q": [4],
    }

    def compress(self, tensor):
        work_dtype = np.float64 if tensor.dtype == np.float64 else np.float32
        work = np.ascontiguousarray(tensor, dtype=work_dtype)
        dims = work_shape(tensor.shape, max_ndim=4)
        with tempfile.TemporaryDirectory() as tmp:
            raw, cmp = Path(tmp) / "in.dat", Path(tmp) / "out.qoz"
            work.reshape(-1).tofile(raw)
            _run(
                find_binary("hpez"),
                [
                    "-i", str(raw), "-z", str(cmp),
                    "-M", "REL", repr(float(self.pwe)),
                    "-q", str(int(self.q)),
                ],
                work_dtype,
                dims,
            )
            stream = cmp.read_bytes()
        meta = {
            "shape": tuple(tensor.shape),
            "dtype": tensor.dtype
        }
        return stream, meta

    @staticmethod
    def decompress(stream, meta):
        shape, dtype = meta["shape"], meta["dtype"]
        work_dtype = np.float64 if dtype == np.float64 else np.float32
        dims = work_shape(shape, max_ndim=4)
        with tempfile.TemporaryDirectory() as tmp:
            cmp, out = Path(tmp) / "in.qoz", Path(tmp) / "out.dat"
            cmp.write_bytes(stream)
            _run(
                find_binary("hpez"), ["-z", str(cmp), "-o", str(out)],
                work_dtype, dims,
            )
            arr = np.fromfile(out, dtype=work_dtype)
        return arr.reshape(shape).astype(dtype, copy=False)
