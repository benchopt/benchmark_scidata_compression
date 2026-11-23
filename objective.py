from benchopt import BaseObjective
import math

import numpy as np

MAX_IMG_WIDTH = 512
_BYTES_PER_MB = 1024 ** 2


def _preview(field, k):
    # Downsampled float32 copy of a 2-D slice, for the result plots.
    return field[::k, ::k].astype(np.float32)


def to_mb(n_bytes):
    return None if n_bytes is None else n_bytes / _BYTES_PER_MB


class Objective(BaseObjective):

    name = "Sci-Data Compression"

    url = (
        "https://github.com/etyl/benchmark-scientific-data-compression"
    )

    requirements = ["pip::numpy"]

    # gpu_available and the hidden_plots config key are only on benchopt main.
    min_benchopt_version = "1.10.1.dev0"

    sampling_strategy = "run_once"

    parameters = {}

    test_dataset_name = "Synthetic"

    def set_data(self, tensor):
        self._dtype = str(tensor.dtype)
        tensor = tensor.astype(np.float64, copy=False)
        self.tensor = tensor
        self._value_range = float(tensor.max()) - float(tensor.min())

        # Middle 2-D slice of the input, to show what the data looks like.
        self._slice = None
        if tensor.ndim >= 2:
            sl = tensor[tuple(s // 2 for s in tensor.shape[:-2])]
            k = max(1, math.ceil(max(sl.shape) / MAX_IMG_WIDTH))
            self._slice = _preview(sl, k)

    def _pop_slice(self):
        # The slice only depends on the dataset: emit it once and None after,
        # instead of duplicating it in every solver row.
        sl, self._slice = self._slice, None
        return sl

    def get_objective(self):
        return dict(tensor=self.tensor)

    def evaluate_result(
        self,
        reconstructed,
        compressed_bytes=None,
        compress_ram_peak=None,
        compress_vram_peak=None,
        decompress_ram_peak=None,
        decompress_vram_peak=None,
        compress_time=None,
        decompress_time=None,
    ):
        # Chunked: a full-size float64 diff OOMs on the largest fields.
        a = self.tensor.reshape(-1)
        b = reconstructed.reshape(-1)
        n = a.size
        chunk = 1 << 24
        sq_sum = 0.0
        max_error = -float("inf")
        for i in range(0, n, chunk):
            d = (a[i:i + chunk].astype(np.float64)
                 - b[i:i + chunk].astype(np.float64))
            sq_sum += float(np.square(d).sum())
            max_error = max(max_error, float(np.abs(d).max()))
        mse = sq_sum / n if n else 0.0

        if mse == 0.0:
            psnr = math.inf
        elif self._value_range == 0.0:
            psnr = -math.inf
        else:
            psnr = 10.0 * math.log10((self._value_range ** 2) / mse)

        return dict(
            value=mse,
            mse=mse,
            psnr=psnr,
            max_error=max_error,
            relative_max_error=max_error / self._value_range
            if self._value_range else math.inf,
            bpp=len(compressed_bytes) * 8 / n if n else 0.0,
            data_shape=tuple(self.tensor.shape),
            data_dtype=self._dtype,
            slice_original=self._pop_slice(),
            compress_ram_peak_mb=to_mb(compress_ram_peak),
            compress_vram_peak_mb=to_mb(compress_vram_peak),
            decompress_ram_peak_mb=to_mb(decompress_ram_peak),
            decompress_vram_peak_mb=to_mb(decompress_vram_peak),
            compress_time_s=compress_time,
            decompress_time_s=decompress_time,
        )

    def get_one_result(self):
        # Smoke-test result: perfect reconstruction, empty payload.
        return dict(
            reconstructed=self.tensor,
            compressed_bytes=b"",
        )
