import ml_dtypes
import numpy as np
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from benchmark_utils import ChoicesDataset, time_index

REPO_ID = "gerkone/cbc-gyroswin-256traj"

# (nvpar, nmu, ns, nkx, nky) per the dataset card; each timestep file holds
# (2, *GRID) bf16 values: the real/imag pair of the ky-Fourier field on a
# LEADING axis (checked from the data: the trailing reading leaves axis 1 with
# ~0 lag-1 autocorrelation, the leading one is smooth on every axis).
GRID = (32, 8, 16, 85, 32)
# ids of the ``iteration_<n>_ifft_realpotens`` directories on the hub: 251 of
# 0..299, the others are absent.
TRAJECTORY_VALUES = tuple(sorted(set(range(300)) - {
    1, 3, 5, 6, 9, 10, 11, 12, 16, 17, 18, 19, 22, 25, 26, 27, 28, 29, 30, 31,
    32, 34, 35, 38, 42, 44, 45, 50, 52, 53, 56, 59, 61, 63, 64, 67, 68, 69, 72,
    77, 78, 81, 83, 87, 89, 91, 92, 95, 99,
}))


class Dataset(ChoicesDataset):

    name = "GyroSwin"

    requirements = ["pip::huggingface_hub", "pip::ml_dtypes"]
    # The timestep file holds both components.
    prepare_cache_ignore = ("component", "base_seed")

    choices = {
        "trajectory": TRAJECTORY_VALUES,
        "timestep": range(266),
        "component": ("real", "imag"),
    }

    parameters = {
        "trajectory": [0],
        "timestep": [100],
        "component": ["real"],
    }

    def _timesteps(self):
        # range() bound-checks an int and resolves open slices ("200:").
        index = time_index(self.timestep)
        return self.choices["timestep"][
            slice(None) if index is None else index
        ]

    def _download(self, timestep, **kwargs):
        # One timestep is 44 MB, a whole trajectory ~12 GB: fetch per file.
        return hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=(
                f"iteration_{self.trajectory}_ifft_realpotens/data/"
                f"timestep_{timestep:05d}.bf16.bin"
            ),
            **kwargs,
        )

    def prepare(self):
        timesteps = self._timesteps()
        for t in [timesteps] if isinstance(timesteps, int) else timesteps:
            self._download(t)

    def get_data(self):
        timesteps = self._timesteps()
        if isinstance(timesteps, int):
            return {"tensor": self._load(timesteps)}
        return {"tensor": np.stack([self._load(t) for t in timesteps])}

    def _load(self, timestep):
        try:
            path = self._download(timestep, local_files_only=True)
        except LocalEntryNotFoundError:
            raise RuntimeError(
                f"{self} is not downloaded. Run "
                f"`benchopt prepare . -d \"{self}\"` first."
            ) from None

        # numpy has no bf16: ml_dtypes supplies the dtype the file is in.
        values = np.fromfile(path, dtype=ml_dtypes.bfloat16)
        expected = 2 * int(np.prod(GRID))
        if values.size != expected:
            raise ValueError(
                f"{path}: expected {expected} bf16 values for grid {GRID} "
                f"(real+imag), got {values.size}"
            )
        part = 0 if self.component == "real" else 1
        values = values.reshape(2, *GRID)[part]

        return np.ascontiguousarray(values)
