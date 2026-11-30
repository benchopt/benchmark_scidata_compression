# Gysela: 5D crop of the ion distribution function f(r, θ, φ, v∥, μ) from a
#     GYSELA gyrokinetic simulation of tokamak plasma turbulence.
# Source: huggingface.co/datasets/scidata-benchmark/Gysela (CC BY 4.0).
# Shape: 64^5, float32 (4 GiB), dataset `f` of gysela-crop.h5.
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from benchopt import BaseDataset
import h5py
import numpy as np

REPO_ID = "scidata-benchmark/Gysela"


class Dataset(BaseDataset):

    name = "Gysela"

    requirements = ["pip::huggingface_hub", "pip::h5py"]

    def _download(self, **kwargs):
        return hf_hub_download(
            REPO_ID, "gysela-crop.h5", repo_type="dataset", **kwargs
        )

    def prepare(self):
        self._download()

    def get_data(self):
        try:
            path = self._download(local_files_only=True)
        except LocalEntryNotFoundError:
            raise RuntimeError(
                f"{self.name} is not downloaded. Run "
                f"`benchopt prepare . -d \"{self.name}\"` first."
            ) from None
        with h5py.File(path, "r") as f:
            return dict(tensor=np.asarray(f["f"], dtype=np.float32))
