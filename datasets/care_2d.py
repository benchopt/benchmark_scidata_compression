# CARE-2D: fluorescence microscopy of DCIS.COM Lifeact-RFP cells (F-actin),
#     the ZeroCostDL4Mic CARE denoising example dataset.
# Source: Henriques Lab, zenodo.org/records/3713330 (CC BY 4.0), mirrored on
#     Hugging Face.
# Shape: 1024 x 1024, float32.
# Fields: high_snr, low_snr (same field of view, selected by `snr`).
# Splits: train 01-22 (185 MB), test 23-24 (17 MB); picked from `image`.
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from benchmark_utils import ChoicesDataset

REPO_ID = "scidata-benchmark/Care2D"


class Dataset(ChoicesDataset):

    name = "CARE-2D"

    requirements = ["pip::huggingface_hub", "pip::h5py"]

    choices = {
        "image": tuple(f"{i:02d}" for i in range(1, 25)),
        "snr": ("high", "low")
    }

    parameters = {
        # SIM fluorescence, 1024x1024 float32. Images 01-22 are the
        # training split, 23-24 the test split.
        "image": ["23"],
        "snr": ["high"],
    }

    def _download(self, **kwargs):
        split = "test" if int(self.image) > 22 else "train"  # 17 / 185 MB
        return hf_hub_download(
            REPO_ID, f"{split}.h5", repo_type="dataset", **kwargs
        )

    def prepare(self):
        self._download()

    def get_data(self):
        import h5py

        try:
            path = self._download(local_files_only=True)
        except LocalEntryNotFoundError:
            raise RuntimeError(
                f"{self.name} is not downloaded. Run "
                f"`benchopt prepare . -d \"{self.name}\"` first."
            ) from None
        with h5py.File(path) as f:
            i = list(f["name"].asstr()[:]).index(self.image)
            return dict(tensor=f[f"{self.snr}_snr"][i])
