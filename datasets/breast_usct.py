# Breast-USCT: 2D numerical breast phantoms for ultrasound computed tomography,
#     one slice per 3D VICTRE-derived phantom, BI-RADS density types A-D.
# Source: Li, Villa, Park, Jeong, Anastasio (UIUC), Illinois Data Bank,
#     doi:10.13012/B2IDB-5648161_V1 (CC BY 4.0), mirrored on Hugging Face.
# Shape: 2560 x 2560, float32 (0.1 mm pixels).
# Fields: sos (speed of sound), den (density), att (attenuation); also label
#     (uint8 tissue map), y (attenuation exponent), not used here.
# Splits: train 871, validation 108, test 110 (used here, 373 MB).
from collections import Counter

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from benchmark_utils import ChoicesDataset

REPO_ID = "scidata-benchmark/BreastUSCT"


class Dataset(ChoicesDataset):

    name = "Breast-USCT"

    requirements = ["pip::huggingface_hub", "pip::h5py"]

    choices = {
        "image": range(110),
        "field": ("sos", "den", "att")
    }

    parameters = {
        # Index into the 110 2560x2560 test phantom slices, ordered
        # round-robin over BI-RADS density A-D (A fatty ... D extremely
        # dense): images 0..N-1 cover all four densities evenly.
        "image": [0],
        "field": ["sos"],
    }

    def _download(self, **kwargs):
        return hf_hub_download(
            REPO_ID, "test.h5", repo_type="dataset", **kwargs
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
            i = _round_robin(f["type"].asstr()[:])[self.image]
            return {"tensor": f[self.field][i]}


def _round_robin(types):
    """Sample indices ordered A0, B0, C0, D0, A1, B1, ... by density type."""
    seen = Counter()
    rank = []
    for t in types:
        rank.append(seen[t])
        seen[t] += 1
    return sorted(range(len(types)), key=lambda i: (rank[i], types[i]))
