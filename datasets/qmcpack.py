# QMCPACK: many-body ab initio Quantum Monte Carlo, einspline orbitals.
# Source: QMCPACK performance test, Ye Luo (ANL).
# Shape: 288 x 115 x 69 x 69 (orbital, x, y, z), float32.
# Fields: einspline.
# Variants: "preconditioned" (used here); "original" (115 x 69 x 69 x 288
#     stored layout, less smooth).
from benchmark_utils.sdrbench import SDRBenchDataset


class Dataset(SDRBenchDataset):

    name = "QMCPACK"

    repo = "qmcpack"
    variant = "preconditioned"  # (288, 115, 69, 69), as SDRBench recommends
    field = "einspline"
    # The orbital is sliced from the one file.
    prepare_cache_ignore = ("orbital",)

    choices = {
        # None = all 288 orbitals, or an int in range(288)
        "orbital": (None, *range(288))
    }

    parameters = {
        "orbital": [None],
    }

    def get_data(self):
        tensor = super().get_data()["tensor"]
        if self.orbital is not None:
            tensor = tensor[self.orbital].copy()
        return {"tensor": tensor}
