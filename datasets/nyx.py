# NYX: cosmology, adaptive-mesh hydrodynamics + N-body simulation (Nyx).
# Source: Zarija Lukic (LBNL).
# Shape: 512 x 512 x 512, float32.
# Fields: the 6 of FIELD_VALUES below.
# Variants: "original" (NeurLZ's data); "log" (densities log10-transformed),
#     picked with log=True. Other fields are identical in both.
import sdrbench

from benchmark_utils.sdrbench import SDRBenchDataset

FIELD_VALUES = (
    "baryon_density", "dark_matter_density", "temperature", "velocity_x",
    "velocity_y", "velocity_z",
)


class Dataset(SDRBenchDataset):

    name = "NYX"

    repo = "nyx"
    variant = "original"

    choices = {
        "field": FIELD_VALUES,
        "log": (False, True)
    }

    parameters = {
        "field": ["temperature"],
        "log": [False],
    }

    def _field(self):
        if not self.log:
            return super()._field()
        field = self.field
        if field.endswith("_density"):
            field += "_log10"
        return sdrbench.dataset(self.repo, "log").field(field)
