# Basilisk-Turbulence: 2D decaying turbulence at Re = 10,000 (Basilisk).
# Source: Xia et al., ICDE 2026, doi:10.1109/ICDE65706.2026.00168.
# Shape: 1001 x 2048 x 2048 (time, y, x), float32; `timestep` frames used.
#     Time step 0 is an all-zero placeholder.
# Fields: u, v (velocity components).
# Variants: "large" (used here); "small" (1501 x 1024 x 1024).
import numpy as np

from benchmark_utils import time_index
from benchmark_utils.sdrbench import SDRBenchDataset


class Dataset(SDRBenchDataset):

    name = "Basilisk-Turbulence"

    repo = "basilisk-turbulence"
    variant = "large"

    choices = {
        "field": ("u", "v"),
        "timestep": range(1001)
    }

    parameters = {
        "field": ["u"],
        "timestep": [500],
    }

    def get_data(self):
        # A memmap: only the selected frames are read into memory.
        frames = self._field().load()
        timestep = time_index(self.timestep)
        if timestep is not None:
            frames = frames[timestep]
        return {"tensor": np.array(frames)}
