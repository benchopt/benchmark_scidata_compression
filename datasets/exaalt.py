# EXAALT: molecular dynamics, one snapshot of 2,869,440 atoms.
# Source: EXAALT team (ECP), released by LANL (LA-UR-18-25670).
# Shape: 1-D, float32.
# Fields: xx, yy, zz (positions), vx, vy, vz (velocities).
# Variants: "small" (used here); "copper-1", "copper-2", "helium-1",
#     "helium-2" (x, y, z trajectories, shape (time step, atom)).
from benchmark_utils.sdrbench import SDRBenchDataset


class Dataset(SDRBenchDataset):

    name = "EXAALT"

    repo = "exaalt"
    variant = "small"

    choices = {
        "field": ("xx", "yy", "zz", "vx", "vy", "vz")
    }

    parameters = {
        "field": ["xx"],
    }
