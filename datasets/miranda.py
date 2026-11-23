# Miranda: hydrodynamics code for large turbulence simulations, here a
#     Rayleigh-Taylor instability.
# Source: Peter Lindstrom (LLNL).
# Shape: 256 x 384 x 384, float64.
# Fields: the 7 of FIELD_VALUES below.
# Variants: "small" (used here, early time step); "big" (density only, late
#     time step, 3072 x 3072 x 3072 float32 in 96 slabs, 116 GB).
from benchmark_utils.sdrbench import SDRBenchDataset

FIELD_VALUES = (
    "density", "velocityx", "velocityy", "velocityz", "pressure", "viscocity",
    "diffusivity",
)


class Dataset(SDRBenchDataset):

    name = "Miranda"

    repo = "miranda"
    variant = "small"

    choices = {
        "field": FIELD_VALUES
    }

    parameters = {
        "field": ["density"],
    }
