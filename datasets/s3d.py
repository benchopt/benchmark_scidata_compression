# S3D: statistically planar premixed methane flame (S3D code).
# Source: Hemanth Kolla (SNL).
# Shape: 500 x 500 x 500 (z, y, x), float64.
# Fields: a var of VARS below at a step of STEPS (one file per step).
# Variants: "default" (used here).
from benchmark_utils.sdrbench import SDRBenchDataset

VARS = ("CH4", "O2", "CO", "CO2", "H2O", "N2", "T", "P", "U", "V", "W")
STEPS = ("1.1000E-03", "1.7000E-03", "2.3500E-03", "2.9000E-03", "2.9950E-03")


class Dataset(SDRBenchDataset):

    name = "S3D"

    repo = "s3d"
    variant = "default"

    choices = {
        "var": VARS,
        "step": STEPS
    }

    parameters = {
        "var": ["CH4"],
        "step": ["1.1000E-03"],
    }

    @property
    def field(self):
        return f"{self.var}/{self.step}"
