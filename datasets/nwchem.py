# NWChem: two-electron repulsion integrals over Gaussian basis sets, libint
#     (integral engine of NWChemEx).
# Source: Valeev group (Virginia Tech).
# Shape: 1-D, float64.
# Fields: 631 (103M values), acd, ccd (~6 GB each).
# Variants: "default" (used here); "f32" (same integrals in float32).
from benchmark_utils.sdrbench import SDRBenchDataset


class Dataset(SDRBenchDataset):

    name = "NWChem"

    repo = "nwchem"
    variant = "default"

    choices = {
        "field": ("631", "acd", "ccd")
    }

    parameters = {
        "field": ["631"],
    }
