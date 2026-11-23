# SCALE-LETKF: weather simulation, SCALE-RM model with LETKF data
#     assimilation.
# Source: RIKEN, Guo-Yuan Lien.
# Shape: 98 x 1200 x 1200 (z, y, x), float32.
# Fields: the 12 of FIELD_VALUES below.
# Variants: "original" (used here); "log" (Q* log10-transformed).
from benchmark_utils.sdrbench import SDRBenchDataset


FIELD_VALUES = (
    "PRES", "QC", "QG", "QI", "QR", "QS", "QV", "RH", "T", "U", "V", "W",
)


class Dataset(SDRBenchDataset):

    name = "SCALE-LETKF"

    repo = "scale-letkf"
    variant = "original"

    choices = {
        "field": FIELD_VALUES
    }

    parameters = {
        "field": ["PRES"],
    }
