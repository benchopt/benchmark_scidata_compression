# EXAFEL: X-ray free-electron laser detector images (LCLS instrument).
# Source: LCLS (SLAC).
# Shape: 130 x 1480 x 1552 (event, row, col), float32.
# Fields: data (used here), nPeaks, peakXPosRaw, peakYPosRaw (Bragg peaks).
# Variants: "assembled" (used here); "small" (10 x 32 x 185 x 388 raw uint16
#     panels), "large" (986 x 32 x 185 x 388 float32, 9 GB).
from benchmark_utils.sdrbench import SDRBenchDataset


class Dataset(SDRBenchDataset):

    name = "EXAFEL"

    repo = "exafel"
    variant = "assembled"
    field = "data"

    parameters = {}
