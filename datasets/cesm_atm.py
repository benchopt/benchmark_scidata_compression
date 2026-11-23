# CESM-ATM: climate simulation, Community Earth System Model, atmosphere
#     component (CAM).
# Source: Mark Taylor (SNL).
# Shape: 26 x 1800 x 3600 (level, lat, lon), float32.
# Fields: the 33 of FIELD_VALUES below.
# Variants: "3d" (used here); "2d" (CESM-ATM-2D), "2d-cleared".
from benchmark_utils.sdrbench import SDRBenchDataset

FIELD_VALUES = (
    "CLDICE", "CLDLIQ", "CLOUD", "CMFDQR", "CMFDQ", "CMFDT", "CONCLD", "DCQ",
    "DTCOND", "DTV", "FICE", "GCLDLWP", "ICIMR", "ICLDIWP", "ICLDTWP",
    "ICWMR", "OMEGAT", "OMEGA", "QC", "QRL", "QRS", "Q", "RELHUM", "T", "UU",
    "U", "VD01", "VQ", "VT", "VU", "VV", "V", "Z3",
)


class Dataset(SDRBenchDataset):

    name = "CESM-ATM"

    repo = "cesm-atm"
    variant = "3d"

    choices = {
        "field": FIELD_VALUES
    }

    parameters = {
        "field": ["CLOUD"],
    }
