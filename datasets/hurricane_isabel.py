# Hurricane ISABEL: hurricane of Sept. 2003, WRF weather model.
# Source: NCAR, released for the IEEE Visualization 2004 Contest.
# Shape: 100 x 500 x 500 (z, y, x), float32.
# Fields: the 20 of FIELD_VALUES below (13 raw, 7 log10).
# Variants: "snapshot" (used here, time step 48); one per variable with all
#     48 hourly time steps.
from benchmark_utils.sdrbench import SDRBenchDataset

FIELD_VALUES = (
    "CLOUD", "PRECIP", "P", "QCLOUD", "QGRAUP", "QICE", "QRAIN", "QSNOW",
    "QVAPOR", "TC", "U", "V", "W", "CLOUD_log10", "PRECIP_log10",
    "QCLOUD_log10", "QGRAUP_log10", "QICE_log10", "QRAIN_log10",
    "QSNOW_log10",
)


class Dataset(SDRBenchDataset):

    name = "Hurricane ISABEL"

    repo = "hurricane-isabel"
    variant = "snapshot"

    choices = {
        "field": FIELD_VALUES
    }

    parameters = {
        "field": ["CLOUD"],
    }
