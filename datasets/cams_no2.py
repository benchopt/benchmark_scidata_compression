# CAMS-NO2: nitrogen dioxide from a CAMS (IFS atmospheric composition) run,
#     experiment hej6, stored without linear packing. ClimateBenchPress.
# Source: ECMWF ESiWACE object store.
# Shape: 8 x 25 x 451 x 900 (3-hourly step, hybrid level, lat, lon),
#     0.4 deg, float32.
from benchmark_utils.climatebenchpress import ClimateBenchPressDataset

URL = ("https://object-store.os-api.cci1.ecmwf.int/esiwacebucket/"
       "CAMS_hej6/cams_no2.nc")


class Dataset(ClimateBenchPressDataset):

    name = "CAMS-NO2"

    choices = {
        "timestep": range(8)
    }

    parameters = {
        "timestep": [None],
    }

    def _load(self):
        return self._open_remote(URL)["no2"]  # 325 MB, read in full
