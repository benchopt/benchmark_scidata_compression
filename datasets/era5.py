# ERA5: ECMWF global reanalysis, ClimateBenchPress subset (one day,
#     2020-03-01, hourly).
# Source: ARCO-ERA5 on Google Cloud (github.com/google-research/arco-era5).
# Shape: 24 x 721 x 1440 (time, lat, lon), 0.25 deg, float32.
# Fields: mean_sea_level_pressure, 10m_u_component_of_wind,
#     10m_v_component_of_wind.
import xarray as xr

from benchmark_utils.climatebenchpress import (
    STORAGE_OPTIONS,
    ClimateBenchPressDataset,
)

URL = ("https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
       "1959-2022-full_37-1h-0p25deg-chunk-1.zarr-v2")


class Dataset(ClimateBenchPressDataset):

    name = "ERA5"

    choices = {
        "field": (
            "mean_sea_level_pressure",
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
        ),
        "timestep": range(24),
    }

    parameters = {
        "field": ["mean_sea_level_pressure"],
        "timestep": [None],
    }

    def _load(self):
        ds = xr.open_zarr(
            URL, chunks=None, consolidated=True,
            storage_options=STORAGE_OPTIONS
        )
        return ds[self.field].sel(time="2020-03-01")
