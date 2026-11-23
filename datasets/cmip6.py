# CMIP6: monthly means of 2020 from the SSP5-8.5 scenario. ClimateBenchPress.
# Source: Pangeo CMIP6 Zarr stores on Google Cloud.
# Shape: ta 12 x 19 x lat x lon (month, pressure level, lat, lon); tos
#     12 x j x i (month, ocean grid). float32. Land in `tos` is NaN in the
#     source and set to the mean of the ocean values here.
#     ACCESS-ESM1-5: ta 144 x 192, tos 300 x 360.
#     CanESM5:       ta 64 x 128,  tos 291 x 360.
#     UKESM1-0-LL:   ta 144 x 192, tos 330 x 360.
# Fields: ta (air temperature), tos (sea surface temperature).
import pandas as pd
import xarray as xr

from benchmark_utils.climatebenchpress import (
    STORAGE_OPTIONS,
    ClimateBenchPressDataset,
)

STORES = ("https://storage.googleapis.com/cmip6/"
          "cmip6-zarr-consolidated-stores.csv")
# field -> CMIP6 table_id (monthly atmosphere / ocean): the catalog lists the
# same variable_id in other tables too (daily, 6-hourly, ...).
TABLES = {"ta": "Amon", "tos": "Omon"}


class Dataset(ClimateBenchPressDataset):

    name = "CMIP6"

    choices = {
        "model": ("ACCESS-ESM1-5", "CanESM5", "UKESM1-0-LL"),
        "field": tuple(TABLES),
        "timestep": range(12),
    }

    parameters = {
        "model": ["ACCESS-ESM1-5"],
        "field": ["tos"],
        "timestep": [None],
    }

    def _load(self):
        df = pd.read_csv(STORES)
        df = df[(df.source_id == self.model) & (df.experiment_id == "ssp585")
                & (df.variable_id == self.field)
                & (df.table_id == TABLES[self.field])]
        # Last listed store, as the ClimateBenchPress data-loader picks it.
        store = df.zstore.values[-1].replace(
            "gs://", "https://storage.googleapis.com/")
        # cftime dates: some stores' time axes overflow datetime64[ns].
        ds = xr.open_zarr(
            store, consolidated=True, storage_options=STORAGE_OPTIONS,
            decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
        return ds[self.field].sel(time=slice("2020", "2020"))
