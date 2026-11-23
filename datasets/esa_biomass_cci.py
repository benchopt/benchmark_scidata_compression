# ESA-Biomass-CCI: above-ground biomass (Mg/ha) for 2020, satellite
#     observations, ESA Climate Change Initiative. ClimateBenchPress crop to
#     mainland France.
# Source: CEDA (dap.ceda.ac.uk), product v5.01.
# Shape: ~9900 x 17000 (lat, lon), 100 m, float32 (~670 MB).
from benchmark_utils.climatebenchpress import ClimateBenchPressDataset

URL = ("https://dap.ceda.ac.uk/neodc/esacci/biomass/data/agb/maps/v5.01/"
       "netcdf/ESACCI-BIOMASS-L4-AGB-MERGED-100m-2020-fv5.01.nc")
# [min_lon, min_lat, max_lon, max_lat]
FRANCE_BBOX = [-5.5, 42.3, 9.6, 51.1]


class Dataset(ClimateBenchPressDataset):

    name = "ESA-Biomass-CCI"

    parameters = {}

    def _load(self):
        # The global file is 19 GB: only the chunks overlapping the crop are
        # fetched (~2 GB uncompressed).
        lon0, lat0, lon1, lat1 = FRANCE_BBOX
        agb = self._open_remote(URL)["agb"]
        return agb.sel(lon=slice(lon0, lon1), lat=slice(lat1, lat0))
