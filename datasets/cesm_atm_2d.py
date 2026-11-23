# CESM-ATM-2D: climate simulation, Community Earth System Model, atmosphere
#     component (CAM).
# Source: Mark Taylor (SNL).
# Shape: 1800 x 3600 (lat, lon), float32.
# Fields: the 79 of FIELD_VALUES below.
# Variants: "2d" (used here); "2d-cleared" (fill values set to 0, without
#     SFCLDICE and SFCLDLIQ), "3d" (CESM-ATM).
from benchmark_utils.sdrbench import SDRBenchDataset

FIELD_VALUES = (
    "AEROD_v", "CLDHGH", "CLDLOW", "CLDMED", "CLDTOT", "FLDS", "FLDSC", "FLNS",
    "FLNSC", "FLNT", "FLNTC", "FLUT", "FLUTC", "FREQSH", "FREQZM", "FSDS",
    "FSDSC", "FSDTOA", "FSNS", "FSNSC", "FSNT", "FSNTC", "FSNTOA", "FSNTOAC",
    "FSUTOA", "ICEFRAC", "LANDFRAC", "LHFLX", "LWCF", "OCNFRAC", "ODV_bcar1",
    "ODV_bcar2", "ODV_dust1", "ODV_dust2", "ODV_dust3", "ODV_dust4",
    "ODV_ocar1", "ODV_ocar2", "ODV_SSLTA", "ODV_SSLTC", "ODV_sulf", "PBLH",
    "PCONVB", "PCONVT", "PHIS", "PRECC", "PRECCDZM", "PRECL", "PRECSC",
    "PRECSH", "PRECSL", "PRECT", "PS", "PSL", "QFLX", "QREFHT", "RHREFHT",
    "SFCLDICE", "SFCLDLIQ", "SHFLX", "SNOWHICE", "SNOWHLND", "SOLIN", "SRFRAD",
    "SWCF", "TAUX", "TAUY",
    "TGCLDIWP", "TGCLDLWP", "TMQ", "TREFHT", "TREFMNAV", "TREFMXAV", "TROP_P",
    "TROP_T", "TROP_Z", "TS", "TSMN", "TSMX",
)


class Dataset(SDRBenchDataset):

    name = "CESM-ATM-2D"

    repo = "cesm-atm"
    variant = "2d"

    choices = {
        "field": FIELD_VALUES
    }

    parameters = {
        "field": ["CLDHGH"],
    }
