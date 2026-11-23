from benchmark_utils.well import WellDataset


# All values in The Well registry: "00".."12", all at Msun 0.1. Both splits
# hold the same 13 files (same parameters, different trajectories in each).
FILE_INDEX_VALUES = tuple(f"{i:02d}" for i in range(13))

FIELD_VALUES = (
    "density", "pressure", "temperature", "velocity_x", "velocity_y",
    "velocity_z",
)


class Dataset(WellDataset):

    name = "Supernova-Explosion"

    well_name = "supernova_explosion_128"

    choices = {
        "file_index": FILE_INDEX_VALUES,
        "field": FIELD_VALUES,
        "timestep": range(59),
    }

    parameters = {
        "file_index": ["00"],
        "field": ["density"],
        "timestep": [None],
    }

    def file_token(self):
        return f"*file_{self.file_index}*"
