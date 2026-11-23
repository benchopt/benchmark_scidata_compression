from benchmark_utils.well import SPLIT, WellDataset

# Unlike the other Well datasets we use, this one splits by file: trajectories
# 0..28 are partitioned across train/valid/test, so the usable
# values depend on SPLIT.
TRAJECTORIES_PER_SPLIT = {
    "valid": ("3", "24", "26"),
    "test": ("11", "17", "20"),
}
TRAJECTORIES_VALUES = TRAJECTORIES_PER_SPLIT.get(
    SPLIT,
    tuple(str(i) for i in range(29) if i not in (3, 11, 17, 20, 24, 26)),
)
FIELD_VALUES = (
    "density", "energy", "pressure", "velocity_r", "velocity_theta",
    "velocity_phi",
)


class Dataset(WellDataset):

    name = "Convective-Envelope"

    well_name = "convective_envelope_rsg"

    choices = {
        "trajectories": TRAJECTORIES_VALUES,
        "field": FIELD_VALUES,
        "timestep": range(100),
    }

    parameters = {
        "trajectories": [TRAJECTORIES_VALUES[0]],
        "field": ["density"],
        "timestep": [None],
    }

    def file_token(self):
        return f"{self.well_name}_trajectories_{self.trajectories}"
