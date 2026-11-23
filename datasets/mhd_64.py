from benchmark_utils.well import WellDataset

FIELD_VALUES = (
    "density", "velocity_x", "velocity_y", "velocity_z",
    "magnetic_field_x", "magnetic_field_y", "magnetic_field_z",
)


class Dataset(WellDataset):

    name = "MHD-64"

    well_name = "MHD_64"

    choices = {
        "alfven_mach": ("0.7", "2"),
        "sonic_mach": ("0.5", "0.7", "1.5", "2", "7"),
        "field": FIELD_VALUES,
        "timestep": range(100),
    }

    parameters = {
        "alfven_mach": ["0.7"],
        "sonic_mach": ["0.5"],
        "field": ["density"],
        "timestep": [None],
    }

    def file_token(self):
        return f"MHD_Ma_{self.alfven_mach}_Ms_{self.sonic_mach}"
