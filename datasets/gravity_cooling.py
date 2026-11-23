from benchmark_utils.well import WellDataset

FIELD_VALUES = (
    "density", "pressure", "temperature", "velocity_x", "velocity_y",
    "velocity_z",
)


class Dataset(WellDataset):

    name = "Gravity-Cooling"

    well_name = "turbulence_gravity_cooling"

    choices = {
        "timestep": range(50),
        "rho0": ("0.445", "4.45", "44.5"),
        "metallicity": ("0", "0.1", "1"),
        "initial_temperature": ("10", "100", "1000"),
        "field": FIELD_VALUES,
    }

    parameters = {
        "timestep": [None],
        "rho0": ["4.45"],
        "metallicity": ["1"],
        "initial_temperature": ["100"],
        "field": ["density"],
    }

    def file_token(self):
        return (
            f"{self.well_name}_rho0_{self.rho0}_Z_{self.metallicity}"
            f"_T0_{self.initial_temperature}"
        )
