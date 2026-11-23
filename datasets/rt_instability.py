from benchmark_utils.well import WellDataset


class Dataset(WellDataset):

    name = "RT-Instability"

    well_name = "rayleigh_taylor_instability"

    choices = {
        "atwood": ("0625", "125", "25", "50", "75"),
        "field": ("density", "velocity_x", "velocity_y", "velocity_z"),
        "timestep": range(119),
    }

    parameters = {
        "atwood": ["75"],
        "field": ["density"],
        "timestep": [None],
    }

    def file_token(self):
        return f"*At_{self.atwood}*"
