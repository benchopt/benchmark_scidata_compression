from benchmark_utils.well import WellDataset


class Dataset(WellDataset):

    name = "Rayleigh-Benard"

    well_name = "rayleigh_benard"

    choices = {
        "rayleigh": ("1e6", "1e7", "1e8", "1e9", "1e10"),
        "prandtl": ("1e-1", "2e-1", "5e-1", "1", "2", "5", "10"),
        "field": ("buoyancy", "pressure", "velocity_x", "velocity_y"),
        "timestep": range(200),
    }

    parameters = {
        "rayleigh": ["1e9"],
        "prandtl": ["1"],
        "field": ["buoyancy"],
        "timestep": [None],
    }

    def file_token(self):
        return (f"rayleigh_benard_Rayleigh_{self.rayleigh}"
                f"_Prandtl_{self.prandtl}")
