from benchmark_utils.well import WellDataset

# All values in The Well registry (train split), as "<gamma>_<gas>".
GAMMA_VALUES = (
    "1.13", "1.22", "1.3", "1.33", "1.365", "1.4", "1.404",
    "1.453", "1.597", "1.76",
)


class Dataset(WellDataset):
    name = "Euler-Multi-Quadrants"

    well_name = "euler_multi_quadrants_openBC"

    choices = {
        "gamma": GAMMA_VALUES,
        "field": ("density", "energy", "pressure", "momentum_x", "momentum_y"),
        "timestep": range(101),
    }

    parameters = {
        "gamma": ["1.4"],
        "field": ["density"],
        "timestep": [None],
    }

    def file_token(self):
        return f"*_gamma_{self.gamma}_*"
