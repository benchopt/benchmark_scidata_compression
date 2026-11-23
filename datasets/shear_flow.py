from benchmark_utils.well import WellDataset


class Dataset(WellDataset):

    name = "Shear-Flow"

    well_name = "shear_flow"

    choices = {
        "reynolds": ("1e4", "5e4", "1e5", "5e5"),
        "schmidt": ("1e-1", "2e-1", "5e-1", "1e0", "2e0", "5e0", "1e1"),
        "field": ("tracer", "pressure", "velocity_x", "velocity_y"),
        "timestep": range(200),
    }

    parameters = {
        "reynolds": ["1e5"],
        "schmidt": ["2e0"],
        "field": ["tracer"],
        "timestep": [None],
    }

    def file_token(self):
        return f"shear_flow_Reynolds_{self.reynolds}_Schmidt_{self.schmidt}"
