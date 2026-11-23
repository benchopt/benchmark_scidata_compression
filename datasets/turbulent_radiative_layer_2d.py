from benchmark_utils.well import WellDataset

# All values in The Well registry (test split).
TCOOL_VALUES = (
    "0.03", "0.06", "0.10", "0.18", "0.32", "0.56", "1.00", "1.78", "3.16"
)


class Dataset(WellDataset):

    name = "Turbulent-Radiative-Layer-2D"

    well_name = "turbulent_radiative_layer_2D"

    choices = {
        "tcool": TCOOL_VALUES,
        "field": ("density", "pressure", "velocity_x", "velocity_y"),
        "timestep": range(101),
    }

    parameters = {
        "tcool": ["0.32"],
        "field": ["density"],
        "timestep": [None],
    }

    def file_token(self):
        return f"turbulent_radiative_layer_tcool_{self.tcool}"
