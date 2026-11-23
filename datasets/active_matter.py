from benchmark_utils.well import WellDataset

# (zeta, alpha) pairs in The Well registry (test split); L is always 10.0.
ZETA_ALPHA_VALUES = (
    ("1.0", "-1.0"), ("1.0", "-2.0"), ("3.0", "-3.0"), ("3.0", "-4.0"),
    ("5.0", "-2.0"), ("5.0", "-3.0"), ("5.0", "-5.0"), ("7.0", "-2.0"),
    ("7.0", "-5.0"), ("9.0", "-3.0"), ("9.0", "-4.0"), ("11.0", "-1.0"),
    ("11.0", "-2.0"), ("11.0", "-3.0"), ("11.0", "-4.0"), ("13.0", "-1.0"),
    ("13.0", "-5.0"), ("15.0", "-2.0"), ("15.0", "-5.0"), ("17.0", "-3.0"),
    ("17.0", "-4.0"),
)


class Dataset(WellDataset):

    name = "Active-Matter"

    well_name = "active_matter"

    choices = {
        "zeta, alpha": ZETA_ALPHA_VALUES,
        "field": ("concentration", "velocity_x", "velocity_y"),
        "timestep": range(81),
    }

    parameters = {
        "zeta": ["1.0"],
        "alpha": ["-2.0"],
        "field": ["concentration"],
        "timestep": [None],
    }

    def file_token(self):
        return f"active_matter_L_10.0_zeta_{self.zeta}_alpha_{self.alpha}"
