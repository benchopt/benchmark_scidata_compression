from benchmark_utils.well import WellDataset


class Dataset(WellDataset):

    name = "Gray-Scott"

    well_name = "gray_scott_reaction_diffusion"

    choices = {
        "pattern": ("bubbles", "gliders", "maze", "spirals", "spots", "worms"),
        "field": ("A", "B"),
        "timestep": range(1001),
    }

    parameters = {
        "pattern": ["gliders"],
        "field": ["A"],
        "timestep": [None],
    }

    def file_token(self):
        return f"*_{self.pattern}_*"
