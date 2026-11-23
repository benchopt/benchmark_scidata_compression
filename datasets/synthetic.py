from benchopt import BaseDataset
import numpy as np


class Dataset(BaseDataset):

    name = "Synthetic"

    requirements = ["pip::scipy"]

    parameters = {
        "seed": [0],
        "ndim": [5],  # any >= 1
        # Side length of the tensor; the total number of values is
        # size ** ndim.
        "size": [32],
    }

    test_config = {"size": 8}

    def prepare(self):
        pass  # generated on the fly, nothing to download

    def get_data(self):
        from scipy.ndimage import gaussian_filter

        for name in ("ndim", "size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")

        rng = np.random.default_rng(self.seed)
        shape = (self.size,) * self.ndim
        values = rng.standard_normal(shape, dtype=np.float32)

        correlation_min = max(0.75, self.size / 32)
        correlation_max = max(correlation_min, self.size / 4)
        base = np.exp(
            rng.uniform(np.log(correlation_min), np.log(correlation_max))
        )
        spread = rng.uniform(0.0, 0.8)
        sigma = np.maximum(
            0.5,
            base * np.exp(rng.normal(0.0, spread, size=self.ndim)),
        )
        gaussian_filter(
            values,
            sigma=sigma,
            mode="reflect",
            output=values,
            truncate=3.0,
        )

        # MAT-SZ also randomizes the value marginal. A smooth tanh warp gives
        # the field phase-like regions without destroying spatial coherence.
        std = float(values.std())
        if std > 0.0:
            values -= values.mean()
            values /= std
            values *= rng.uniform(1.0, 3.0)
            np.tanh(values, out=values)

        lo = float(values.min())
        value_range = float(values.max()) - lo
        if value_range > 0.0:
            values -= lo
            values /= value_range
        else:
            values.fill(0.5)

        return dict(tensor=values)
