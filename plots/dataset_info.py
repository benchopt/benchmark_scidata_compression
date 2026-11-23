import numpy as np
import pandas as pd

try:
    import ml_dtypes  # noqa: F401
except ImportError:
    pass

from benchopt import BasePlot


class Plot(BasePlot):
    name = "Dataset Info"
    type = "table"
    options = {}

    def plot(self, df):
        names = df["dataset_name"].fillna("")
        base = names.str.split("[", regex=False).str[0]
        # benchopt saves each parameter as p_dataset_<name>; the name may be
        # short (no brackets), so don't parse it.
        pcols = [c for c in df.columns if c.startswith("p_dataset_")]

        rows = []
        # Order of appearance = order the datasets are listed in the config.
        for dataset in base.unique():
            mask = base == dataset
            sub = df[mask]
            shapes = sub["objective_data_shape"].dropna()
            if shapes.empty:
                continue
            shape = tuple(shapes.iloc[0])
            dtypes = sub.get(
                "objective_data_dtype", pd.Series(dtype=object)
            ).dropna()
            # Results saved before data_dtype existed: assume float32.
            dtype = np.dtype(str(dtypes.iloc[0]) if len(dtypes) else "float32")
            rows.append([
                dataset,
                " | ".join(sorted({
                    ",".join(f"{c[len('p_dataset_'):]}={v}"
                             for c, v in row.items() if pd.notna(v))
                    for row in sub[pcols].to_dict("records")
                } - {""})),
                " x ".join(str(s) for s in shape),
                dtype.name,
                dtype.itemsize * float(np.prod(shape)) / 1024 ** 2,
            ])
        return rows

    def get_metadata(self, df):
        return {
            "title": "Dataset info",
            "columns": [
                "dataset", "parameters", "shape", "dtype", "size [MB]",
            ],
            "default_order_ascending": False,
            "default_order_column": 4,
        }
