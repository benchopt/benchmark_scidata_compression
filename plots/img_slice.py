import numpy as np

from benchopt import BasePlot


class Plot(BasePlot):
    name = "Data Slice"
    type = "image"
    options = {
        "dataset": ...,
    }

    def plot(self, df, dataset):
        sub = df[df["dataset_name"] == dataset]
        if sub.empty:
            return []
        # Only one row per dataset carries the slice (see objective.py);
        # 1D datasets store none.
        imgs = sub["objective_slice_original"].dropna()
        if imgs.empty:
            return []
        img = imgs.iloc[0]

        img = np.asarray(img, dtype=float)
        mn, mx = img.min(), img.max()
        img = np.zeros_like(img) if mx == mn else (img - mn) / (mx - mn)
        return [{"image": img, "label": "Original"}]

    def get_metadata(self, df, dataset):
        return {"title": f"{dataset} (middle slice)"}
