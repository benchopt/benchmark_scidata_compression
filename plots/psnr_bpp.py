import numpy as np

from benchopt import BasePlot
from benchmark_utils.plot_utils import (
    is_focus, solver_color, solver_label, variant_mean,
)


REFERENCE = "SZ3"
X_VALUES = ["Bits-Per-Point", "PSNR"]
RELATIVE = f"{REFERENCE} relative"


def _x_values(df):
    """X axes available, the relative one only if the reference was run."""
    if (solver_label(df) == REFERENCE).any():
        return X_VALUES + [RELATIVE]
    return X_VALUES


def _datasets(df):
    """Dataset names without their variant: the plot averages over them."""
    return sorted(df["dataset_name"].str.split("[", n=1).str[0].unique())


def _sz3_bpp_at(pts, column, values):
    """Reference bpp at each distortion value, along its curve.

    The match is done on ``column`` (the plotted distortion metric), the bpp
    log-interpolated in between; relative max error spans orders of magnitude,
    so it is matched in log scale too. ``None`` if the reference has no usable
    curve for this dataset.
    """
    if REFERENCE not in pts.index:
        return None
    pts = pts.loc[REFERENCE, [column, "objective_bpp"]].dropna()
    pts = pts[(pts > 0).all(axis=1) & np.isfinite(pts).all(axis=1)]
    pts = pts.sort_values(column)
    if len(pts) < 2:
        return None
    x, xp = np.asarray(values, dtype=float), pts[column].to_numpy()
    if column != "objective_psnr":
        # A measured relative error can legitimately be zero (exact
        # reconstruction).  In log space it lies below every positive point
        # on the reference curve, so let np.interp select the left endpoint
        # without reporting the expected log(0) divide-by-zero warning.
        with np.errstate(divide="ignore", invalid="ignore"):
            x, xp = np.log(x), np.log(xp)
    return np.exp(np.interp(x, xp, np.log(pts["objective_bpp"].to_numpy())))


class Plot(BasePlot):
    name = "Rate Distortion"
    type = "scatter"
    options = {
        "dataset": _datasets,
        "objective": ...,
        "X": _x_values,
        "Y": ["PSNR", "Relative Max Error"],
    }

    def plot(self, df, dataset, objective, X, Y):
        plots = []

        df = df[df["objective_name"] == objective]
        # A base name selects all the variants of that dataset.
        df = df[df["dataset_name"].str.split("[", n=1).str[0] == dataset]
        df = df.assign(base_name=solver_label(df))
        if "p_solver_pwe" in df.columns:
            # Lossless run: plot it at its requested error bound, not at 0.
            err = df["objective_relative_max_error"]
            df["objective_relative_max_error"] = err.mask(
                err == 0, df["p_solver_pwe"].astype(float)
            )

        # One point per parameter config (solver_name), averaged over the
        # variants: same aggregate as the saving tables.
        columns = [
            "objective_psnr", "objective_relative_max_error", "objective_bpp",
        ]
        pts = variant_mean(
            df, ["base_name", "solver_name"], columns
        ).droplevel("base_dataset")

        if Y == "Relative Max Error":
            y_column = "objective_relative_max_error"
        elif Y == "PSNR":
            y_column = "objective_psnr"
        else:
            raise ValueError(f"Unknown Y value {Y!r}")

        for solver, solver_pts in pts.groupby("base_name"):
            bpp = solver_pts["objective_bpp"]
            psnr = solver_pts["objective_psnr"]
            y_val = solver_pts[y_column]

            if X == "Bits-Per-Point":
                x_val = bpp
            elif X == "PSNR":
                x_val = psnr
            elif X == RELATIVE:
                ref_bpp = _sz3_bpp_at(pts, y_column, y_val.to_numpy())
                if ref_bpp is None:
                    return []
                x_val = 100 * (bpp - ref_bpp) / ref_bpp
            else:
                raise ValueError(f"Unknown X value {X!r}")

            # A lossless run has zero error and infinite PSNR: neither fits
            # on a log axis, so drop it whatever the scale.
            keep = np.isfinite(x_val) & np.isfinite(y_val)
            if Y == "Relative Max Error":
                keep &= y_val > 0
            if X == "Bits-Per-Point":
                keep &= x_val > 0
            x_val, y_val = x_val[keep], y_val[keep]
            if not len(x_val):
                continue

            # Order points along the distortion axis: the rate is not always
            # monotonic in it (relative axis, lossless fallback at tight
            # bounds), and sorting on x would zigzag the curve.
            order = y_val.argsort()
            x_val = x_val.iloc[order]
            y_val = y_val.iloc[order]

            plots.append({
                "x": x_val.tolist(),
                "y": y_val.tolist(),
                "label": solver,
                "color": solver_color(self, solver),
                "marker": "o",
            })

        # Draw the focused solver last so it sits on top of the rest.
        plots.sort(key=lambda c: is_focus(c["label"]))

        return plots

    def get_metadata(self, df, dataset, objective, X, Y):
        xlabel = X
        if X == RELATIVE:
            xlabel = f"Rate gain vs {REFERENCE}"
        return {
            "title": dataset,
            "xlabel": xlabel,
            "ylabel": Y,
        }
