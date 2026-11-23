import numpy as np

from benchopt import BasePlot
from benchmark_utils.plot_utils import (
    base_datasets, is_focus, pwe_solvers, select, solver_color, solver_label,
    variant_mean,
)


QUANTILES = ["10%-90%", "20%-80%", "30%-70%", "std"]


def _curve(pts):
    """(achieved error, bpp) per config, in log space, sorted.

    Only used for the solvers that give no error bound: their bpp at a
    bound can only be estimated along this curve.
    """
    pts = pts[["objective_relative_max_error", "objective_bpp"]]
    pts = pts[(pts > 0).all(axis=1) & np.isfinite(pts).all(axis=1)]
    pts = pts.sort_values("objective_relative_max_error")
    if len(pts) < 2:
        return None
    return (
        np.log(pts["objective_relative_max_error"].to_numpy()),
        np.log(pts["objective_bpp"].to_numpy()),
    )


def _bpp_at(curve, targets):
    """Bpp at each target error, log-log interpolated. No extrapolation."""
    x, y = curve
    t = np.log(targets)
    out = np.exp(np.interp(t, x, y))
    out[(t < x[0]) | (t > x[-1])] = np.nan
    return out


class Plot(BasePlot):
    name = "Global Savings"
    type = "scatter"
    options = {
        "objective": ...,
        "reference": pwe_solvers,
        "quantile": QUANTILES,
    }

    def plot(self, df, objective, reference, quantile):
        df = df[df["objective_name"] == objective].copy()
        if "p_solver_pwe" not in df.columns:
            return []
        df["base_name"] = solver_label(df)
        # Bounds are stored as strings ("1e-3"): compare them as numbers.
        df["p_solver_pwe"] = df["p_solver_pwe"].astype(float)

        # One point per error bound: those the reference was actually run at.
        targets = np.sort(
            df.loc[df["base_name"] == reference, "p_solver_pwe"]
            .dropna().astype(float).unique()
        )
        if not len(targets):
            return []

        # Bpp per error bound, and the achieved (error, bpp) curve of the
        # solvers without one, both averaged over the variants of a dataset:
        # one gain per dataset, on the cost of compressing all of it.
        bounded = variant_mean(
            df[df["p_solver_pwe"].notna()], ["base_name", "p_solver_pwe"],
            ["objective_bpp"],
        )["objective_bpp"]
        achieved = variant_mean(
            df, ["base_name", "solver_name"],
            ["objective_relative_max_error", "objective_bpp"],
        )
        with_pwe = set(bounded.index.unique("base_name"))
        ref_bpp = {
            dataset: ref.reindex(targets).to_numpy()
            for dataset in bounded.index.unique("base_dataset")
            if len(ref := select(bounded, dataset, reference))
        }

        plots = []
        for solver in sorted(set(df["base_name"])):
            # No error bound to run at: read the bpp off the achieved curve.
            estimated = solver not in with_pwe
            gains = []
            for dataset, ref in ref_bpp.items():
                if estimated:
                    curve = _curve(select(achieved, dataset, solver))
                    if curve is None:
                        continue
                    cur = _bpp_at(curve, targets)
                else:
                    cur = select(bounded, dataset, solver)
                    if not len(cur):
                        continue
                    cur = cur.reindex(targets).to_numpy()
                gains.append(100 * (cur - ref) / ref)
            if not gains:
                continue
            # Datasets in rows: a bound missing on a dataset drops out.
            g = np.vstack(gains)
            keep = np.isfinite(g).any(axis=0)
            g, y = g[:, keep], targets[keep]
            if not len(y):
                continue
            mean = np.nanmean(g, axis=0)
            if quantile == "std":
                std = np.nanstd(g, axis=0)
                low, high = mean - std, mean + std
            else:
                q = float(quantile.split("%")[0]) / 100
                low, high = np.nanquantile(g, (q, 1 - q), axis=0)
            label = f"{solver} *" if estimated else solver
            plots.append({
                "x": mean.tolist(),
                "y": y.tolist(),
                "x_low": low.tolist(),
                "x_high": high.tolist(),
                "label": label,
                "color": solver_color(self, solver),
                "marker": "o",
            })

        # Draw the focused solver last so it sits on top of the rest.
        plots.sort(key=lambda c: is_focus(c["label"]))

        return plots

    def get_metadata(self, df, objective, reference, quantile):
        n = len(base_datasets(df[df["objective_name"] == objective]))
        band = quantile if quantile == "std" else f"{quantile} quantiles"
        return {
            "title": (
                f"Mean rate gain vs {reference} over {n} datasets "
                f"(%, lower is better, {band} over datasets)\n"
                f" * means estimated at the reference bounds"
            ),
            "xlabel": f"Rate gain vs {reference} (%)",
            "ylabel": "Error bound",
        }
