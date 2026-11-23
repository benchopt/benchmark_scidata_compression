import numpy as np
import pandas as pd

from benchopt import BasePlot
from benchmark_utils.plot_utils import (
    mark_best, sorted_datasets, pwe_solvers, select, solver_label,
    variant_mean,
)


def _bpp_interp(pts, targets):
    """Bpp a non-`pwe` solver would reach at each target error bound.

    Log-log interpolation of its own (achieved error, bpp) curve. Targets
    outside the measured range give NaN: no extrapolation.
    """
    curve = (
        pts.groupby("objective_relative_max_error")["objective_bpp"]
        .median().sort_index()
    )
    x, y = np.asarray(curve.index, float), np.asarray(curve.values, float)
    keep = (x > 0) & np.isfinite(x) & (y > 0) & np.isfinite(y)
    x, y = np.log(x[keep]), np.log(y[keep])
    if len(x) < 2:
        return pd.Series(np.nan, index=targets)
    t = np.log(np.asarray(targets, float))
    out = np.exp(np.interp(t, x, y))
    out[(t < x[0]) | (t > x[-1])] = np.nan
    return pd.Series(out, index=targets)


def _bpp_extrap(bpp, targets):
    """Bpp a `pwe` solver would reach at tighter bounds than it could run.

    Linear in log(bound) through its two tightest measured bounds: the
    high-rate regime, ~log2(10) bits per decade. Looser targets give NaN.
    Only reliable about one decade past the measured bounds.
    """
    x = np.log(np.asarray(bpp.index, float))
    i0, i1 = np.argsort(x)[:2]
    y = bpp.to_numpy()
    t = np.log(np.asarray(targets, float))
    out = y[i0] + (t - x[i0]) * (y[i1] - y[i0]) / (x[i1] - x[i0])
    return pd.Series(np.where(t < x[i0], out, np.nan), index=targets)


class Plot(BasePlot):
    name = "Saving Rate-Error"
    type = "table"
    options = {
        "objective": ...,
        "reference": pwe_solvers,
    }

    def plot(self, df, objective, reference):
        df = df[df["objective_name"] == objective]
        if "p_solver_pwe" not in df.columns:
            return []
        df = df.assign(base_name=solver_label(df))
        # Bpp per error bound, and the achieved (error, bpp) curve of the
        # solvers without one, per dataset variant (field): no mean.
        bounded = variant_mean(
            df[df["p_solver_pwe"].notna()], ["base_name", "p_solver_pwe"],
            ["objective_bpp"], per_variant=True,
        )["objective_bpp"]
        achieved = variant_mean(
            df, ["base_name", "solver_name"],
            ["objective_relative_max_error", "objective_bpp"],
            per_variant=True,
        )
        with_pwe = pwe_solvers(df)

        datasets = sorted_datasets(df)
        rows = []
        for solver in sorted(set(df["base_name"]) - {reference}):
            # No error bound to run at: compare on the interpolated curve.
            no_pwe = solver not in with_pwe
            estimated = no_pwe
            cells = []
            for dataset in datasets:
                ref = select(bounded, dataset, reference)
                if no_pwe:
                    cur = _bpp_interp(
                        select(achieved, dataset, solver), ref.index
                    )
                else:
                    cur = select(bounded, dataset, solver)
                    # Bounds it could not run (e.g. JPEG-XL past 16-bit
                    # codes): extrapolate, so it averages the same bounds.
                    missing = ref.index.difference(cur.index)
                    if len(missing) and len(cur) >= 2:
                        cur = pd.concat([cur, _bpp_extrap(cur, missing)])
                        estimated |= cur[missing].notna().any()
                # Only error bounds run by both solvers are comparable.
                common = ref.index.intersection(cur.dropna().index)
                gain = 100 * (cur[common] - ref[common]) / ref[common]
                cells.append(float(gain.mean()) if len(common) else np.nan)
            rows.append([f"{solver} *" if estimated else solver] + cells)

        rows.append(
            [reference]
            + [
                0.0 if len(select(bounded, dataset, reference)) else np.nan
                for dataset in datasets
            ]
        )

        return mark_best(rows)

    def get_metadata(self, df, objective, reference):
        datasets = sorted_datasets(df[df["objective_name"] == objective])
        return {
            "title": (
                f"Mean rate gain vs {reference} "
                f"(%, lower is better)\n"
                f" * means inter/extrapolated at some reference bounds"
            ),
            "columns": ["Method"] + datasets,
            "default_order_ascending": False,
            "default_order_column": 1,
        }
