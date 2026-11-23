import numpy as np

from benchopt import BasePlot
from benchmark_utils.plot_utils import (
    bpp_at_psnr, mark_best, rd_curve, sorted_datasets, solver_label,
    variant_mean,
)


N_SAMPLES = 100


def _solvers(df):
    return sorted(solver_label(df).unique())


class Plot(BasePlot):
    name = "Saving Rate-Distortion"
    type = "table"
    options = {
        "objective": ...,
        "reference": _solvers,
    }

    def plot(self, df, objective, reference):
        # The curves do not depend on the reference: compute them once for
        # all the references. Keyed on id(df), which works as long as
        # benchopt keeps the same df alive across the option grid.
        key = (id(df), objective)
        cache = self.__dict__.setdefault("_curves", {})
        if key not in cache:
            df = df[df["objective_name"] == objective]
            df = df.assign(base_name=solver_label(df))
            labels = sorted(df["base_name"].unique())
            # One point per config and dataset variant (field): no mean.
            pts = variant_mean(
                df, ["base_name", "solver_name"],
                ["objective_psnr", "objective_bpp"], per_variant=True,
            )
            curves = {}
            for (dataset, solver), sub in pts.groupby(
                level=["base_dataset", "base_name"]
            ):
                if (c := rd_curve(sub)) is not None:
                    curves.setdefault(dataset, {})[solver] = c
            cache[key] = sorted_datasets(df), labels, curves
        datasets, labels, curves = cache[key]
        solvers = [s for s in labels if s != reference]

        # Common psnr range per dataset: every solver must cover it.
        ranges = {}
        for dataset, per_solver in curves.items():
            if reference not in per_solver or len(per_solver) < 2:
                continue
            lo = max(x[0] for x, _ in per_solver.values())
            hi = min(x[-1] for x, _ in per_solver.values())
            if lo < hi:
                ranges[dataset] = np.linspace(lo, hi, N_SAMPLES)

        rows = []
        for solver in solvers:
            row = [solver]
            for dataset in datasets:
                psnr = ranges.get(dataset)
                cur = curves.get(dataset, {}).get(solver)
                if psnr is None or cur is None:
                    row.append(np.nan)
                    continue
                ref_bpp = bpp_at_psnr(curves[dataset][reference], psnr)
                gain = 100 * (bpp_at_psnr(cur, psnr) - ref_bpp) / ref_bpp
                row.append(float(gain.mean()))
            rows.append(row)

        rows.append(
            [reference]
            + [0.0 if d in ranges else np.nan for d in datasets]
        )

        return mark_best(rows)

    def get_metadata(self, df, objective, reference):
        datasets = sorted_datasets(df[df["objective_name"] == objective])
        return {
            "title": (
                f"Mean rate gain vs {reference} at "
                f"equal PSNR (%, lower is better)"
            ),
            "columns": ["Method"] + datasets,
            "default_order_ascending": False,
            "default_order_column": 1,
        }
