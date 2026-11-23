from benchopt import BasePlot
from benchmark_utils.plot_utils import solver_color, solver_label


# One bar per compressor, median over every parameter config (pwe/eps/...)
# and repetition: the renderer takes the median of the "y" list.
METRICS = {
    "Compress time [s]": "objective_compress_time_s",
    "Decompress time [s]": "objective_decompress_time_s",
    "Compress RAM [MB]": "objective_compress_ram_peak_mb",
    "Decompress RAM [MB]": "objective_decompress_ram_peak_mb",
    "Compress VRAM [MB]": "objective_compress_vram_peak_mb",
    "Decompress VRAM [MB]": "objective_decompress_vram_peak_mb",
}


class Plot(BasePlot):
    name = "Metrics"
    type = "bar_chart"
    options = {
        "dataset": ...,
        "objective": ...,
        "metric": list(METRICS),
    }

    def plot(self, df, dataset, objective, metric):
        df = df[
            (df["dataset_name"] == dataset)
            & (df["objective_name"] == objective)
        ].copy()
        df["base_name"] = solver_label(df)

        column = METRICS[metric]
        if column not in df:
            return []

        plots = []
        for solver, df_solver in df.groupby("base_name"):
            values = df_solver[column].dropna().astype(float)
            if values.empty:
                continue
            plots.append({
                "y": [float(values.median())],
                "label": solver,
                "color": solver_color(self, solver),
            })

        return plots

    def get_metadata(self, df, dataset, objective, metric):
        return {
            "title": dataset.split('[')[0],
            "ylabel": metric,
        }
