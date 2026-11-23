"""Helpers shared by the plots in ``plots/``."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml


def solver_label(df):
    """Plot label of each run: the solver name plus its meaningful variant.

    A checkpoint given as
    ``"label=/path/to.pt"`` adds that label; when several unlabeled
    checkpoints are present, their run-directory names distinguish them.
    """
    name = df["solver_name"].str.split("[", n=1).str[0]

    # Read it off solver_name: p_solver_checkpoint is not in every plot's df.
    ckpt = df["solver_name"].str.extract(r"checkpoint=([^,\]]*)", expand=False)
    tag = ckpt.str.extract(r"^([^/=]*)=", expand=False)
    # A `named:` short label (no path) is its own tag; None is the default.
    short = ~ckpt.str.contains("[/=]", na=True) & (ckpt != "None")
    tag = tag.mask(short, ckpt)
    if ckpt.dropna().nunique() > 1:
        tag = tag.fillna(ckpt.str.rsplit("/", n=2).str[-2])

    # pandas 3: on an empty df these come out object vs str and won't concat.
    name, tag = name.astype(str), tag.fillna("").astype(str)
    return name.where(tag == "", name + " (" + tag + ")")


@lru_cache(maxsize=None)
def focus_solver():
    """Solver highlighted in the plots: ``focus:`` in
    ``config/plot_config.yml``."""
    config = Path(__file__).parent.parent / "config" / "plot_config.yml"
    if not config.exists():
        return ""
    return (yaml.safe_load(config.read_text()) or {}).get("focus", "")


def is_focus(label):
    """Whether a plot label is the focused solver (or one of its variants)."""
    focus = focus_solver()
    return bool(focus) and label.startswith(focus)


# Saturated warm colors for the focused solver's variants, pale cool ones for
# the rest, so the focus stands out whatever the number of competitors.
FOCUS_COLORS = ["#d62728", "#ff7f0e", "#8c1d18", "#e7298a", "#b8860b"]
OTHER_COLORS = [
    "#aec7e8", "#98df8a", "#c5b0d5", "#c49c94", "#c7c7c7", "#dbdb8d",
    "#9edae5",
]


def solver_color(plot, label):
    """Color of ``label`` in ``plot``: focus/pale palettes, or benchopt's."""
    if not focus_solver():
        return plot.get_style(label)["color"]
    # One index per palette, kept on the plot so colors stay stable per label.
    focus = is_focus(label)
    palette = FOCUS_COLORS if focus else OTHER_COLORS
    seen = plot.__dict__.setdefault("_palette_idx", {}).setdefault(focus, {})
    idx = seen.setdefault(label, len(seen))
    return palette[idx % len(palette)]


def sorted_datasets(df):
    """Dataset names ordered by rank, then name (unknown shape last)."""
    def key(dataset):
        shapes = df.loc[
            df["dataset_name"] == dataset, "objective_data_shape"
        ].dropna()
        return (len(shapes.iloc[0]) if len(shapes) else np.inf, dataset)

    return sorted(df["dataset_name"].unique(), key=key)


def pwe_solvers(df):
    """Labels of the solvers parametrized by an error bound (``pwe``)."""
    if "p_solver_pwe" not in df.columns:
        return []
    return sorted(solver_label(df[df["p_solver_pwe"].notna()]).unique())


def base_datasets(df):
    """Dataset names without their variant (``[...]``), in sorted order."""
    return list(dict.fromkeys(d.split("[")[0] for d in sorted_datasets(df)))


def variant_mean(df, by, columns, per_variant=False):
    """Median over repetitions, then mean over the variants of each dataset.

    Indexed by ``base_dataset`` then ``by``. The bpp is weighted by each
    variant's number of points: it is the dataset's total bits over its total
    points, i.e. the cost of compressing the whole dataset. A group missing
    a variant of its dataset is dropped: a mean over a subset of the
    variants is not comparable with one over all of them. With
    ``per_variant``, each variant is its own dataset: no mean.
    """
    name = df["dataset_name"]
    df = df.assign(
        base_dataset=name if per_variant else name.str.split("[", n=1).str[0],
        n_points=df["objective_data_shape"].map(np.prod).astype(float),
    )
    keys = ["base_dataset", *by]
    pts = (
        df.groupby(keys + ["dataset_name"])[columns + ["n_points"]]
        .median().astype(float).dropna()
    )
    w = pts.pop("n_points")
    groups = pts.groupby(level=keys)
    out = groups.mean()
    if "objective_bpp" in columns:
        bits = (pts["objective_bpp"] * w).groupby(level=keys).sum()
        out["objective_bpp"] = bits / w.groupby(level=keys).sum()
    n_variants = df.groupby("base_dataset")["dataset_name"].nunique()
    complete = groups.size().to_numpy() == n_variants.reindex(
        out.index.get_level_values("base_dataset")
    ).to_numpy()
    return out[complete]


def rd_curve(pts):
    """(psnr, bpp) per parameter config, sorted by increasing psnr.

    The bpp is the lower envelope: the cheapest config reaching at least
    that psnr. A config beaten on both axes (e.g. SZ3 at loose bounds,
    where its rate hits the header floor) would otherwise overstate it.
    """
    pts = pts[(pts["objective_bpp"] > 0) & np.isfinite(pts).all(axis=1)]
    pts = pts.sort_values("objective_psnr")
    x = pts["objective_psnr"].to_numpy()
    y = np.minimum.accumulate(pts["objective_bpp"].to_numpy()[::-1])[::-1]
    return (x, y) if len(x) >= 2 else None


def bpp_at_psnr(curve, psnr):
    """Bpp at each target psnr, log-interpolated along an ``rd_curve``."""
    x, y = curve
    return np.exp(np.interp(psnr, x, np.log(y)))


def select(s, dataset, solver):
    """Rows of a ``variant_mean`` result for one dataset and solver.

    Empty, indexed like a match would be, if that pair was not run.
    """
    try:
        return s.loc[(dataset, solver)]
    except KeyError:
        return s.iloc[:0].droplevel([0, 1])


def mark_best(rows):
    """Bold the best gain of each dataset column, underline the runner-up."""
    for row in rows:
        if is_focus(row[0]):
            row[0] = f"**{row[0]}**"
    for col in range(1, len(rows[0]) if rows else 0):
        ranked = sorted(
            (r[col], i) for i, r in enumerate(rows) if np.isfinite(r[col])
        )
        for (value, i), mark in zip(ranked[:2], ("**{}**", "__{}__")):
            rows[i][col] = mark.format(value)
        for row in rows:
            if not isinstance(row[col], str) and not np.isfinite(row[col]):
                row[col] = "/"
    return rows
