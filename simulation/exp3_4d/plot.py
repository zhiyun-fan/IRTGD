"""Draw the complete six-method paper figure from this archive's merged results."""
import argparse
from pathlib import Path
import pickle
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "irtgd_formal_mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "irtgd_formal_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cbook import boxplot_stats
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
FOUR_WAY = True
METHODS = {
    "srgd_blockwise": ("IRTGD", "#1f77b4"),
    "rgd_entrywise": ("RGD", "#ff7f0e"),
    "srgd_dense": ("IRTGD-dense", "#d62728"),
    "huber_gd": ("Huber-GD", "#9467bd"),
    "srgd_noclip": ("ScaledGD", "#8c564b"),
    "gd_noclip": ("GD", "#7f7f7f"),
}
SCENARIOS = [
    ("heavy", "heavy", "X: heavy-tailed, e: heavy-tailed"),
    ("heavy", "normal", "X: heavy-tailed, e: Gaussian"),
    ("normal", "heavy", "X: Gaussian, e: heavy-tailed"),
    ("normal", "normal", "X: Gaussian, e: Gaussian"),
]


def valid(row):
    error = row["final_error"]
    return bool(row["selection_valid"] and row["fit_valid"] and error is not None
                and np.isfinite(error) and error >= 0)


def load_results(directory):
    """Validate coverage, retaining every valid method independently of other methods."""
    directory = Path(directory)
    expected = ({f"seed_{seed}.pkl" for seed in range(200)} if FOUR_WAY else
                {f"rep_{seed}_x_{x}_e_{e}.pkl" for x, e, _ in SCENARIOS for seed in range(200)})
    pattern = "seed_*.pkl" if FOUR_WAY else "rep_*_x_*_e_*.pkl"
    paths = {path.name: path for path in directory.glob(pattern)}
    if set(paths) != expected:
        raise ValueError(f"Expected {len(expected)} complete cases in {directory}; "
                         f"missing={len(expected - set(paths))}, extra={len(set(paths) - expected)}")
    rows = []
    for name, path in sorted(paths.items()):
        with path.open("rb") as stream:
            record = pickle.load(stream)
        settings = record["settings"]
        seed = settings["seed"] if FOUR_WAY else settings["rep_id"]
        x, e = ("heavy", "heavy") if FOUR_WAY else (settings["x_type"], settings["noise_type"])
        expected_name = f"seed_{seed}.pkl" if FOUR_WAY else f"rep_{seed}_x_{x}_e_{e}.pkl"
        methods = [r["method"] for r in record["results"]]
        if name != expected_name or record["status"] != "completed" or \
                len(methods) != len(METHODS) or set(methods) != set(METHODS) or \
                set(record["completed_methods"]) != set(METHODS):
            raise ValueError(f"Incomplete or mismatched six-method result: {path}")
        for row in record["results"]:
            if valid(row):
                rows.append({"x_type": x, "noise_type": e, "seed": int(seed),
                             "method": row["method"], "final_error": float(row["final_error"])})
    return pd.DataFrame(rows)


def plot(frame, output):
    sns.set_theme(style="whitegrid", font_scale=1.15,
                  rc={"axes.grid": True, "grid.linestyle": "--", "grid.alpha": .35})
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    if FOUR_WAY:
        fig, ax = plt.subplots(figsize=(11.6, 6.15))
        axes = [ax]
        fig.subplots_adjust(left=.11, right=.98, bottom=.14, top=.97)
        scenarios = SCENARIOS[:1]
    else:
        fig, arr = plt.subplots(2, 2, figsize=(18.5, 8.25), sharey=True)
        axes = arr.ravel()
        scenarios = SCENARIOS
    for i, (ax, (x, e, title)) in enumerate(zip(axes, scenarios)):
        sub = frame[(frame.x_type == x) & (frame.noise_type == e)]
        for pos, (method, (label, color)) in enumerate(METHODS.items(), 1):
            values = sub.loc[sub.method == method, "final_error"].to_numpy()
            if not len(values):
                raise ValueError(f"No valid results for {x}/{e}/{method}")
            artists = ax.bxp(boxplot_stats(values, whis=1.5), positions=[pos], widths=.65,
                showfliers=False, patch_artist=True, manage_ticks=False,
                medianprops={"color": "#333333", "linewidth": 1.4},
                boxprops={"edgecolor": "#555555", "linewidth": 1.1},
                whiskerprops={"color": "#555555"}, capprops={"color": "#555555"})
            artists["boxes"][0].set_facecolor(sns.desaturate(color, .75))
        ax.set_xlim(.4, 6.6)
        ax.set_xticks([])
        ax.set_ylabel("Final relative error", fontsize=18 if FOUR_WAY else 19)
        ax.tick_params(axis="y", labelsize=13 if FOUR_WAY else 15)
        ax.set_axisbelow(True)
        ax.grid(False, axis="x")
        if not FOUR_WAY:
            ax.text(.5, -.075, f"({chr(97 + i)}) {title}", transform=ax.transAxes,
                    ha="center", va="top", fontsize=20)
        ax.relim()
        ax.autoscale_view(scalex=False)
    if not FOUR_WAY:
        for ax in axes:
            ax.set_yscale("log")
            ax.grid(True, which="minor", axis="y", linestyle="--", alpha=.18)
    handles = [Patch(facecolor=sns.desaturate(color, .75), edgecolor=".25", label=label)
               for label, color in METHODS.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .025 if FOUR_WAY else .014),
               ncol=6, frameon=False, fontsize=14 if FOUR_WAY else 20,
               handlelength=1.15, columnspacing=.8, handletextpad=.4)
    if not FOUR_WAY:
        fig.tight_layout(rect=(0, .075, 1, .97), h_pad=.55, w_pad=1.35)
    fig.savefig(output, bbox_inches=None if FOUR_WAY else "tight", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "result")
    parser.add_argument("--output", type=Path, default=HERE / "exp3_4d.pdf")
    args = parser.parse_args()
    frame = load_results(args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(frame, args.output)
    print(f"Saved {args.output}; {len(frame)} valid method records, independently filtered by method")


if __name__ == "__main__":
    main()
