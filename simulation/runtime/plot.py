"""Plot runtime components and geometry overhead across ranks."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "irtgd_formal_mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "irtgd_formal_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

STAGES = ("gradient", "gram", "normalization", "clipping_averaging",
          "denormalization", "parameter_update", "thresholding")


def load_timings(directory):
    cfg = json.loads((directory / "config.json").read_text())["settings"]
    groups = defaultdict(list)
    for path in sorted(directory.glob("rep_*_r*.json")):
        saved = json.loads(path.read_text())
        if saved["settings"] != cfg:
            raise ValueError(f"Mixed experiment settings or source hashes: {path}")
        fit = saved["result"]
        if not fit["fit_valid"]:
            continue
        run = {name: fit["stage_seconds"][name] / cfg["steps"] for name in STAGES}
        run["other"] = fit["iteration_other_seconds"] / cfg["steps"]
        run["total"] = fit["iteration_seconds"] / cfg["steps"]
        groups[saved["rank"]].append(run)
    rows = []
    for rank in cfg["ranks"]:
        runs = groups[rank]
        if len(runs) < 2:
            raise ValueError(f"Rank {rank} needs at least two valid repetitions for the original SD plot")
        row = dict(rank=rank)
        for name in (*STAGES, "other"):
            row[name + "_seconds_per_step_mean"] = np.mean([run[name] for run in runs])
        totals = [run["total"] for run in runs]
        row["seconds_per_step_mean"] = np.mean(totals)
        row["seconds_per_step_sd"] = np.std(totals, ddof=1)
        for name in ("gram", "normalization", "denormalization", "combined"):
            names = ("gram", "normalization", "denormalization") if name == "combined" else (name,)
            shares = [sum(run[n] for n in names) / run["total"] for run in runs]
            row[name + "_share_mean"] = np.mean(shares)
            row[name + "_share_sd"] = np.std(shares, ddof=1)
        rows.append(row)
    return rows


def plot(rows, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelsize": 14, "axes.titlesize": 13, "legend.fontsize": 12,
                         "pdf.fonttype": 42, "axes.titlepad": 10,
                         "axes.labelpad": 7})
    x = np.arange(len(rows))
    colors = ["#4477AA", "#AA3377", "#66CCEE", "#EE7733", "#228833", "#6B4C3B", "#CCBB44", "#BBBBBB"]
    names = (*STAGES, "other")
    labels = ("Partial gradients", "Gram & matrix roots", "Normalization",
              "Clipping & averaging", "Denormalization", "Parameter update", "Intrinsic thresholding", "Other")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.5))
    bottom = np.zeros(len(rows))
    for name, label, color in zip(names, labels, colors):
        heights = np.array([r[name + "_seconds_per_step_mean"] for r in rows]) * 1000
        axes[0].bar(x, heights, bottom=bottom, label=label, color=color, width=.65)
        bottom += heights
    axes[0].errorbar(x, [r["seconds_per_step_mean"] * 1000 for r in rows],
                    yerr=[r["seconds_per_step_sd"] * 1000 for r in rows],
                    fmt="none", color="black", capsize=3, linewidth=1)
    axes[0].set_ylabel("Mean time per iteration (ms)")
    for name, label, color in zip(("gram", "normalization", "denormalization", "combined"),
                                  ("Gram & roots", "Normalization", "Denormalization", "Combined"),
                                  (colors[1], colors[2], colors[4], "#222222")):
        axes[1].errorbar(x, [100 * r[name + "_share_mean"] for r in rows],
                        yerr=[100 * r[name + "_share_sd"] for r in rows],
                        marker="o", label=label, color=color, capsize=3,
                        linestyle="--" if name == "combined" else "-")
    axes[1].set_ylabel("Share of iteration time (%)")
    axes[1].legend(frameon=False)
    for ax, label in zip(axes, ("(a)", "(b)")):
        ax.set_title(label, loc="left")
        ax.set_xticks(x, [str(r["rank"]) for r in rows])
        ax.set_xlabel("rank")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E7EB", linewidth=.6)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.5, .015),
               ncol=4, frameon=False, columnspacing=1.6)
    fig.subplots_adjust(left=.075, right=.98, bottom=.24, top=.91, wspace=.28)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", "--result-dir", type=Path, default=HERE / "result")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.output or HERE / "sim_runtime.pdf").resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a .pdf file")
    output.parent.mkdir(parents=True, exist_ok=True)
    plot(load_timings(args.results_dir), output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
