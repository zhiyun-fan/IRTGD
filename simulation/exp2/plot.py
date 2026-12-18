"""Plot mean error trajectories for each condition number."""
import argparse
from collections import defaultdict
import pickle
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

KAPPAS = [1.0, 5.0, 10.0]
METHOD_LABELS = {"srgd_blockwise": "IRTGD", "rgd_entrywise": "RGD"}
METHOD_COLORS = {"srgd_blockwise": "tab:blue", "rgd_entrywise": "tab:orange"}
ETA_ORDER = {"srgd_blockwise": [0.1, 0.01, 0.001], "rgd_entrywise": [0.01, 0.001]}
ETA_LINESTYLES = {0.1: "-", 0.01: "--", 0.001: ":"}


def load_curves(directory):
    groups = defaultdict(list)
    for path in sorted(directory.glob("rep_*.pkl"), key=lambda p: int(p.stem.split("_")[1])):
        with path.open("rb") as stream:
            saved = pickle.load(stream)
        for row in saved["results"]:
            method, eta = row["method"], float(row["eta"])
            if eta not in ETA_ORDER[method]:
                continue
            error = np.asarray(row["history"]["error"], dtype=float)
            if row["selection_valid"] and row["convergence"] != -1 and np.isfinite(error).all():
                groups[float(row["kappa"]), method, eta].append(error)
    return {key: np.mean(np.stack(values), axis=0) for key, values in groups.items()}


def plot(curves, output):
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "axes.grid": True,
        "grid.linestyle": "--", "grid.alpha": 0.35, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), sharey=True)
    handles, labels = [], []
    for ax, kappa in zip(axes, KAPPAS):
        for method, etas in ETA_ORDER.items():
            for eta in etas:
                key = kappa, method, eta
                if key not in curves:
                    continue
                label = rf"{METHOD_LABELS[method]}, $\eta={eta:g}$"
                line, = ax.plot(np.arange(len(curves[key])), curves[key], color=METHOD_COLORS[method],
                                linestyle=ETA_LINESTYLES[eta], linewidth=1.25, label=label)
                if label not in labels:
                    handles.append(line)
                    labels.append(label)
        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylim(0, 0.5)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Mean relative estimation error", fontsize=12)
    for label, kappa, ax in zip(["(a)", "(b)", "(c)"], KAPPAS, axes):
        ax.text(0.5, -0.28, rf"{label} $\kappa={kappa:g}$", transform=ax.transAxes,
                ha="center", va="top", fontsize=13)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               ncol=len(labels), fontsize=10)
    fig.subplots_adjust(bottom=0.30, wspace=0.12)
    # Include the full rotated label, which extends above the short panels.
    fig.savefig(output, bbox_inches="tight",
                bbox_extra_artists=[axes[0].yaxis.label, *fig.legends])
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "result")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.output or HERE / "exp2.pdf").resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a .pdf file")
    curves = load_curves(args.results_dir)
    if not curves:
        parser.error(f"No valid curves in {args.results_dir}; pass --results-dir to select a different result directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    plot(curves, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
