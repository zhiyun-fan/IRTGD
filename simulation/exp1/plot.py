"""Plot sample-size error curves and fitted slopes."""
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

COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
          "#9467bd", "#8c564b", "#e377c2", "#7f7f7f")


def load_curves(directory):
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted(directory.glob("rep_*.pkl")):
        with path.open("rb") as stream:
            saved = pickle.load(stream)
        for row in saved["results"]:
            error = row["final_error"]
            if row["fit_valid"] and error is not None and np.isfinite(error) and error > 0:
                groups[row["epsilon"]][row["n"]].append(float(error))
    curves = []
    for epsilon, group in sorted(groups.items()):
        ns = sorted(group)
        x = np.log(ns)
        # Average log errors across repetitions, then shift the first point to zero.
        means = np.log(np.column_stack([group[n] for n in ns])).mean(axis=0)
        curves.append(dict(epsilon=epsilon, x=x, y=means - means[0],
                           slope=np.polyfit(x, means, 1)[0]))
    return curves


def plot(curves, output):
    epsilons = [curve["epsilon"] for curve in curves]
    # Layout and typography from the original exp1 paper plotting notebook.
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 10,
                         "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.42,
                         "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    for color, curve in zip(COLORS, curves):
        ax0.plot(curve["x"], curve["y"], color=color, linewidth=1.25,
                 label=rf"$\epsilon={curve['epsilon']:g}$")

    ax1.plot(epsilons, [curve["slope"] for curve in curves], color=COLORS[0],
             linewidth=1.5, marker="o", markersize=5,
             markerfacecolor="white", markeredgewidth=1)
    ax1.axhline(-0.5, color="0.25", linestyle="--", linewidth=1.05, label=r"$-1/2$")
    ax1.axvline(1, color="0.45", linestyle=":", linewidth=1)
    ax0.set_xlabel(r"$\log(n)$", fontsize=14)
    ax0.set_ylabel("Shifted log estimation error", fontsize=14)
    ax0.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.9,
               facecolor="white", edgecolor="0.82")
    ax1.set_xlabel(r"$\epsilon$", fontsize=14)
    ax1.set_ylabel("Fitted slope", fontsize=14)
    ax1.legend(loc="best", fontsize=9, frameon=True, framealpha=0.9,
               facecolor="white", edgecolor="0.82")
    for ax, label in zip((ax0, ax1), ("(a)", "(b)")):
        ax.tick_params(labelsize=11)
        ax.text(0.5, -0.25, label, transform=ax.transAxes,
                ha="center", va="top", fontsize=13)
    fig.subplots_adjust(bottom=0.24, wspace=0.30)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "result")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.output or HERE / "exp1.pdf").resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a .pdf file")
    output.parent.mkdir(parents=True, exist_ok=True)
    curves = load_curves(args.results_dir)
    if not curves:
        parser.error(f"No valid curves in {args.results_dir}")
    plot(curves, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
