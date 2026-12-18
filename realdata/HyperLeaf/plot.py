#!/usr/bin/env python3
"""Render the single paper figure from the archived HyperLeaf full-cohort fit."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "irstgd_matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "irstgd_plot_cache"))

from analyze import HERE, read_archive
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_paper_figure(archive, output_dir):
    """Preserve the manuscript's spatial-overlay and spectral-energy styling."""
    coefficient, raw = archive["coefficient"], archive["raw"]
    occupancy = np.zeros(coefficient.shape[:2])
    for row in range(len(raw)):
        occupancy += np.any(raw[row] > 0, axis=2)
    occupancy /= len(raw)
    spatial = np.sqrt(np.sum(coefficient ** 2, axis=2))
    spectral_energy = np.sum(coefficient ** 2, axis=(0, 1))
    share = 100 * spectral_energy / spectral_energy.sum()
    bands = np.flatnonzero(np.any(coefficient != 0, axis=(0, 1)))
    plt.rcParams.update({"font.size": 13, "axes.labelsize": 16,
                         "xtick.labelsize": 13, "ytick.labelsize": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained",
                             gridspec_kw={"width_ratios": [1.12, 1]})
    fig.get_layout_engine().set(wspace=.08)
    ax = axes[0]
    ax.imshow(occupancy, cmap="Greys", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    image = ax.imshow(np.ma.masked_where(spatial == 0, spatial), cmap="magma", vmin=0,
                      aspect="auto", interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=.037, pad=.025)
    ax.set(xlabel="Spatial column", ylabel="Spatial row")
    ax.set_xticks(np.arange(0, 176, 25))
    ax.set_yticks([0, 5, 10, 15, 20])
    ax = axes[1]
    ax.bar(np.arange(len(share)), share, width=.85, color="#1976a3")
    ax.plot(bands, np.zeros(len(bands)), "|", color="#1976a3", ms=7, clip_on=False)
    ax.set(xlabel="Spectral band", ylabel="Coefficient energy (%)", xlim=(-1, 102), ylim=(0, 18))
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([0, 5, 10, 15])
    ax.grid(axis="y", color="#e7ebef", linewidth=.6)
    ax.set_axisbelow(True)
    for ax, label in zip(axes, ("(A)", "(B)")):
        ax.set_title(label, loc="left", pad=8, fontsize=16)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "HyperLeaf_fitted_A.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=HERE / "result")
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without creating a PDF")
    args = parser.parse_args()
    archive = read_archive(args.result_dir, args.data_dir)
    if args.check_only:
        result = dict(status="passed", full_fit=archive["summary"]["full_fit"], written=[])
    else:
        result = dict(status="passed", written=[str(plot_paper_figure(archive, args.output_dir))])
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
