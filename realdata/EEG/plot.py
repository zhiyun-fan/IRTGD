#!/usr/bin/env python3
"""Draw the four paper EEG PDFs from the self-contained formal archive."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "irstgd_matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "irstgd_plot_cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator, PercentFormatter
import numpy as np
from scipy.stats import kurtosis

from analyze import HERE, MAIN_RANK, RANKS, load_bundle, load_data, metric_summary, rank_group, spectrum


def plot_kurtosis(data, output):
    flat = data["X"].reshape(122, -1)
    groups = {}
    for value, name in ((0, "control"), (1, "alcoholic")):
        values = kurtosis(flat[data["y"] == value], axis=0, fisher=True, nan_policy="omit")
        groups[name] = values[np.isfinite(values)]
    all_values = np.concatenate(list(groups.values()))
    bins = np.linspace(np.min(all_values), np.max(all_values), 81)
    with plt.rc_context():
        plt.figure(figsize=(12, 4.8))
        for name, values in groups.items():
            plt.hist(values, bins=bins, alpha=.55, label=name, edgecolor="white", linewidth=.25)
        plt.axvline(0., color="black", linewidth=1.2, linestyle="--")
        plt.xlabel("Sample excess kurtosis", fontsize=18)
        plt.yscale("log")
        plt.ylabel("Number of tensor entries", fontsize=18)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.legend(fontsize=16, frameon=False)
        plt.tight_layout()
        plt.savefig(output, bbox_inches="tight")
        plt.close()


def plot_coefficients(coefficient, data, output):
    matrix = coefficient.reshape(coefficient.shape[0], -1)
    channels, frequencies, times = coefficient.shape
    ticks = np.arange(frequencies) * times + (times - 1) / 2
    channel_ticks = np.arange(0, channels, 4)
    vmax = np.quantile(np.abs(matrix), .99)
    with plt.rc_context():
        fig, ax = plt.subplots(figsize=(12, 6.5))
        image = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
        for boundary in range(times, frequencies * times, times):
            ax.axvline(boundary - .5, color="white", linewidth=.7, alpha=.75)
        ax.set_xlabel("Frequency blocks; time varies within each block", fontsize=18)
        ax.set_ylabel("Channel", fontsize=18)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{frequency:.2g}" for frequency in data["freqs"]], fontsize=14)
        ax.set_yticks(channel_ticks)
        ax.set_yticklabels(data["channels"][channel_ticks], fontsize=13)
        colorbar = fig.colorbar(image, ax=ax, fraction=.025, pad=.02)
        colorbar.set_label("Coefficient", fontsize=16)
        colorbar.ax.tick_params(labelsize=13)
        fig.tight_layout()
        fig.savefig(output, bbox_inches="tight")
        plt.close(fig)


RANK_STYLE = {"font.family": "DejaVu Sans", "font.size": 12, "axes.labelsize": 14,
              "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E6EC", linewidth=.8)
    ax.tick_params(axis="both", length=3, color="#9BA7B2", pad=7)
    for name in ("left", "bottom"):
        ax.spines[name].set_color("#9BA7B2")


def plot_spectrum(coefficient, output):
    spectra = spectrum(coefficient)
    styles = (("#0072B2", "o", "-"), ("#D55E00", "s", "--"), ("#009E73", "^", "-."))
    with plt.rc_context(RANK_STYLE):
        fig, ax = plt.subplots(figsize=(8.1, 4.5))
        fig.subplots_adjust(left=.14, right=.98, bottom=.19, top=.95)
        for mode, (row, rank, (color, marker, line)) in enumerate(zip(spectra, (5, 4, 4), styles), 1):
            ax.plot(range(1, rank + 1), row["cumulative_energy"][:rank], color=color,
                    marker=marker, linestyle=line, linewidth=1.8, markersize=6.5,
                    markerfacecolor="white", markeredgewidth=1.5, label=f"Mode {mode}", zorder=3)
        ax.set_xlim(.75, 5.2)
        ax.set_xticks(range(1, 6))
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_locator(MultipleLocator(.2))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.set_xlabel("Number of retained singular values", labelpad=12)
        ax.set_ylabel("Cumulative coefficient energy", labelpad=10)
        style_axis(ax)
        ax.legend(loc="lower right", frameon=False, fontsize=12, handlelength=2.8)
        fig.savefig(output, facecolor="white")
        plt.close(fig)


def plot_ranks(rows, output):
    styles = {"IRTGD": ("IRTGD", "#0072B2", "o"), "RGD": ("RGD", "#D55E00", "s"),
              "ScaledGD": ("ScaledGD", "#009E73", "D"), "IRTGD_dense": ("IRTGD-dense", "#CC79A7", "^"),
              "SparseInit": ("HOOI initialization", "#E69F00", "v")}
    with plt.rc_context(RANK_STYLE):
        fig, ax = plt.subplots(figsize=(8.1, 4.5))
        fig.subplots_adjust(left=.14, right=.98, bottom=.19, top=.95)
        positions = list(range(len(RANKS)))
        for method, (label, color, marker) in styles.items():
            values = [metric_summary(rank_group(rows, rank, method))["mean"] for rank in RANKS]
            ax.plot(positions, values, label=label, color=color, marker=marker,
                    linewidth=2.3 if method == "IRTGD" else 1.5, markersize=6 if method == "IRTGD" else 5,
                    markeredgecolor="white", markeredgewidth=.7, zorder=4 if method == "IRTGD" else 3)
        ax.axhline(metric_summary(rank_group(rows, MAIN_RANK, "LASSO"))["mean"], label="LASSO (rank-independent)",
                   color="#666666", linestyle="--", linewidth=1.5, zorder=2)
        ax.set_xticks(positions, ["(" + ",".join(map(str, rank)) + ")" for rank in RANKS])
        ax.set_xlim(-.45, len(RANKS) - .55)
        ax.set_ylim(.5, .9)
        ax.yaxis.set_major_locator(MultipleLocator(.1))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel(r"Tucker rank $(r_1,r_2,r_3)$", labelpad=12)
        ax.set_ylabel("Mean test AUC", labelpad=10)
        style_axis(ax)
        ax.legend(loc="lower left", bbox_to_anchor=(.01, .025), ncol=3, frameon=False,
                  fontsize=12, columnspacing=1.3, handlelength=2.2)
        fig.savefig(output, facecolor="white")
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", "--input", type=Path, default=HERE / "result")
    parser.add_argument("--data", type=Path, default=HERE / "data/eeg_tfr_S1_122.mat")
    parser.add_argument("--output-dir", "--output", type=Path, default=HERE)
    args = parser.parse_args(argv)
    rows = load_bundle(args.result_dir)["records"]
    data = load_data(args.data)
    models = {}
    for rank in ("322", "544"):
        with np.load(args.result_dir / f"full_{rank}.npz", allow_pickle=False) as saved:
            models[rank] = saved["coefficient_standardized"].copy()
        if models[rank].shape != (64, 9, 8) or not np.isfinite(models[rank]).all():
            raise ValueError(f"Invalid full-data coefficient tensor: {rank}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / name for name in ("EEG_kurt.pdf", "EEG_fitted_A.pdf",
                                                  "irtgd_rank544_cumulative_energy.pdf", "eeg_all_methods_rank_mean_auc.pdf")]
    plot_kurtosis(data, outputs[0])
    plot_coefficients(models["322"], data, outputs[1])
    plot_spectrum(models["544"], outputs[2])
    plot_ranks(rows, outputs[3])
    print(json.dumps({"pdfs": [str(path.resolve()) for path in outputs]}, indent=2))


if __name__ == "__main__":
    main()
