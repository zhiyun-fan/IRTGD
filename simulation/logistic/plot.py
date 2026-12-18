"""Draw the two Logistic paper figures from this archive's complete results.

No training or cross-validation is performed. All four condition numbers remain
in the result files; the paper displays trajectory kappa=1,5 and final kappa=1.
"""
import argparse
import os
from pathlib import Path
import pickle
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "irtgd_logistic_plot"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "irtgd_logistic_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
KAPPAS = (1., 5.)
ETAS = {"IRTGD": (.2, .02, .002), "RGD": (.02, .002)}
METHODS = ("IRTGD", "RGD", "ScGD", "IRTGD-dense")
LABELS = {"IRTGD": "IRTGD", "RGD": "RGD", "ScGD": "ScaledGD", "IRTGD-dense": "IRTGD-dense"}
COLORS = {"IRTGD": "tab:blue", "RGD": "tab:orange", "ScGD": "#66c2a5", "IRTGD-dense": "#cc79a7"}
STYLES = {.2: "-", .02: "--", .002: ":"}
REPS = tuple(range(200))


def load(results_dir, experiment):
    directory = Path(results_dir) / experiment
    paths = sorted(directory.glob("rep_*.pkl"), key=lambda p: int(p.stem[4:]))
    if [int(p.stem[4:]) for p in paths] != list(REPS):
        raise ValueError(f"Expected repetitions 0–199 in {directory}")
    trajectory = experiment == "logi_trajectory"
    expected = {(k, m, e) for k in (1., 2., 5., 10.)
                for m in ("IRTGD", "RGD") for e in (.2, .02, .002)} if trajectory else {
                (k, m) for k in (1., 2., 5., 10.) for m in METHODS}
    objects = {}
    for path in paths:
        with path.open("rb") as stream:
            saved = pickle.load(stream)
        rep = int(path.stem[4:])
        if saved["settings"]["rep_id"] != rep:
            raise ValueError(f"Repetition mismatch in {path}")
        rows = {}
        for row in saved["results"]:
            key = (float(row["kappa"]), row["method"])
            if trajectory:
                key += (float(row["eta"]),)
            error = np.asarray(row["history"]["error"])
            if (key in rows or row["rep_id"] != rep or row["n_iter"] != 500
                    or row["convergence"] == -1 or len(error) != 501
                    or not np.isfinite(error).all()
                    or not np.isfinite(row["final_error"]) or row["final_error"] <= 0):
                raise ValueError(f"Incomplete or invalid result {key} in {path}")
            np.testing.assert_allclose(error[-1], row["final_error"], rtol=1e-12, atol=1e-12)
            rows[key] = row
        if set(rows) != expected:
            raise ValueError(f"Parameter/method grid mismatch in {path}")
        objects[rep] = {"settings": saved["settings"], "rows": rows}
    return objects


def save(fig, output, stem):
    extra = [ax.yaxis.label for ax in fig.axes] + list(fig.legends)
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight", bbox_extra_artists=extra)
    plt.close(fig)



def curve(data, key):
    return np.mean(np.stack([data[rep]["rows"][key]["history"]["error"] for rep in REPS]), axis=0)


def values(data, method):
    return np.array([data[rep]["rows"][(1., method)]["final_error"] for rep in REPS])


def trajectory_axes(axes, means):
    handles, labels = [], []
    for ax, kappa in zip(axes, KAPPAS):
        for method, etas in ETAS.items():
            for eta in etas:
                label = rf"{method}, $\eta={eta:g}$"
                y = means[(kappa, method, eta)]
                line, = ax.plot(np.arange(len(y)), y, color=COLORS[method],
                                linestyle=STYLES[eta], linewidth=1.35, label=label)
                if label not in labels:
                    labels.append(label)
                    handles.append(line)
        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylim(0, .70)
        ax.tick_params(labelsize=10)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Mean relative estimation error", fontsize=12)
    return handles, labels


def format_box_axis(ax):
    ax.set_xlabel("")
    ax.set_ylabel("Final relative estimation error", fontsize=12)
    ax.set_yscale("log")
    ax.set_ylim(.12, 1.2)
    ax.grid(True, which="minor", axis="y", linestyle="--", alpha=.18)
    ax.grid(True, which="major", axis="y", linestyle="--", alpha=.35)
    ax.tick_params(axis="y", labelsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def draw(output, new_means, final_new):
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "axes.grid": True,
                         "grid.linestyle": "--", "grid.alpha": .35, "legend.frameon": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9., 3.6), sharey=True)
    handles, labels = trajectory_axes(axes, new_means)
    for label, kappa, ax in zip(("(a)", "(b)"), KAPPAS, axes):
        ax.text(.5, -.25, rf"{label} $\kappa={kappa:g}$", transform=ax.transAxes,
                ha="center", va="top", fontsize=13)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.025), ncol=5, fontsize=9.5)
    fig.subplots_adjust(bottom=.28, wspace=.10)
    save(fig, output, "logistic_exp2")

    sns.set_theme(style="whitegrid", font_scale=1.1,
                  rc={"grid.linestyle": "--", "grid.alpha": .35, "pdf.fonttype": 42})
    frame = pd.DataFrame([{"method": LABELS[m], "error": error}
                          for m in METHODS for error in values(final_new, m)])
    order = [LABELS[m] for m in METHODS]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=frame, x="method", y="error", hue="method", order=order, hue_order=order,
                palette={LABELS[m]: COLORS[m] for m in METHODS}, ax=ax,
                showfliers=False, whis=1.5, width=.62, dodge=False, legend=False)
    format_box_axis(ax)
    ax.tick_params(axis="x", labelsize=11)
    fig.tight_layout()
    save(fig, output, "logistic_exp3")




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "result")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    trajectory = load(args.results_dir, "logi_trajectory")
    final = load(args.results_dir, "logi_finalerrors")
    means = {(k, m, e): curve(trajectory, (k, m, e))
             for k in KAPPAS for m, etas in ETAS.items() for e in etas}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    draw(output, means, final)
    print(f"Saved {output / 'logistic_exp2.pdf'}")
    print(f"Saved {output / 'logistic_exp3.pdf'}")


if __name__ == "__main__":
    main()
