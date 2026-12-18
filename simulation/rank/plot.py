"""Plot the distribution of final errors by fitted rank."""
import argparse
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

RANKS = tuple(range(2, 9))


def load_errors(directory):
    directory = Path(directory)
    paths = sorted(directory.glob("job_*.pkl"))
    expected_files = {f"job_{task:03d}.pkl" for task in range(100)}
    if {path.name for path in paths} != expected_files:
        raise ValueError("Expected all 100 task files (job_000.pkl through job_099.pkl)")
    values = {rank: [] for rank in RANKS}
    true_rank = None
    settings = None
    seen = set()
    for path in paths:
        with path.open("rb") as stream:
            saved = pickle.load(stream)
        if settings is not None and saved["settings"] != settings:
            raise ValueError(f"Mixed experiment settings or source hashes: {path}")
        settings = saved["settings"]
        task = int(path.stem.split("_")[1])
        reps = [2 * task, 2 * task + 1]
        if saved["task_id"] != task or saved["rep_ids"] != reps or saved["status"] != "completed":
            raise ValueError(f"Incomplete or incorrect task mapping: {path}")
        if (settings["n"] != 2000 or tuple(settings["shape"]) != (30,) * 3
                or tuple(settings["fit_ranks"]) != RANKS or tuple(settings["true_rank"]) != (5,) * 3
                or settings["max_iter"] != 1000 or settings["qr_every"] != 0
                or settings["iht_rule"] != "current_state_gram" or settings["threads"] != 2):
            raise ValueError(f"Unexpected rank experiment configuration: {path}")
        expected = {(rep, rank) for rep in reps for rank in RANKS}
        actual = [(row["rep_id"], row["rank"]) for row in saved["results"]]
        if len(actual) != len(expected) or set(actual) != expected or seen.intersection(actual):
            raise ValueError(f"Missing, duplicate or out-of-task fits: {path}")
        seen.update(actual)
        true_rank = saved["settings"]["true_rank"][0]
        for row in saved["results"]:
            error = row["final_error"]
            if (row["task_id"] != task or row["truth_seed"] != 913 + row["rep_id"]
                    or row["data_seed"] != 2077 + 1000 * row["rep_id"]):
                raise ValueError(f"Incorrect fit seed or task identity: {path}")
            if row["fit_valid"] and (row["iterations_completed"] != 1000 or error is None
                                     or not np.isfinite(error)):
                raise ValueError(f"A valid fit has an incomplete budget or nonfinite error: {path}")
            if row["fit_valid"] and error is not None and np.isfinite(error):
                values[row["rank"]].append(float(error))
    return values, true_rank


def plot(groups, true_rank, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.labelsize": 16,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300})
    values = [groups[rank] for rank in RANKS]
    all_values = np.asarray([value for group in values for value in group])
    if not all_values.size:
        raise ValueError("No valid rank results to plot")
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    fig.subplots_adjust(left=.115, right=.98, bottom=.18, top=.96)
    boxes = ax.boxplot(values, positions=RANKS, widths=.55, whis=1.5, showfliers=True,
                       patch_artist=True,
                       boxprops={"linewidth": 1.2, "edgecolor": "#28516e"},
                       medianprops={"linewidth": 1.65, "color": "#17354a"},
                       whiskerprops={"linewidth": 1.1, "color": "#46677e"},
                       capprops={"linewidth": 1.1, "color": "#46677e"},
                       flierprops={"marker": "o", "markersize": 3.4,
                                   "markerfacecolor": "none", "markeredgecolor": "#52768e",
                                   "markeredgewidth": .8, "alpha": .75})
    for rank, box in zip(RANKS, boxes["boxes"]):
        box.set_facecolor("#75baa9" if rank == true_rank else "#bbd5e8")
    ax.set_xticks(RANKS, [str(r) for r in RANKS])
    ax.annotate("(true rank)", xy=(true_rank, 0), xycoords=ax.get_xaxis_transform(),
                xytext=(0, -22), textcoords="offset points", ha="center", va="top", fontsize=15)
    ax.set_xlabel(r"Fitting Tucker rank $(r,r,r)$", labelpad=27)
    ax.set_ylabel("Relative error")
    ax.set_xlim(1.45, 8.55)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=.65, alpha=.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, np.ceil(all_values.max() * 1.06 * 10) / 10)
    fig.savefig(output, facecolor="white")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", "--result-dir", type=Path, default=HERE / "result")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.output or HERE / "sim_rank.pdf").resolve()
    if output.suffix.lower() != ".pdf":
        parser.error("--output must be a .pdf file")
    output.parent.mkdir(parents=True, exist_ok=True)
    values, true_rank = load_errors(args.results_dir)
    plot(values, true_rank, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
