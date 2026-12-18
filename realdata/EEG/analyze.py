#!/usr/bin/env python3
"""Recompute the paper's EEG tables and numerical summaries from the archive."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import ttest_rel


HERE = Path(__file__).resolve().parent
METHODS = ("IRTGD", "LASSO", "RGD", "SparseInit", "IRTGD_dense", "ScaledGD")
TENSOR_METHODS = ("IRTGD", "RGD", "ScaledGD", "IRTGD_dense", "SparseInit")
LABELS = {"LASSO": "Vectorized LASSO", "SparseInit": "HOOI initialization",
          "IRTGD_dense": "IRTGD-dense"}
RANKS = ((1, 1, 1), (2, 1, 2), (2, 2, 1), (2, 2, 2), (3, 2, 2),
         (3, 3, 3), (4, 2, 2), (4, 3, 3), (5, 4, 4))
MAIN_RANK = (3, 2, 2)
TAUS = (.005, .01, .03, .05, .1, .2, .5)
CV_RANKS = tuple(rank for rank in itertools.product(range(1, 6), range(1, 4), range(1, 4))
                 if all(rank[k] <= np.prod([rank[j] for j in range(3) if j != k]) for k in range(3)))


def expected_records():
    """Define the complete, deduplicated paper grid independently of saved rows."""
    expected = {}
    for method in METHODS:
        for repeat in range(50):
            expected[f"main/{method}/{repeat:03d}"] = ("main", method, None if method == "LASSO" else MAIN_RANK, repeat, None)
    for rank in RANKS:
        if rank != MAIN_RANK:
            for method in TENSOR_METHODS:
                for repeat in range(50):
                    expected[f"rank/{'-'.join(map(str, rank))}/{method}/{repeat:03d}"] = ("rank", method, rank, repeat, None)
    for method in ("IRTGD", "RGD", "IRTGD_dense"):
        for tau in TAUS:
            if tau == .1 or (method != "IRTGD_dense" and tau < .03):
                continue
            for repeat in range(50):
                expected[f"tau/{tau:.3g}/{method}/{repeat:03d}"] = ("tau", method, MAIN_RANK, repeat, None)
    for rank in CV_RANKS:
        for fold in range(5):
            expected[f"cv/{'-'.join(map(str, rank))}/{fold}"] = ("cv", "IRTGD", rank, None, fold)
    return expected


def load_bundle(result_dir):
    result_dir = Path(result_dir)
    bundle = json.loads((result_dir / "records.json").read_text(encoding="utf-8"))
    if bundle.get("schema_version") != 1:
        raise ValueError("Unsupported EEG records schema")
    rows = bundle["records"]
    expected = expected_records()
    actual = {row["id"]: row for row in rows}
    if len(actual) != len(rows) or set(actual) != set(expected):
        raise ValueError("Expected exactly 3110 unique records covering the complete paper grid")
    for identity, row in actual.items():
        signature = (row["analysis"], row["method"], tuple(row["rank"]) if row["rank"] is not None else None,
                     row.get("repeat"), row.get("fold"))
        if signature != expected[identity] or type(row["valid"]) is not bool:
            raise ValueError(f"Invalid record identity/status: {identity}")
        if row["analysis"] == "tau" and float(row["tau_frac"]) != float(identity.split("/")[1]):
            raise ValueError(f"Incorrect clipping multiplier: {identity}")
        if row["analysis"] != "cv" and row.get("split_seed") != 565 + row["repeat"]:
            raise ValueError(f"Incorrect split seed: {identity}")
        prefix = "validation" if row["analysis"] == "cv" else "test"
        for metric in ("auc", "acc", "loss"):
            value = row[f"{prefix}_{metric}"]
            if row["valid"] and (value is None or not np.isfinite(value)):
                raise ValueError(f"Nonfinite valid metric: {identity}/{metric}")
            if not row["valid"] and value is not None:
                raise ValueError(f"A failed fit must retain null metrics: {identity}/{metric}")
    return bundle


def load_data(data_path):
    mat = loadmat(data_path, variable_names=["X", "y", "channels", "freqs", "time_bin_edges_ms"])
    data = {"X": mat["X"].astype(float, copy=False), "y": mat["y"].ravel().astype(int),
            "channels": np.asarray([str(item.item()) for item in mat["channels"].ravel()]),
            "freqs": mat["freqs"].ravel().astype(float),
            "time_edges_ms": mat["time_bin_edges_ms"].ravel().astype(float)}
    if data["X"].shape != (122, 64, 9, 8) or not np.isfinite(data["X"]).all():
        raise ValueError("Expected finite EEG data with shape (122, 64, 9, 8)")
    if dict(zip(*np.unique(data["y"], return_counts=True))) != {0: 45, 1: 77}:
        raise ValueError("Expected 45 controls and 77 alcoholic subjects")
    if (len(data["channels"]), len(data["freqs"]), len(data["time_edges_ms"])) != (64, 9, 9):
        raise ValueError("EEG labels do not match the tensor dimensions")
    return data


def metric_summary(rows, key="test_auc"):
    values = np.array([row[key] for row in rows if row["valid"]], dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f"At least two finite valid observations are required for {key}")
    return {"n": len(rows), "n_valid": len(values), "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)), "median": float(np.median(values))}


def rank_group(rows, rank, method):
    if method == "LASSO":
        return [row for row in rows if row["analysis"] == "main" and row["method"] == method]
    analysis = "main" if tuple(rank) == MAIN_RANK else "rank"
    return [row for row in rows if row["analysis"] == analysis and row["method"] == method
            and tuple(row["rank"] or ()) == tuple(rank)]


def tau_group(rows, tau, method):
    analysis = "main" if tau == .1 else "tau"
    return [row for row in rows if row["analysis"] == analysis and row["method"] == method
            and float(row["tau_frac"]) == tau]


def spectrum(coefficient):
    if coefficient.shape != (64, 9, 8) or not np.isfinite(coefficient).all():
        raise ValueError("Invalid full-data coefficient tensor")
    result = []
    for mode in range(3):
        unfolding = np.moveaxis(coefficient, mode, 0).reshape(coefficient.shape[mode], -1)
        singular = np.linalg.svd(unfolding, compute_uv=False)
        energy = singular ** 2
        if energy.sum() <= 0:
            raise ValueError("The full-data coefficient tensor has zero energy")
        energy /= energy.sum()
        result.append({"mode": mode + 1, "singular_values": singular.tolist(),
                       "energy_fraction": energy.tolist(), "cumulative_energy": energy.cumsum().tolist()})
    return result


def numerical_summary(bundle, result_dir, data):
    rows = bundle["records"]
    summary = {"records": len(rows), "invalid_record_ids": [row["id"] for row in rows if not row["valid"]]}
    summary["main"] = {method: {metric: metric_summary(rank_group(rows, MAIN_RANK, method), f"test_{metric}")
                                for metric in ("auc", "acc")} for method in METHODS}
    summary["rank"] = [{"rank": list(rank), "method": method,
                        **metric_summary(rank_group(rows, rank, method))}
                       for rank in RANKS for method in TENSOR_METHODS]
    summary["tau"] = [{"tau_frac": tau, "method": method, **metric_summary(tau_group(rows, tau, method))}
                      for tau in TAUS for method in ("IRTGD", "RGD", "IRTGD_dense")
                      if tau >= .03 or method == "IRTGD_dense"]
    cv = [{"rank": list(rank), **metric_summary([row for row in rows if row["analysis"] == "cv"
                                                and tuple(row["rank"]) == rank], "validation_auc")}
          for rank in CV_RANKS]
    summary["cv_ranking"] = sorted(cv, key=lambda item: (-item["mean"], item["rank"]))
    summary["paired_ttests"] = []
    main = {method: {row["repeat"]: row for row in rank_group(rows, MAIN_RANK, method)} for method in METHODS}
    for method in METHODS[1:]:
        for metric in ("auc", "acc"):
            repeats = [repeat for repeat in range(50) if main["IRTGD"][repeat]["valid"] and main[method][repeat]["valid"]]
            a = [main["IRTGD"][repeat][f"test_{metric}"] for repeat in repeats]
            b = [main[method][repeat][f"test_{metric}"] for repeat in repeats]
            test = ttest_rel(a, b, alternative="two-sided")
            if len(repeats) != 50 or not np.isfinite([test.statistic, test.pvalue]).all():
                raise ValueError("The paper's paired tests require 50 complete shared splits")
            summary["paired_ttests"].append({"baseline": method, "metric": metric, "n_pairs": 50,
                                               "statistic": float(test.statistic), "pvalue": float(test.pvalue)})
    summary["coefficient_cosine"] = {}
    with np.load(Path(result_dir) / "coefficients.npz", allow_pickle=False) as saved:
        for method in ("IRTGD", "RGD", "ScaledGD"):
            coefficients = saved[method]
            if coefficients.shape != (50, 64, 9, 8) or not np.isfinite(coefficients).all():
                raise ValueError(f"Invalid coefficient stack for {method}")
            flattened = coefficients.reshape(50, -1)
            norms = np.linalg.norm(flattened, axis=1)
            if np.any(norms <= 0):
                raise ValueError(f"Undefined coefficient cosine for {method}")
            unit = flattened / norms[:, None]
            values = np.array([np.dot(unit[i], unit[j]) for i in range(50) for j in range(i + 1, 50)])
            summary["coefficient_cosine"][method] = {"mean": float(values.mean()), "n_pairs": 1225}
    with np.load(Path(result_dir) / "full_544.npz", allow_pickle=False) as saved:
        summary["spectrum"] = spectrum(saved["coefficient_standardized"])
    summary["working_rank_energy"] = [row["cumulative_energy"][rank - 1]
                                       for row, rank in zip(summary["spectrum"], MAIN_RANK)]
    with np.load(Path(result_dir) / "full_322.npz", allow_pickle=False) as saved:
        coefficient = saved["coefficient_standardized"]
    if coefficient.shape != (64, 9, 8) or not np.isfinite(coefficient).all():
        raise ValueError("Invalid full-data rank-(3,2,2) coefficient tensor")
    supports = [np.flatnonzero(np.any(coefficient != 0, axis=tuple(j for j in range(3) if j != mode)))
                for mode in range(3)]
    summary["support_indices_zero_based"] = [indices.tolist() for indices in supports]
    summary["support_labels"] = {"channels": data["channels"][supports[0]].tolist(),
                                 "frequencies_hz": data["freqs"][supports[1]].tolist(),
                                 "time_bins_ms": [[float(data["time_edges_ms"][i]), float(data["time_edges_ms"][i + 1])]
                                                  for i in supports[2]]}
    return summary


def write_tables(summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def save(name, rows):
        with (output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def mean_sd(row):
        return f"{row['mean']:.3f} ({row['sd']:.3f})"

    classification = []
    for method in METHODS:
        auc, acc = (summary["main"][method][metric] for metric in ("auc", "acc"))
        classification.append({"Method": LABELS.get(method, method), "Mean AUC": mean_sd(auc),
                               "Median AUC": f"{auc['median']:.3f}", "Mean ACC": mean_sd(acc),
                               "Median ACC": f"{acc['median']:.3f}"})
    save("EEG_classification_table.csv", classification)
    pvalues = {(row["baseline"], row["metric"]): row["pvalue"] for row in summary["paired_ttests"]}

    def pvalue(value):
        return "<0.001" if value < .001 else f"{value:.4f}"

    save("EEG_paired_ttests.csv", [{"Baseline": LABELS.get(method, method),
                                "AUC p-value": pvalue(pvalues[method, "auc"]),
                                "ACC p-value": pvalue(pvalues[method, "acc"])} for method in METHODS[1:]])
    lookup = {(row["method"], row["tau_frac"]): row for row in summary["tau"]}
    sensitivity = []
    for tau in TAUS:
        row = {"tau/tau0": f"{tau:g}"}
        for method in ("IRTGD", "RGD", "IRTGD_dense"):
            stats = lookup.get((method, tau))
            label = LABELS.get(method, method)
            row[f"{label} Mean (SD)"] = "--" if stats is None else mean_sd(stats)
            row[f"{label} Median"] = "--" if stats is None else f"{stats['median']:.3f}"
        sensitivity.append(row)
    save("EEG_tau_sensitivity_table.csv", sensitivity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", "--input", type=Path, default=HERE / "result")
    parser.add_argument("--data", type=Path, default=HERE / "data/eeg_tfr_S1_122.mat")
    parser.add_argument("--output-dir", "--output", type=Path, help="Default: RESULT_DIR/paper_tables")
    parser.add_argument("--check-only", action="store_true", help="Print numerical summaries without writing tables")
    args = parser.parse_args(argv)
    summary = numerical_summary(load_bundle(args.result_dir), args.result_dir, load_data(args.data))
    if not args.check_only:
        write_tables(summary, args.output_dir or args.result_dir / "paper_tables")
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
