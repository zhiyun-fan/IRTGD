#!/usr/bin/env python3
"""Recompute HyperLeaf selection, paper statistics, and its single table."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
METHODS = ("IRTGD", "RGD", "IRTGD-dense", "ScaledGD", "Initialization", "LASSO")
RANKS = (1, 2, 3, 4, 6, 8)
ALPHA_RATIOS = np.geomspace(1.0, 0.01, 10)
LABELS = {"Initialization": "HOOI initialization", "LASSO": "Vectorized LASSO"}
ITERATIONS = {"IRTGD": 200, "RGD": 200, "IRTGD-dense": 200,
              "ScaledGD": 400, "Initialization": 0}
STEP_SIZES = {"IRTGD": .001, "RGD": .001, "IRTGD-dense": .001,
              "ScaledGD": .0005, "Initialization": 0.0}
TABLE_NAME = "HyperLeaf_prediction_table.csv"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message, *, rtol=1e-12, atol=1e-10):
    require(actual is not None and np.isfinite(actual)
            and np.isclose(actual, expected, rtol=rtol, atol=atol), message)


def expected_records():
    """Define the 206 identities independently of the saved result file."""
    expected = {}
    for fold in range(1, 6):
        for method in METHODS:
            if method == "LASSO":
                for index, ratio in enumerate(ALPHA_RATIOS):
                    expected[f"cv/{fold}/LASSO/a{index:02d}"] = dict(
                        stage="cv", method=method, fold=fold, rank=None,
                        candidate_index=index, alpha_ratio=float(ratio))
            else:
                for rank in RANKS:
                    expected[f"cv/{fold}/{method}/r{rank}"] = dict(
                        stage="cv", method=method, fold=fold, rank=rank,
                        candidate_index=None, alpha_ratio=None)
    for method in METHODS:
        expected[f"test/{method}"] = dict(stage="test", method=method, fold=None)
    return expected


def load_data(data_dir, expected_hashes):
    data_dir = Path(data_dir)
    require(set(expected_hashes) == {"X.npy", "cohort.csv"},
            "Expected hashes for processed X.npy and cohort.csv")
    for name, expected in expected_hashes.items():
        require(sha256(data_dir / name) == expected, f"Data hash mismatch: {name}")
    raw = np.load(data_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    require(raw.shape == (480, 24, 176, 102) and raw.dtype == np.float32,
            "Expected the float32 480-by-24-by-176-by-102 processed tensor")
    for batch in range(0, len(raw), 16):
        require(np.isfinite(raw[batch:batch + 16]).all(), "Nonfinite processed image")
    table = pd.read_csv(data_dir / "cohort.csv", dtype={"ImageId": str})
    columns = {"ImageId", "GrainWeight", "inferred_plot_group", "role", "cv_validation_fold"}
    require(columns <= set(table.columns) and len(table) == 480,
            "The cohort must identify 480 images, targets, groups, and fixed splits")
    require(not table[list(columns)].isna().any().any()
            and not table.ImageId.duplicated().any(), "Missing or duplicate cohort identity")
    target = table.GrainWeight.to_numpy(dtype=float)
    require(np.isfinite(target).all(), "Nonfinite GrainWeight response")
    groups = table.groupby("inferred_plot_group", sort=False)
    require(len(groups) == 24 and (groups.size().to_numpy() == 20).all(),
            "Expected 24 plot groups with 20 selected images each")
    require((groups[["GrainWeight", "role", "cv_validation_fold"]].nunique().to_numpy() == 1).all(),
            "A plot must have one response, outer partition, and validation fold")
    train = np.flatnonzero(table.role.eq("train"))
    test = np.flatnonzero(table.role.eq("test"))
    require(len(train) == 380 and len(test) == 100 and len(train) + len(test) == len(table),
            "Expected the fixed 380-training / 100-test partition")
    fold_ids = table.cv_validation_fold.to_numpy()
    require(set(fold_ids[train]) == set(range(1, 6)) and (fold_ids[test] == 0).all(),
            "Expected five grouped training folds and zero for held-out images")
    fold_rows = {fold: train[fold_ids[train] == fold] for fold in range(1, 6)}
    require([len(fold_rows[fold]) for fold in range(1, 6)] == [80, 80, 80, 80, 60],
            "Unexpected validation-fold sizes")
    return raw, table, target, train, test, fold_rows


def load_full_coefficient(path, rank):
    """Reconstruct a Tucker tensor using the trainer's mode-product order."""
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == {"core", "factor_0", "factor_1", "factor_2"},
                "The descriptive model must contain only a core and three factors")
        coefficient = saved["core"]
        require(coefficient.shape == (rank,) * 3 and np.isfinite(coefficient).all(),
                "Invalid descriptive-model core")
        for mode, dimension in enumerate((24, 176, 102)):
            factor = saved[f"factor_{mode}"]
            require(factor.shape == (dimension, rank) and np.isfinite(factor).all(),
                    f"Invalid descriptive-model factor {mode}")
            coefficient = np.moveaxis(np.tensordot(coefficient, factor, axes=([mode], [1])), -1, mode)
    require(np.isfinite(coefficient).all() and np.any(coefficient != 0),
            "The descriptive coefficient tensor must be finite and nonzero")
    return coefficient


def read_archive(result_dir, data_dir):
    """Validate the complete archive and return independently derived statistics."""
    result_dir = Path(result_dir)
    bundle = json.loads((result_dir / "records.json").read_text(encoding="utf-8"))
    require(bundle.get("schema_version") == 1, "Unsupported HyperLeaf records schema")
    expected = expected_records()
    records = bundle["records"]
    rows = {row["id"]: row for row in records}
    require(len(records) == 206 and len(rows) == 206 and set(rows) == set(expected),
            "Expected exactly 200 CV and six test records, without duplicate identities")
    for identity, signature in expected.items():
        row = rows[identity]
        for key, value in signature.items():
            if key == "alpha_ratio" and value is not None:
                close(row.get(key), value, f"Incorrect alpha ratio: {identity}", atol=1e-15)
            else:
                require(row.get(key) == value, f"Incorrect {key}: {identity}")
        require(type(row.get("valid")) is bool, f"Missing validity flag: {identity}")
        if row["valid"]:
            require(row.get("prediction_key") == identity.replace("/", "__"),
                    f"Incorrect prediction mapping: {identity}")
            require(row.get("n_iter") is not None and row["n_iter"] >= 0,
                    f"Missing iteration count: {identity}")
            if row["method"] in ITERATIONS:
                require(row["n_iter"] == ITERATIONS[row["method"]],
                        f"Incorrect iteration budget: {identity}")
                require(row.get("convergence") != -1, f"Failed fit marked valid: {identity}")
        else:
            require(row["stage"] == "cv" and row.get("prediction_key") is None
                    and row.get("validation_sse") is None,
                    f"An invalid CV fit must have no prediction or finite score: {identity}")

    raw, table, target, train, test, fold_rows = load_data(
        data_dir, bundle["settings"]["data_sha256"])
    normalization = bundle["normalization"]
    close(normalization.get("y_mean"), float(target[train].mean()), "Training response mean mismatch")
    y_scale = float(target[train].std(ddof=0))
    close(normalization.get("y_scale"), y_scale, "Training response population SD mismatch")
    require(y_scale > 0 and np.isfinite(normalization["c"]) and normalization["c"] > 0,
            "Degenerate training normalization")

    for identity, row in rows.items():
        method = row["method"]
        if row["stage"] == "cv":
            require(row.get("n_validation") == len(fold_rows[row["fold"]]),
                    f"Wrong validation count: {identity}")
            if method != "LASSO":
                expected_tau = .5 * np.sqrt((len(train) - len(fold_rows[row["fold"]])) / np.log(176))
                close(row.get("tau"), float(expected_tau), f"Incorrect CV clipping setting: {identity}")
        elif method != "LASSO":
            for key in ("cv_steps", "test_steps"):
                if key in row:
                    require(row[key] == ITERATIONS[method], f"Incorrect {key}: {identity}")
            if "eta" in row:
                close(row["eta"], STEP_SIZES[method], f"Incorrect step size: {identity}")
            if "initialization_sparsity" in row:
                require(row["initialization_sparsity"] == [8, 16, 12],
                        f"Incorrect initialization sparsity: {identity}")
            if method in ("IRTGD", "IRTGD-dense"):
                close(row.get("c_tau"), .5, f"Incorrect clipping multiplier: {identity}")
                close(row.get("tau"), float(.5 * np.sqrt(len(train) / np.log(176))),
                      f"Incorrect test-fit clipping threshold: {identity}")
        elif "alpha_reference" in row and "alpha" in row:
            close(row["alpha"], row["alpha_ratio"] * row["alpha_reference"],
                  "Selected LASSO penalty does not match its training alpha reference")

    recomputed = {}
    with np.load(result_dir / "predictions.npz", allow_pickle=False) as predictions:
        keys = {row["prediction_key"] for row in records if row["valid"]}
        require(set(predictions.files) == keys, "Missing, duplicate, or unreferenced prediction arrays")
        for identity, row in rows.items():
            if not row["valid"]:
                recomputed[identity] = None
                continue
            selected_rows = fold_rows[row["fold"]] if row["stage"] == "cv" else test
            prediction = predictions[row["prediction_key"]]
            require(prediction.shape == (len(selected_rows),) and np.isfinite(prediction).all(),
                    f"Invalid prediction array: {identity}")
            residual = prediction - target[selected_rows]
            if row["stage"] == "cv":
                sse = float(residual @ residual)
                close(row.get("validation_sse"), sse, f"Validation SSE mismatch: {identity}", atol=1e-6)
                recomputed[identity] = sse
            else:
                require(row.get("n_test") == 100, f"Wrong test count: {identity}")
                standardized = residual / y_scale
                mse = float(np.mean(standardized ** 2))
                mae = float(np.mean(np.abs(standardized)))
                close(row.get("test_mse"), mse, f"Test MSE mismatch: {identity}")
                close(row.get("test_mae"), mae, f"Test MAE mismatch: {identity}")
                recomputed[identity] = dict(test_mse=mse, test_mae=mae)

    cv_scores, selected, test_results = {}, {}, []
    for method in METHODS:
        candidates = list(ALPHA_RATIOS) if method == "LASSO" else list(RANKS)
        scores = []
        for index, parameter in enumerate(candidates):
            suffix = f"a{index:02d}" if method == "LASSO" else f"r{parameter}"
            values = [recomputed[f"cv/{fold}/{method}/{suffix}"] for fold in range(1, 6)]
            mse = float(sum(values) / len(train)) if all(value is not None for value in values) else None
            scores.append(dict(candidate_index=index, rank=None if method == "LASSO" else int(parameter),
                               alpha_ratio=float(parameter) if method == "LASSO" else None,
                               mse_raw=mse, valid_folds=sum(value is not None for value in values)))
        numeric = [score["mse_raw"] if score["mse_raw"] is not None else np.inf for score in scores]
        require(np.isfinite(numeric).any(), f"No eligible candidate for {method}")
        best = scores[int(np.argmin(numeric))]
        final = rows[f"test/{method}"]
        if method == "LASSO":
            require(final.get("rank") is None and final.get("candidate_index") == best["candidate_index"],
                    "LASSO test model does not match training-only CV selection")
            close(final.get("alpha_ratio"), best["alpha_ratio"], "LASSO selected alpha mismatch", atol=1e-15)
        else:
            require(final.get("rank") == best["rank"] and final.get("candidate_index") is None
                    and final.get("alpha_ratio") is None, f"Selected rank mismatch: {method}")
        cv_scores[method] = scores
        selected[method] = best
        test_results.append(dict(method=method, rank=best["rank"], alpha_ratio=best["alpha_ratio"],
                                 **recomputed[f"test/{method}"]))

    full = bundle.get("full_fit")
    rank = selected["IRTGD"]["rank"]
    require(isinstance(full, dict) and full.get("valid") is True and full.get("method") == "IRTGD"
            and full.get("n_fit") == 480 and full.get("rank") == rank
            and full.get("n_iter") == 200 and full.get("convergence") != -1,
            "The descriptive full-cohort fit must reuse the training-selected IRTGD rank")
    close(full.get("eta"), .001, "Incorrect full-cohort step size")
    close(full.get("c_tau"), .5, "Incorrect full-cohort clipping multiplier")
    close(full.get("tau"), float(.5 * np.sqrt(480 / np.log(176))), "Incorrect full-cohort clipping threshold")
    require(full.get("sparsity") == [8, 16, 12], "Incorrect full-cohort sparsity budget")
    coefficient = load_full_coefficient(result_dir / "irtgd_full480.npz", rank)
    support = [np.flatnonzero(np.any(coefficient != 0, axis=tuple(j for j in range(3) if j != mode))).tolist()
               for mode in range(3)]
    require(all(0 < len(indices) <= limit for indices, limit in zip(support, (8, 16, 12))),
            "The full-cohort coefficient violates the sparse support budget")
    if "supported_indices" in full:
        require(support == full["supported_indices"], "Full-cohort support differs from its metadata")
    energy = np.sum(coefficient ** 2, axis=(0, 1))
    share = 100 * energy / energy.sum()
    summary = dict(
        schema_version=1, status="passed", n_records=206,
        n_cv=200, n_cv_valid=sum(row["valid"] for row in records if row["stage"] == "cv"),
        n_test=6, n_train_images=380, n_test_images=100,
        validation_fold_sizes=[len(fold_rows[fold]) for fold in range(1, 6)],
        cv_metric="Pooled validation SSE / 380, original GrainWeight units",
        test_metric="Residual divided by full-training response population SD",
        training_y_mean=float(target[train].mean()), training_y_scale=y_scale,
        selected=selected, cv_scores=cv_scores, test_results=test_results,
        best_test_mse=min(test_results, key=lambda item: item["test_mse"])["method"],
        best_test_mae=min(test_results, key=lambda item: item["test_mae"])["method"],
        full_fit=dict(n_fit=480, rank=rank, purpose="descriptive; includes previous holdout",
                      support_indices_0based=support, support_sizes=list(map(len, support)),
                      nonzero_coefficients=int(np.count_nonzero(coefficient)),
                      squared_coefficient_norm=float(energy.sum()),
                      spectral_energy_percent=share.tolist()))
    return dict(bundle=bundle, raw=raw, table=table, coefficient=coefficient, summary=summary)


def write_table(summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / TABLE_NAME
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Method", "Selected rank", "Test MSE", "Test MAE"])
        for row in summary["test_results"]:
            rank = "---" if row["rank"] is None else "(" + ",".join([str(row["rank"])] * 3) + ")"
            writer.writerow([LABELS.get(row["method"], row["method"]), rank,
                             f"{row['test_mse']:.4f}", f"{row['test_mae']:.4f}"])
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=HERE / "result")
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output-dir", type=Path, help="CSV directory; default RESULT_DIR/paper_tables")
    parser.add_argument("--check-only", action="store_true", help="Validate and print statistics without writing files")
    args = parser.parse_args()
    archive = read_archive(args.result_dir, args.data_dir)
    summary = archive["summary"]
    if not args.check_only:
        summary["paper_table"] = str(write_table(summary, args.output_dir or args.result_dir / "paper_tables"))
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
