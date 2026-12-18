#!/usr/bin/env python3
"""Run archived EEG experiments from data, without historical result dependencies.

Examples:
  python run.py all --dry-run
  python run.py main --repeat 0 --method IRTGD --output-dir runs/check/result
  python run.py all --output-dir runs/new_fit/result

Each invocation requires an empty output directory. Selectors produce a partial
bundle with canonical record IDs; all defaults produce 3110 records and two
full-data models. Shared main/rank/tau evaluations are fitted only once.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import warnings

sys.dont_write_bytecode = True
import protocol as p
import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent


def rank_name(rank):
    return "-".join(map(str, rank))


def parse_rank(text):
    try:
        rank = tuple(map(int, text.replace(",", "-").split("-")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use a rank such as 3-2-2 or 3,2,2.") from exc
    if len(rank) != 3 or rank not in set(p.RANKS + p.CV_RANKS):
        raise argparse.ArgumentTypeError("Rank must belong to the archived rank or CV grid.")
    return rank


def task(analysis, method, rank=None, repeat=None, fold=None, tau_frac=.1):
    if analysis == "full":
        identifier = f"full/{rank_name(rank)}"
    elif analysis == "cv":
        identifier = f"cv/{rank_name(rank)}/{fold}"
    elif analysis == "main":
        identifier = f"main/{method}/{repeat:03d}"
    elif analysis == "rank":
        identifier = f"rank/{rank_name(rank)}/{method}/{repeat:03d}"
    else:
        identifier = f"tau/{tau_frac:.3g}/{method}/{repeat:03d}"
    return dict(id=identifier, analysis=analysis, method=method,
                rank=None if method == "LASSO" else list(rank), repeat=repeat,
                fold=fold, tau_frac=None if method == "LASSO" else tau_frac,
                split_seed=p.BASE_SEED + repeat if repeat is not None else None)


def build_tasks(analysis, *, repeats=None, ranks=None, methods=None, tau_fracs=None, folds=None):
    """Select canonical fits; reused evaluations have main IDs, never copies."""
    methods = set(p.METHODS if methods is None else methods)
    repeats = list(range(p.N_REPEATS) if repeats is None else sorted(set(repeats)))
    folds = list(range(p.CV_FOLDS) if folds is None else sorted(set(folds)))
    selected_ranks = None if ranks is None else set(ranks)
    selected_taus = None if tau_fracs is None else set(tau_fracs)
    rows = {}

    def add(row):
        rows[row["id"]] = row

    if analysis in ("main", "rank", "all") and (selected_taus is None or .1 in selected_taus):
        grid = p.RANKS if analysis in ("rank", "all") else (p.MAIN_RANK,)
        for rank in grid:
            if selected_ranks is not None and rank not in selected_ranks:
                continue
            for repeat in repeats:
                for method in p.TENSOR_METHODS:
                    if method in methods:
                        add(task("main" if rank == p.MAIN_RANK else "rank", method, rank, repeat))
        # Vectorized LASSO is fitted once per split, independent of Tucker rank.
        if "LASSO" in methods and any(selected_ranks is None or rank in selected_ranks for rank in grid):
            for repeat in repeats:
                add(task("main", "LASSO", repeat=repeat))

    if analysis in ("tau", "all") and (selected_ranks is None or p.MAIN_RANK in selected_ranks):
        for method in p.TAU_METHODS:
            if method not in methods:
                continue
            grid = p.DENSE_TAU_FRACS if method == "IRTGD_dense" else p.TAU_FRACS
            for tau_frac in grid:
                if selected_taus is not None and tau_frac not in selected_taus:
                    continue
                for repeat in repeats:
                    add(task("main" if tau_frac == .1 else "tau", method,
                             p.MAIN_RANK, repeat, tau_frac=tau_frac))

    if analysis in ("cv", "all") and "IRTGD" in methods and (selected_taus is None or .1 in selected_taus):
        for rank in p.CV_RANKS:
            if selected_ranks is None or rank in selected_ranks:
                for fold in folds:
                    add(task("cv", "IRTGD", rank, fold=fold))

    if analysis in ("full", "all") and "IRTGD" in methods and (selected_taus is None or .1 in selected_taus):
        for rank in p.FULL_RANKS:
            if selected_ranks is None or rank in selected_ranks:
                add(task("full", "IRTGD", rank))

    def order(row):
        # Share one initializer across methods/tau values on the same split/rank.
        if row["analysis"] == "cv":
            return (1, row["fold"], tuple(row["rank"]), 0, row["id"])
        if row["analysis"] == "full":
            return (2, 0, tuple(row["rank"]), 0, row["id"])
        return (0, row["repeat"], tuple(row["rank"] or (0, 0, 0)),
                row["tau_frac"] or 0., p.METHODS.index(row["method"]))

    return sorted(rows.values(), key=order)


def write_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".json-", delete=False,
                                     encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(p.clean(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def save_arrays(path, arrays):
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=".npz-", delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def group_key(row):
    if row["analysis"] in ("cv", "full"):
        return row["analysis"], row["fold"], tuple(row["rank"])
    return "split", row["repeat"], tuple(row["rank"] or ())


def invalid_row(evaluation):
    return dict(valid=False, n_iter=None, convergence=-1,
                **{f"{part}_{metric}": None for part in ("train", evaluation)
                   for metric in ("auc", "acc", "loss")})


def run(tasks, output_dir, *, data_path=p.DATA_PATH):
    output = Path(output_dir).expanduser().resolve()
    official = (HERE / "result").resolve()
    if output == official or official in output.parents:
        raise ValueError("The archived result directory is read-only; choose a new run directory.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output must be empty: {output}")
    # Validate both inputs before creating any new files or starting training.
    module, x, y, hashes = p.load_inputs(data_path)
    splits = p.make_splits(y)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()) + "\n")
    coefficients, cv_predictions = {}, {}
    bundle = dict(schema_version=1, complete=False, settings=p.configuration(),
                  records=[], full_fits={})
    bundle["settings"].update(source_sha256=dict(hashes, run_script=p.digest(Path(__file__)),
        protocol_script=p.digest(Path(p.__file__))),
        started_utc=datetime.now(timezone.utc).isoformat(),
        selected_tasks=[row["id"] for row in tasks],
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      scipy=scipy.__version__, sklearn=sklearn.__version__))

    def checkpoint():
        if coefficients:
            save_arrays(output / "coefficients.npz", coefficients)
        if cv_predictions:
            save_arrays(output / "cv_predictions.npz", cv_predictions)
        write_json(output / "records.json", bundle)

    try:
        save_arrays(output / "splits.npz", splits)
        with threadpool_limits(limits=1):
            bundle["settings"]["threadpools"] = p.clean(threadpool_info())
            checkpoint()
            done = 0
            for key, grouped in itertools.groupby(tasks, key=group_key):
                group = list(grouped)
                kind, index, rank = key
                if kind == "full":
                    tr = ev = np.arange(len(y))
                elif kind == "cv":
                    tr, ev = splits[f"cv_train_{index}"], splits[f"cv_validation_{index}"]
                else:
                    tr, ev = splits[f"train_{index:03d}"], splits[f"test_{index:03d}"]
                # The original 544 spectrum fit standardized the MAT array
                # directly; the 322 full fit indexed all subjects first. Keep
                # their array layouts to preserve floating-point reductions.
                raw_train = x if kind == "full" and rank == (5, 4, 4) else x[tr]
                raw_eval = raw_train if kind == "full" else x[ev]
                xtr, xev = p.standardize(raw_train, raw_eval)
                evaluation = "validation" if kind == "cv" else "test"
                initial = None
                if rank:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            initial = p.make_initial(module, xtr, y[tr], rank)
                        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                            pass
                for selected in group:
                    row = dict(selected, source_id="rerun")
                    state = predictions = None
                    if selected["method"] == "LASSO":
                        row.update(p.fit_lasso(xtr, y[tr], xev, y[ev], selected["repeat"]))
                    elif initial is None:
                        row.update(invalid_row(evaluation))
                    else:
                        fitted, state, predictions = p.fit_tensor(module, initial, xtr, y[tr],
                            xev, y[ev], selected["method"], selected["tau_frac"],
                            evaluation=evaluation, clip=selected["analysis"] == "tau")
                        row.update(fitted)
                    if selected["analysis"] == "full":
                        # Full-data fits have training metrics only, with no duplicate evaluation.
                        row = {k: v for k, v in row.items() if not k.startswith("test_")}
                        tag = "".join(map(str, rank))
                        if row["valid"]:
                            arrays = dict(core=state.core, coefficient_standardized=state.to_tensor(),
                                          feature_mean=raw_train.mean(axis=0), feature_std=raw_train.std(axis=0))
                            arrays.update({f"factor_{k + 1}": factor for k, factor in enumerate(state.factors)})
                            save_arrays(output / f"full_{tag}.npz", arrays)
                            row["support_indices_zero_based"] = [np.flatnonzero(np.any(f != 0, axis=1)).tolist()
                                                                  for f in state.factors]
                        bundle["full_fits"][tag] = row
                    else:
                        bundle["records"].append(row)
                        if row["valid"] and selected["analysis"] == "main" and selected["method"] in p.COEFFICIENT_METHODS:
                            method = selected["method"]
                            if method not in coefficients:
                                coefficients[method] = np.full((p.N_REPEATS, *p.SHAPE), np.nan)
                            coefficients[method][selected["repeat"]] = state.to_tensor()
                        if row["valid"] and selected["analysis"] == "cv":
                            prefix = f"r{rank_name(rank)}_fold_{selected['fold']}"
                            for part in ("train", "validation"):
                                cv_predictions[f"{prefix}_{part}"] = predictions[part]
                                errors = predictions[part] - (y[tr] if part == "train" else y[ev])
                                row[f"{part}_mae"] = float(np.abs(errors).mean())
                                row[f"{part}_mse"] = float((errors * errors).mean())
                    done += 1
                    print(f"{done}/{len(tasks)} {selected['id']} valid={row['valid']}", flush=True)
                checkpoint()
        bundle["complete"] = True
        bundle["settings"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
        checkpoint()
    except BaseException:
        checkpoint()
        raise
    finally:
        lock.unlink(missing_ok=True)
    return bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis", nargs="?", choices=("main", "rank", "tau", "cv", "full", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=HERE / "runs/manual/result")
    parser.add_argument("--data-path", type=Path, default=p.DATA_PATH, help="Identical archived MAT at another path; SHA256 is checked.")
    parser.add_argument("--dry-run", action="store_true", help="Print config/task mapping without reading data, training, or writing files.")
    parser.add_argument("--repeat", type=int, nargs="+", choices=range(p.N_REPEATS))
    parser.add_argument("--rank", type=parse_rank, nargs="+", help="One or more ranks, e.g. 3-2-2 5-4-4.")
    parser.add_argument("--method", nargs="+", choices=p.METHODS)
    parser.add_argument("--tau-frac", type=float, nargs="+", choices=p.DENSE_TAU_FRACS)
    parser.add_argument("--fold", type=int, nargs="+", choices=range(p.CV_FOLDS))
    args = parser.parse_args(argv)
    if args.analysis in ("cv", "full") and args.repeat is not None:
        parser.error("--repeat applies to main/rank/tau, not CV or full-data fits.")
    if args.analysis not in ("cv", "all") and args.fold is not None:
        parser.error("--fold applies only to cv/all.")
    tasks = build_tasks(args.analysis, repeats=args.repeat, ranks=args.rank, methods=args.method,
                        tau_fracs=args.tau_frac, folds=args.fold)
    if not tasks:
        parser.error("The selected settings do not include any archived experiment tasks.")
    if args.dry_run:
        print(json.dumps(p.clean(dict(settings=p.configuration(), counts=dict(Counter(row["analysis"] for row in tasks)),
                                     tasks=tasks)), ensure_ascii=False, indent=2, allow_nan=False))
    else:
        run(tasks, args.output_dir, data_path=args.data_path)


if __name__ == "__main__":
    main()
