"""Reproduce the compact HyperLeaf archive; use --dry-run to inspect task coverage."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import protocol as p
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits


def save_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_arrays(path, arrays):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def checkpoint(output, bundle, predictions):
    save_arrays(output / "predictions.npz", predictions)
    save_json(output / "records.json", bundle)


def row_template(stage, method, rank=None, fold=None, candidate_index=None):
    rid = p.cv_id(fold, method, rank, candidate_index) if stage == "cv" else f"test/{method}"
    return dict(id=rid, stage=stage, method=method, rank=rank, fold=fold,
                alpha_ratio=float(p.ALPHA_RATIOS[candidate_index]) if method == "LASSO" else None,
                candidate_index=candidate_index, valid=False, n_iter=None, convergence=None,
                prediction_key=None, source_id="rerun", algorithm_id="simulation_shared")


def scientific_fields(method, tau):
    if method == "LASSO":
        return {}
    name, eta, steps = p.METHODS[method]
    clipped = name is not None and p.algorithm().METHODS[name]["grad_clip"]
    return dict(eta=eta, cv_steps=steps, test_steps=steps, c_tau=p.C_TAU if clipped else None,
                tau=tau if clipped else None, initialization_sparsity=list(p.SPARSITY))


def append_result(bundle, predictions, row, prediction=None):
    if prediction is not None:
        row.update(valid=True, prediction_key=p.prediction_key(row["id"]))
        predictions[row["prediction_key"]] = prediction
    bundle["records"].append(row)
    print(f"{row['id']}: {'complete' if row['valid'] else 'numerically invalid'}", flush=True)


def run_cv(raw, table, y, train, bundle, predictions, output, folds, methods, ranks):
    fold_array = table.cv_validation_fold.to_numpy()
    for fold in folds:
        fit_rows = train[fold_array[train] != fold]
        valid_rows = train[fold_array[train] == fold]
        X, z, prep = p.prepare_training(raw, fit_rows, y)
        if "LASSO" in methods:
            A = np.asfortranarray(X.reshape(len(X), -1)[:, prep["active"]])
            reference = float(np.max(np.abs(A.T @ z)) / len(z))
            for j, ratio in enumerate(p.ALPHA_RATIOS):
                row = row_template("cv", "LASSO", fold=fold, candidate_index=j)
                row.update(validation_sse=None, n_validation=len(valid_rows))
                prediction = None
                try:
                    beta, details = p.fit_lasso(X, z, prep, ratio, reference, A)
                    prediction = p.predict(raw, valid_rows, beta, prep)
                    residual = prediction - y[valid_rows]
                    row.update(validation_sse=float(residual @ residual), **details)
                except (FloatingPointError, np.linalg.LinAlgError, ConvergenceWarning):
                    pass
                append_result(bundle, predictions, row, prediction)
                checkpoint(output, bundle, predictions)
            del A
        tau = float(p.C_TAU * np.sqrt(len(z) / np.log(max(raw.shape[1:]))))
        for rank in ranks:
            tensor_methods = [m for m in p.METHODS if m in methods]
            if not tensor_methods:
                break
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    initial = p.initialize(X, z, rank)
            except (FloatingPointError, np.linalg.LinAlgError):
                initial = None
            for method in tensor_methods:
                row = row_template("cv", method, rank, fold)
                row.update(validation_sse=None, n_validation=len(valid_rows), **scientific_fields(method, tau))
                # Historical CV metadata records the common threshold even for un-clipped methods.
                row["tau"] = tau
                prediction = None
                if initial is not None:
                    try:
                        state, details = p.tensor_fit(initial, X, z, method, tau)
                        prediction = p.predict(raw, valid_rows, state.to_tensor(), prep)
                        residual = prediction - y[valid_rows]
                        row.update(validation_sse=float(residual @ residual), **details)
                    except (FloatingPointError, np.linalg.LinAlgError):
                        pass
                append_result(bundle, predictions, row, prediction)
                checkpoint(output, bundle, predictions)
        del X, z, prep


def run_fit(raw, y, train, test, bundle, predictions, output, selected, methods):
    X, z, prep = p.prepare_training(raw, train, y)
    bundle["normalization"] = {k: prep[k] for k in ("c", "y_mean", "y_scale")}
    coefficients, records = {}, {}
    # Match the original separation: fit every selected model before held-out prediction.
    if "LASSO" in methods:
        choice = selected["LASSO"]
        beta, details = p.fit_lasso(X, z, prep, choice["alpha_ratio"])
        row = row_template("test", "LASSO", candidate_index=choice["candidate_index"])
        row.update(**details)
        coefficients["LASSO"], records["LASSO"] = beta, row
    tau = float(p.C_TAU * np.sqrt(len(z) / np.log(max(raw.shape[1:]))))
    initializers = {}
    for method in p.METHODS:
        if method not in methods:
            continue
        rank = selected[method]["rank"]
        if rank not in initializers:
            initializers[rank] = p.initialize(X, z, rank)
        state, details = p.tensor_fit(initializers[rank], X, z, method, tau)
        row = row_template("test", method, rank)
        row.update(**scientific_fields(method, tau), **details)
        coefficients[method], records[method] = state.to_tensor(), row
        print(f"Final training: {method}, rank {rank}, completed", flush=True)
    del X, z, initializers
    for method in ("LASSO", *p.METHODS):
        if method not in methods:
            continue
        prediction = p.predict(raw, test, coefficients[method], prep)
        residual = (prediction - y[test]) / prep["y_scale"]
        row = records[method]
        row.update(test_mse=float(np.mean(residual ** 2)), test_mae=float(np.mean(np.abs(residual))), n_test=len(test))
        append_result(bundle, predictions, row, prediction)
        checkpoint(output, bundle, predictions)


def run_full(raw, y, bundle, output, selected):
    X, z, prep = p.prepare_training(raw, np.arange(len(raw)), y)
    rank = selected["IRTGD"]["rank"]
    initial = p.initialize(X, z, rank)
    tau = float(p.C_TAU * np.sqrt(len(z) / np.log(max(raw.shape[1:]))))
    state, details = p.tensor_fit(initial, X, z, "IRTGD", tau)
    arrays = dict(core=state.core, **{f"factor_{k}": value for k, value in enumerate(state.factors)})
    save_arrays(output / "irtgd_full480.npz", arrays)
    bundle["full_fit"] = dict(valid=True, method="IRTGD", rank=rank, n_fit=480, eta=.001,
                              tau=tau, c_tau=p.C_TAU, sparsity=list(p.SPARSITY), purpose="descriptive",
                              source_id="rerun", algorithm_id="simulation_shared", **details)
    print(f"Descriptive full-cohort IRTGD, rank {rank}: complete", flush=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", nargs="?", default="all", choices=("cv", "fit", "full", "all"))
    ap.add_argument("--data-dir", type=Path, default=p.DATA)
    ap.add_argument("--input-result", type=Path, help="Complete CV prerequisite for fit; 206 records for full")
    ap.add_argument("--output-dir", type=Path, default=p.HERE / "runs/manual/result")
    ap.add_argument("--fold", type=int, choices=range(1, 6), action="append", help="CV subset; may repeat")
    ap.add_argument("--rank", type=int, choices=p.RANKS, action="append", help="CV tensor subset; may repeat")
    ap.add_argument("--method", choices=p.PAPER_METHODS, action="append", help="CV or fit subset; may repeat")
    ap.add_argument("--dry-run", action="store_true", help="Validate configuration/task mapping without loading X or writing")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    args.data_dir = args.data_dir.expanduser().resolve()
    if args.input_result is not None:
        args.input_result = args.input_result.expanduser().resolve()
    if args.stage in ("fit", "full") and args.input_result is None:
        raise ValueError(f"{args.stage} requires --input-result")
    if args.stage in ("cv", "all") and args.input_result is not None:
        raise ValueError("--input-result is only for fit or full")
    if args.stage != "cv" and (args.fold is not None or args.rank is not None):
        raise ValueError("--fold and --rank are CV-only subset selectors")
    if args.stage in ("all", "full") and args.method is not None:
        raise ValueError("--method is only for cv or fit")
    folds = sorted(set(args.fold or range(1, 6)))
    ranks = [r for r in p.RANKS if args.rank is None or r in args.rank]
    methods = [m for m in p.PAPER_METHODS if args.method is None or m in args.method]
    inherited = None
    inherited_predictions = {}
    selected = None
    if args.input_result is not None:
        inherited, inherited_predictions, selected, _ = p.load_bundle(
            args.input_result, "test" if args.stage == "full" else "cv", args.data_dir)
    cv_count = len(folds) * (len(ranks) * sum(m != "LASSO" for m in methods) + (10 if "LASSO" in methods else 0))
    planned = dict(stage=args.stage, cv_evaluations=cv_count if args.stage in ("cv", "all") else 0,
                   test_evaluations=len(methods) if args.stage in ("fit", "all") else 0,
                   descriptive_models=int(args.stage in ("full", "all")),
                   folds=folds if args.stage == "cv" else None,
                   tensor_ranks=ranks if args.stage == "cv" else None, methods=methods,
                   selected=selected, configuration=p.configuration())
    output = args.output_dir.expanduser().resolve()
    official = (p.HERE / "result").resolve()
    if output == official or official in output.parents:
        raise ValueError("Cannot write into the official archived result directory")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Output already exists and is nonempty; choose a fresh directory")
    if args.dry_run:
        print(json.dumps(planned, indent=2, allow_nan=False))
        return planned
    with threadpool_limits(limits=1):
        p.algorithm()
        raw, table, y, train, test = p.load_data(args.data_dir)
        output.mkdir(parents=True, exist_ok=True)
        lock = output / ".running"
        with lock.open("x") as stream:
            stream.write("This output is reserved by a HyperLeaf run.\n")
        try:
            bundle = dict(schema_version=1, settings=p.configuration(), normalization=None,
                          records=[], full_fit=None, stage=args.stage, complete=False,
                          run=dict(source_sha256={"run.py": p.digest(Path(__file__)), "protocol.py": p.digest(p.HERE / "protocol.py")},
                                   versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                                                 sklearn=__import__("sklearn").__version__),
                                   command_arguments=vars(args) | {"data_dir": str(args.data_dir),
                                                               "input_result": str(args.input_result) if args.input_result else None,
                                                               "output_dir": str(output)}))
            predictions = {}
            if inherited is not None:
                bundle["run"]["inherited_files_sha256"] = {name: p.digest(args.input_result / name)
                                                          for name in ("records.json", "predictions.npz")}
                bundle["run"]["inherited_settings"] = copy.deepcopy(inherited["settings"])
                bundle["records"] = [copy.deepcopy(r) for r in inherited["records"]
                                     if args.stage == "full" or r["stage"] == "cv"]
                keys = {r["prediction_key"] for r in bundle["records"] if r["valid"]}
                predictions = {k: inherited_predictions[k] for k in keys}
                bundle["normalization"] = copy.deepcopy(inherited.get("normalization"))
            checkpoint(output, bundle, predictions)
            if args.stage in ("cv", "all"):
                run_cv(raw, table, y, train, bundle, predictions, output, folds, methods, ranks)
                if cv_count == 200:
                    selected, _ = p.validate_bundle(bundle, predictions, "cv", allow_in_progress=True)
                else:
                    bundle["partial"] = True
            if args.stage in ("fit", "all"):
                run_fit(raw, y, train, test, bundle, predictions, output, selected, methods)
                if len(methods) == 6:
                    p.validate_bundle(bundle, predictions, "test", allow_in_progress=True)
                else:
                    bundle["partial"] = True
            if args.stage in ("full", "all"):
                run_full(raw, y, bundle, output, selected)
            bundle["complete"] = not bundle.get("partial", False)
            checkpoint(output, bundle, predictions)
        finally:
            lock.unlink(missing_ok=True)
    return dict(output=str(output), records=len(bundle["records"]), complete=bundle["complete"])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise SystemExit(f"HyperLeaf: {error}") from error
