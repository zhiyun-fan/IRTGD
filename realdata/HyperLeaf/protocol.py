"""Original HyperLeaf scientific protocol using the shared IHT implementation."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import warnings

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ALGORITHM_PATH = HERE.parent.parent / "algorithms/functions.py"
ALGORITHM_SHA256 = "2bb2440d24f1a128402dd069eb438dadcf95ae25fe433af634246d03664f8c6d"
HISTORICAL_ALGORITHM_SHA256 = "21bc9f9e45bea14a2f79cf5675217df9499e3e04798ad4f0342b022575544ffc"
DATA_SHA256 = {
    "X.npy": "ff4025ce97fe1e625c48c8a64cc0ef81674acea0aeb9d0f235934366a2e85e5e",
    "cohort.csv": "d6cc29ad4bea252042ebd6dcbd3a6b87c2ba68b4c0294d0163a1eaf27f52a408",
}
RANKS = (1, 2, 3, 4, 6, 8)
SPARSITY = (8, 16, 12)
C_TAU = .5
ALPHA_RATIOS = np.geomspace(1., .01, 10)
METHODS = {
    "IRTGD": ("srgd", .001, 200),
    "RGD": ("rgd", .001, 200),
    "IRTGD-dense": ("srgd_dense", .001, 200),
    "Initialization": (None, 0., 0),
    "ScaledGD": ("scaled_gd", .0005, 400),
}
PAPER_METHODS = ("IRTGD", "RGD", "IRTGD-dense", "ScaledGD", "Initialization", "LASSO")
SHAPE = (480, 24, 176, 102)
_ALGORITHM = None


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def algorithm():
    """Load only the verified shared implementation, independent of cwd."""
    global _ALGORITHM
    if _ALGORITHM is None:
        if digest(ALGORITHM_PATH) != ALGORITHM_SHA256:
            raise ValueError("Shared functions.py does not match this protocol's SHA256")
        name = "formal_hyperleaf_functions"
        spec = importlib.util.spec_from_file_location(name, ALGORITHM_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _ALGORITHM = module
    return _ALGORITHM


def configuration():
    return dict(experiment="HyperLeaf_current_Gram_IHT", target="GrainWeight",
                data_sha256=dict(DATA_SHA256), algorithm_sha256=ALGORITHM_SHA256,
                shape=list(SHAPE), rank_grid=list(RANKS), sparsity=list(SPARSITY),
                methods=list(PAPER_METHODS), alpha_ratios=ALPHA_RATIOS.tolist(), c_tau=C_TAU,
                tensor_methods={k: dict(algorithm=v[0], eta=v[1], max_iter=v[2])
                                for k, v in METHODS.items()},
                n_train=380, n_test=100, cv_validation_sizes=[80, 80, 80, 80, 60],
                initialization=dict(quantile=.99, truncation="quant", hooi_iterations=5,
                                    sparsity=list(SPARSITY), scalar_calibration="training least squares"),
                standardization="training-position means; one shared X scale; y population SD",
                tol=0., qr_every=0, numerical_threads=1, cv="grouped_serial",
                lasso=dict(fit_intercept=False, max_iter=10000, precompute=False,
                           copy_X=False, tol=1e-4, selection="cyclic", warm_start=False),
                cv_selection="sum of five validation SSE values / 380; first grid entry wins ties",
                test_metric_scale="full-training target population SD")


def load_data(data_dir=DATA, verify_hashes=True):
    data_dir = Path(data_dir).expanduser().resolve()
    if verify_hashes:
        for name, expected in DATA_SHA256.items():
            if digest(data_dir / name) != expected:
                raise ValueError(f"{name} SHA256 differs from the archived data")
    raw = np.load(data_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    table = pd.read_csv(data_dir / "cohort.csv", dtype={"ImageId": str})
    train = np.flatnonzero(table.role.eq("train"))
    test = np.flatnonzero(table.role.eq("test"))
    if raw.shape != SHAPE or raw.dtype != np.float32 or len(table) != 480 or len(train) != 380 or len(test) != 100:
        raise ValueError("Expected float32 (480,24,176,102) data with 380 train and 100 test rows")
    group = table.groupby("inferred_plot_group")
    assignments = group[["role", "cv_validation_fold"]].nunique()
    folds = table.cv_validation_fold.to_numpy()
    if (len(group) != 24 or not group.size().eq(20).all() or assignments.to_numpy().max() != 1
            or set(folds[train]) != set(range(1, 6)) or not np.all(folds[test] == 0)
            or [int(np.sum(folds[train] == f)) for f in range(1, 6)] != [80, 80, 80, 80, 60]):
        raise ValueError("Invalid original group partition or CV assignments")
    y = table.GrainWeight.to_numpy(dtype=float)
    if table.ImageId.duplicated().any() or not np.isfinite(y).all():
        raise ValueError("Duplicate image identifiers or nonfinite targets")
    return raw, table, y, train, test


def training_statistics(raw, rows, y):
    """Keep the original block size and reduction order."""
    flat = raw.reshape(len(raw), -1)
    mean, variance = np.empty(flat.shape[1]), np.empty(flat.shape[1])
    for start in range(0, flat.shape[1], 4096):
        block = flat[rows, start:start + 4096].astype(float)
        mean[start:start + 4096] = block.mean(axis=0)
        variance[start:start + 4096] = block.var(axis=0)
    active = variance > 0
    c = float(np.sqrt(variance[active].mean()))
    ym, ys = float(y[rows].mean()), float(y[rows].std())
    if not c > 0 or not ys > 0:
        raise ValueError("Degenerate training scale")
    return dict(x_mean=mean, active=active, c=c, y_mean=ym, y_scale=ys)


def prepare_training(raw, rows, y):
    prep = training_statistics(raw, rows, y)
    flat = raw.reshape(len(raw), -1)
    X = np.empty((len(rows), flat.shape[1]), dtype=float)
    for i, row in enumerate(rows):
        X[i] = (flat[row].astype(float) - prep["x_mean"]) / prep["c"]
    return X.reshape((len(rows),) + raw.shape[1:]), (y[rows] - prep["y_mean"]) / prep["y_scale"], prep


def predict(raw, rows, coefficient, prep):
    flat = raw.reshape(len(raw), -1)
    result = np.empty(len(rows))
    for start in range(0, len(rows), 16):
        X = (flat[rows[start:start + 16]].astype(float) - prep["x_mean"]) / prep["c"]
        result[start:start + 16] = prep["y_mean"] + prep["y_scale"] * (X @ coefficient.ravel())
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite predictions")
    return result


def initialize(X, y, rank):
    alg = algorithm()
    state = alg.sparse_hooi_init(X, y, (rank,) * 3, SPARSITY, R=.99, truncation="quant", n_iter=5)
    prediction = X.reshape(len(y), -1) @ state.to_tensor().ravel()
    denominator = float(prediction @ prediction)
    if denominator <= 0 or not np.isfinite(denominator):
        raise FloatingPointError("Degenerate initializer predictions")
    state.core *= float(y @ prediction / denominator)
    return state


def tensor_fit(initial, X, z, method, tau):
    alg = algorithm()
    name, eta, steps = METHODS[method]
    if name is None:
        return initial.copy(), dict(n_iter=0, convergence=None)
    settings = alg.METHODS[name]
    config = alg.TrainConfig(eta=eta, max_iter=steps,
                            tau=tau if settings["grad_clip"] else np.inf, clip_type="blockwise",
                            sparsity=SPARSITY if settings["sparse"] else None,
                            tol=0., verbose=0, qr_every=0)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        state, history = alg.train(initial, X, z, name, config)
    if history.convergence == -1 or history.n_iter != steps:
        raise FloatingPointError(f"{method} completed {history.n_iter}/{steps} steps")
    return state, dict(n_iter=int(history.n_iter), convergence=int(history.convergence))


def fit_lasso(X, z, prep, ratio, reference=None, design=None):
    A = np.asfortranarray(X.reshape(len(X), -1)[:, prep["active"]]) if design is None else design
    if reference is None:
        reference = float(np.max(np.abs(A.T @ z)) / len(z))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = Lasso(alpha=float(ratio * reference), fit_intercept=False, max_iter=10000,
                      precompute=False, copy_X=False).fit(A, z)
    coefficient = np.zeros(X.shape[1:])
    coefficient.ravel()[prep["active"]] = model.coef_
    details = dict(alpha_ratio=float(ratio), alpha=float(ratio * reference), alpha_reference=reference,
                   n_iter=int(model.n_iter_), convergence=None,
                   nonzero_coefficients=int(np.count_nonzero(coefficient)))
    return coefficient, details


def cv_id(fold, method, rank=None, candidate_index=None):
    suffix = f"a{candidate_index:02d}" if method == "LASSO" else f"r{rank}"
    return f"cv/{fold}/{method}/{suffix}"


def prediction_key(record_id):
    return record_id.replace("/", "__")


def expected_cv_ids():
    return {cv_id(f, m, r) for f in range(1, 6) for m in METHODS for r in RANKS} | {
        cv_id(f, "LASSO", candidate_index=j) for f in range(1, 6) for j in range(len(ALPHA_RATIOS))}


def select_parameters(records):
    by_id = {r["id"]: r for r in records}
    if not expected_cv_ids().issubset(by_id):
        raise ValueError("Parameter selection requires all 200 CV records")
    selected, scores = {}, {}
    for method in PAPER_METHODS:
        values = []
        grid = ALPHA_RATIOS if method == "LASSO" else RANKS
        for j, param in enumerate(grid):
            rows = [by_id[cv_id(f, method, None if method == "LASSO" else param,
                                      j if method == "LASSO" else None)] for f in range(1, 6)]
            score = sum(r["validation_sse"] for r in rows) / 380 if all(r["valid"] for r in rows) else None
            values.append(dict(alpha_ratio=float(param), candidate_index=j, mse_raw=score) if method == "LASSO"
                          else dict(rank=int(param), mse_raw=score))
        numeric = [v["mse_raw"] if v["mse_raw"] is not None else np.inf for v in values]
        if not np.isfinite(numeric).any():
            raise ValueError(f"No eligible CV candidate for {method}")
        selected[method] = values[int(np.argmin(numeric))]
        scores[method] = values
    return selected, scores


def validate_bundle(bundle, predictions, require="cv", *, allow_in_progress=False):
    """Reject incomplete or incompatible prerequisite results before training."""
    if bundle.get("schema_version") != 1:
        raise ValueError("Unsupported result schema")
    if not allow_in_progress and (bundle.get("partial") or bundle.get("complete") is False):
        raise ValueError("Partial or unfinished output cannot be a prerequisite")
    settings = bundle.get("settings", {})
    if settings.get("data_sha256") != DATA_SHA256 or settings.get("rank_grid") != list(RANKS):
        raise ValueError("Prerequisite data identity or rank grid differs from the archived protocol")
    if settings.get("algorithm_sha256") not in (ALGORITHM_SHA256, HISTORICAL_ALGORITHM_SHA256):
        raise ValueError("Prerequisite algorithm is not a verified compatible implementation")
    for key, expected in dict(target="GrainWeight", n_train=380, n_test=100,
                              sparsity=list(SPARSITY), c_tau=C_TAU, tol=0,
                              qr_every=0, cv="grouped_serial").items():
        if settings.get(key) != expected:
            raise ValueError(f"Prerequisite scientific setting differs: {key}")
    tensor_shape = settings.get("tensor_shape", settings.get("shape", [None])[1:])
    if tensor_shape != list(SHAPE[1:]) or settings.get("threads", settings.get("numerical_threads")) != 1:
        raise ValueError("Prerequisite tensor shape or thread setting differs")
    ratios = settings.get("alpha_ratios", [])
    if len(ratios) != len(ALPHA_RATIOS) or not np.allclose(ratios, ALPHA_RATIOS, rtol=1e-14, atol=0):
        raise ValueError("Prerequisite LASSO grid differs")
    specs = settings.get("tensor_methods", {})
    if set(specs) != set(METHODS):
        raise ValueError("Prerequisite tensor methods differ")
    for method, (name, eta, steps) in METHODS.items():
        spec = specs[method]
        if spec.get("eta") != eta or spec.get("steps", spec.get("max_iter")) != steps or spec.get("algorithm", name) != name:
            raise ValueError(f"Prerequisite iteration settings differ: {method}")
    init = settings.get("initialization", {})
    if (init.get("truncation") != "quant" or init.get("R", init.get("quantile")) != .99
            or init.get("hooi_iterations") != 5 or init.get("sparsity", list(SPARSITY)) != list(SPARSITY)
            or not (init.get("training_scalar_calibration") is True
                    or init.get("scalar_calibration") == "training least squares")):
        raise ValueError("Prerequisite initialization differs")
    lasso = settings.get("lasso", {})
    for key, value in configuration()["lasso"].items():
        if lasso.get(key, "cyclic" if key == "selection" else None) != value:
            raise ValueError(f"Prerequisite LASSO setting differs: {key}")
    records = bundle.get("records", [])
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate result identifiers")
    cv_ids = expected_cv_ids()
    test_ids = {f"test/{m}" for m in PAPER_METHODS}
    if set(by_id) != cv_ids and set(by_id) != cv_ids | test_ids:
        raise ValueError("Prerequisite must contain exactly 200 CV or 206 complete evaluations")
    if require == "test" and set(by_id) != cv_ids | test_ids:
        raise ValueError("Full fit requires all 200 CV and six final test records")
    if require not in ("cv", "test"):
        raise ValueError("Unknown prerequisite validation level")
    expected_predictions = set()
    for rid, row in by_id.items():
        method = row.get("method")
        if method not in PAPER_METHODS:
            raise ValueError(f"Unknown method in {rid}")
        if type(row.get("valid")) is not bool:
            raise ValueError(f"Missing validity flag: {rid}")
        if method == "LASSO":
            j = row.get("candidate_index")
            if (row.get("rank") is not None or type(j) is not int or j not in range(10)
                    or not np.isclose(row.get("alpha_ratio", np.nan), ALPHA_RATIOS[j], rtol=1e-14, atol=0)):
                raise ValueError(f"Wrong LASSO candidate: {rid}")
        elif row.get("rank") not in RANKS or row.get("candidate_index") is not None or row.get("alpha_ratio") is not None:
            raise ValueError(f"Wrong tensor candidate: {rid}")
        if row["stage"] == "cv":
            fold = row.get("fold")
            j, rank = row.get("candidate_index"), row.get("rank")
            if fold not in range(1, 6) or rid != cv_id(fold, method, rank, j):
                raise ValueError(f"Invalid CV identity: {rid}")
            count = 60 if fold == 5 else 80
            if row.get("n_validation") != count:
                raise ValueError(f"Wrong validation size: {rid}")
            metric = row.get("validation_sse")
            if method != "LASSO" and not np.isclose(row.get("tau", np.nan), C_TAU * np.sqrt((380 - count) / np.log(176)), rtol=1e-14):
                raise ValueError(f"Wrong CV threshold: {rid}")
        elif row["stage"] == "test" and rid == f"test/{method}" and row.get("fold") is None:
            count = 100
            if row.get("n_test") != count:
                raise ValueError(f"Wrong test size: {rid}")
            metric = row.get("test_mse")
            if (not row["valid"] or row.get("test_mae") is None
                    or not np.isfinite(row["test_mae"]) or row["test_mae"] < 0):
                raise ValueError(f"Test prerequisites require a valid fit and finite MAE: {rid}")
        else:
            raise ValueError(f"Invalid result stage: {rid}")
        if row["valid"]:
            if method in METHODS and (row.get("n_iter") != METHODS[method][2] or row.get("convergence") == -1):
                raise ValueError(f"Wrong iteration budget or invalid convergence: {rid}")
            key = prediction_key(rid)
            if row.get("prediction_key") != key or key not in predictions:
                raise ValueError(f"Missing predictions: {rid}")
            values = np.asarray(predictions[key])
            if values.shape != (count,) or not np.isfinite(values).all() or not np.isfinite(metric) or metric < 0:
                raise ValueError(f"Invalid values: {rid}")
            expected_predictions.add(key)
        elif row.get("prediction_key") is not None or metric is not None:
            raise ValueError(f"Invalid fits must have missing prediction and metric: {rid}")
    if set(predictions) != expected_predictions:
        raise ValueError("Prediction keys do not match the evaluated records")
    selected, scores = select_parameters(records)
    if require == "test":
        norm = bundle.get("normalization") or {}
        if not all(np.isfinite(norm.get(k, np.nan)) for k in ("c", "y_mean", "y_scale")) or norm["c"] <= 0 or norm["y_scale"] <= 0:
            raise ValueError("Missing full-training normalization")
        for method, choice in selected.items():
            row = by_id[f"test/{method}"]
            field = "candidate_index" if method == "LASSO" else "rank"
            if row.get(field) != choice[field]:
                raise ValueError(f"Test fit did not use CV-selected parameter: {method}")
    return selected, scores


def load_bundle(result_dir, require="cv", data_dir=DATA):
    result_dir = Path(result_dir).expanduser().resolve()
    bundle = json.loads((result_dir / "records.json").read_text())
    with np.load(result_dir / "predictions.npz", allow_pickle=False) as source:
        predictions = {k: source[k] for k in source.files}
    selected, scores = validate_bundle(bundle, predictions, require)
    # A prerequisite's saved scores must agree with its predictions. This only reads
    # the small cohort CSV and never maps or loads the processed image tensor.
    cohort_path = Path(data_dir).expanduser().resolve() / "cohort.csv"
    if digest(cohort_path) != DATA_SHA256["cohort.csv"]:
        raise ValueError("Prerequisite cohort identity differs")
    cohort = pd.read_csv(cohort_path, dtype={"ImageId": str})
    y = cohort.GrainWeight.to_numpy(dtype=float)
    train = np.flatnonzero(cohort.role.eq("train"))
    test = np.flatnonzero(cohort.role.eq("test"))
    folds = cohort.cv_validation_fold.to_numpy()
    ys = float(y[train].std())
    for row in bundle["records"]:
        if not row["valid"]:
            continue
        rows = train[folds[train] == row["fold"]] if row["stage"] == "cv" else test
        residual = predictions[row["prediction_key"]] - y[rows]
        if row["stage"] == "cv":
            if not np.isclose(row["validation_sse"], float(residual @ residual), rtol=1e-12, atol=1e-6):
                raise ValueError(f"Prerequisite CV score disagrees with prediction: {row['id']}")
        else:
            residual = residual / ys
            for key, value in (("test_mse", float(np.mean(residual ** 2))),
                               ("test_mae", float(np.mean(np.abs(residual))))):
                if not np.isclose(row[key], value, rtol=1e-12, atol=1e-12):
                    raise ValueError(f"Prerequisite test metric disagrees with prediction: {row['id']}")
    if any(row["stage"] == "test" for row in bundle["records"]):
        normalization = bundle.get("normalization") or {}
        for key, expected in (("y_mean", float(y[train].mean())), ("y_scale", ys)):
            actual = normalization.get(key)
            if actual is None or not np.isclose(actual, expected, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Prerequisite training normalization differs: {key}")
    return bundle, predictions, selected, scores
