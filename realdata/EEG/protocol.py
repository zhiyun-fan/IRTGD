"""Numerical protocol for the archived EEG experiments.

Only functions.py implements optimization. This module supplies the original
data splits, initialization, standardization and evaluation conventions.
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import os
from pathlib import Path
import sys
import warnings

sys.dont_write_bytecode = True
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.io import loadmat
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

HERE = Path(__file__).resolve().parent
ALGORITHM_PATH = HERE.parent.parent / "algorithms/functions.py"
DATA_PATH = HERE / "data/eeg_tfr_S1_122.mat"
ALGORITHM_SHA256 = "2bb2440d24f1a128402dd069eb438dadcf95ae25fe433af634246d03664f8c6d"
DATA_SHA256 = "f9f4420c70ea3c08a798dbdbd4998e6fd74cad7802cde3043dbaab45947b534c"
SHAPE = (64, 9, 8)
MAIN_RANK = (3, 2, 2)
RANKS = ((1, 1, 1), (2, 1, 2), (2, 2, 1), (2, 2, 2), (3, 2, 2),
         (3, 3, 3), (4, 2, 2), (4, 3, 3), (5, 4, 4))
CV_RANKS = tuple(rank for rank in itertools.product(range(1, 6), (1, 2, 3), (1, 2, 3))
                 if all(rank[k] <= np.prod([rank[j] for j in range(3) if j != k])
                        for k in range(3)))
FULL_RANKS = ((3, 2, 2), (5, 4, 4))
METHODS = ("IRTGD", "LASSO", "RGD", "SparseInit", "IRTGD_dense", "ScaledGD")
TENSOR_METHODS = ("IRTGD", "RGD", "ScaledGD", "IRTGD_dense", "SparseInit")
COEFFICIENT_METHODS = ("IRTGD", "RGD", "ScaledGD")
TAU_METHODS = ("IRTGD", "RGD", "IRTGD_dense")
TAU_FRACS = (.03, .05, .1, .2, .5)
DENSE_TAU_FRACS = (.005, .01, .03, .05, .1, .2, .5)
FIT_SPARSITY, INIT_SPARSITY = (20, 4, 4), (30, 8, 8)
ETA, MAX_ITER, TOL = .1, 400, 1e-4
BASE_SEED, N_REPEATS, TEST_SIZE, CV_FOLDS = 565, 50, .2, 5
METHOD_SPECS = {
    "IRTGD": ("srgd_logistic", "blockwise", FIT_SPARSITY),
    "RGD": ("rgd_logistic", "entrywise", FIT_SPARSITY),
    "ScaledGD": ("scaled_gd_logistic", "blockwise", FIT_SPARSITY),
    "IRTGD_dense": ("srgd_logistic_dense", "blockwise", None),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def configuration():
    return clean(dict(
        experiment="EEG_current_Gram_IHT", shape=SHAPE, main_rank=MAIN_RANK,
        rank_grid=RANKS, cv_rank_grid=CV_RANKS, full_ranks=FULL_RANKS,
        methods=METHODS, tau_fracs=TAU_FRACS, dense_tau_fracs=DENSE_TAU_FRACS,
        fit_sparsity=FIT_SPARSITY, init_sparsity=INIT_SPARSITY,
        eta=ETA, max_iter=MAX_ITER, tol=TOL, qr_retraction=False, blas_threads=1,
        base_seed=BASE_SEED, n_repeats=N_REPEATS, test_size=TEST_SIZE,
        cv_folds=CV_FOLDS, cv_shuffle=False,
        initialization=dict(quantile=.99, moment_scale=1., hooi_iterations=5,
                            method="logistic", truncation="quant"),
        tau_formula="tau_frac * sqrt(n_training / log(64))",
        preprocessing="training-only feature mean/std; ddof=0",
        probability_clipping="none for main/rank/CV/full; [1e-12,1-1e-12] for non-0.1 tau",
        lasso=dict(Cs=np.logspace(-4, 4, 20), cv=5, penalty="l1", solver="liblinear",
                   scoring="neg_log_loss", fit_intercept=False, n_jobs=1,
                   max_iter=100, tol=1e-4, random_state="565 + repeat"),
        expected_source_sha256=dict(algorithm=ALGORITHM_SHA256, data=DATA_SHA256)))


def load_inputs(data_path=DATA_PATH):
    """Load the shared simulation algorithm and verified EEG data."""
    data_path = Path(data_path).expanduser().resolve()
    hashes = dict(algorithm=digest(ALGORITHM_PATH), data=digest(data_path))
    if hashes != dict(algorithm=ALGORITHM_SHA256, data=DATA_SHA256):
        raise ValueError("Algorithm or MAT SHA256 differs from the archived EEG protocol.")
    name = "formal_eeg_functions"
    spec = importlib.util.spec_from_file_location(name, ALGORITHM_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    data = loadmat(data_path, variable_names=["X", "y"])
    x = data["X"].astype(float, copy=False)
    y = data["y"].ravel().astype(float)
    if x.shape != (122, *SHAPE) or not np.isfinite(x).all():
        raise ValueError("Expected finite X with shape (122,64,9,8).")
    if y.shape != (122,) or not np.isin(y, [0, 1]).all() or list(np.bincount(y.astype(int))) != [45, 77]:
        raise ValueError("Expected 45 controls and 77 cases, labelled 0/1.")
    return module, x, y, hashes


def make_splits(y):
    arrays = {}
    for repeat in range(N_REPEATS):
        tr, te = train_test_split(np.arange(len(y)), test_size=TEST_SIZE,
                                 random_state=BASE_SEED + repeat, stratify=y.astype(int))
        arrays[f"train_{repeat:03d}"] = tr
        arrays[f"test_{repeat:03d}"] = te
    for fold, (tr, va) in enumerate(StratifiedKFold(CV_FOLDS, shuffle=False).split(np.zeros(len(y)), y)):
        arrays[f"cv_train_{fold}"] = tr
        arrays[f"cv_validation_{fold}"] = va
    return arrays


def standardize(x_train, x_evaluation):
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    if not np.isfinite(std).all() or not (std > 0).all():
        raise ValueError("Nonfinite or zero training-feature standard deviation.")
    return (x_train - mean) / std, (x_evaluation - mean) / std


def make_initial(module, x, y, rank):
    initial = module.sparse_hooi_init(
        x, y, ranks=tuple(rank), sparsity=INIT_SPARSITY, R=.99,
        init_method="logistic", truncation="quant", moment_scale=1., n_iter=5)
    if not np.isfinite(initial.to_tensor()).all():
        raise ValueError("Nonfinite initializer.")
    return initial


def metrics(y, probabilities, clip=False):
    if clip:
        probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1. - 1e-12)
    return dict(auc=float(roc_auc_score(y, probabilities)),
                acc=float(accuracy_score(y, (probabilities >= .5).astype(int))),
                loss=float(log_loss(y, probabilities, labels=[0, 1])))


def fit_tensor(module, initial, x_train, y_train, x_eval, y_eval, method,
               tau_frac=.1, evaluation="test", clip=False):
    """Return compact metrics and in-memory state/predictions, never histories."""
    row = dict(valid=False, n_iter=None, convergence=None)
    fields = [f"{part}_{metric}" for part in ("train", evaluation) for metric in ("auc", "acc", "loss")]
    row.update({field: None for field in fields})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if method == "SparseInit":
                state = initial
                row.update(n_iter=0, convergence=1)
            else:
                name, clipping, sparsity = METHOD_SPECS[method]
                cfg = module.TrainConfig(eta=ETA, max_iter=MAX_ITER,
                    tau=float(tau_frac * np.sqrt(len(y_train) / np.log(64))),
                    clip_type=clipping, sparsity=sparsity, tol=TOL, verbose=0, qr_every=0)
                state, history = module.train(initial, x_train, y_train, name, cfg)
                row.update(n_iter=int(history.n_iter), convergence=int(history.convergence))
            tensor = state.to_tensor()
            if row["convergence"] == -1 or not np.isfinite(tensor).all():
                return row, None, None
            predictions = {}
            for part, xx, yy in (("train", x_train, y_train), (evaluation, x_eval, y_eval)):
                p = expit(np.tensordot(xx, tensor, axes=([1, 2, 3], [0, 1, 2])))
                if not np.isfinite(p).all():
                    raise ValueError("Nonfinite predictions.")
                predictions[part] = p
                row.update({f"{part}_{key}": value for key, value in metrics(yy, p, clip).items()})
            row["valid"] = all(np.isfinite(row[key]) for key in fields)
            if not row["valid"]:
                raise ValueError("Nonfinite metrics.")
            return row, state, predictions
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        row.update(valid=False, convergence=-1)
        row.update({field: None for field in fields})
        return row, None, None


def fit_lasso(x_train, y_train, x_eval, y_eval, repeat):
    """Original notebook/reproduce.py LASSO selection; this is not AUC CV."""
    model = LogisticRegressionCV(Cs=np.logspace(-4, 4, 20), cv=5, penalty="l1",
        solver="liblinear", scoring="neg_log_loss", fit_intercept=False,
        n_jobs=1, random_state=BASE_SEED + repeat)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model.fit(x_train.reshape(len(y_train), -1), y_train.astype(int))
    row = dict(valid=True, C=float(model.C_[0]), n_iter=int(model.n_iter_.max()),
        convergence=int(not any(issubclass(w.category, ConvergenceWarning) for w in recorded)))
    for part, xx, yy in (("train", x_train, y_train), ("test", x_eval, y_eval)):
        p = model.predict_proba(xx.reshape(len(xx), -1))[:, 1]
        row.update({f"{part}_{key}": value for key, value in metrics(yy, p).items()})
    return row
