"""Four-way experiment: pre-update Gram IHT, fresh CV, no QR; all six methods by default."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ALGORITHMS_DIR = SCRIPT_DIR.parent.parent / "algorithms"
sys.path.insert(0, str(ALGORITHMS_DIR))
import functions_4d as alg
OUTPUT_DIR = Path(os.environ.get("EXP3_4D_RESULTS_DIR", str(
    SCRIPT_DIR / "runs" / os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", "manual")) / "result"
))).expanduser()
ALGORITHM_SHA256 = hashlib.sha256(Path(alg.__file__).read_bytes()).hexdigest()
EXPECTED_ALGORITHM_SHA256 = "b9eb1daca7c6127eb1068837467a579343d05fb1102b53bdc27276b848191179"
IHT_GRAM_STATE = "pre_update_core_and_factors"
# Retain the 1007_4d_2 experiment workflow with the specified DGP.
SHAPE = (15, 15, 15, 15)
RANK = (4, 4, 4, 4)
TRUE_SPARSITY = (5, 5, 5, 5)
FIT_SPARSITY = (7, 7, 7, 7)
INIT_SPARSITY = (7, 7, 7, 7)
INIT_R_QUANTILE = 0.99
INIT_TRUNCATION = "quant"
INIT_HOOI_N_ITER = 5
KAPPA = 4.0
SIGMA = 10.0
TRUTH_CORE_DIAG = tuple(float(value) for value in np.linspace(10.0, 2.5, RANK[0]))
N = 4000
DF_X = 2.5
DF_E = 1.3
NOISE_SCALE = 0.4
CV_MAX_ITER = 1000
FINAL_MAX_ITER = 1000
CV_FOLDS = 5
CV_N_JOBS = 5
IRTGD_QR_EVERY = 0
ETA_GRIDS = {
    "srgd_blockwise": (0.1, 0.01, 0.001),
    "rgd_entrywise": (0.1, 0.01, 0.001),
    "srgd_dense": (0.1, 0.01, 0.001),
    "huber_gd": (0.1, 0.01, 0.001),
    "srgd_noclip": (0.1, 0.01, 0.001),
    "gd_noclip": (0.1, 0.01, 0.001),
}
TAU_FRACS = (0.1, 0.2, 0.5, 1.0, 2.5, 5.0)
HUBER_TAUS = (0.1, 0.5, 1.0, 2.0, 3.0, 5.0)
METHODS = (
    ("srgd_blockwise", "srgd", "blockwise", "eta_tau"),
    ("rgd_entrywise", "rgd", "entrywise", "eta_tau"),
    ("srgd_dense", "srgd_dense", "blockwise", "eta_tau"),
    ("huber_gd", "huber_gd", None, "eta_huber_tau"),
    ("srgd_noclip", "scaled_gd", None, "eta_only"),
    ("gd_noclip", "gd", None, "eta_only"),
)
METHOD_GROUPS = {
    "all": tuple(spec[0] for spec in METHODS),
    "sparse": tuple(spec[0] for spec in METHODS if spec[0] != "srgd_dense"),
    "irtgd": ("srgd_blockwise",),
    "rgd": ("rgd_entrywise",),
    "irtgd_dense": ("srgd_dense",),
    "scaled_gd": ("srgd_noclip",),
    "baselines": ("huber_gd", "srgd_noclip", "gd_noclip"),
    "rgd_huber": ("rgd_entrywise", "huber_gd"),
    "irtgd_baselines": ("srgd_blockwise", "srgd_noclip", "gd_noclip"),
}
ARRAY_GROUPS = ("rgd_huber", "irtgd_baselines")


def task_mapping(task_id, *, include_dense=True):
    limit = 200 if include_dense else 400
    if not 0 <= task_id < limit:
        raise ValueError(f"task-id must be between 0 and {limit - 1}")
    if include_dense:
        return task_id, "all"
    return task_id % 200, ARRAY_GROUPS[task_id // 200]


def log(event, message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{event}] {message}", flush=True)


def verify_algorithm():
    if Path(alg.__file__).resolve() != ALGORITHMS_DIR / "functions_4d.py":
        raise RuntimeError(f"Unexpected algorithm import: {alg.__file__}")
    if ALGORITHM_SHA256 != EXPECTED_ALGORITHM_SHA256:
        raise RuntimeError("Algorithm SHA-256 mismatch: expected the verified pre-update Gram implementation")


def group_methods(method_group):
    labels = METHOD_GROUPS[method_group]
    return tuple(spec for spec in METHODS if spec[0] in labels)


def result_path(seed, method_group="all"):
    return OUTPUT_DIR / f"seed_{seed}.pkl"

def make_truth(rng):
    factors = []
    supports = []
    for p, r, s in zip(SHAPE, RANK, TRUE_SPARSITY):
        idx = np.sort(rng.choice(p, size=s, replace=False))
        Q, _ = np.linalg.qr(rng.normal(size=(s, r)))
        O, _ = np.linalg.qr(rng.normal(size=(r, r)))
        U = np.zeros((p, r))
        U[idx] = Q[:, :r] @ O
        factors.append(U)
        supports.append(set(int(i) for i in idx))
    core = np.zeros(RANK)
    idx = np.arange(RANK[0])
    core[idx, idx, idx, idx] = TRUTH_CORE_DIAG
    return alg.TuckerState(core=core, factors=factors, supports=supports)


def make_data(rng, A_star):
    X = rng.standard_t(DF_X, size=(N, *SHAPE)) / np.sqrt(DF_X / (DF_X - 2))
    noise = NOISE_SCALE * rng.standard_t(DF_E, size=N)
    y_signal = np.tensordot(X, A_star, axes=([1, 2, 3, 4], [0, 1, 2, 3]))
    return X, y_signal + noise


def make_init(X, y):
    return alg.sparse_hooi_init(
        X, y, ranks=RANK, sparsity=INIT_SPARSITY,
        R=INIT_R_QUANTILE, truncation=INIT_TRUNCATION, n_iter=INIT_HOOI_N_ITER,
    )


def param_grid(cv_type, base_tau, eta_grid):
    if cv_type == "eta_tau":
        return [{"eta": float(eta), "tau": float(frac * base_tau)}
                for eta in eta_grid for frac in TAU_FRACS]
    if cv_type == "eta_huber_tau":
        return [{"eta": float(eta), "huber_tau": float(tau)}
                for eta in eta_grid for tau in HUBER_TAUS]
    if cv_type == "eta_only":
        return [{"eta": float(eta)} for eta in eta_grid]
    raise ValueError(f"Unknown cv_type={cv_type!r}.")


def base_config(method, clip_type, cv_type, base_tau, max_iter, eta_grid):
    return alg.TrainConfig(
        eta=eta_grid[0], max_iter=max_iter,
        tau=TAU_FRACS[0] * base_tau if cv_type == "eta_tau" else np.inf,
        clip_type=clip_type,
        huber_tau=HUBER_TAUS[0] if cv_type == "eta_huber_tau" else None,
        sparsity=None if method.endswith("_dense") else FIT_SPARSITY,
        tol=0.0, verbose=0,
    )


def fit_failure_reason(state, history):
    if history.convergence == -1:
        return "training_failure"
    if history.final_loss is None or not np.isfinite(history.final_loss):
        return "nonfinite_loss"
    if not (np.all(np.isfinite(state.core))
            and all(np.all(np.isfinite(U)) for U in state.factors)):
        return "nonfinite_state"
    return None


def run_one(X, y, A_star, state0, method_spec, base_tau, cv_seed):
    method_label, method, clip_type, cv_type = method_spec
    eta_grid = ETA_GRIDS[method_label]
    cv_cfg = base_config(method, clip_type, cv_type, base_tau, CV_MAX_ITER, eta_grid)
    cv_cfg = replace(cv_cfg, qr_every=IRTGD_QR_EVERY
                     if method_label in ("srgd_blockwise", "srgd_dense") else 0)
    grid = param_grid(cv_type, base_tau, eta_grid)

    def init_fn(X_fold, y_fold, _fold_seed):
        return make_init(X_fold, y_fold)

    def cv_progress(candidate_id, params, row):
        prefix = f"method={method_label} candidate={candidate_id}/{len(grid)} params={params}"
        if row is None:
            log("CV_CANDIDATE_START", prefix)
        else:
            log("CV_CANDIDATE_END", f"{prefix} mean_score={row['mean_score']} "
                f"fold_scores={row['fold_scores']} elapsed_seconds={time.perf_counter() - started:.3f}")

    log("CV_START", f"method={method_label} candidates={len(grid)} folds={CV_FOLDS} "
        f"max_iter={CV_MAX_ITER} seed={cv_seed} n_jobs={CV_N_JOBS} qr_every={cv_cfg.qr_every}")
    started = time.perf_counter()
    best, table = alg.cv_select(
        X, y, method, cv_cfg, grid, init_fn, k_fold=CV_FOLDS, seed=cv_seed, n_jobs=CV_N_JOBS,
        progress_fn=cv_progress,
    )
    cv_seconds = time.perf_counter() - started
    selection_valid = any(np.isfinite(row["mean_score"]) for row in table)
    log("CV_END", f"method={method_label} seconds={cv_seconds:.3f} "
        f"best_params={best} selection_valid={selection_valid}")
    final_cfg = replace(cv_cfg, **best, max_iter=FINAL_MAX_ITER, verbose=1)
    log("FINAL_START", f"method={method_label} eta={final_cfg.eta} tau={final_cfg.tau} "
        f"huber_tau={final_cfg.huber_tau} max_iter={FINAL_MAX_ITER} qr_every={final_cfg.qr_every}")
    started = time.perf_counter()
    state_hat, history = alg.train(state0, X, y, method, final_cfg, A_star=A_star)
    final_seconds = time.perf_counter() - started
    failure_reason = fit_failure_reason(state_hat, history)
    fit_valid = failure_reason is None
    log("FINAL_END", f"method={method_label} seconds={final_seconds:.3f} "
        f"n_iter={history.n_iter} "
        f"fit_valid={fit_valid} failure_reason={failure_reason} "
        f"convergence={history.convergence} final_error={history.final_error}")
    return {
        "method": method_label,
        "iht_gram_state": IHT_GRAM_STATE if method_label != "srgd_dense" else "not_applied_dense",
        "algorithm_sha256": ALGORITHM_SHA256,
        "cv_seconds": float(cv_seconds), "final_seconds": float(final_seconds),
        "qr_every": int(final_cfg.qr_every),
        "best_params": best,
        "cv_score": float(min(row["mean_score"] for row in table)),
        "selection_valid": bool(selection_valid),
        "final_error": history.final_error,
        "fit_valid": bool(fit_valid),
        "failure_reason": failure_reason,
        "n_iter": int(history.n_iter),
        "convergence": history.convergence,
    }


def save_result(output_file, output, initial=False):
    # Publish the first complete checkpoint without replacing another writer's file.
    # Only the process that successfully claimed the output continues to later saves.
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=output_file.parent, prefix="." + output_file.stem + "_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            pickle.dump(output, stream, protocol=pickle.HIGHEST_PROTOCOL)
        if initial:
            os.link(name, output_file)
        else:
            os.replace(name, output_file)
    finally:
        Path(name).unlink(missing_ok=True)

def experiment_settings(seed, method_group):
    methods = group_methods(method_group)
    return {
        "experiment": "III_4d", "dgp": "heavy_heavy", "shape": SHAPE, "rank": RANK,
        "tensor_order": 4, "iht_gram_state": IHT_GRAM_STATE, "algorithm_sha256": ALGORITHM_SHA256,
        "dense_policy": "train_included_dense" if any(s[0] == "srgd_dense" for s in methods)
                        else "skip_training_reuse_archived_noqr",
        "true_sparsity": TRUE_SPARSITY, "fit_sparsity": FIT_SPARSITY, "init_sparsity": INIT_SPARSITY,
        "init_R_quantile": INIT_R_QUANTILE, "init_truncation": INIT_TRUNCATION,
        "init_hooi_n_iter": INIT_HOOI_N_ITER,
        "kappa": KAPPA, "sigma": SIGMA, "truth_core_diag": TRUTH_CORE_DIAG,
        "n": N, "df_x": DF_X, "df_e": DF_E, "noise_scale": NOISE_SCALE,
        "cv_max_iter": CV_MAX_ITER, "final_max_iter": FINAL_MAX_ITER, "cv_folds": CV_FOLDS,
        "cv_n_jobs": CV_N_JOBS,
        "qr_every_by_method": {
            spec[0]: IRTGD_QR_EVERY if spec[0] in ("srgd_blockwise", "srgd_dense") else 0
            for spec in methods
        },
        "eta_grids": {spec[0]: ETA_GRIDS[spec[0]] for spec in methods},
        "tau_fracs": TAU_FRACS, "tau0": float(np.sqrt(N / np.log(max(SHAPE)))),
        "huber_taus": HUBER_TAUS,
        "method_group": method_group, "methods": methods,
        # Group and job ID do not enter the paired random streams.
        "truth_seed": 913 + seed, "data_seed": 2077 + 1000 * seed,
        "cv_seed": 90000 + 1000 * seed, "seed": seed,
        "tol": 0.0,
    }


def run_experiment(seed, *, method_group="all"):
    verify_algorithm()
    settings = experiment_settings(seed, method_group)
    methods = settings["methods"]
    output_file = result_path(seed, method_group)
    if output_file.exists():
        raise FileExistsError(f"Output already exists: {output_file}.")
    run_start = time.perf_counter()
    log("RUN_START", f"group={method_group} seed={seed} shape={SHAPE} rank={RANK} n={N}")
    log("ALGORITHM", f"path={Path(alg.__file__).resolve()} sha256={ALGORITHM_SHA256} "
        f"iht_gram_state={IHT_GRAM_STATE} qr_every=0")
    true_state = make_truth(np.random.default_rng(settings["truth_seed"]))
    A_star = true_state.to_tensor()
    X, y = make_data(np.random.default_rng(settings["data_seed"]), A_star)
    started = time.perf_counter()
    state0 = make_init(X, y)
    init_seconds = time.perf_counter() - started
    init_error = float(np.linalg.norm(state0.to_tensor() - A_star) / np.linalg.norm(A_star))
    log("INIT_END", f"seconds={init_seconds:.3f} init_error={init_error:.6g}")
    output = {
        "results": [], "settings": settings,
        "init_error": init_error, "status": "running",
        "completed_methods": [],
    }
    save_result(output_file, output, initial=True)
    for method_id, spec in enumerate(methods, start=1):
        log("METHOD_START", f"group={method_group} method={spec[0]} index={method_id}/{len(methods)}")
        result = run_one(X, y, A_star, state0, spec, settings["tau0"], settings["cv_seed"])
        output["results"].append(result)
        output["completed_methods"].append(spec[0])
        output["run_seconds"] = float(time.perf_counter() - run_start)
        if method_id == len(methods):
            output["status"] = "completed"
        save_result(output_file, output)
    log("RUN_END", f"group={method_group} seed={seed} seconds={time.perf_counter() - run_start:.3f} output={output_file}")
    return output_file


def main():
    global CV_N_JOBS, OUTPUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument("--seed", type=int, help="Seed 0..199 for a direct run")
    entry.add_argument("--task-id", "--task_id", type=int,
                       help="0..199: one seed with all six methods per task")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Destination for complete six-method PKLs; existing files are refused")
    parser.add_argument("--cv-jobs", type=int, default=5, help="1..5 CV fold workers; default 5")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print settings and derived seeds without generating data or fitting")
    args = parser.parse_args()
    OUTPUT_DIR = args.output_dir.expanduser().resolve()
    if args.task_id is not None:
        try:
            seed, method_group = task_mapping(args.task_id)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        seed = args.seed
        if not 0 <= seed < 200:
            parser.error("seed must be between 0 and 199")
        method_group = "all"
    if not 1 <= args.cv_jobs <= CV_FOLDS:
        parser.error(f"cv-jobs must be between 1 and {CV_FOLDS}")
    CV_N_JOBS = args.cv_jobs
    verify_algorithm()
    if args.dry_run:
        settings = experiment_settings(seed, method_group)
        grid_sizes = {
            label: len(param_grid(cv_type, settings["tau0"], ETA_GRIDS[label]))
            for label, _method, _clip_type, cv_type in settings["methods"]
        }
        print(json.dumps({
            **settings,
            "task_id": args.task_id,
            "output": str(result_path(seed, method_group)),
            "cv_candidates_per_method": grid_sizes,
            "cv_fits": CV_FOLDS * sum(grid_sizes.values()), "final_fits": len(settings["methods"]),
        }, indent=2))
        return
    run_experiment(seed, method_group=method_group)


if __name__ == "__main__":
    main()
