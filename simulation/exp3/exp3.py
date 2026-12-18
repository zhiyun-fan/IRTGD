"""Experiment III (3D): pre-update Gram IHT; 400 tasks, two sequential seeds per task."""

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
from scipy.special import gamma

SCRIPT_DIR = Path(__file__).resolve().parent
ALGORITHMS_DIR = SCRIPT_DIR.parent.parent / "algorithms"
sys.path.insert(0, str(ALGORITHMS_DIR))
import functions as alg
OUTPUT_DIR = Path(os.environ.get("EXP3_RESULTS_DIR", str(
    SCRIPT_DIR / "runs" / os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", "manual")) / "result"
))).expanduser()
ALGORITHM_SHA256 = hashlib.sha256(Path(alg.__file__).read_bytes()).hexdigest()
EXPECTED_ALGORITHM_SHA256 = "2bb2440d24f1a128402dd069eb438dadcf95ae25fe433af634246d03664f8c6d"
IHT_GRAM_STATE = "pre_update_core_and_factors"
SHAPE = (30, 30, 30)
RANK = (5, 5, 5)
TRUE_SPARSITY = (10, 10, 10)
FIT_SPARSITY = (15, 15, 15)
INIT_SPARSITY = (16, 16, 16)
INIT_R_QUANTILE = 0.99
INIT_TRUNCATION = "quant"
INIT_HOOI_N_ITER = 5
KAPPA = 5
SIGMA = 10.0
TRUTH_CORE_DIAG = (10.0, 8.0, 6.0, 4.0, 2.0)
N = 2000
DF_X = 2.5
DF_E = 1.3
NOISE_SCALE = 0.4
T_ABS_MOMENT = 2 * np.sqrt(DF_E) * gamma((DF_E + 1) / 2) / (
    (DF_E - 1) * np.sqrt(np.pi) * gamma(DF_E / 2)
)
NORMAL_NOISE_SCALE = float(NOISE_SCALE * T_ABS_MOMENT / np.sqrt(2 / np.pi))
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
ALL_METHODS = (
    ("srgd_blockwise", "srgd", "blockwise", "eta_tau"),
    ("rgd_entrywise", "rgd", "entrywise", "eta_tau"),
    ("srgd_dense", "srgd_dense", "blockwise", "eta_tau"),
    ("huber_gd", "huber_gd", None, "eta_huber_tau"),
    ("srgd_noclip", "srgd", "blockwise", "eta_only"),
    ("gd_noclip", "gd", None, "eta_only"),
)
METHODS = ALL_METHODS
SCENARIOS = (
    ("heavy", "heavy"),
    ("heavy", "normal"),
    ("normal", "heavy"),
    ("normal", "normal"),
)
# Keep SCENARIOS unchanged: its indices determine the original random seeds.
JOB_SCENARIOS = (SCENARIOS[0], SCENARIOS[3], SCENARIOS[1], SCENARIOS[2])
REPLICATIONS_PER_SCENARIO = 200
SEEDS_PER_TASK = 2


def task_mapping(task_id):
    tasks_per_scenario = REPLICATIONS_PER_SCENARIO // SEEDS_PER_TASK
    total_tasks = len(JOB_SCENARIOS) * tasks_per_scenario
    if not 0 <= task_id < total_tasks:
        raise ValueError(f"task_id must be between 0 and {total_tasks - 1}")
    case_index, seed_pair = divmod(task_id, tasks_per_scenario)
    first_seed = SEEDS_PER_TASK * seed_pair
    return JOB_SCENARIOS[case_index], tuple(range(first_seed, first_seed + SEEDS_PER_TASK))


def log(event, message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{event}] {message}", flush=True)


def verify_algorithm():
    if Path(alg.__file__).resolve() != ALGORITHMS_DIR / "functions.py":
        raise RuntimeError(f"Unexpected algorithm import: {alg.__file__}")
    if ALGORITHM_SHA256 != EXPECTED_ALGORITHM_SHA256:
        raise RuntimeError("Algorithm SHA-256 mismatch: expected the verified pre-update Gram implementation")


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
    core[idx, idx, idx] = TRUTH_CORE_DIAG
    return alg.TuckerState(core=core, factors=factors, supports=supports)


def make_data(rng, A_star, x_type, noise_type):
    if x_type == "heavy":
        X = rng.standard_t(DF_X, size=(N, *SHAPE)) / np.sqrt(DF_X / (DF_X - 2))
    elif x_type == "normal":
        X = rng.standard_normal(size=(N, *SHAPE))
    else:
        raise ValueError("x_type must be 'heavy' or 'normal'.")
    if noise_type == "heavy":
        noise_scale = NOISE_SCALE
        noise = noise_scale * rng.standard_t(DF_E, size=N)
    elif noise_type == "normal":
        noise_scale = NORMAL_NOISE_SCALE
        noise = noise_scale * rng.standard_normal(size=N)
    else:
        raise ValueError("noise_type must be 'heavy' or 'normal'.")
    y_signal = np.tensordot(X, A_star, axes=([1, 2, 3], [0, 1, 2]))
    return X, y_signal + noise, y_signal, noise, noise_scale


def make_init(X, y):
    started = time.perf_counter()
    state = alg.sparse_hooi_init(
        X, y, ranks=RANK, sparsity=INIT_SPARSITY,
        R=INIT_R_QUANTILE, truncation=INIT_TRUNCATION, n_iter=INIT_HOOI_N_ITER,
    )
    return state, {"q": INIT_R_QUANTILE, "seconds": time.perf_counter() - started}


def history_dict(history):
    result = {
        key: np.asarray([np.nan if value is None else float(value) for value in getattr(history, key)])
        for key in ("loss", "error", "change", "grad_norm")
    }
    result["clip_core"] = np.asarray([
        np.nan if row["core"] is None else float(row["core"]) for row in history.clip_rate
    ])
    result["clip_factors"] = np.asarray([
        [np.nan] * 3 if row["factors"] is None else row["factors"]
        for row in history.clip_rate
    ], dtype=float).reshape(-1, 3)
    return result


def state_arrays(state):
    return {
        "core": state.core.copy(),
        "factors": [factor.copy() for factor in state.factors],
        "supports": None if state.supports is None else [sorted(map(int, S)) for S in state.supports],
    }


def support_diagnostics(state, true_supports):
    if state.supports is None:
        estimated = precision = recall = None
    else:
        estimated = [sorted(map(int, S)) for S in state.supports]
        counts = [len(set(S) & set(T)) for S, T in zip(estimated, true_supports)]
        precision = [hit / max(len(S), 1) for hit, S in zip(counts, estimated)]
        recall = [hit / max(len(S), 1) for hit, S in zip(counts, true_supports)]
    return {
        "estimated_supports": estimated,
        "support_precision": precision,
        "support_recall": recall,
    }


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


def run_one(X, y, A_star, true_supports, state0, method_spec, base_tau, cv_seed):
    method_label, method, clip_type, cv_type = method_spec
    eta_grid = ETA_GRIDS[method_label]
    cv_cfg = base_config(method, clip_type, cv_type, base_tau, CV_MAX_ITER, eta_grid)
    # Use the display label: ScaledGD also uses the internal method "srgd".
    cv_cfg = replace(cv_cfg, qr_every=IRTGD_QR_EVERY
                     if method_label == "srgd_blockwise" else 0)
    grid = param_grid(cv_type, base_tau, eta_grid)

    def init_fn(X_fold, y_fold, fold_seed):
        return make_init(X_fold, y_fold)[0]

    def cv_fold_event(event, details):
        details = dict(details)
        if event == "FOLD_START":
            details.update(pid=os.getpid(), openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
                           omp_threads=os.environ.get("OMP_NUM_THREADS"))
        candidate = details.pop("candidate_id")
        fold = details.pop("fold")
        params = details.pop("params")
        fields = " ".join(f"{key}={value!r}" for key, value in details.items())
        log(f"CV_{event}", f"method={method_label} candidate={candidate}/{len(grid)} "
            f"fold={fold}/{CV_FOLDS} params={params} {fields}".rstrip())

    def cv_progress(candidate_id, params, row):
        prefix = f"method={method_label} candidate={candidate_id}/{len(grid)} params={params}"
        if row is None:
            log("CV_CANDIDATE_START", prefix)
        else:
            log("CV_CANDIDATE", f"{prefix} mean_score={row['mean_score']} "
                f"fold_scores={row['fold_scores']} elapsed_seconds={time.perf_counter() - started:.3f}")

    log("CV_START", f"method={method_label} candidates={len(grid)} folds={CV_FOLDS} "
        f"max_iter={CV_MAX_ITER} seed={cv_seed} n_jobs={CV_N_JOBS} qr_every={cv_cfg.qr_every}")
    started = time.perf_counter()
    best, table = alg.cv_select(
        X, y, method, cv_cfg, grid, init_fn, k_fold=CV_FOLDS, seed=cv_seed,
        n_jobs=CV_N_JOBS, progress_fn=cv_progress, fold_event_fn=cv_fold_event,
    )
    cv_seconds = time.perf_counter() - started
    selection_valid = any(np.isfinite(row["mean_score"]) for row in table)
    log("CV_END", f"method={method_label} seconds={cv_seconds:.3f} "
        f"best_params={best} selection_valid={selection_valid}")
    final_cfg = replace(cv_cfg, **best, max_iter=FINAL_MAX_ITER, verbose=0)
    log("FINAL_START", f"method={method_label} eta={final_cfg.eta} tau={final_cfg.tau} "
        f"huber_tau={final_cfg.huber_tau} max_iter={FINAL_MAX_ITER} qr_every={final_cfg.qr_every}")

    def final_event(event, details):
        fields = " ".join(f"{key}={value!r}" for key, value in details.items())
        log(f"FINAL_{event}", f"method={method_label} {fields}")

    started = time.perf_counter()
    state_hat, history = alg.train(
        state0, X, y, method, final_cfg, A_star=A_star,
        event_fn=final_event, progress_every=100,
    )
    final_seconds = time.perf_counter() - started
    failure_reason = fit_failure_reason(state_hat, history)
    fit_valid = failure_reason is None
    support = support_diagnostics(state_hat, true_supports)
    tau = None if cv_type == "eta_huber_tau" else float(final_cfg.tau)
    huber_tau = None if cv_type != "eta_huber_tau" else float(final_cfg.huber_tau)
    log("FINAL_END", f"method={method_label} seconds={final_seconds:.3f} "
        f"eta={final_cfg.eta} max_iter={final_cfg.max_iter} n_iter={history.n_iter} "
        f"fit_valid={fit_valid} failure_reason={failure_reason} "
        f"convergence={history.convergence} final_error={history.final_error} "
        f"estimated_supports={support['estimated_supports']} "
        f"precision={support['support_precision']} recall={support['support_recall']}")
    return {
        "method": method_label,
        "iht_gram_state": IHT_GRAM_STATE,
        "algorithm_sha256": ALGORITHM_SHA256,
        "base_method": method,
        "clip_type": clip_type,
        "cv_type": cv_type,
        "eta": float(final_cfg.eta),
        "final_max_iter": int(final_cfg.max_iter),
        "qr_every": int(final_cfg.qr_every),
        "fit_valid": bool(fit_valid),
        "failure_reason": failure_reason,
        "tau": tau,
        "tau_frac": None if tau is None else float(tau / base_tau),
        "huber_tau": huber_tau,
        "best_params": best,
        "selection_valid": bool(selection_valid),
        "cv_table": table,
        "cv_seconds": float(cv_seconds),
        "history": history_dict(history),
        "final_error": None if history.final_error is None else float(history.final_error),
        "final_loss": None if history.final_loss is None else float(history.final_loss),
        "n_iter": int(history.n_iter),
        "convergence": history.convergence,
        "final_seconds": float(final_seconds),
        **support,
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
    log("SAVED", f"path={output_file} status={output['status']} methods={len(output['results'])}")

def experiment_settings(rep_id, x_type, noise_type, snr=None):
    sid = SCENARIOS.index((x_type, noise_type))
    truth_seed = 913 + rep_id
    data_seed = 2077 + 1000 * rep_id + sid
    cv_seed = 90000 + 1000 * rep_id + 10 * sid
    base_tau = float(np.sqrt(N / np.log(max(SHAPE))))
    noise_scale = NOISE_SCALE if noise_type == "heavy" else NORMAL_NOISE_SCALE
    return {
        "experiment": "III", "tensor_order": 3,
        "iht_gram_state": IHT_GRAM_STATE, "algorithm_sha256": ALGORITHM_SHA256,
        "dense_policy": ("train_all_six" if any(s[0] == "srgd_dense" for s in METHODS)
                         else "skip_training_reuse_archived_noqr"), "shape": SHAPE, "rank": RANK,
        "true_sparsity": TRUE_SPARSITY, "fit_sparsity": FIT_SPARSITY, "init_sparsity": INIT_SPARSITY,
        "init_R_quantile": INIT_R_QUANTILE, "init_truncation": INIT_TRUNCATION,
        "init_hooi_n_iter": INIT_HOOI_N_ITER,
        "kappa": KAPPA, "sigma": SIGMA, "truth_core_diag": TRUTH_CORE_DIAG,
        "truth_core_construction": "superdiagonal_arithmetic", "truth_tensor_normalization": "none",
        "truth_factor_generation": "active Gaussian QR with independent right orthogonal rotation",
        "n": N, "df_x": DF_X, "df_e": DF_E, "noise_scale_heavy": NOISE_SCALE,
        "noise_scale_normal_abs1_matched": NORMAL_NOISE_SCALE, "actual_noise_scale": float(noise_scale),
        "cv_max_iter": CV_MAX_ITER, "final_max_iter": FINAL_MAX_ITER, "cv_folds": CV_FOLDS,
        "cv_n_jobs": CV_N_JOBS,
        "qr_every_by_method": {
            spec[0]: IRTGD_QR_EVERY if spec[0] == "srgd_blockwise" else 0
            for spec in METHODS
        },
        "eta_grids": {spec[0]: ETA_GRIDS[spec[0]] for spec in METHODS}, "tau_fracs": TAU_FRACS, "tau0": base_tau,
        "tau0_type": "normal_base_sqrt_n_over_log_pmax", "huber_taus": HUBER_TAUS,
        "methods": METHODS, "scenarios": SCENARIOS, "truth_seed": truth_seed,
        "data_seed": data_seed, "cv_seed": cv_seed, "rep_id": rep_id, "scenario_id": sid,
        "x_type": x_type, "noise_type": noise_type, "snr": snr, "init": "sparse_hooi",
        "noise_normalization": "match_first_absolute_moment", "init_method": "linear",
        "init_moment_scale": 1.0, "tol": 0.0, "cv_tau_uses_full_sample_n": True,
    }


def run_scenario(rep_id, x_type, noise_type):
    verify_algorithm()
    output_file = OUTPUT_DIR / f"rep_{rep_id}_x_{x_type}_e_{noise_type}.pkl"
    if output_file.exists():
        raise FileExistsError(f"Output already exists: {output_file}.")
    scenario_start = time.perf_counter()
    sid = SCENARIOS.index((x_type, noise_type))
    truth_seed = 913 + rep_id
    data_seed = 2077 + 1000 * rep_id + sid
    cv_seed = 90000 + 1000 * rep_id + 10 * sid
    base_tau = float(np.sqrt(N / np.log(max(SHAPE))))
    log("SCENARIO_START", f"rep_id={rep_id} x_type={x_type} noise_type={noise_type} "
        f"shape={SHAPE} rank={RANK} n={N} s_true/fit/init={TRUE_SPARSITY}/{FIT_SPARSITY}/{INIT_SPARSITY} "
        f"cv_iter={CV_MAX_ITER} final_iter={FINAL_MAX_ITER} tau0={base_tau:.6g}")
    true_state = make_truth(np.random.default_rng(truth_seed))
    A_star = true_state.to_tensor()
    started = time.perf_counter()
    X, y, y_signal, noise, noise_scale = make_data(
        np.random.default_rng(data_seed), A_star, x_type, noise_type,
    )
    data_seconds = time.perf_counter() - started
    state0, init_info = make_init(X, y)
    init_error = float(np.linalg.norm(state0.to_tensor() - A_star) / np.linalg.norm(A_star))
    snr = float(np.mean(np.abs(y_signal)) / np.mean(np.abs(noise)))
    log("DATA_INIT_END", f"data_seconds={data_seconds:.3f} init_seconds={init_info['seconds']:.3f} "
        f"init_quantile={INIT_R_QUANTILE} init_error={init_error:.6g} snr={snr:.6g}")
    settings = experiment_settings(rep_id, x_type, noise_type, snr=snr)
    output = {
        "results": [], "settings": settings, "truth": state_arrays(true_state),
        "initial_state": state_arrays(state0), "initialization": init_info,
        "init_error": init_error, "data_seconds": float(data_seconds),
        "status": "running", "completed_methods": [],
    }
    save_result(output_file, output, initial=True)
    for method_id, spec in enumerate(METHODS, start=1):
        log("METHOD_START", f"index={method_id}/{len(METHODS)} method={spec[0]}")
        result = run_one(X, y, A_star, true_state.supports, state0, spec, base_tau, cv_seed)
        result.update({
            "rep_id": rep_id, "x_type": x_type, "noise_type": noise_type, "scenario_id": sid,
            "kappa": KAPPA, "sigma": SIGMA, "n": N, "df_x": DF_X, "df_e": DF_E,
            "noise_scale": float(noise_scale), "noise_scale_heavy": NOISE_SCALE,
            "noise_scale_normal_abs1_matched": NORMAL_NOISE_SCALE, "tau0": base_tau, "snr": snr,
            "init_R_quantile": INIT_R_QUANTILE, "init_truncation": INIT_TRUNCATION,
            "init_sparsity": INIT_SPARSITY, "init_hooi_n_iter": INIT_HOOI_N_ITER,
            "init_error": init_error,
            "true_supports": [sorted(S) for S in true_state.supports],
            "initial_supports": [sorted(S) for S in state0.supports],
            "true_tensor_norm": float(np.linalg.norm(A_star)), "truth_core_diag": TRUTH_CORE_DIAG,
        })
        output["results"].append(result)
        output["completed_methods"].append(spec[0])
        output["scenario_seconds"] = float(time.perf_counter() - scenario_start)
        save_result(output_file, output)
    output["status"] = "completed"
    output["scenario_seconds"] = float(time.perf_counter() - scenario_start)
    save_result(output_file, output)
    log("SCENARIO_END", f"seconds={output['scenario_seconds']:.3f} output={output_file}")
    return output_file


def main():
    global CV_N_JOBS, IRTGD_QR_EVERY, OUTPUT_DIR, METHODS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", "--task_id", dest="task_id", type=int, default=0,
                        help="0..399: two consecutive seeds per task; 100 tasks each for HH, NN, HN, NH")
    parser.add_argument("--cv-jobs", type=int, default=5, help="1..5 fold workers; default 5")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Destination for complete six-method PKLs; existing files are refused")
    parser.add_argument("--dry-run", action="store_true", help="Print settings without data, CV or output files")
    args = parser.parse_args()
    verify_algorithm()
    METHODS = ALL_METHODS
    OUTPUT_DIR = args.output_dir.expanduser().resolve()
    if not 1 <= args.cv_jobs <= CV_FOLDS:
        parser.error(f"--cv-jobs must be between 1 and {CV_FOLDS}")
    CV_N_JOBS, IRTGD_QR_EVERY = args.cv_jobs, 0
    try:
        (x_type, noise_type), rep_ids = task_mapping(args.task_id)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        base_tau = float(np.sqrt(N / np.log(max(SHAPE))))
        fits = sum(len(param_grid(spec[3], base_tau, ETA_GRIDS[spec[0]])) * CV_FOLDS for spec in METHODS)
        runs = [dict(rep_id=rep_id, settings=experiment_settings(rep_id, x_type, noise_type),
                     output=str(OUTPUT_DIR / f"rep_{rep_id}_x_{x_type}_e_{noise_type}.pkl"))
                for rep_id in rep_ids]
        print(json.dumps(dict(task_id=args.task_id, rep_ids=rep_ids, execution="sequential", runs=runs,
            cv_fits_per_seed=fits, final_fits_per_seed=len(METHODS),
            cv_fits_per_task=fits * len(rep_ids), final_fits_per_task=len(METHODS) * len(rep_ids)), indent=2))
        return
    for rep_id in rep_ids:
        target = OUTPUT_DIR / f"rep_{rep_id}_x_{x_type}_e_{noise_type}.pkl"
        if target.exists():
            raise FileExistsError(f"Output already exists: {target}.")
    log("ALGORITHM", f"path={Path(alg.__file__).resolve()} sha256={ALGORITHM_SHA256} "
        f"iht_gram_state={IHT_GRAM_STATE} dense_policy={experiment_settings(rep_ids[0], x_type, noise_type)['dense_policy']}")
    log("TASK_MAPPING", f"task_id={args.task_id} rep_ids={list(rep_ids)} execution=sequential "
        f"x_type={x_type} noise_type={noise_type}")
    for rep_id in rep_ids:
        run_scenario(rep_id, x_type, noise_type)
    log("EXPERIMENT_END", f"experiment=III task_id={args.task_id} rep_ids={list(rep_ids)} "
        f"x_type={x_type} noise_type={noise_type} scenarios=1 seeds={len(rep_ids)}")


if __name__ == "__main__":
    main()
