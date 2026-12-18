"""Experiment II rerun: pre-update Gram IHT, one replication per process."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import tempfile

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ALGORITHMS_DIR = SCRIPT_DIR.parent.parent / "algorithms"
sys.path.insert(0, str(ALGORITHMS_DIR))
import functions as alg

if Path(alg.__file__).resolve() != (ALGORITHMS_DIR / "functions.py").resolve():
    raise ImportError("Expected the archived shared functions.py")
OUTPUT_DIR = SCRIPT_DIR / "runs" / os.environ.get("SLURM_ARRAY_JOB_ID", "manual") / "result"
SHAPE = (30, 30, 30)
RANK = (4, 4, 4)
TRUE_SPARSITY = (10, 10, 10)
FIT_SPARSITY = (13, 13, 13)
INIT_SPARSITY = (16, 16, 16)
INIT_R_QUANTILE = 0.99
INIT_TRUNCATION = "quant"
INIT_HOOI_N_ITER = 5
KAPPA_LIST = (1.0, 5.0, 10.0)
SIGMA = 10.0
N = 2000
EPS_X = 0.5
EPS_E = 0.5
NOISE_SCALE = 0.1
CV_MAX_ITER = 1000
MAX_ITER = 1000
CV_FOLDS = 5
ETAS = (0.1, 0.01, 0.001)
TAU_FRACS = (0.1, 0.2, 0.5, 0.8, 2.0)
METHODS = (
    ("srgd_blockwise", "srgd", "blockwise"),
    ("rgd_entrywise", "rgd", "entrywise"),
)


def make_truth(rng, kappa):
    factors, supports = [], []
    for p, r, s in zip(SHAPE, RANK, TRUE_SPARSITY):
        idx = np.sort(rng.choice(p, size=s, replace=False))
        angles = 2 * np.pi * np.arange(s) / s
        # Two Fourier pairs retain the original equal supported-row energy.
        Q = np.column_stack(
            [np.cos(angles), np.sin(angles), np.cos(2 * angles), np.sin(2 * angles)]
        ) * np.sqrt(2 / s)
        O, _ = np.linalg.qr(rng.normal(size=(r, r)))
        U = np.zeros((p, r))
        U[idx] = Q @ O
        factors.append(U)
        supports.append(set(int(i) for i in idx))
    core = np.zeros(RANK)
    diag = np.arange(RANK[0])
    core[diag, diag, diag] = np.linspace(SIGMA, SIGMA / kappa, RANK[0])
    return alg.TuckerState(core=core, factors=factors, supports=supports)


def make_data(rng, A_star):
    df_x = 2 + EPS_X
    X = rng.standard_t(df_x, size=(N, *SHAPE)) / np.sqrt(df_x / (df_x - 2))
    noise = NOISE_SCALE * rng.standard_t(1 + EPS_E, size=N)
    signal = np.tensordot(X, A_star, axes=([1, 2, 3], [0, 1, 2]))
    return X, signal + noise, signal, noise


def make_init(X, y):
    started = time.perf_counter()
    state = alg.sparse_hooi_init(
        X, y, ranks=RANK, sparsity=INIT_SPARSITY,
        R=INIT_R_QUANTILE, truncation=INIT_TRUNCATION,
        n_iter=INIT_HOOI_N_ITER,
    )
    return state, {"q": INIT_R_QUANTILE, "seconds": time.perf_counter() - started}


def tau0(n):
    return float(np.sqrt(n / np.log(max(SHAPE))))


def history_dict(history):
    result = {
        name: np.asarray([np.nan if value is None else float(value) for value in getattr(history, name)])
        for name in ("loss", "error", "change", "grad_norm")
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
    return {"core": state.core.copy(), "factors": [factor.copy() for factor in state.factors],
            "supports": [sorted(map(int, S)) for S in state.supports]}


def support_diagnostics(state, true_supports):
    estimated = [sorted(map(int, S)) for S in state.supports]
    counts = [len(set(selected) & set(S)) for selected, S in zip(estimated, true_supports)]
    return {
        "estimated_supports": estimated,
        "support_precision": [hit / max(len(S), 1) for hit, S in zip(counts, estimated)],
        "support_recall": [hit / max(len(S), 1) for hit, S in zip(counts, true_supports)],
    }


def save_results(path, output, initial=False):
    # Atomically reserve a new output before fitting, then replace checkpoints.
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.stem + "_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            pickle.dump(output, stream, protocol=pickle.HIGHEST_PROTOCOL)
        if initial:
            os.link(name, path)
        else:
            os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def run_one(X, y, A_star, true_supports, state0, method_spec, eta, base_tau, cv_seed,
            qr_every=0, cv_jobs=1):
    method_label, method, clip_type = method_spec
    base_cfg = alg.TrainConfig(
        eta=eta, max_iter=CV_MAX_ITER, tau=TAU_FRACS[0] * base_tau,
        clip_type=clip_type, sparsity=FIT_SPARSITY, tol=0.0, verbose=0,
        # RGD is unscaled and does not admit the compensated QR option.
        qr_every=qr_every if method == "srgd" else 0,
    )
    grid = [{"tau": float(frac * base_tau)} for frac in TAU_FRACS]
    def init_fn(X_fold, y_fold, _seed):
        return make_init(X_fold, y_fold)[0]

    def fold_event(event, details):
        # The library supplies stable labels; counters are not shared by workers.
        if event == "FOLD_START":
            details = {**details, "pid": os.getpid(),
                       "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                       "omp_threads": os.environ.get("OMP_NUM_THREADS")}
        if event in ("FOLD_START", "FOLD_END", "FIT_FAILED", "NUMERICAL_WARNING"):
            print(f"    CV {event}: " + json.dumps(details, default=str), flush=True)

    print(f"    CV start: {len(grid)} taus, {CV_FOLDS} folds, {CV_MAX_ITER} steps, "
          f"workers={min(cv_jobs, CV_FOLDS)}", flush=True)
    started = time.perf_counter()
    best, table = alg.cv_select(
        X, y, method, base_cfg, grid, init_fn, k_fold=CV_FOLDS, seed=cv_seed,
        n_jobs=cv_jobs, fold_event_fn=fold_event,
    )
    cv_seconds = time.perf_counter() - started
    selection_valid = bool(any(np.isfinite(row["mean_score"]) for row in table))
    for row in table:
        print(f"    CV tau={row['params']['tau']:.6g}, mean_score={row['mean_score']:.6g}", flush=True)
    print(f"    CV end: seconds={cv_seconds:.3f}, selection_valid={selection_valid}, "
          f"selected={best}", flush=True)

    # Keep the implementation's fallback when every candidate is invalid,
    # and record selection_valid=False so it is not treated as an optimal tau.
    cfg = replace(base_cfg, **best, max_iter=MAX_ITER, verbose=0)
    print(f"    Final fit start: {MAX_ITER} steps", flush=True)
    started = time.perf_counter()
    state_hat, history = alg.train(state0, X, y, method, cfg, A_star=A_star)
    fit_seconds = time.perf_counter() - started
    result = {
        "method": method_label, "base_method": method, "clip_type": clip_type,
        "tune": True, "eta": float(eta), "tau": float(cfg.tau),
        "tau_frac": float(cfg.tau / base_tau), "huber_tau": None,
        "cv_table": table, "cv_seconds": cv_seconds, "selection_valid": selection_valid,
        "history": history_dict(history), "final_error": history.final_error,
        "final_loss": history.final_loss, "n_iter": int(history.n_iter),
        "convergence": history.convergence, "fit_seconds": fit_seconds,
        "cv_max_iter": CV_MAX_ITER, "final_max_iter": MAX_ITER,
        "qr_every": cfg.qr_every,
        "cv_jobs": min(cv_jobs, CV_FOLDS),
    }
    result.update(support_diagnostics(state_hat, true_supports))
    print(f"    Final fit end: seconds={fit_seconds:.3f}, tau_frac={result['tau_frac']:.6g}, "
          f"error={history.final_error}, n_iter={history.n_iter}, "
          f"convergence={history.convergence}, supports={result['estimated_supports']}, "
          f"precision={result['support_precision']}, recall={result['support_recall']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rep_id", "--rep-id", dest="rep_id", type=int, default=0)
    parser.add_argument("--qr-every", type=int, default=0,
                        help="Compensated QR interval for IRTGD only; 0 disables it (default).")
    parser.add_argument("--cv-jobs", type=int, default=1,
                        help="Parallel CV folds (1-5); HPC script supplies 5, each with 1 BLAS thread.")
    parser.add_argument("--output-dir", type=Path,
                        help="Results directory; defaults to runs/JOB_ID/result or runs/manual/result.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print settings and fit counts without generating data or fitting.")
    args = parser.parse_args()
    if args.rep_id < 0:
        parser.error("rep_id must be nonnegative")
    if args.qr_every < 0:
        parser.error("qr-every must be nonnegative")
    if not 1 <= args.cv_jobs <= CV_FOLDS:
        parser.error(f"cv-jobs must be between 1 and {CV_FOLDS}")
    output_dir = Path(args.output_dir or os.environ.get("EXP2_RESULTS_DIR") or OUTPUT_DIR).expanduser()
    if args.qr_every:
        output_dir = output_dir / f"qr_{args.qr_every}"
    output_file = output_dir / f"rep_{args.rep_id}.pkl"
    if not args.dry_run and output_file.exists():
        raise FileExistsError(f"Result already exists: {output_file}")

    started = time.perf_counter()
    seed = 327 + args.rep_id
    rng = np.random.default_rng(seed)
    base_tau = tau0(N)
    settings = {
        "shape": SHAPE, "rank": RANK, "true_sparsity": TRUE_SPARSITY,
        "fit_sparsity": FIT_SPARSITY, "init_sparsity": INIT_SPARSITY,
        "init_R_quantile": INIT_R_QUANTILE, "init_truncation": INIT_TRUNCATION,
        "init_hooi_n_iter": INIT_HOOI_N_ITER, "kappa_list": KAPPA_LIST,
        "sigma": SIGMA, "sigma_max": SIGMA, "core_type": "superdiagonal",
        "singular_value_rule": "linspace(10, 10/kappa, 4), no rescaling",
        "n": N, "eps_x": EPS_X, "eps_e": EPS_E, "noise_scale": NOISE_SCALE,
        "max_iter": MAX_ITER, "cv_max_iter": CV_MAX_ITER, "final_max_iter": MAX_ITER,
        "cv_folds": CV_FOLDS, "etas": ETAS, "tau_fracs": TAU_FRACS,
        "tau0": base_tau, "tau0_type": "normal_base_sqrt_n_over_log_pmax",
        "cv_tau_uses_full_sample_n": True, "methods": tuple(row[0] for row in METHODS),
        "seed": seed, "cv_seed_rule": "10000 * rep_id + kappa_id",
        "tol": 0.0, "rep_id": args.rep_id, "init": "sparse_hooi",
        "implementation": "functions.py",
        "iht_gram_state": "pre_update_core_and_factors",
        "qr_every_by_method": {label: args.qr_every if method == "srgd" else 0
                               for label, method, _ in METHODS},
        "algorithm_sha256": hashlib.sha256(Path(alg.__file__).read_bytes()).hexdigest(),
        "cv_jobs": args.cv_jobs,
        "cv_worker_threads": 1 if args.cv_jobs > 1 else None,
    }
    total_tasks = len(KAPPA_LIST) * len(METHODS) * len(ETAS)
    if args.dry_run:
        print(json.dumps({"settings": settings, "output_file": str(output_file),
                          "cv_fits_per_rep": total_tasks * len(TAU_FRACS) * CV_FOLDS,
                          "final_fits_per_rep": total_tasks}, indent=2))
        return
    output = {"experiment": "II", "status": "running", "settings": settings,
              "cases": [], "results": [], "completed_fit_count": 0}
    print(f"Experiment II: rep_id={args.rep_id}, seed={seed}, shape={SHAPE}, rank={RANK}, "
          f"n={N}, kappas={KAPPA_LIST}", flush=True)
    print(f"s(true/fit/init)={TRUE_SPARSITY}/{FIT_SPARSITY}/{INIT_SPARSITY}, "
          f"init_q={INIT_R_QUANTILE}, CV/final_steps={CV_MAX_ITER}/{MAX_ITER}, "
          f"etas={ETAS}, tau_fracs={TAU_FRACS}, tau0={base_tau:.6g}", flush=True)
    print(f"Total fits: CV={total_tasks * len(TAU_FRACS) * CV_FOLDS}, "
          f"final={total_tasks}; output={output_file}", flush=True)
    print(f"IHT Gram={settings['iht_gram_state']}, QR={settings['qr_every_by_method']}, "
          f"algorithm_sha256={settings['algorithm_sha256']}", flush=True)

    save_results(output_file, output, initial=True)
    task_id = 0
    for kappa_id, kappa in enumerate(KAPPA_LIST):
        cv_seed = 10000 * args.rep_id + kappa_id
        true_state = make_truth(rng, kappa)
        A_star = true_state.to_tensor()
        data_started = time.perf_counter()
        X, y, signal, noise = make_data(rng, A_star)
        data_seconds = time.perf_counter() - data_started
        state0, init_info = make_init(X, y)
        init_error = float(np.linalg.norm(state0.to_tensor() - A_star) / np.linalg.norm(A_star))
        snr = float(np.mean(np.abs(signal)) / np.mean(np.abs(noise)))
        diag = np.arange(RANK[0])
        case = {
            "rep_id": args.rep_id, "cv_seed": cv_seed, "kappa": float(kappa),
            "n": N, "eps_x": EPS_X, "eps_e": EPS_E, "tau0": base_tau,
            "snr": snr, "snr_rule": "mean(abs(signal))/mean(abs(noise))",
            "true_supports": [sorted(S) for S in true_state.supports],
            "initial_supports": [sorted(S) for S in state0.supports],
            "true_tensor_norm": float(np.linalg.norm(A_star)),
            "singular_values": true_state.core[diag, diag, diag].copy(),
            "true_state": state_arrays(true_state), "initial_state": state_arrays(state0),
            "init_info": init_info, "init_R_quantile": INIT_R_QUANTILE,
            "init_truncation": INIT_TRUNCATION, "init_sparsity": INIT_SPARSITY,
            "init_hooi_n_iter": INIT_HOOI_N_ITER, "init_error": init_error,
            "data_seconds": data_seconds,
        }
        output["cases"].append(case)
        print(f"kappa={kappa:g}, cv_seed={cv_seed}, singular_values={case['singular_values']}, "
              f"snr={snr:.6g}, init_seconds={init_info['seconds']:.3f}, "
              f"init_error={init_error:.6g}", flush=True)

        for method_spec in METHODS:
            for eta in ETAS:
                task_id += 1
                print(f"[{task_id}/{total_tasks}] kappa={kappa:g}, "
                      f"method={method_spec[0]}, eta={eta:g}", flush=True)
                result = run_one(
                    X, y, A_star, true_state.supports, state0,
                    method_spec, eta, base_tau, cv_seed, qr_every=args.qr_every,
                    cv_jobs=args.cv_jobs,
                )
                result.update({key: value for key, value in case.items()
                               if key not in ("true_state", "initial_state")})
                output["results"].append(result)
                output["completed_fit_count"] = len(output["results"])
                output["elapsed_seconds"] = time.perf_counter() - started
                save_results(output_file, output)
                print(f"Saved {task_id}/{total_tasks} final fits; "
                      f"elapsed_seconds={output['elapsed_seconds']:.3f}", flush=True)

    output["status"] = "completed"
    output["elapsed_seconds"] = time.perf_counter() - started
    save_results(output_file, output)
    print(f"Experiment II completed: elapsed_seconds={output['elapsed_seconds']:.3f}, "
          f"saved={output_file}", flush=True)


if __name__ == "__main__":
    main()
