import argparse
import hashlib
import json
from pathlib import Path
import os
import pickle
import sys
from dataclasses import replace

import numpy as np
from scipy.special import expit


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ALGORITHM_PATH = Path(SCRIPT_DIR).parent.parent / "algorithms" / "functions.py"
sys.path.insert(0, str(ALGORITHM_PATH.parent))
import functions as algorithm
if Path(algorithm.__file__).resolve() != ALGORITHM_PATH.resolve():
    raise ImportError("The algorithm must be loaded from this archive's algorithms directory.")
IMPLEMENTATION_SHA256 = hashlib.sha256(ALGORITHM_PATH.read_bytes()).hexdigest()

from functions import (
    TrainConfig,
    TuckerState,
    cv_select,
    multi_mode_dot,
    sparse_hooi_init,
    support_cover_rate,
    train,
)


SHAPE = (12, 12, 12)
RANK = (2, 2, 2)
TRUE_SPARSITY = (4, 4, 4)
FIT_SPARSITY = (6, 6, 6)
INIT_SPARSITY = (8, 8, 8)
INIT_R_QUANTILE = 0.99
INIT_TRUNCATION = "quant"
INIT_MOMENT_SCALE = 6.0
INIT_HOOI_N_ITER = 5
INIT_TRANSFORM_COND = 1.0

KAPPA_LIST = (1.0, 2.0, 5.0, 10.0)
SIGMA = 2
N = 1200
DF_X = 2.5
BULK_SCALE = 1.0
OUTLIER_PROB = 0.03
OUTLIER_DF = 1.1
OUTLIER_SCALE = 1500.0
OUTLIER_RAW_CLIP = 5.0
CORE_ATTACK_WEIGHT = 0.6
OFFSUPPORT_ATTACK_WEIGHT = 1.0
FACTOR_STYLE = "angle"

CV_MAX_ITER = 500
FINAL_MAX_ITER = 500
CV_FOLDS = 5
ETA_GRID = (0.2, 0.02, 0.002)
TAU_FRACS = (0.1, 0.2, 0.4, 0.8, 1.6, 3.5)
METHODS = (
    ("IRTGD", "srgd_logistic", "blockwise", "eta_tau"),
    ("RGD", "rgd_logistic", "entrywise", "eta_tau"),
    ("ScGD", "scaled_gd_logistic", "blockwise", "eta_only"),
    ("IRTGD-dense", "srgd_logistic_dense", "blockwise", "eta_tau"),
)


def history_dict(history):
    clip_core = []
    clip_factors = []
    for row in history.clip_rate:
        clip_core.append(row["core"])
        factors = row["factors"]
        clip_factors.append([np.nan, np.nan, np.nan] if factors is None else factors)
    return {
        "loss": np.asarray([np.nan if v is None else float(v) for v in history.loss], dtype=float),
        "error": np.asarray([np.nan if v is None else float(v) for v in history.error], dtype=float),
        "change": np.asarray([np.nan if v is None else float(v) for v in history.change], dtype=float),
        "grad_norm": np.asarray([np.nan if v is None else float(v) for v in history.grad_norm], dtype=float),
        "clip_core": np.asarray([np.nan if v is None else float(v) for v in clip_core], dtype=float),
        "clip_factors": np.asarray(clip_factors, dtype=float),
    }


def diagnostics(X, y, logits, probs, aux):
    norms = np.linalg.norm(X.reshape(X.shape[0], -1), axis=1)
    return {
        "event_rate": float(np.mean(y)),
        "outlier_count": int(aux["outlier_count"]),
        "attack_inner_product": float(aux["attack_inner_product"]),
        "mean_abs_logit": float(np.mean(np.abs(logits))),
        "median_abs_logit": float(np.median(np.abs(logits))),
        "q90_abs_logit": float(np.quantile(np.abs(logits), 0.90)),
        "q95_abs_logit": float(np.quantile(np.abs(logits), 0.95)),
        "q99_abs_logit": float(np.quantile(np.abs(logits), 0.99)),
        "mean_bernoulli_var": float(np.mean(probs * (1.0 - probs))),
        "q90_x_norm": float(np.quantile(norms, 0.90)),
        "q95_x_norm": float(np.quantile(norms, 0.95)),
        "q99_x_norm": float(np.quantile(norms, 0.99)),
        "max_x_norm": float(np.max(norms)),
        "max_abs_x": float(np.max(np.abs(X))),
    }


def nanmedian_or_none(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return None
    return float(np.nanmedian(arr))


def summarize_history_arrays(history):
    errors = np.asarray(history.error, dtype=float) if history.error else np.asarray([], dtype=float)
    clip_core = []
    clip_factor = []
    for row in history.clip_rate:
        clip_core.append(np.nan if row["core"] is None else float(row["core"]))
        factors = row["factors"]
        clip_factor.append(np.nan if factors is None else float(np.mean(factors)))
    if errors.size:
        running_min = np.minimum.accumulate(errors)
        drawup = errors - running_min
        min_iter = int(np.nanargmin(errors))
        min_error = float(np.nanmin(errors))
        final_minus_min = float(errors[-1] - min_error)
        max_drawup = float(np.nanmax(drawup))
    else:
        min_iter = None
        min_error = None
        final_minus_min = None
        max_drawup = None
    return {
        "initial_error": None if errors.size == 0 else float(errors[0]),
        "min_error": min_error,
        "min_iter": min_iter,
        "final_minus_min": final_minus_min,
        "max_drawup": max_drawup,
        "median_clip_core": nanmedian_or_none(clip_core),
        "median_clip_factor": nanmedian_or_none(clip_factor),
    }


def run_one(X, y, A_star, true_supports, state0, method_label, method, clip_type, cv_type, base_tau, seed):
    sparsity = None if method.endswith("_dense") else FIT_SPARSITY
    if cv_type == "eta_tau":
        grid = [
            {"eta": float(eta), "tau": float(frac * base_tau)}
            for eta in ETA_GRID
            for frac in TAU_FRACS
        ]
        cv_cfg = TrainConfig(
            eta=ETA_GRID[0],
            max_iter=CV_MAX_ITER,
            tau=TAU_FRACS[0] * base_tau,
            clip_type=clip_type,
            sparsity=sparsity,
            qr_every=0,
            verbose=0,
        )
    elif cv_type == "eta_only":
        grid = [{"eta": float(eta)} for eta in ETA_GRID]
        cv_cfg = TrainConfig(
            eta=ETA_GRID[0],
            max_iter=CV_MAX_ITER,
            tau=np.inf,
            clip_type=clip_type,
            sparsity=sparsity,
            qr_every=0,
            verbose=0,
        )
    else:
        raise ValueError(f"Unknown cv_type={cv_type!r}.")

    def init_fn(X_fold, y_fold, _seed):
        fold_state = sparse_hooi_init(
            X_fold,
            y_fold,
            ranks=RANK,
            sparsity=INIT_SPARSITY,
            R=INIT_R_QUANTILE,
            init_method="logistic",
            truncation=INIT_TRUNCATION,
            moment_scale=INIT_MOMENT_SCALE,
            n_iter=INIT_HOOI_N_ITER,
        )
        if INIT_TRANSFORM_COND <= 1.0:
            return fold_state
        factors = []
        core = fold_state.core.copy()
        for mode, U in enumerate(fold_state.factors):
            r = U.shape[1]
            scales = np.exp(np.linspace(-0.5 * np.log(INIT_TRANSFORM_COND), 0.5 * np.log(INIT_TRANSFORM_COND), r))
            factors.append(U @ np.diag(scales))
            core = multi_mode_dot(core, [np.diag(1.0 / scales)], modes=[mode + 1])
        return TuckerState(
            core=core,
            factors=factors,
            supports=None if fold_state.supports is None else [set(S) for S in fold_state.supports],
        )

    best_params, _ = cv_select(
        X,
        y,
        method,
        cv_cfg,
        grid,
        init_fn,
        k_fold=CV_FOLDS,
        seed=seed,
        n_jobs=1,
    )
    final_cfg = replace(
        cv_cfg,
        max_iter=FINAL_MAX_ITER,
        **best_params,
        verbose=0,
    )
    state_hat, history = train(state0, X, y, method, final_cfg, A_star=A_star)
    cover_rate, full_cover, cover_counts = support_cover_rate(state_hat, true_supports)

    tau = None if cv_type == "eta_only" else float(final_cfg.tau)
    tau_frac = None if tau is None else float(final_cfg.tau / base_tau)

    return {
        "method": method_label,
        "base_method": method,
        "clip_type": clip_type,
        "cv_type": cv_type,
        "eta": float(final_cfg.eta),
        "tau": tau,
        "tau_frac": tau_frac,
        "cv_params": {key: float(value) for key, value in best_params.items()},
        "history": history_dict(history),
        "final_error": None if history.final_error is None else float(history.final_error),
        "final_loss": None if history.final_loss is None else float(history.final_loss),
        "n_iter": int(history.n_iter),
        "convergence": int(history.convergence),
        "support_cover_rate": float(cover_rate),
        "full_support_cover": bool(full_cover),
        "support_cover_counts": cover_counts,
        "estimated_supports": None if state_hat.supports is None else [sorted(S) for S in state_hat.supports],
        **summarize_history_arrays(history),
    }


def default_results_dir():
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "manual"
    return Path(SCRIPT_DIR) / "runs" / job_id / "result"


def result_path(rep_id, output_dir=None):
    if not 0 <= int(rep_id) < 200:
        raise ValueError("rep_id must be between 0 and 199.")
    root = default_results_dir() if output_dir is None else Path(output_dir)
    return root.resolve() / "logi_finalerrors" / f"rep_{rep_id}.pkl"


def run_rep(rep_id, output_dir=None):
    output_file = result_path(rep_id, output_dir)
    if output_file.exists():
        raise FileExistsError(f"Refusing to overwrite {output_file}")
    rep_seed = int(rep_id)
    rng = np.random.default_rng(rep_seed)
    base_tau = float(np.sqrt(N / np.log(max(SHAPE))))

    print("Logistic final-error experiment: malicious high-leverage covariates")
    print(f"rep_id={rep_id}, rep_seed={rep_seed}")
    print(f"shape={SHAPE}, rank={RANK}, true_sparsity={TRUE_SPARSITY}, n={N}")
    print(f"sigma={SIGMA}, kappas={KAPPA_LIST}, cv_iter={CV_MAX_ITER}, final_iter={FINAL_MAX_ITER}")
    print(f"tau0={base_tau:.4g}")
    print(
        f"init_R_quantile={INIT_R_QUANTILE}, moment_scale={INIT_MOMENT_SCALE}, "
        f"init_transform_cond={INIT_TRANSFORM_COND}"
    )

    results = []
    total_tasks = len(KAPPA_LIST) * len(METHODS)
    task_id = 0
    for kappa_id, kappa in enumerate(KAPPA_LIST):
        cv_seed = 10000 * int(rep_id) + kappa_id

        factors = []
        supports = []
        for p, r, s in zip(SHAPE, RANK, TRUE_SPARSITY):
            idx = np.sort(rng.choice(p, size=s, replace=False))
            if FACTOR_STYLE == "angle" and r == 2:
                angles = 2.0 * np.pi * np.arange(s) / s
                Q = np.column_stack([np.cos(angles), np.sin(angles)]) * np.sqrt(2.0 / s)
            else:
                Q, _ = np.linalg.qr(rng.normal(size=(s, r)))
            O, _ = np.linalg.qr(rng.normal(size=(r, r)))
            U = np.zeros((p, r))
            U[idx] = Q[:, :r] @ O
            factors.append(U)
            supports.append(set(int(i) for i in idx))
        core = np.zeros(RANK)
        core[0, 0, 0] = SIGMA
        core[1, 1, 1] = SIGMA / kappa
        true_state = TuckerState(core=core, factors=factors, supports=supports)
        A_star = true_state.to_tensor()

        X = BULK_SCALE * rng.standard_t(DF_X, size=(N, *SHAPE)) / np.sqrt(DF_X / (DF_X - 2.0))
        attack_core = rng.normal(size=RANK)
        for j in range(min(RANK)):
            attack_core[(j, j, j)] = 0.0
        attack_core_norm = np.linalg.norm(attack_core)
        if attack_core_norm == 0.0:
            attack_core.flat[0] = 1.0
            for j in range(min(RANK)):
                attack_core[(j, j, j)] = 0.0
            attack_core_norm = np.linalg.norm(attack_core)
        attack_core /= attack_core_norm
        D_core = multi_mode_dot(attack_core, true_state.factors)
        D_core /= np.linalg.norm(D_core)

        offsupport_pieces = []
        for mode, p in enumerate(SHAPE):
            active = set(true_state.supports[mode])
            inactive = [idx for idx in range(p) if idx not in active]
            vectors = []
            for k in range(3):
                if k == mode:
                    v = np.zeros(SHAPE[k])
                    v[inactive] = 1.0 / np.sqrt(len(inactive))
                else:
                    v = np.asarray(true_state.factors[k][:, 0], dtype=float).copy()
                v /= np.linalg.norm(v)
                vectors.append(v)
            offsupport_pieces.append(np.einsum("i,j,k->ijk", vectors[0], vectors[1], vectors[2]))
        D_off = np.sum(offsupport_pieces, axis=0)
        D_off /= np.linalg.norm(D_off)
        direction = CORE_ATTACK_WEIGHT * D_core + OFFSUPPORT_ATTACK_WEIGHT * D_off
        direction /= np.linalg.norm(direction)
        attack_inner_product = float(np.tensordot(direction, A_star, axes=3))

        is_outlier = rng.random(N) < OUTLIER_PROB
        if OUTLIER_PROB > 0 and not np.any(is_outlier):
            is_outlier[int(rng.integers(N))] = True
        outlier_count = int(np.sum(is_outlier))
        if outlier_count:
            amplitudes = rng.standard_t(OUTLIER_DF, size=outlier_count)
            amplitudes = OUTLIER_SCALE * np.clip(
                amplitudes, -OUTLIER_RAW_CLIP, OUTLIER_RAW_CLIP
            )
            X[is_outlier] += amplitudes.reshape(outlier_count, 1, 1, 1) * direction

        logits = np.tensordot(X, A_star, axes=([1, 2, 3], [0, 1, 2]))
        probs = expit(logits)
        y = rng.binomial(1, probs).astype(float)
        aux = {
            "outlier_count": outlier_count,
            "attack_inner_product": attack_inner_product,
        }

        moment_terms = X * (y - 0.5).reshape(N, 1, 1, 1)
        init_R = np.quantile(np.abs(moment_terms), INIT_R_QUANTILE)
        state0 = sparse_hooi_init(
            X,
            y,
            ranks=RANK,
            sparsity=INIT_SPARSITY,
            R=INIT_R_QUANTILE,
            init_method="logistic",
            truncation=INIT_TRUNCATION,
            moment_scale=INIT_MOMENT_SCALE,
            n_iter=INIT_HOOI_N_ITER,
        )
        if INIT_TRANSFORM_COND > 1.0:
            transformed_factors = []
            transformed_core = state0.core.copy()
            for mode, U in enumerate(state0.factors):
                r = U.shape[1]
                scales = np.exp(np.linspace(-0.5 * np.log(INIT_TRANSFORM_COND), 0.5 * np.log(INIT_TRANSFORM_COND), r))
                transformed_factors.append(U @ np.diag(scales))
                transformed_core = multi_mode_dot(transformed_core, [np.diag(1.0 / scales)], modes=[mode + 1])
            state0 = TuckerState(
                core=transformed_core,
                factors=transformed_factors,
                supports=None if state0.supports is None else [set(S) for S in state0.supports],
            )

        init_error = np.linalg.norm(state0.to_tensor() - A_star) / np.linalg.norm(A_star)
        init_cover_rate, init_full_cover, init_cover_counts = support_cover_rate(
            state0,
            true_state.supports,
        )
        diag = diagnostics(X, y, logits, probs, aux)

        print(
            f"kappa={kappa:g}, init_R={init_R:.4g}, init_error={init_error:.4g}, "
            f"init_support={support_cover_rate(state0, true_state.supports)}"
        )
        print(
            f"    outliers={diag['outlier_count']}, <D,A*>={diag['attack_inner_product']:.3g}, "
            f"event_rate={diag['event_rate']:.3g}, q95|logit|={diag['q95_abs_logit']:.3g}"
        )

        for method_id, (method_label, method, clip_type, cv_type) in enumerate(METHODS, start=1):
            task_id += 1
            print(f"[{task_id}/{total_tasks}] kappa={kappa:g}, method={method_label}")
            result = run_one(
                X,
                y,
                A_star,
                true_state.supports,
                state0,
                method_label,
                method,
                clip_type,
                cv_type,
                base_tau,
                seed=cv_seed,
            )
            result.update(
                {
                    "rep_id": int(rep_id),
                    "rep_seed": int(rep_seed),
                    "kappa_id": int(kappa_id),
                    "cv_seed": int(cv_seed),
                    "shape": SHAPE,
                    "rank": RANK,
                    "true_sparsity": TRUE_SPARSITY,
                    "fit_sparsity": FIT_SPARSITY,
                    "init_sparsity": INIT_SPARSITY,
                    "kappa": float(kappa),
                    "sigma": float(SIGMA),
                    "n": int(N),
                    "df_x": float(DF_X),
                    "bulk_scale": float(BULK_SCALE),
                    "outlier_prob": float(OUTLIER_PROB),
                    "outlier_df": float(OUTLIER_DF),
                    "outlier_scale": float(OUTLIER_SCALE),
                    "outlier_raw_clip": float(OUTLIER_RAW_CLIP),
                    "core_attack_weight": float(CORE_ATTACK_WEIGHT),
                    "offsupport_attack_weight": float(OFFSUPPORT_ATTACK_WEIGHT),
                    "factor_style": FACTOR_STYLE,
                    "tau0": float(base_tau),
                    "init_R": float(init_R),
                    "init_R_quantile": float(INIT_R_QUANTILE),
                    "init_truncation": INIT_TRUNCATION,
                    "init_moment_scale": float(INIT_MOMENT_SCALE),
                    "init_transform_cond": float(INIT_TRANSFORM_COND),
                    "init_hooi_n_iter": int(INIT_HOOI_N_ITER),
                    "init_error": float(init_error),
                    "init_support_cover_rate": float(init_cover_rate),
                    "init_full_support_cover": bool(init_full_cover),
                    "init_support_cover_counts": init_cover_counts,
                    "true_supports": [sorted(S) for S in true_state.supports],
                    "initial_supports": None if state0.supports is None else [sorted(S) for S in state0.supports],
                    "true_tensor_norm": float(np.linalg.norm(A_star)),
                    "truth_core_diag": [float(SIGMA), float(SIGMA / kappa)],
                    **diag,
                }
            )
            results.append(result)
            print(
                f"    eta={result['eta']}, tau_frac={result['tau_frac']}, "
                f"final_error={result['final_error']}, min_error={result['min_error']}, "
                f"median_clip=({result['median_clip_core']}, {result['median_clip_factor']}), "
                f"convergence={result['convergence']}"
            )

    output = {
        "results": results,
        "settings": {
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "algorithm_file": "algorithms/functions.py",
            "iht_gram_state": "pre_update_core_and_factors",
            "qr_every": 0,
            "cv_n_jobs": 1,
            "shape": SHAPE,
            "rank": RANK,
            "true_sparsity": TRUE_SPARSITY,
            "fit_sparsity": FIT_SPARSITY,
            "init_sparsity": INIT_SPARSITY,
            "init_R_quantile": INIT_R_QUANTILE,
            "init_truncation": INIT_TRUNCATION,
            "init_moment_scale": INIT_MOMENT_SCALE,
            "init_hooi_n_iter": INIT_HOOI_N_ITER,
            "init_transform_cond": INIT_TRANSFORM_COND,
            "kappa_list": KAPPA_LIST,
            "sigma": SIGMA,
            "truth_core_diag_rule": "[sigma, sigma / kappa]",
            "truth_tensor_normalization": "none",
            "truth_factor_generation": "rank-2 equal-angle active factors with independent right rotation",
            "n": N,
            "df_x": DF_X,
            "bulk_scale": BULK_SCALE,
            "outlier_prob": OUTLIER_PROB,
            "outlier_df": OUTLIER_DF,
            "outlier_scale": OUTLIER_SCALE,
            "outlier_raw_clip": OUTLIER_RAW_CLIP,
            "outlier_direction": "normalized 0.6 * core nuisance direction + off-support nuisance direction",
            "cv_max_iter": CV_MAX_ITER,
            "final_max_iter": FINAL_MAX_ITER,
            "cv_folds": CV_FOLDS,
            "eta_grid": ETA_GRID,
            "tau_fracs": TAU_FRACS,
            "tau0_type": "sqrt_n_over_log_pmax",
            "methods": METHODS,
            "rep_id": rep_id,
            "rep_seed": rep_seed,
            "cv_seed_rule": "10000 * rep_id + kappa_id; shared by all methods within each kappa",
            "init": "logistic sparse_hooi with entrywise quantile truncation",
        },
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects completed outputs, including concurrent reruns.
    with output_file.open("xb") as f:
        pickle.dump(output, f)
    print(f"Saved results to {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(
        description="Logistic final-error experiment with malicious high-leverage covariates."
    )
    parser.add_argument("--rep_id", "--rep-id", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Result root; the experiment-specific subdirectory is appended.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print settings and task mapping without data generation or training.")
    parser.add_argument("--all-tasks", action="store_true",
                        help="With --dry-run, print all 200 task mappings.")
    args = parser.parse_args()
    if not 0 <= args.rep_id < 200:
        parser.error("--rep_id must be between 0 and 199")
    if args.all_tasks and not args.dry_run:
        parser.error("--all-tasks requires --dry-run")
    if args.dry_run:
        reps = range(200) if args.all_tasks else [args.rep_id]
        print(json.dumps({
            "experiment": Path(__file__).stem,
            "algorithm_file": str(ALGORITHM_PATH.resolve()),
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "qr_every": 0, "cv_n_jobs": 1,
            "shape": SHAPE, "rank": RANK, "n": N,
            "kappas": KAPPA_LIST, "methods": METHODS,
            "eta_grid": ETA_GRID, "tau_fracs": TAU_FRACS,
            "cv_folds": CV_FOLDS, "cv_max_iter": CV_MAX_ITER,
            "final_max_iter": FINAL_MAX_ITER,
            "tasks": [{"task_id": rep, "rep_id": rep,
                       "output": str(result_path(rep, args.output_dir)),
                       "exists": result_path(rep, args.output_dir).exists()}
                      for rep in reps],
        }, indent=2))
        return
    run_rep(args.rep_id, args.output_dir)


if __name__ == "__main__":
    main()
