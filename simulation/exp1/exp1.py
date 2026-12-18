"""Experiment I: current-iterate Gram scores, optional compensated QR."""

import argparse
from decimal import Decimal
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
import functions as alg

if Path(alg.__file__).resolve() != (ALGORITHMS_DIR / "functions.py").resolve():
    raise ImportError("Expected the archived shared functions.py")
OUTPUT_DIR = SCRIPT_DIR / "runs" / os.environ.get("SLURM_ARRAY_JOB_ID", "manual") / "result"
N_LIST = (2500, 2916, 3402, 3969, 4629, 5400, 6300, 7349, 8572, 10000)
EPS_E_LIST = (0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0)
SHAPE = (30, 30, 30)
RANK = (3, 3, 3)
TRUE_SPARSITY = (10, 10, 10)
FIT_SPARSITY = (13, 13, 13)
INIT_SPARSITY = (16, 16, 16)
CORE_DIAGONAL = (5.0, 5.0, 5.0)
EPS_X = 0.5
NOISE_DF_OFFSET = 1.05
NOISE_SCALE = 1.0
INIT_R_QUANTILE = 0.99
INIT_HOOI_N_ITER = 5
ETA = 0.1
MAX_ITER = 500
TRAIN_VERBOSE = 1
SEED_BASE = 10032026
SHARE_DATA_ACROSS_TAU = False


def canonical_tau(value):
    c_tau = float(value)
    if not np.isfinite(c_tau) or c_tau <= 0:
        raise ValueError("c_tau must be finite and positive")
    text = format(Decimal(str(c_tau)), "f")
    return c_tau, text.rstrip("0").rstrip(".") if "." in text else text


def tau_seed_words(value):
    # Stable seeds when tau values are appended or reordered in exp1.sh.
    digest = hashlib.sha256(canonical_tau(value)[1].encode("ascii")).digest()
    return [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 32, 4)]


def result_path(output_dir, c_tau, rep_id):
    label = canonical_tau(c_tau)[1].replace(".", "p")
    directory = Path(output_dir) if canonical_tau(c_tau)[0] == 0.07 else Path(output_dir) / f"tau_{label}"
    return directory / f"rep_{rep_id:03d}.pkl"


def seed_key(c_tau, rep_id, stream, n=0, epsilon=0.0):
    group = [0] * 8 if SHARE_DATA_ACROSS_TAU else tau_seed_words(c_tau)
    return [SEED_BASE, *group, rep_id, stream, int(n), int(round(epsilon * 1000))]


def state_arrays(state):
    return {"core": state.core.copy(), "factors": [U.copy() for U in state.factors],
            "supports": [sorted(S) for S in state.supports]}


def support_diagnostics(state, true_supports):
    estimated = [sorted(S) for S in state.supports]
    hits = [len(set(S) & T) for S, T in zip(estimated, true_supports)]
    return {"estimated_supports": estimated,
            "support_precision": [hit / len(S) for hit, S in zip(hits, estimated)],
            "support_recall": [hit / len(T) for hit, T in zip(hits, true_supports)],
            "full_support_cover": all(hit == len(T) for hit, T in zip(hits, true_supports))}


def save_results(path, output, initial=False):
    # Atomic checkpoints; the first save refuses to overwrite an existing seed.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau-frac", type=float, default=0.07)
    parser.add_argument("--rep-id", type=int, default=0)
    parser.add_argument("--qr-every", type=int, default=0,
                        help="Compensated QR interval; 0 disables it (formal default)")
    parser.add_argument("--output-dir", type=Path,
                        help="Results directory; default tau=0.07 is flat, other tau values use tau_LABEL/.")
    parser.add_argument("--dry-run", action="store_true", help="Show settings without fitting")
    args = parser.parse_args()
    if args.rep_id < 0:
        parser.error("rep_id must be nonnegative")
    if args.qr_every < 0:
        parser.error("qr_every must be nonnegative")
    try:
        c_tau, tau_label = canonical_tau(args.tau_frac)
    except ValueError as exc:
        parser.error(str(exc))
    output_dir = Path(args.output_dir or os.environ.get("EXP1_RESULTS_DIR") or OUTPUT_DIR).expanduser()
    if args.qr_every:
        output_dir = output_dir / f"qr_{args.qr_every}"
    path = result_path(output_dir, c_tau, args.rep_id)
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    task_id = int(task) if task else None
    total = len(N_LIST) * len(EPS_E_LIST)
    truth_key = seed_key(c_tau, args.rep_id, 0)
    settings = {
        "protocol_version": 2, "n_list": N_LIST, "epsilon_list": EPS_E_LIST,
        "shape": SHAPE, "rank": RANK, "true_sparsity": TRUE_SPARSITY,
        "fit_sparsity": FIT_SPARSITY, "init_sparsity": INIT_SPARSITY,
        "core_rule": "superdiagonal, entries (5,5,5); kappa=1; no global rescaling",
        "core_diagonal": CORE_DIAGONAL, "signal_norm": float(np.linalg.norm(CORE_DIAGONAL)),
        "eps_x": EPS_X, "noise_df_offset": NOISE_DF_OFFSET, "noise_scale": NOISE_SCALE,
        "init_quantile": INIT_R_QUANTILE, "init_hooi_n_iter": INIT_HOOI_N_ITER,
        "eta": ETA, "max_iter": MAX_ITER, "tol": 0.0,
        "method": "srgd", "clip_type": "blockwise",
        "qr_every": args.qr_every,
        "iht_gram_state": "pre_update_core_and_factors",
        "iht_candidate_state": "half_step_factors_and_core",
        "tau_rule": "c_tau * (n/log(max(shape)))**(1/(1+min(epsilon,1)))",
        "seed_base": SEED_BASE, "share_data_across_tau": SHARE_DATA_ACROSS_TAU,
        "sampling_across_n_epsilon": "independent design/noise, fixed truth within each task",
        "seed_rule": "[base, 8 SHA256(canonical c_tau) little-endian uint32 words "
                     "(or eight zeros if shared), rep_id, stream, n, round(1000*epsilon)]",
        "seed_streams": {"truth": 0, "design": 1, "noise": 2},
        "implementation": "functions.py",
        "implementation_sha256": hashlib.sha256(Path(alg.__file__).read_bytes()).hexdigest(),
    }
    if args.dry_run:
        print(json.dumps({"tau_frac": c_tau, "tau_label": tau_label, "rep_id": args.rep_id,
                          "task_id": task_id, "output": str(path), "fits_per_task": total,
                          "truth_seed_key": truth_key, "settings": settings}, indent=2))
        return 0
    if path.exists():
        raise FileExistsError(f"Result already exists; it will not be overwritten: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # One truth per seed, fixed across all n and epsilon values.
    if RANK != (3, 3, 3):
        raise ValueError("The equal-energy Fourier construction requires rank=(3,3,3)")
    rng = np.random.default_rng(np.random.SeedSequence(truth_key))
    factors, supports = [], []
    for p, r, s in zip(SHAPE, RANK, TRUE_SPARSITY):
        indices = np.sort(rng.choice(p, s, replace=False))
        angles = 2 * np.pi * np.arange(s) / s
        frame = np.column_stack((np.ones(s) / np.sqrt(s),
                                 np.sqrt(2 / s) * np.cos(angles),
                                 np.sqrt(2 / s) * np.sin(angles)))
        rotation, _ = np.linalg.qr(rng.normal(size=(r, r)))
        factor = np.zeros((p, r))
        factor[indices] = frame @ rotation
        factors.append(factor)
        supports.append(set(map(int, indices)))
    core = np.zeros(RANK)
    diagonal = np.arange(RANK[0])
    core[diagonal, diagonal, diagonal] = CORE_DIAGONAL
    truth = alg.TuckerState(core, factors, supports)
    A_star = truth.to_tensor()
    A_norm = np.linalg.norm(A_star)

    output = {"experiment": "I", "schema_version": 2, "status": "running",
              "training_history_saved": False,
              "tau_label": tau_label, "tau_frac": c_tau, "rep_id": args.rep_id,
              "task_id": task_id, "settings": settings, "truth_seed_key": truth_key,
              "slurm": {key: os.environ.get(key) for key in
                        ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                         "SLURM_CPUS_PER_TASK")},
              "true_state": state_arrays(truth), "results": [], "completed_fit_count": 0}
    print(f"[TASK_START] task_id={task_id} rep_id={args.rep_id} c_tau={tau_label} "
          f"total_fits={total} output={path}", flush=True)
    print(f"[SETTINGS] {settings}", flush=True)
    print(f"[TRUTH] seed_key={truth_key} norm={A_norm:.6g} supports={output['true_state']['supports']}", flush=True)
    save_results(path, output, initial=True)

    case_id = 0
    for n in N_LIST:
        for epsilon in EPS_E_LIST:
            case_id += 1
            base_tau = float((n / np.log(max(SHAPE))) ** (1 / (1 + min(epsilon, 1))))
            tau = c_tau * base_tau
            x_key = seed_key(c_tau, args.rep_id, 1, n, epsilon)
            noise_key = seed_key(c_tau, args.rep_id, 2, n, epsilon)
            result = {"n": n, "epsilon": epsilon, "tau_frac": c_tau, "tau0": base_tau, "tau": tau,
                      "x_seed_key": x_key, "noise_seed_key": noise_key,
                      "fit_valid": False, "failure_reason": None}
            print(f"[CASE_START] {case_id}/{total} n={n} epsilon={epsilon:g} tau={tau:.6g}", flush=True)

            data_started = time.perf_counter()
            df_x = 2 + EPS_X
            X = np.random.default_rng(np.random.SeedSequence(x_key)).standard_t(df_x, size=(n, *SHAPE))
            X /= np.sqrt(df_x / (df_x - 2))
            noise = NOISE_SCALE * np.random.default_rng(np.random.SeedSequence(noise_key)).standard_t(
                NOISE_DF_OFFSET + epsilon, n)
            signal = np.tensordot(X, A_star, axes=([1, 2, 3], [0, 1, 2]))
            y = signal + noise
            snr = float(np.mean(np.abs(signal)) / np.mean(np.abs(noise)))
            result.update(data_seconds=time.perf_counter() - data_started, snr_abs1=snr, X_bytes=X.nbytes)
            print(f"[DATA] seconds={result['data_seconds']:.3f} X_GiB={X.nbytes / 2**30:.3f} snr_abs1={snr:.6g}", flush=True)

            init_started = time.perf_counter()
            try:
                state0 = alg.sparse_hooi_init(X, y, ranks=RANK, sparsity=INIT_SPARSITY,
                                             R=INIT_R_QUANTILE, truncation="quant", n_iter=INIT_HOOI_N_ITER)
            except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
                result.update(init_seconds=time.perf_counter() - init_started,
                              failure_reason=f"initialization: {type(exc).__name__}: {exc}")
            else:
                result.update(init_seconds=time.perf_counter() - init_started,
                              init_error=float(np.linalg.norm(state0.to_tensor() - A_star) / A_norm),
                              init_support=support_diagnostics(state0, truth.supports))
                print(f"[INIT] seconds={result['init_seconds']:.3f} error={result['init_error']:.6g} "
                      f"recall={result['init_support']['support_recall']}", flush=True)
                config = alg.TrainConfig(eta=ETA, max_iter=MAX_ITER, tau=tau, clip_type="blockwise",
                                         sparsity=FIT_SPARSITY, tol=0.0, verbose=TRAIN_VERBOSE,
                                         qr_every=args.qr_every)
                print(f"[TRAIN] eta={ETA:g} max_iter={MAX_ITER} tau={tau:.6g} "
                      f"qr_every={args.qr_every} iht_gram=pre_update", flush=True)
                fit_started = time.perf_counter()
                estimate, history = alg.train(state0, X, y, "srgd", config, A_star=A_star)
                result["fit_seconds"] = time.perf_counter() - fit_started
                valid = (history.convergence != -1 and history.n_iter == MAX_ITER
                         and history.final_error is not None and np.isfinite(history.final_error)
                         and history.final_loss is not None and np.isfinite(history.final_loss)
                         and np.isfinite(estimate.core).all()
                         and all(np.isfinite(U).all() for U in estimate.factors))
                reference_step = 3 * MAX_ITER // 4
                reference_error = history.error[reference_step] if reference_step < len(history.error) else None
                result.update(fit_valid=bool(valid), failure_reason=None if valid else "invalid or incomplete training",
                              n_iter=history.n_iter, convergence=history.convergence,
                              final_error=history.final_error, final_loss=history.final_loss,
                              final_state=state_arrays(estimate),
                              final_tensor_change=float(history.change[-1]) if history.change else None,
                              late_error_ratio_reference_step=reference_step,
                              late_error_ratio=(float(history.final_error / reference_error)
                                                if reference_error is not None and reference_error > 0
                                                and history.final_error is not None else None),
                              tail100_median_change=float(np.median(history.change[-100:])) if history.change else None)
                result.update(support_diagnostics(estimate, truth.supports))
                print(f"[FIT_END] seconds={result['fit_seconds']:.3f} error={history.final_error} "
                      f"n_iter={history.n_iter} valid={bool(valid)} recall={result['support_recall']} "
                      f"late_error_ratio={result['late_error_ratio']}", flush=True)

            output["results"].append(result)
            output["completed_fit_count"] = case_id
            output["elapsed_seconds"] = time.perf_counter() - started
            save_results(path, output)
            print(f"[CHECKPOINT] {case_id}/{total} valid={result['fit_valid']} failure={result['failure_reason']} "
                  f"elapsed_seconds={output['elapsed_seconds']:.3f}", flush=True)
            del X, y  # Release the current design before allocating the next one.

    output["failed_fit_count"] = sum(not row["fit_valid"] for row in output["results"])
    output["status"] = "completed" if output["failed_fit_count"] == 0 else "completed_with_failures"
    output["elapsed_seconds"] = time.perf_counter() - started
    save_results(path, output)
    print(f"[TASK_END] status={output['status']} fits={total} failed={output['failed_fit_count']} "
          f"seconds={output['elapsed_seconds']:.3f} output={path}", flush=True)
    return 0 if output["failed_fit_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
