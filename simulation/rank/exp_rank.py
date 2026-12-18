"""IRTGD rank sensitivity: 100 tasks x 2 paired replications x 7 ranks.

DGP follows the original rank experiment (heavy/heavy). No CV is run.
IHT uses the update's input state for Gram matrices; QR is disabled.
Gram instrumentation detects the first failed operation without regularization.
"""

import argparse
import json
from collections import Counter
from contextlib import AbstractContextManager
import os
from pathlib import Path
import pickle
import platform
import time
import traceback
import warnings

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from run_io import check_output, default_output, exclusive_lock, load_algorithm, provenance, task_reps

alg = load_algorithm()


HERE = Path(__file__).resolve().parent
SHAPE = (30, 30, 30)
TRUE_RANK = (5, 5, 5)
TRUE_SPARSITY = (10, 10, 10)
FIT_SPARSITY = (15, 15, 15)
INIT_SPARSITY = (16, 16, 16)
TRUTH_CORE_DIAG = (6.0, 6.0, 6.0, 6.0, 6.0)
N = 2000
DF_X = 2.5
DF_E = 1.3
NOISE_SCALE = 0.4
ETA = 0.1
TAU_FRAC = 1.0
TAU0 = float(np.sqrt(N / np.log(max(SHAPE))))
TAU = TAU_FRAC * TAU0
RANKS = (2, 3, 4, 5, 6, 7, 8)
MAX_ITER = 1000
REPS_PER_JOB = 2


def log(event, message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{event}] {message}", flush=True)


def make_truth(rng):
    """Same draws, order, and signal construction as exp3.make_truth."""
    factors, supports = [], []
    for p, r, s in zip(SHAPE, TRUE_RANK, TRUE_SPARSITY):
        idx = np.sort(rng.choice(p, size=s, replace=False))
        Q, _ = np.linalg.qr(rng.normal(size=(s, r)))
        O, _ = np.linalg.qr(rng.normal(size=(r, r)))
        U = np.zeros((p, r))
        U[idx] = Q[:, :r] @ O
        factors.append(U)
        supports.append(set(int(i) for i in idx))
    core = np.zeros(TRUE_RANK)
    idx = np.arange(TRUE_RANK[0])
    core[idx, idx, idx] = TRUTH_CORE_DIAG
    return alg.TuckerState(core=core, factors=factors, supports=supports)


def make_data(rng, A_star):
    """Same heavy/heavy draws as exp3.make_data, including their order."""
    X = rng.standard_t(DF_X, size=(N, *SHAPE)) / np.sqrt(DF_X / (DF_X - 2))
    noise = NOISE_SCALE * rng.standard_t(DF_E, size=N)
    y_signal = np.tensordot(X, A_star, axes=([1, 2, 3], [0, 1, 2]))
    return X, y_signal + noise


def make_init(X, y, rank):
    return alg.sparse_hooi_init(
        X, y, ranks=(rank,) * 3, sparsity=INIT_SPARSITY,
        R=0.99, truncation="quant", n_iter=5,
    )


def state_arrays(state):
    if state is None:
        return None
    return {
        "core": state.core.copy(),
        "factors": [U.copy() for U in state.factors],
        "supports": None if state.supports is None else [sorted(map(int, s)) for s in state.supports],
    }


class NumericalFailure(RuntimeError):
    def __init__(self, detail):
        self.detail = detail
        super().__init__(detail["message"])


class GramMonitor(AbstractContextManager):
    """Observe original sqrt/invsqrt calls; do not change finite outputs.

    Each geometry call evaluates H_1..H_3 and then B_1..B_3 once for
    each operation. H_k = U_k.T @ U_k; B_k = V_k.T @ V_k.
    """

    def __init__(self):
        self.iteration = 0
        self.stage = "initialization"
        self.active_gram = None
        self.counts = Counter()
        self.warning_counts = Counter()
        self.warning_examples = []
        self.original = {}

    def begin(self, stage, iteration):
        self.stage, self.iteration = stage, iteration
        self.counts.clear()

    def location(self):
        return {"iteration": self.iteration, "stage": self.stage, **(self.active_gram or {})}

    def fail(self, reason, message, exception=None, matrix=None):
        detail = {
            **self.location(), "reason": reason, "message": message,
            "gram_related": self.active_gram is not None,
            "at_gram_inverse": bool(self.active_gram and self.active_gram["operation"] == "mat_invsqrt"),
            "exception_type": None if exception is None else type(exception).__name__,
        }
        if matrix is not None:
            detail["gram_matrix_values"] = matrix.copy()
            detail["gram_input_finite"] = bool(np.isfinite(matrix).all())
            if detail["gram_input_finite"]:
                try:
                    eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
                    detail["gram_eigenvalues"] = eigenvalues
                    detail["lambda_min"] = float(eigenvalues[0])
                    detail["lambda_max"] = float(eigenvalues[-1])
                except np.linalg.LinAlgError as exc:
                    detail["diagnostic_error"] = repr(exc)
        raise NumericalFailure(detail) from exception

    def require_finite(self, *arrays):
        if not all(np.isfinite(a).all() for a in arrays):
            self.fail("nonfinite_value", f"Nonfinite value at {self.stage}")

    def wrap(self, name, original):
        def checked(matrix, singular_tol=1e-10):
            index = self.counts[name]
            self.counts[name] += 1
            self.active_gram = {
                "matrix": "H" if index < 3 else "B",
                "mode": index % 3 + 1, "operation": name,
            }
            prefix = "gram_inverse" if name == "mat_invsqrt" else "gram_sqrt"
            try:
                if not np.isfinite(matrix).all():
                    self.fail(prefix + "_nonfinite_input", "Nonfinite Gram matrix input", matrix=matrix)
                try:
                    value = original(matrix, singular_tol=singular_tol)
                except (np.linalg.LinAlgError, FloatingPointError) as exc:
                    self.fail(prefix + "_exception", str(exc), exception=exc, matrix=matrix)
                if not np.isfinite(value).all():
                    self.fail(prefix + "_nonfinite_output", f"{name} returned NaN/Inf", matrix=matrix)
                return value
            finally:
                self.active_gram = None
        return checked

    def on_warning(self, message, category, filename, lineno, file=None, line=None):
        key = f"{category.__name__}: {str(message).split(': lambda_min=')[0]}"
        self.warning_counts[key] += 1
        if len(self.warning_examples) < 10:
            self.warning_examples.append({**self.location(), "message": str(message)})

    def __enter__(self):
        self.warning_context = warnings.catch_warnings()
        self.warning_context.__enter__()
        warnings.simplefilter("always", RuntimeWarning)
        warnings.showwarning = self.on_warning
        for name in ("mat_sqrt", "mat_invsqrt"):
            self.original[name] = getattr(alg, name)
            setattr(alg, name, self.wrap(name, self.original[name]))
        return self

    def __exit__(self, *args):
        for name, original in self.original.items():
            setattr(alg, name, original)
        self.warning_context.__exit__(*args)
        return False


def run_fit(X, y, A_star, rank, max_iter, design, *, state0=None):
    """Current-state Gram srgd/blockwise updates with numerical failure logging."""
    started = time.perf_counter()
    monitor = GramMonitor()
    state = initial_state = None
    initial_error = last_error = last_loss = None
    completed = 0
    history_error, history_loss = [], []
    failure = None
    init_seconds = 0.0
    try:
        with monitor:
            initial_state = make_init(X, y, rank) if state0 is None else state0.copy()
            init_seconds = time.perf_counter() - started
            monitor.require_finite(initial_state.core, *initial_state.factors)
            monitor.begin("initial_evaluation", 0)
            A = initial_state.to_tensor()
            pred = np.tensordot(X, A, axes=([1, 2, 3], [0, 1, 2]))
            loss, score = alg.loss_and_score(pred, y, "linear", None)
            norm_star = np.linalg.norm(A_star)
            error = float(np.linalg.norm(A - A_star) / norm_star)
            monitor.require_finite(loss, error)
            state = initial_state.copy()
            initial_error = last_error = error
            last_loss = float(loss)
            history_error.append(error)
            history_loss.append(float(loss))
            for iteration in range(1, max_iter + 1):
                monitor.begin("gradient", iteration)
                G0, Gs, _ = alg.compute_update_direction(
                    state, X, y, "srgd", tau=TAU, clip_type="blockwise",
                    _score=score, _design=design,
                )
                monitor.require_finite(G0, *Gs)
                monitor.begin("parameter_update", iteration)
                half = alg.TuckerState(
                    core=state.core - ETA * G0,
                    factors=[U - ETA * G for U, G in zip(state.factors, Gs)],
                    supports=None,
                )
                monitor.require_finite(half.core, *half.factors)
                monitor.begin("intrinsic_thresholding", iteration)
                candidate = alg.sparsify_step(half, FIT_SPARSITY, reference_state=state)
                monitor.require_finite(candidate.core, *candidate.factors)
                monitor.begin("evaluation", iteration)
                A = candidate.to_tensor()
                pred = np.tensordot(X, A, axes=([1, 2, 3], [0, 1, 2]))
                loss, score = alg.loss_and_score(pred, y, "linear", None)
                error = float(np.linalg.norm(A - A_star) / norm_star)
                monitor.require_finite(loss, error)
                state, last_error, last_loss = candidate, error, float(loss)
                completed = iteration
                history_error.append(error)
                history_loss.append(float(loss))
                if iteration % 100 == 0:
                    log("PROGRESS", f"rank={rank} iter={iteration}/{max_iter} error={error:.6g}")
    except NumericalFailure as exc:
        failure = {**exc.detail, "traceback": traceback.format_exc()}
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        failure = {
            **monitor.location(), "reason": "numerical_exception", "message": str(exc),
            "exception_type": type(exc).__name__, "gram_related": False,
            "at_gram_inverse": False, "traceback": traceback.format_exc(),
        }
    # Unexpected programming/I/O errors propagate; they are not numerical failures.
    fit_valid = failure is None and completed == max_iter
    return {
        "rank": rank, "fit_rank": (rank,) * 3,
        "status": "completed" if fit_valid else "numerical_failure", "fit_valid": fit_valid,
        "initial_error": initial_error,
        "final_error": last_error if fit_valid else None,
        "final_loss": last_loss if fit_valid else None,
        "iterations_completed": completed,
        "failure": failure,
        "failure_reason": None if failure is None else failure["reason"],
        "failure_at_gram_inverse": False if failure is None else failure["at_gram_inverse"],
        "failure_gram_related": False if failure is None else failure["gram_related"],
        "last_valid_error": last_error, "last_valid_loss": last_loss,
        "initial_state": state_arrays(initial_state), "last_valid_state": state_arrays(state),
        "history": {"error": np.asarray(history_error), "loss": np.asarray(history_loss)},
        "warning_counts": dict(monitor.warning_counts), "warning_examples": monitor.warning_examples,
        "initialization_seconds": init_seconds, "total_seconds": time.perf_counter() - started,
    }


def settings(max_iter):
    return {
        "experiment": "IRTGD_rank_sensitivity", "x_type": "heavy", "noise_type": "heavy",
        "shape": SHAPE, "n": N, "true_rank": TRUE_RANK, "fit_ranks": RANKS,
        "true_sparsity": TRUE_SPARSITY, "fit_sparsity": FIT_SPARSITY, "init_sparsity": INIT_SPARSITY,
        "truth_core_diag": TRUTH_CORE_DIAG, "df_x": DF_X, "df_e": DF_E, "noise_scale": NOISE_SCALE,
        "eta": ETA, "tau_frac": TAU_FRAC, "tau0": TAU0, "tau": TAU,
        "method": "srgd", "clip_type": "blockwise", "max_iter": max_iter, "tol": 0.0,
        "init_R_quantile": 0.99, "init_truncation": "quant", "init_hooi_n_iter": 5,
        "reps_per_job": REPS_PER_JOB,
        "threads": 2,
        **provenance("exp_rank.py", alg),
    }


def save_result(path, output):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".pkl.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(output, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_job(task_id, output_dir, max_iter=MAX_ITER):
    task_reps(task_id)
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    output_dir = check_output(output_dir, task_id)
    with exclusive_lock(output_dir / f".task_{task_id:03d}.lock"):
        # Recheck after acquiring the lock: another writer may have just completed.
        check_output(output_dir, task_id)
        with threadpool_limits(limits=2):
            return _run_job(task_id, output_dir, max_iter)


def _run_job(task_id, output_dir, max_iter):
    path = Path(output_dir) / f"job_{task_id:03d}.pkl"
    cfg = settings(max_iter)
    rep_ids = task_reps(task_id)
    output = {
            "schema_version": 2, "task_id": task_id, "rep_ids": rep_ids, "settings": cfg,
            "status": "running", "replications": {}, "results": [],
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "host": platform.node(),
                            "threadpools": threadpool_info(),
                            "slurm": {k: v for k, v in os.environ.items() if k in (
                                "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                                "SLURM_CPUS_PER_TASK", "SLURM_JOB_NODELIST")}},
    }
    done = set()
    expected = {(rep, rank) for rep in rep_ids for rank in RANKS}
    log("JOB", f"task_id={task_id} rep_ids={rep_ids} finished={len(done)}/{len(expected)} output={path}")
    for rep_id in rep_ids:
        truth_seed = 913 + rep_id
        data_seed = 2077 + 1000 * rep_id
        true_state = make_truth(np.random.default_rng(truth_seed))
        A_star = true_state.to_tensor()
        X, y = make_data(np.random.default_rng(data_seed), A_star)
        design = alg._TensorDesign(X)
        output["replications"][rep_id] = {
            "truth_seed": truth_seed, "data_seed": data_seed,
            "truth": state_arrays(true_state),
        }
        save_result(path, output)
        for rank in RANKS:
            log("FIT_START", f"rep_id={rep_id} rank={rank} eta={ETA} tau={TAU:.10g} max_iter={max_iter}")
            result = run_fit(X, y, A_star, rank, max_iter, design)
            result.update(rep_id=rep_id, task_id=task_id,
                          truth_seed=truth_seed, data_seed=data_seed)
            output["results"].append(result)
            done.add((rep_id, rank))
            save_result(path, output)
            log("FIT_END", f"rep_id={rep_id} rank={rank} status={result['status']} "
                f"error={result['final_error']} failure={result['failure_reason']} "
                f"gram_inverse={result['failure_at_gram_inverse']}")
        del design, X, y
    output["status"] = "completed"  # All fits attempted, including recorded numerical failures.
    output["n_fits"] = len(output["results"])
    output["n_numerical_failures"] = sum(not row["fit_valid"] for row in output["results"])
    save_result(path, output)
    log("JOB_END", f"task_id={task_id} fits={output['n_fits']} numerical_failures={output['n_numerical_failures']}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", "--task_id", type=int, default=0)
    parser.add_argument("--max-iter", "--max_iter", type=int, default=MAX_ITER,
                        help="Default 1000; smaller values are for smoke tests")
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=default_output("rank"))
    parser.add_argument("--dry-run", "--check-config", action="store_true", help="Check settings and mapping without training or writing")
    args = parser.parse_args(argv)
    if args.max_iter < 1:
        parser.error("max_iter must be positive")
    if not 0 <= args.task_id < 100:
        parser.error("task_id must be in 0..99")
    if args.dry_run:
        check_output(args.output_dir, args.task_id)
        print(json.dumps(dict(task_id=args.task_id, rep_ids=task_reps(args.task_id),
                              fits_per_task=2 * len(RANKS), settings=settings(args.max_iter),
                              output_dir=str(args.output_dir.resolve())), indent=2))
        return
    run_job(args.task_id, args.output_dir, args.max_iter)


if __name__ == "__main__":
    main()
