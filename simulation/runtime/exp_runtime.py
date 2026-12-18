"""IRTGD runtime vs rank at kappa=1: fixed signal norm, paired data, no CV."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
ALGORITHMS_DIR = HERE.parent.parent / "algorithms"
sys.path.insert(0, str(ALGORITHMS_DIR))
import functions as alg
from timing import StageTimer, instrument, profile_train
from run_io import (atomic_json, default_output, ensure_config, exclusive_lock,
                    provenance, task_reps, validate_algorithm, validate_output)

validate_algorithm(alg)
REPETITIONS_PER_TASK = 2


@dataclass(frozen=True)
class Settings:
    n: int = 2000
    p: int = 30
    ranks: tuple = (2, 4, 6, 8, 10)
    true_s: int = 10
    fit_s: int = 15
    init_s: int = 16
    steps: int = 500
    warmup: int = 5
    eta: float = 0.1
    tau_frac: float = 1.0
    init_quantile: float = 0.99
    hooi_steps: int = 5
    df_x: float = 2.5
    df_e: float = 1.3
    noise_scale: float = 0.4
    signal_norm: float = np.sqrt(180.0)
    kappa: float = 1.0
    truth_seed_base: int = 913
    data_seed_base: int = 2077
    data_seed_stride: int = 1000
    # Used only for rank ordering; truth/data seeds match exp3 heavy-heavy.
    seed: int = 20261005
    threads: int = 2


def environment():
    return dict(host=platform.node(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__,
                threadpools=threadpool_info(),
                slurm={key: os.environ[key] for key in
                       ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                        "SLURM_CPUS_PER_TASK", "SLURM_JOB_NODELIST") if key in os.environ})


def paired_fixture(cfg, rep_id):
    """Use exp3's heavy-heavy data seed and draw order; pair X/noise across ranks."""
    rng = np.random.default_rng(cfg.data_seed_base + cfg.data_seed_stride * rep_id)
    X = rng.standard_t(cfg.df_x, size=(cfg.n, cfg.p, cfg.p, cfg.p))
    X /= np.sqrt(cfg.df_x / (cfg.df_x - 2))
    noise = cfg.noise_scale * rng.standard_t(cfg.df_e, size=cfg.n)
    order_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, rep_id]))
    order = [int(r) for r in order_rng.permutation(cfg.ranks)]
    return X, noise, order


def truth_at_rank(cfg, rank, rep_id):
    """Equal nonzero singular values; rank 5 matches the kappa=1 sensitivity DGP."""
    rng = np.random.default_rng(cfg.truth_seed_base + rep_id)
    factors, supports = [], []
    for _ in range(3):
        support = np.sort(rng.choice(cfg.p, size=cfg.true_s, replace=False))
        Q, _ = np.linalg.qr(rng.normal(size=(cfg.true_s, rank)))
        O, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
        U = np.zeros((cfg.p, rank))
        U[support] = Q[:, :rank] @ O
        factors.append(U)
        supports.append(set(int(i) for i in support))
    # sqrt(180/r) = 6*sqrt(5/r); rank 5 recovers (6,6,6,6,6).
    sigma = np.full(rank, cfg.signal_norm / np.sqrt(rank))
    core = np.zeros((rank, rank, rank))
    idx = np.arange(rank)
    core[idx, idx, idx] = sigma
    state = alg.TuckerState(core, factors, supports)
    return state, sigma


def initialize(cfg, X, y, rank):
    return alg.sparse_hooi_init(X, y, ranks=(rank,) * 3, sparsity=(cfg.init_s,) * 3,
                              R=cfg.init_quantile, truncation="quant", n_iter=cfg.hooi_steps)


def relative_error(state, truth):
    value = float(np.linalg.norm(state.to_tensor() - truth) / np.linalg.norm(truth))
    return value if np.isfinite(value) else None


def run_fit(cfg, X, y, truth, rank):
    tau = float(cfg.tau_frac * np.sqrt(cfg.n / np.log(cfg.p)))
    # Warmup includes the initialization path; all warmup work is outside fit timing.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        try:
            warm_state = initialize(cfg, X, y, rank)
            _, warm_history = alg.train(
                warm_state, X, y, "srgd",
                alg.TrainConfig(eta=cfg.eta, max_iter=cfg.warmup, tau=tau,
                                sparsity=(cfg.fit_s,) * 3, tol=0, verbose=0, qr_every=0),
                A_star=None,
            )
            warmup_info = dict(completed_steps=warm_history.n_iter,
                               convergence=warm_history.convergence)
            del warm_state, warm_history, _
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
            warmup_info = dict(failure=type(exc).__name__, message=str(exc))
    warmup_info["warning_counts"] = dict(Counter(str(w.message) for w in caught))
    timer = StageTimer()
    prepared = (timer, *instrument(alg, timer))
    gc.collect()
    with warnings.catch_warnings(record=True) as init_warnings:
        warnings.simplefilter("always", RuntimeWarning)
        fit_start = time.perf_counter()
        try:
            state0 = initialize(cfg, X, y, rank)
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
            elapsed = time.perf_counter() - fit_start
            return dict(fit_valid=False, failure=dict(stage="initialization", iteration=0,
                        type=type(exc).__name__, message=str(exc)), tau=tau,
                        initialization_seconds=elapsed, fit_seconds=elapsed,
                        completed_steps=0, requested_steps=cfg.steps,
                        initial_error=None, final_error=None, warmup=warmup_info,
                        initialization_warning_counts=dict(Counter(str(w.message) for w in init_warnings)))
        initialization_seconds = time.perf_counter() - fit_start
        state, report = profile_train(
            alg, state0, X, y, eta=cfg.eta, tau=tau, sparsity=(cfg.fit_s,) * 3,
            steps=cfg.steps, prepared=prepared,
        )
        fit_seconds = time.perf_counter() - fit_start
    # Error evaluation and JSON output are deliberately outside all fit timers.
    initial_error = relative_error(state0, truth)
    last_error = relative_error(state, truth)
    report.update(
        initialization_seconds=initialization_seconds, fit_seconds=fit_seconds,
        driver_other_seconds=fit_seconds - initialization_seconds - report["train_seconds"],
        initial_error=initial_error, final_error=last_error if report["fit_valid"] else None,
        last_state_error=last_error, tau=tau, warmup=warmup_info,
        initialization_warning_counts=dict(Counter(str(w.message) for w in init_warnings)),
    )
    return report


def main(argv=None):
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", "--task_id", type=int, default=0,
                        help="Array task j runs repetitions 2*j and 2*j+1")
    parser.add_argument("--steps", "--max_iter", type=int, default=defaults.steps)
    parser.add_argument("--warmup", type=int, default=defaults.warmup)
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=default_output("runtime"))
    parser.add_argument("--dry-run", action="store_true", help="Check settings and mapping without training or writing")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("steps must be positive")
    if args.warmup < 0:
        parser.error("warmup must be nonnegative")
    if not 0 <= args.task_id < 100:
        parser.error("task_id must be in 0..99")
    cfg = replace(defaults, steps=args.steps, warmup=args.warmup)
    settings = {**asdict(cfg), "ranks": list(cfg.ranks), **provenance("exp_runtime.py", alg)}
    output_dir = validate_output(args.output_dir)
    if args.dry_run:
        print(json.dumps(dict(task_id=args.task_id, rep_ids=task_reps(args.task_id),
                              fits_per_task=2 * len(cfg.ranks), settings=settings,
                              output_dir=str(output_dir)), indent=2))
        return
    ensure_config(output_dir, settings)
    with exclusive_lock(output_dir / f".task_{args.task_id:03d}.lock"):
        run_task(cfg, args.task_id, output_dir, settings)


def run_task(cfg, task_id, output_dir, settings):
    expected = [output_dir / f"rep_{rep:03d}_r{rank:02d}.json"
                for rep in task_reps(task_id) for rank in cfg.ranks]
    existing = [path for path in expected if path.exists()]
    if existing:
        raise FileExistsError(f"Task output already exists; choose a fresh output directory: {existing[0]}")
    with threadpool_limits(limits=cfg.threads):
        env = environment()
        for rep in task_reps(task_id):
            paths = {r: output_dir / f"rep_{rep:03d}_r{r:02d}.json" for r in cfg.ranks}
            X, noise, order = paired_fixture(cfg, rep)
            for rank in order:
                truth_state, sigma = truth_at_rank(cfg, rank, rep)
                truth = truth_state.to_tensor()
                y = np.tensordot(X, truth, axes=([1, 2, 3], [0, 1, 2])) + noise
                print(f"[START] rep={rep} rank={rank} steps={cfg.steps}", flush=True)
                result = run_fit(cfg, X, y, truth, rank)
                row = dict(rep_id=rep, rank=rank, rank_order=order,
                           task_id=task_id,
                           settings=settings, environment=env,
                           completed_at_utc=datetime.now(timezone.utc).isoformat(),
                           truth_seed=cfg.truth_seed_base + rep,
                           data_seed=cfg.data_seed_base + cfg.data_seed_stride * rep,
                           true_supports=[sorted(s) for s in truth_state.supports],
                           core_diagonal=sigma.tolist(),
                           truth_norm=float(np.linalg.norm(truth)), result=result)
                atomic_json(paths[rank], row)
                print(f"[END] rep={rep} rank={rank} valid={result['fit_valid']} "
                      f"steps={result['completed_steps']} fit_seconds={result['fit_seconds']:.3f} "
                      f"error={result['final_error']}", flush=True)
            del X, noise, truth, truth_state, y
            gc.collect()


if __name__ == "__main__":
    main()
