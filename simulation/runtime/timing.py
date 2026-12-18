"""Exclusive stage timers around current-state Gram IRTGD (QR disabled)."""
import ast
from collections import Counter
from contextlib import contextmanager
import inspect
import time
import warnings

import numpy as np

STAGES = (
    "gradient", "gram", "normalization", "clipping_averaging",
    "denormalization", "parameter_update", "thresholding",
)


class StageTimer:
    def __init__(self):
        self.stack = []
        self.reset()

    def reset(self):
        self.seconds = dict.fromkeys(STAGES, 0.0)

    @contextmanager
    def measure(self, name):
        frame = [time.perf_counter(), 0.0]
        self.stack.append(frame)
        try:
            yield
        finally:
            elapsed = time.perf_counter() - frame[0]
            self.stack.pop()
            # A Gram call inside IHT is assigned to Gram, never counted twice.
            self.seconds[name] += elapsed - frame[1]
            if self.stack:
                self.stack[-1][1] += elapsed


def _wrap(node, label):
    scope = ast.parse(f"with _runtime_timer.measure({label!r}):\n    pass").body[0]
    scope.body = [node]
    return ast.copy_location(scope, node)


def instrument(alg, timer):
    """Compile timed copies; do not patch the imported module or its source."""
    tree = ast.parse(inspect.getsource(alg.compute_update_direction))
    body = []
    for node in tree.body[0].body:
        label = None
        target = (node.targets[0].id if isinstance(node, ast.Assign)
                  and isinstance(node.targets[0], ast.Name) else None)
        if target == "geom":
            label = "gram"
        elif target in ("X1", "X12", "projected_X_core", "core_grads_for_clip"):
            label = "gradient"
        elif target in ("avg_core_grad", "avg_factor_grads"):
            label = "clipping_averaging"
        elif isinstance(node, ast.If) and ast.unparse(node.test) == "method_settings['scaled']":
            label = ("normalization" if "projected_X_core" in ast.unparse(node)
                     else "denormalization")
        elif isinstance(node, ast.If) and ast.unparse(node.test) == "method_settings['grad_clip']":
            label = "clipping_averaging"
        elif isinstance(node, ast.For) and ast.unparse(node.target) == "k":
            node.body = [
                _wrap(child, "normalization" if isinstance(child, ast.If)
                      and ast.unparse(child.test) == "method_settings['scaled']"
                      else "gradient") for child in node.body
            ]
        body.append(_wrap(node, label) if label else node)
    tree.body[0].body = body
    ast.fix_missing_locations(tree)
    namespace = dict(alg.__dict__, _runtime_timer=timer)
    exec(compile(tree, str(alg.__file__) + " [timing only]", "exec"), namespace)
    direction = namespace["compute_update_direction"]

    def timed_geometry(*args, **kwargs):
        with timer.measure("gram"):
            return alg.compute_tucker_geometry(*args, **kwargs)

    iht_namespace = dict(alg.__dict__, compute_tucker_geometry=timed_geometry)
    exec(compile(inspect.getsource(alg.sparsify_step),
                 str(alg.__file__) + " [IHT timing only]", "exec"), iht_namespace)
    return direction, iht_namespace["sparsify_step"]


def profile_train(alg, state0, X, y, *, eta, tau, sparsity, steps, prepared=None):
    """Fixed-budget training. Truth errors and serialization are outside this timer.

    Numerical operations follow alg.train with tol=0, verbose=0, A_star=None.
    Adds small finite-state checks and failure details, charged to other time.
    """
    if prepared is None:
        timer = StageTimer()
        direction, sparsify = instrument(alg, timer)
    else:
        timer, direction, sparsify = prepared
    records, losses, clips = [], [], []
    failure = None
    design = None
    current = state0
    loop_start = loop_end = None
    setup_seconds = 0.0
    completed = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        train_start = time.perf_counter()
        try:
            current = state0.copy()
            A = current.to_tensor()
            pred = np.tensordot(X, A, axes=([1, 2, 3], [0, 1, 2]))
            loss, score = alg.loss_and_score(pred, y, "linear")
            losses.append(float(loss) if np.isfinite(loss) else None)
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite initial loss")
            design = alg._TensorDesign(X)
            loop_start = time.perf_counter()
            setup_seconds = loop_start - train_start
            for t in range(steps):
                timer.reset()
                step_start = time.perf_counter()
                phase = "update_direction"
                try:
                    old_A = A
                    G_core, G_factors, info = direction(
                        current, X, y, "srgd", tau=tau, clip_type="blockwise",
                        _score=score, _design=design,
                    )
                    phase = "parameter_update"
                    with timer.measure("parameter_update"):
                        half = alg.TuckerState(
                            current.core - eta * G_core,
                            [U - eta * G for U, G in zip(current.factors, G_factors)],
                        )
                    phase = "thresholding"
                    with timer.measure("thresholding"):
                        candidate = sparsify(half, sparsity, reference_state=current)
                    phase = "prediction"
                    with timer.measure("gradient"):
                        next_A = candidate.to_tensor()
                        pred = np.tensordot(X, next_A, axes=([1, 2, 3], [0, 1, 2]))
                        loss, next_score = alg.loss_and_score(pred, y, "linear")
                    phase = "diagnostics"
                    change = np.linalg.norm(next_A - old_A) / np.linalg.norm(old_A)
                    if not (np.isfinite(loss) and np.isfinite(candidate.core).all()
                            and all(np.isfinite(U).all() for U in candidate.factors)):
                        raise FloatingPointError("Nonfinite loss or parameter")
                    current, A, score = candidate, next_A, next_score
                    completed += 1
                    losses.append(float(loss))
                    clips.append({"core": info["clip_rate_core"],
                                  "factors": info["clip_rate_factors"]})
                except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
                    failure = dict(iteration=t + 1, stage=phase,
                                   type=type(exc).__name__, message=str(exc))
                elapsed = time.perf_counter() - step_start
                parts = timer.seconds.copy()
                other = elapsed - sum(parts.values())
                records.append(dict(iteration=t + 1, complete=failure is None,
                                    seconds=elapsed, other_seconds=other, stages=parts,
                                    change=None if failure or not np.isfinite(change) else float(change)))
                if failure:
                    break
            loop_end = time.perf_counter()
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
            failure = dict(iteration=0, stage="setup", type=type(exc).__name__, message=str(exc))
            setup_seconds = time.perf_counter() - train_start
        # Release the fit-local cache inside the measured training region.
        del design
        train_seconds = time.perf_counter() - train_start

    iteration_seconds = 0.0 if loop_start is None else loop_end - loop_start
    stage_seconds = {key: sum(row["stages"][key] for row in records) for key in STAGES}
    iteration_other = iteration_seconds - sum(stage_seconds.values())
    finish_seconds = train_seconds - setup_seconds - iteration_seconds
    half = len(records) // 2
    early = np.mean([r["seconds"] for r in records[:half]]) if half else None
    late = np.mean([r["seconds"] for r in records[half:]]) if half else None
    report = dict(
        requested_steps=steps, completed_steps=completed, attempted_steps=len(records),
        fit_valid=failure is None and completed == steps, failure=failure,
        setup_seconds=setup_seconds, iteration_seconds=iteration_seconds,
        finish_seconds=finish_seconds, train_seconds=train_seconds,
        stage_seconds=stage_seconds, iteration_other_seconds=iteration_other,
        early_seconds_per_step=None if early is None else float(early),
        late_seconds_per_step=None if late is None else float(late),
        late_to_early_ratio=None if early is None or early == 0 else float(late / early),
        step_timings=records, loss=losses, clip_rates=clips,
        warning_counts=dict(Counter(str(w.message) for w in caught)),
    )
    return current, report
