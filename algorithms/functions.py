import pickle
import warnings
import operator
import os
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy.special import expit


# =============================================================================
# Parameter containers and configs
# =============================================================================


@dataclass
class TuckerState:
    """Tucker parameterization A = core x_1 U_1 ... x_d U_d."""

    core: np.ndarray
    factors: List[np.ndarray]
    supports: Optional[List[Set[int]]] = None

    def copy(self) -> "TuckerState":
        return TuckerState(
            core=self.core.copy(),
            factors=[U.copy() for U in self.factors],
            supports=None if self.supports is None else [set(S) for S in self.supports],
        )

    def to_tensor(self) -> np.ndarray:
        return multi_mode_dot(self.core, self.factors)


@dataclass
class TrainConfig:
    eta: float
    max_iter: int
    tau: float = np.inf
    clip_type: str = "blockwise"
    huber_tau: Optional[float] = None
    sparsity: Optional[Tuple[int, ...]] = None
    tol: float = 0.0
    verbose: int = 1
    qr_every: int = 0  # 0 disables QR; positive integers set its update interval.


@dataclass
class DebugConfig:
    enabled: bool = False
    freq: int = 10
    quantiles: Tuple[float, ...] = (0.01, 0.05, 0.5, 0.95, 0.99)


@dataclass
class TrainHistory:
    loss: List[float] = field(default_factory=list)
    error: List[float] = field(default_factory=list)
    change: List[float] = field(default_factory=list)
    grad_norm: List[Optional[float]] = field(default_factory=list)
    clip_rate: List[Dict[str, Any]] = field(default_factory=list)
    debug: List[Dict[str, Any]] = field(default_factory=list)
    convergence: Optional[int] = None
    final_loss: Optional[float] = None
    final_error: Optional[float] = None
    n_iter: int = 0


METHODS: Dict[str, Dict[str, Any]] = {
    "srgd": {"loss_name": "linear", "scaled": True, "grad_clip": True, "sparse": True},
    "rgd": {"loss_name": "linear", "scaled": False, "grad_clip": True, "sparse": True},
    "huber_gd": {"loss_name": "huber", "scaled": False, "grad_clip": False, "sparse": True},
    "scaled_gd": {"loss_name": "linear", "scaled": True, "grad_clip": False, "sparse": True},
    "gd": {"loss_name": "linear", "scaled": False, "grad_clip": False, "sparse": True},
    "srgd_dense": {"loss_name": "linear", "scaled": True, "grad_clip": True, "sparse": False},
    "rgd_dense": {"loss_name": "linear", "scaled": False, "grad_clip": True, "sparse": False},
    "huber_dense": {"loss_name": "huber", "scaled": False, "grad_clip": False, "sparse": False},
    "srgd_logistic": {"loss_name": "logistic", "scaled": True, "grad_clip": True, "sparse": True},
    "rgd_logistic": {"loss_name": "logistic", "scaled": False, "grad_clip": True, "sparse": True},
    "scaled_gd_logistic": {"loss_name": "logistic", "scaled": True, "grad_clip": False, "sparse": True},
    "gd_logistic": {"loss_name": "logistic", "scaled": False, "grad_clip": False, "sparse": True},
    "srgd_logistic_dense": {"loss_name": "logistic", "scaled": True, "grad_clip": True, "sparse": False},
    "rgd_logistic_dense": {"loss_name": "logistic", "scaled": False, "grad_clip": True, "sparse": False},
}

# =============================================================================
# Tensor algebra
# =============================================================================


def unfold(T: np.ndarray, mode: int) -> np.ndarray:
    """Mode-1/2/3 matricization for a tensor or sample tensor array.

    For a third-order tensor ``T`` with shape ``(p1, p2, p3)``, returns a
    matrix. For a sample array with shape ``(n, p1, p2, p3)``, returns one
    unfolding per sample with shape ``(n, p_mode, -1)``.

    The non-mode indices are arranged in reverse order, matching the paper's
    convention: mode 1 uses (3, 2), mode 2 uses (3, 1), and mode 3 uses (2, 1).
    """
    if mode not in (1, 2, 3):
        raise ValueError("mode must be 1, 2, or 3.")

    if T.ndim == 3:
        if mode == 1:
            return T.transpose(0, 2, 1).reshape(T.shape[0], -1)
        if mode == 2:
            return T.transpose(1, 2, 0).reshape(T.shape[1], -1)
        return T.transpose(2, 1, 0).reshape(T.shape[2], -1)

    if T.ndim == 4:
        if mode == 1:
            return T.transpose(0, 1, 3, 2).reshape(T.shape[0], T.shape[1], -1)
        if mode == 2:
            return T.transpose(0, 2, 3, 1).reshape(T.shape[0], T.shape[2], -1)
        return T.transpose(0, 3, 2, 1).reshape(T.shape[0], T.shape[3], -1)

    raise ValueError(f"Expected shape (p1, p2, p3) or (n, p1, p2, p3), got {T.shape}.")


def fold(M: np.ndarray, mode: int, shape: Sequence[int]) -> np.ndarray:
    shape = tuple(shape)
    if len(shape) != 3:
        raise ValueError("shape must have length 3.")
    if mode == 1:
        return M.reshape(shape[0], shape[2], shape[1]).transpose(0, 2, 1)
    if mode == 2:
        return M.reshape(shape[1], shape[2], shape[0]).transpose(2, 0, 1)
    if mode == 3:
        return M.reshape(shape[2], shape[1], shape[0]).transpose(2, 1, 0)
    raise ValueError("mode must be 1, 2, or 3.")


def mode_dot(T: np.ndarray, M: np.ndarray, mode: int) -> np.ndarray:
    """Multiply along mode 1/2/3.

    Supports a single third-order tensor ``(p1, p2, p3)`` and a sample array
    ``(n, p1, p2, p3)``. For sample arrays, the first axis is left untouched.
    """
    if mode not in (1, 2, 3):
        raise ValueError("mode must be 1, 2, or 3.")

    if T.ndim == 3:
        axis = mode - 1
        if M.shape[1] != T.shape[axis]:
            raise ValueError(
                f"mode_dot shape mismatch: matrix has {M.shape[1]} columns, "
                f"mode {mode} has length {T.shape[axis]}."
            )
        result = np.tensordot(T, M, axes=([axis], [1]))
        return np.moveaxis(result, -1, axis)

    if T.ndim == 4:
        axis = mode
        if M.shape[1] != T.shape[axis]:
            raise ValueError(
                f"mode_dot shape mismatch: matrix has {M.shape[1]} columns, "
                f"mode {mode} has length {T.shape[axis]}."
            )
        result = np.tensordot(T, M, axes=([axis], [1]))
        return np.moveaxis(result, -1, axis)

    raise ValueError(f"Expected shape (p1, p2, p3) or (n, p1, p2, p3), got {T.shape}.")


def multi_mode_dot(
    T: np.ndarray,
    matrices: Sequence[np.ndarray],
    modes: Optional[Sequence[int]] = (1, 2, 3),
) -> np.ndarray:
    """Apply a sequence of mode products."""
    if len(matrices) != len(modes):
        raise ValueError("matrices and modes must have the same length.")
    result = T
    for M, mode in zip(matrices, modes):
        result = mode_dot(result, M, mode)
    return result


class _TensorDesign:
    """Fit-local contraction layouts.

    Cache only mode 1/2, whose tensordot operations otherwise copy the full
    sample array on every iteration. Both layouts are prepared once per fit.
    """

    def __init__(self, X: np.ndarray):
        self.X = X
        self.layouts = {}
        for mode in (1, 2):
            axes = [axis for axis in range(4) if axis != mode]
            layout = np.ascontiguousarray(X.transpose(axes + [mode]))
            self.layouts[mode] = layout.reshape(-1, X.shape[mode])

    def project(self, M: np.ndarray, mode: int) -> np.ndarray:
        layout = self.layouts.get(mode)
        if layout is None:
            return mode_dot(self.X, M, mode)
        free_shape = tuple(self.X.shape[axis] for axis in range(4) if axis != mode)
        result = (layout @ M.T).reshape(free_shape + (M.shape[0],))
        return np.moveaxis(result, -1, mode)


def mat_sqrt(M: np.ndarray, singular_tol: float = 1e-10) -> np.ndarray:
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"Expected a square matrix, got shape {M.shape}.")
    M = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M)
    lambda_min = float(vals[0])
    if lambda_min < -singular_tol:
        warnings.warn(
            f"mat_sqrt received a non-PSD matrix: lambda_min={lambda_min:.3e}.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif lambda_min <= singular_tol:
        warnings.warn(
            f"mat_sqrt received a nearly singular matrix: lambda_min={lambda_min:.3e}.",
            RuntimeWarning,
            stacklevel=2,
        )
    return (vecs * np.sqrt(vals)) @ vecs.T


def mat_invsqrt(M: np.ndarray, singular_tol: float = 1e-10) -> np.ndarray:
    M = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(M)
    lambda_min = float(vals[0])
    if lambda_min < -singular_tol:
        warnings.warn(
            f"mat_invsqrt received a non-PSD matrix: lambda_min={lambda_min:.3e}.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif lambda_min <= singular_tol:
        warnings.warn(
            f"mat_invsqrt received a nearly singular matrix: lambda_min={lambda_min:.3e}.",
            RuntimeWarning,
            stacklevel=2,
        )
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


# =============================================================================
# Loss and metrics
# =============================================================================


def loss_and_score(
    pred: np.ndarray,
    y: np.ndarray,
    loss_name: str = "linear",
    huber_tau: Optional[float] = None,
) -> Tuple[float, np.ndarray]:
    """Return empirical loss and derivative with respect to ``pred``."""
    if pred.shape != y.shape:
        raise ValueError(f"pred shape {pred.shape} does not match y shape {y.shape}.")

    if loss_name == "linear":
        score = pred - y
        return 0.5 * np.mean(score**2), score

    if loss_name == "huber":
        if huber_tau is None or huber_tau <= 0:
            raise ValueError("huber_tau must be positive for Huber loss.")
        resid = pred - y
        abs_resid = np.abs(resid)
        score = np.clip(resid, -huber_tau, huber_tau)
        loss = np.where(
            abs_resid <= huber_tau,
            0.5 * resid**2,
            huber_tau * (abs_resid - 0.5 * huber_tau),
        )
        return np.mean(loss), score

    if loss_name == "logistic":
        prob = expit(pred)
        loss = np.logaddexp(0.0, pred) - y * pred
        return np.mean(loss), prob - y

    raise ValueError(f"Unknown loss_name={loss_name!r}.")


def support_cover_rate(
    state: TuckerState,
    true_supports: Sequence[Set[int]],
) -> Tuple[float, bool, List[int]]:
    if state.supports is None:
        return 0.0, False, [0 for _ in true_supports]
    if len(state.supports) != len(true_supports):
        raise ValueError("state.supports and true_supports must have the same length.")

    cover_nums = [len(set(est) & set(true)) for est, true in zip(state.supports, true_supports)]
    full_cover = all(set(true).issubset(set(est)) for est, true in zip(state.supports, true_supports))
    denom = np.prod([max(len(S), 1) for S in true_supports])
    rate = float(np.prod(cover_nums) / denom)
    return rate, full_cover, cover_nums


# =============================================================================
# Geometry, clipping, and thresholding
# =============================================================================


def compute_tucker_geometry(state: TuckerState, singular_tol: float = 1e-10) -> Dict[str, Any]:
    """Precompute geometry used by scaled gradients and invariant IHT."""
    d = 3
    H = [U.T @ U for U in state.factors]
    H_sqrt = [mat_sqrt(G, singular_tol=singular_tol) for G in H]
    H_invsqrt = [mat_invsqrt(G, singular_tol=singular_tol) for G in H]
    ortho_factors = [U @ H_halfinv for U, H_halfinv in zip(state.factors, H_invsqrt)]

    B_sqrt = []
    B_invsqrt = []

    for k in range(d):
        matrices = [H_sqrt[j] for j in range(d) if j != k]
        modes = [j + 1 for j in range(d) if j != k]
        S_minus = multi_mode_dot(state.core, matrices, modes=modes)
        S_minus_k = unfold(S_minus, k + 1)
        B_k = S_minus_k @ S_minus_k.T # equal to V_k'V_k

        B_sqrt.append(mat_sqrt(B_k, singular_tol=singular_tol))
        B_invsqrt.append(mat_invsqrt(B_k, singular_tol=singular_tol))

    return {
        "H_invsqrt": H_invsqrt,
        "ortho_factors": ortho_factors,
        "B_sqrt": B_sqrt,
        "B_invsqrt": B_invsqrt,
    }


def compute_update_direction(
    current: TuckerState,
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    tau: float = np.inf,
    clip_type: str = "blockwise",
    huber_tau: Optional[float] = None,
    debug_cfg: Optional[DebugConfig] = None,
    *,
    _score: Optional[np.ndarray] = None,
    _design: Optional[_TensorDesign] = None,
) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, Any]]:
    
    if method not in METHODS:
        raise ValueError(f"Unknown method={method!r}. Available methods: {list(METHODS)}")
    method_settings = METHODS[method]
    tau_is_finite = np.isfinite(tau)
    huber_tau_is_finite = huber_tau is not None and np.isfinite(huber_tau)
    if tau_is_finite and huber_tau_is_finite:
        raise ValueError("tau and huber_tau cannot both be finite.")
    geom = compute_tucker_geometry(current) if method_settings["scaled"] else None
    if _score is None:
        pred = np.tensordot(X, current.to_tensor(), axes=([1, 2, 3], [0, 1, 2]))
        _, score = loss_and_score(pred, y, method_settings["loss_name"], huber_tau)
    else:
        score = _score

    if not method_settings["grad_clip"]:
        # Without sample-wise gradient clipping, linearity lets us project the
        # mean tensor gradient G = (1/n) * sum_i score_i * X_i instead of each sample.
        # [None, ...] keeps a sample axis of length 1 for the shared batch code below.
        X = (np.tensordot(score, X, axes=(0, 0)) / X.shape[0])[None, ...]
        # G already includes the scores and averaging; use weight 1 below.
        score = np.ones(1, dtype=X.dtype)
        # X now holds G, so cached layouts of the original samples no longer apply.
        _design = None

    # Share projections, retaining the original factor contraction order.
    X1 = (
        _design.project(current.factors[0].T, 1)
        if _design is not None
        else mode_dot(X, current.factors[0].T, 1)
    )
    X12 = mode_dot(X1, current.factors[1].T, 2)
    projected_X_core = mode_dot(X12, current.factors[2].T, 3)
    if method_settings["scaled"]:
        projected_X_core = multi_mode_dot(projected_X_core, geom["H_invsqrt"])
    core_grads_for_clip = projected_X_core * score[:, None, None, None]
    factor_grads_for_clip = []
    for k in range(3):
        if k == 0:
            X2 = (
                _design.project(current.factors[1].T, 2)
                if _design is not None
                else mode_dot(X, current.factors[1].T, 2)
            )
            projected_X = mode_dot(X2, current.factors[2].T, 3)
            del X2
        elif k == 1:
            projected_X = mode_dot(X1, current.factors[2].T, 3)
            del X1
        else:
            projected_X = X12
        raw_factor_grads = unfold(projected_X, k + 1) @ unfold(current.core, k + 1).T
        raw_factor_grads = raw_factor_grads * score[:, None, None]
        if method_settings["scaled"]:
            factor_grads_for_clip.append(raw_factor_grads @ geom["B_invsqrt"][k])
        else:
            factor_grads_for_clip.append(raw_factor_grads)
    del projected_X, X12

    step_info: Dict[str, Any] = {}
    debug_on = debug_cfg is not None and debug_cfg.enabled
    core_grads_clipped = core_grads_for_clip
    factor_grads_clipped = factor_grads_for_clip

    if method_settings["grad_clip"]:
        if clip_type == "blockwise":
            # core_norms[i] = the Frobenius norm of sample i's whole core block.
            core_norms = np.sqrt(np.sum(core_grads_for_clip**2, axis=(1, 2, 3)))
            # factor_norms[k][i, a] = the row norm for sample i and row a.
            factor_norms = [np.linalg.norm(Gk, axis=2) for Gk in factor_grads_for_clip]

            # debug info
            step_info["clip_rate_core"] = float(np.mean(core_norms > tau))
            step_info["clip_rate_factors"] = [
                float(np.mean(norms > tau)) for norms in factor_norms
            ]
            if debug_on:
                step_info["preclip_quantiles_core"] = {
                    float(q): float(v) for q, v in zip(debug_cfg.quantiles, np.quantile(core_norms, debug_cfg.quantiles))
                }
                step_info["preclip_quantiles_factors"] = [
                    {float(q): float(v) for q, v in zip(debug_cfg.quantiles, np.quantile(norms.ravel(), debug_cfg.quantiles))}
                    for norms in factor_norms
                ]

            core_large = core_norms > tau # a list of sample IDs to be clipped
            core_scale = np.ones_like(core_norms)
            core_scale[core_large] = tau / core_norms[core_large]
            core_grads_clipped = (
                core_grads_for_clip
                * core_scale[:, np.newaxis, np.newaxis, np.newaxis]
            )

            factor_grads_clipped = []
            for Gk, norms in zip(factor_grads_for_clip, factor_norms):
                large = norms > tau # a mask matrix indicating the sample ID and row index to be clipped
                factor_scale = np.ones_like(norms)
                factor_scale[large] = tau / norms[large]
                Gk_clipped = Gk * factor_scale[:, :, np.newaxis]
                factor_grads_clipped.append(Gk_clipped)

        elif clip_type == "entrywise":
            core_abs = np.abs(core_grads_for_clip)
            factor_abs = [np.abs(Gk) for Gk in factor_grads_for_clip]

            step_info["clip_rate_core"] = float(np.mean(core_abs > tau))
            step_info["clip_rate_factors"] = [
                float(np.mean(abs_Gk > tau)) for abs_Gk in factor_abs
            ]

            if debug_on:
                step_info["preclip_quantiles_core"] = {
                    float(q): float(v) for q, v in zip(debug_cfg.quantiles, np.quantile(core_abs.ravel(), debug_cfg.quantiles))
                }
                step_info["preclip_quantiles_factors"] = [
                    {float(q): float(v) for q, v in zip(debug_cfg.quantiles, np.quantile(abs_Gk.ravel(), debug_cfg.quantiles))}
                    for abs_Gk in factor_abs
                ]

            core_grads_clipped = np.clip(core_grads_for_clip, -tau, tau)
            factor_grads_clipped = [
                np.clip(Gk, -tau, tau) for Gk in factor_grads_for_clip
            ]

        else:
            raise ValueError("clip_type must be 'blockwise' or 'entrywise'.")

    avg_core_grad = core_grads_clipped.mean(axis=0)
    avg_factor_grads = [Gk.mean(axis=0) for Gk in factor_grads_clipped]

    if method_settings["scaled"]:
        # Transport clipped normalized directions back to current Tucker coordinates.
        update_core = multi_mode_dot(avg_core_grad, geom["H_invsqrt"])
        update_factors = [Gk @ geom["B_invsqrt"][k] for k, Gk in enumerate(avg_factor_grads)]
    else:
        update_core = avg_core_grad
        # RobustTensor Algorithm 1 regularization with a=b=1: U_k (U_k' U_k - I).
        regu_grad = [
            U @ (U.T @ U - np.eye(U.shape[1]))
            for U in current.factors
        ]
        update_factors = [Gk + Rk for Gk, Rk in zip(avg_factor_grads, regu_grad)]


    grad_sq = np.linalg.norm(update_core) ** 2
    grad_sq += sum(np.linalg.norm(Gk) ** 2 for Gk in update_factors)
    step_info["grad_norm"] = float(np.sqrt(grad_sq))

    return update_core, update_factors, step_info


def sparsify_step(
    current: TuckerState,
    sparsity: Sequence[int],
    singular_tol: float = 1e-10,
    reference_state: Optional[TuckerState] = None,
) -> TuckerState:
    """Score candidate rows with the pre-update core and factor geometry.

    Keep half-step rows/core. Omitted reference_state retains the standalone
    legacy behavior; train always supplies its current pre-update state.
    """
    reference = current if reference_state is None else reference_state
    geom = compute_tucker_geometry(reference, singular_tol=singular_tol)
    new_factors = []
    supports = []
    for k, (U, s) in enumerate(zip(current.factors, sparsity)):
        U_bar = U @ geom["B_sqrt"][k]
        idx = np.argsort(-np.linalg.norm(U_bar, axis=1), kind="mergesort")[:s]
        U_bar_ht = np.zeros_like(U_bar)
        U_bar_ht[idx] = U_bar[idx]
        new_factors.append(U_bar_ht @ geom["B_invsqrt"][k])
        supports.append(set(idx))
    return TuckerState(core=current.core.copy(), factors=new_factors, supports=supports)


# =============================================================================
# Trainer
# =============================================================================


def _qr_protect(state: TuckerState) -> TuckerState:
    """Thin QR on nonzero rows, absorbing each R into the matching core mode.

    Preserves the represented tensor and zero rows up to round-off. This is
    a change of coordinates, not a repair for true rank deficiency or NaNs.
    """
    factors, transforms = [], []
    for U in state.factors:
        active = np.flatnonzero(np.any(U != 0, axis=1))
        if len(active) < U.shape[1]:
            raise ValueError("QR protection requires at least rank-many nonzero rows.")
        Q, R = np.linalg.qr(U[active], mode="reduced")
        V = np.zeros_like(U)
        V[active] = Q
        factors.append(V)
        transforms.append(R)
    return TuckerState(
        core=multi_mode_dot(state.core, transforms),
        factors=factors,
        supports=state.supports,
    )


@contextmanager
def _summarize_training_warnings(event_fn, iteration_fn):
    """Count numerical warnings per fit; leave other warnings unchanged."""
    if event_fn is None:
        yield
        return
    summaries = {}
    with warnings.catch_warnings():
        original_showwarning = warnings.showwarning

        def showwarning(message, category, filename, lineno, file=None, line=None):
            if not issubclass(category, RuntimeWarning):
                return original_showwarning(message, category, filename, lineno, file, line)
            message = str(message)
            # Eigenvalues vary by step, but these messages describe the same issue.
            kind = message.split(": lambda_min=", 1)[0]
            key = (category, filename, lineno, kind)
            if key not in summaries:
                summaries[key] = {
                    "category": category.__name__, "count": 0,
                    "first_iter": iteration_fn(), "source": f"{os.path.basename(filename)}:{lineno}",
                    "message": message,
                }
            summaries[key]["count"] += 1

        # Respect explicit warning-as-error policies, which affect fit failure.
        if not any(rule[0] == "error" for rule in warnings.filters):
            warnings.simplefilter("always", RuntimeWarning)
        warnings.showwarning = showwarning
        try:
            yield
        finally:
            for summary in summaries.values():
                event_fn("NUMERICAL_WARNING", summary)


def train(
    state0: TuckerState,
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    train_cfg: TrainConfig,
    A_star: Optional[np.ndarray] = None,
    debug_cfg: Optional[DebugConfig] = None,
    *,
    event_fn: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    progress_every: int = 0,
) -> Tuple[TuckerState, TrainHistory]:
    """Fit with optional structured events; progress_every=0 disables progress.

    With event_fn, RuntimeWarnings are summarized per fit and failures include
    the attempted iteration (0 means initial evaluation). No events are emitted
    for individual QR operations. Logging does not enter parameter updates.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method={method!r}. Available methods: {list(METHODS)}")
    method_settings = METHODS[method]

    qr_every = getattr(train_cfg, "qr_every", 0)
    if not isinstance(qr_every, (int, np.integer)) or qr_every < 0:
        raise ValueError("qr_every must be a nonnegative integer (0 disables QR).")
    if qr_every and (
        not method_settings["scaled"]
        or (method_settings["grad_clip"] and np.isfinite(train_cfg.tau)
            and train_cfg.clip_type != "blockwise")
    ):
        raise ValueError("QR protection requires a scaled method with blockwise or no clipping.")

    current = state0.copy()
    history = TrainHistory()
    A_star_norm = np.linalg.norm(A_star) if A_star is not None else None

    iteration = 0
    started = time.perf_counter()
    with _summarize_training_warnings(event_fn, lambda: iteration):
        try:
            A = current.to_tensor()
            pred = np.tensordot(X, A, axes=([1, 2, 3], [0, 1, 2]))
            initial_loss, score = loss_and_score(pred, y, method_settings["loss_name"], train_cfg.huber_tau)
            if not method_settings["scaled"]:
                initial_loss += 0.25 * sum(
                    np.linalg.norm(U.T @ U - np.eye(U.shape[1])) ** 2
                    for U in current.factors
                )
            history.loss.append(initial_loss)
            if A_star is not None:
                history.error.append(np.linalg.norm(A - A_star) / A_star_norm)
            if train_cfg.verbose:
                msg = f"iter=0, loss={history.loss[-1]:.3g}"
                if history.error:
                    msg += f", error={history.error[-1]:.3g}"
                print(msg)

            if not np.isfinite(initial_loss):
                history.convergence = -1
                if event_fn is not None:
                    event_fn("FIT_FAILED", {"iter": 0, "exception_type": "NonFiniteLoss",
                                            "message": "Initial loss is not finite."})

            design = _TensorDesign(X) if method_settings["grad_clip"] else None

            for t in range(train_cfg.max_iter):
                if history.convergence == -1:
                    break

                iteration = t + 1
                A_old = A
                G_core, G_factors, step_info = compute_update_direction(
                    current,
                    X,
                    y,
                    method,
                    tau=train_cfg.tau,
                    clip_type=train_cfg.clip_type,
                    huber_tau=train_cfg.huber_tau,
                    debug_cfg=debug_cfg,
                    _score=score,
                    _design=design,
                )
                half_step = TuckerState(
                    core=current.core - train_cfg.eta * G_core,
                    factors=[U - train_cfg.eta * Gk for U, Gk in zip(current.factors, G_factors)],
                    supports=None,
                )
                if method_settings["sparse"] and train_cfg.sparsity is not None:
                    current = sparsify_step(half_step, train_cfg.sparsity, reference_state=current)
                else:
                    current = half_step

                if qr_every and (t + 1) % qr_every == 0:
                    current = _qr_protect(current)

                A = current.to_tensor()
                pred = np.tensordot(X, A, axes=([1, 2, 3], [0, 1, 2]))
                loss, score = loss_and_score(pred, y, method_settings["loss_name"], train_cfg.huber_tau)
                if not method_settings["scaled"]:
                    loss += 0.25 * sum(
                        np.linalg.norm(U.T @ U - np.eye(U.shape[1])) ** 2
                        for U in current.factors
                    )
                change = np.linalg.norm(A - A_old) / np.linalg.norm(A_old)
                history.loss.append(loss)
                history.change.append(change)
                history.grad_norm.append(step_info.get("grad_norm"))
                history.clip_rate.append(
                    {
                        "core": step_info.get("clip_rate_core"),
                        "factors": step_info.get("clip_rate_factors"),
                    }
                )

                if A_star is not None:
                    history.error.append(np.linalg.norm(A - A_star) / A_star_norm)

                if debug_cfg is not None and debug_cfg.enabled:
                    history.debug.append(step_info)

                freq = debug_cfg.freq if debug_cfg is not None and debug_cfg.enabled else 10
                if train_cfg.verbose and (t == 0 or (t + 1) % max(int(freq), 1) == 0):
                    msg = f"iter={t + 1}, loss={history.loss[-1]:.3g}, change={history.change[-1]:.3g}"
                    if history.error:
                        msg += f", error={history.error[-1]:.3g}"
                    if step_info.get("clip_rate_core") is not None:
                        msg += f", clip_core={step_info['clip_rate_core']:.2%}"
                    if step_info.get("clip_rate_factors") is not None:
                        rates = ", ".join(f"{rate:.2%}" for rate in step_info["clip_rate_factors"])
                        msg += f", clip_factors=[{rates}]"
                    print(msg)

                if event_fn is not None and progress_every and iteration % progress_every == 0:
                    event_fn("PROGRESS", {
                        "iter": iteration, "max_iter": train_cfg.max_iter,
                        "error": float(history.error[-1]) if history.error else None,
                        "seconds": time.perf_counter() - started,
                    })

                if not np.isfinite(loss):
                    history.convergence = -1
                    if event_fn is not None:
                        event_fn("FIT_FAILED", {"iter": iteration, "exception_type": "NonFiniteLoss",
                                                "message": "Training loss is not finite."})
                    break

                if train_cfg.tol and change < train_cfg.tol:
                    history.convergence = 1
                    break

            if history.convergence is None:
                history.convergence = 0

        except Exception as exc:
            history.convergence = -1
            if event_fn is not None:
                event_fn("FIT_FAILED", {"iter": iteration, "exception_type": type(exc).__name__,
                                        "message": str(exc)})
            if train_cfg.verbose:
                print(f"Training failed: {exc}")

    history.n_iter = len(history.change)
    history.final_loss = history.loss[-1] if history.loss else None
    history.final_error = history.error[-1] if history.error else None
    return current, history


# =============================================================================
# Initialization helpers
# =============================================================================

def _sparse_spectral_map(
    M: np.ndarray,
    rank: int,
    sparsity: int,
) -> np.ndarray:
    U, _, _ = np.linalg.svd(M, full_matrices=False)
    candidate = U[:, :rank]
    support_idx = np.argsort(-np.linalg.norm(candidate, axis=1), kind="mergesort")[:sparsity]
    Q, _ = np.linalg.qr(candidate[support_idx, :])
    out = np.zeros((M.shape[0], rank), dtype=float)
    out[support_idx, :] = Q[:, :rank]
    return out


def sparse_hooi_init(
    X: np.ndarray,
    y: np.ndarray,
    ranks: Sequence[int],
    sparsity: Sequence[int],
    R: float = np.inf,
    init_method: str = "linear",
    truncation: str = "value",
    moment_scale: float = 1.0,
    n_iter: int = 5,
) -> TuckerState:
    """Robust sparse Tucker initializer based on sparse HOOI.

    ``init_method="linear"`` computes the moment from ``y_i X_i``.
    ``init_method="logistic"`` uses ``(y_i - 1/2) X_i``. With
    ``truncation="value"``, ``R`` is the clipping threshold. With
    ``truncation="quant"``, ``R`` is the entrywise absolute-value quantile used
    to choose the clipping threshold.
    """
    if X.ndim != 4 or len(X.shape[1:]) != 3 or len(ranks) != 3 or len(sparsity) != 3:
        raise ValueError("Only sample arrays with shape (n, p1, p2, p3) are supported.")
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError("y must be a one-dimensional array with len(y) == X.shape[0].")

    ranks = tuple(int(r) for r in ranks)
    sparsity = tuple(int(s) for s in sparsity)
    for k, (r, s) in enumerate(zip(ranks, sparsity)):
        if s < r:
            raise ValueError(f"sparsity[{k}] must be at least ranks[{k}].")

    R = np.inf if R is None else float(R)
    n = len(y)
    moment_dtype = np.float32 if X.dtype == np.float32 else float
    y = y.astype(moment_dtype, copy=False)
    if init_method == "linear":
        score = y
    elif init_method == "logistic":
        score = y - np.asarray(0.5, dtype=moment_dtype)
    else:
        raise ValueError("init_method must be 'linear' or 'logistic'.")
    moment_terms = X * score.reshape(n, 1, 1, 1)
    if truncation == "value":
        clip_R = R
    elif truncation == "quant":
        if np.isfinite(R):
            abs_terms = np.empty_like(moment_terms)
            np.abs(moment_terms, out=abs_terms)
            clip_R = np.quantile(abs_terms, R, overwrite_input=True)
        else:
            clip_R = np.inf
    else:
        raise ValueError("truncation must be 'value' or 'quant'.")
    if np.isfinite(clip_R):
        np.clip(moment_terms, -clip_R, clip_R, out=moment_terms)
    moment = float(moment_scale) * moment_terms.mean(axis=0)

    factors = [
        _sparse_spectral_map(unfold(moment, k + 1), ranks[k], sparsity[k])
        for k in range(3)
    ]
    for _ in range(n_iter):
        for k in range(3):
            projected = moment
            for j, U in enumerate(factors):
                if j != k:
                    projected = mode_dot(projected, U.T, j + 1)
            factors[k] = _sparse_spectral_map(
                unfold(projected, k + 1),
                ranks[k],
                sparsity[k],
            )

    core = multi_mode_dot(moment, [U.T for U in factors])
    supports = [
        set(int(i) for i in np.flatnonzero(np.linalg.norm(U, axis=1) > 0))
        for U in factors
    ]
    return TuckerState(core=core, factors=factors, supports=supports)


# =============================================================================
# Cross-validation
# =============================================================================


def _validation_score(
    pred: np.ndarray,
    y: np.ndarray,
    method_settings: Dict[str, Any],
    huber_tau: Optional[float],
) -> float:
    if method_settings["loss_name"] == "logistic":
        score, _ = loss_and_score(pred, y, "logistic", huber_tau=None)
        return float(score)
    return float(np.mean((pred - y) ** 2))


def _cv_score_fold(X, y, method, config, params, init_fn, folds, fold_id, seed,
                   candidate_id=None, fold_event_fn=None):
    """Score an independent fold using the same slices and seed in both paths."""
    def emit(event, details):
        fold_event_fn(event, {"candidate_id": candidate_id, "fold": fold_id + 1,
                              "params": dict(params), **details})

    started = time.perf_counter()
    hist = None
    stage = "initialization"
    if fold_event_fn is not None:
        emit("FOLD_START", {})
    try:
        val_idx = folds[fold_id]
        train_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != fold_id])
        cfg = replace(config, **params, verbose=0)
        # Keep separate slices so initialization cannot mutate training input.
        state0 = init_fn(X[train_idx], y[train_idx], seed + fold_id)
        stage = "training"
        state_hat, hist = train(
            state0, X[train_idx], y[train_idx], method, cfg,
            A_star=None, debug_cfg=None,
            event_fn=emit if fold_event_fn is not None else None,
        )
        score = float(np.inf)
        if hist.convergence != -1:
            stage = "validation"
            pred = np.tensordot(
                X[val_idx], state_hat.to_tensor(),
                axes=([1, 2, 3], [0, 1, 2]),
            )
            score = _validation_score(pred, y[val_idx], METHODS[method], cfg.huber_tau)
            if not np.isfinite(score):
                score = float(np.inf)
                if fold_event_fn is not None:
                    emit("FIT_FAILED", {"stage": stage, "iter": hist.n_iter,
                                        "exception_type": "NonFiniteScore",
                                        "message": "Validation score is not finite."})
        if fold_event_fn is not None:
            emit("FOLD_END", {"seconds": time.perf_counter() - started, "steps": hist.n_iter,
                              "score": float(score), "status": "ok" if np.isfinite(score) else "failed"})
        return float(score)
    except Exception as exc:
        if fold_event_fn is not None:
            emit("FIT_FAILED", {"stage": stage, "iter": hist.n_iter if hist is not None else 0,
                                "exception_type": type(exc).__name__, "message": str(exc)})
        # Initialization/validation exceptions still abort the job, as before.
        raise


def cv_select(
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    base_train_cfg: TrainConfig,
    param_grid: Sequence[Dict[str, Any]],
    init_fn: Callable[[np.ndarray, np.ndarray, int], TuckerState],
    k_fold: int = 5,
    seed: int = 42,
    *,
    n_jobs: Optional[int] = 1,
    progress_fn: Optional[Callable[[int, Dict[str, Any], Optional[Dict[str, Any]]], None]] = None,
    fold_event_fn: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Select CV parameters, optionally evaluating folds in worker processes.

    n_jobs=1 (default) preserves serial execution without requiring joblib.
    n_jobs=5 runs up to five folds at once. n_jobs=None reads Slurm's
    SLURM_CPUS_PER_TASK, falling back to 1 outside Slurm. Workers are capped
    at k_fold. Candidate groups remain sequential and reuse one process pool.

    Parallel CV requires joblib >= 1.3 and uses its default automatic read-only
    memory mapping with the loky backend. Each worker's BLAS/OpenMP thread
    count is set to 1; no shell thread settings are needed for the CV workers.
    init_fn must return an independent state and use its supplied seed for
    any randomness. Callback counters are process-local: label folds by
    seed-cv_seed instead of a shared counter. Fold score order, failed-fit
    handling and candidate tie order are identical in both execution paths.
    Different BLAS thread counts can still introduce round-off differences.
    progress_fn runs in the parent before/after each candidate, receiving its
    one-based index, parameters, and None (start) or the completed score row.
    fold_event_fn runs in each worker for fold start/end and training diagnostics;
    its payload includes the one-based candidate/fold indices and parameters.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method={method!r}. Available methods: {list(METHODS)}")
    if n_jobs is None:
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    n_jobs = operator.index(n_jobs)
    if n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer or None (Slurm CPUs).")
    if not 2 <= k_fold <= len(y):
        raise ValueError("k_fold must be between 2 and the number of samples.")

    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y)), k_fold)
    table = []
    parallel_context = nullcontext()
    if n_jobs > 1:
        from joblib import Parallel, delayed, parallel_config

        parallel_context = parallel_config(
            backend="loky", n_jobs=min(n_jobs, k_fold), inner_max_num_threads=1,
        )
    with parallel_context:
        pool_context = Parallel() if n_jobs > 1 else nullcontext()
        with pool_context as parallel:
            for candidate_id, params in enumerate(param_grid, start=1):
                if progress_fn is not None:
                    progress_fn(candidate_id, params, None)
                if parallel is None:
                    fold_scores = [
                        _cv_score_fold(X, y, method, base_train_cfg, params, init_fn,
                                       folds, fold_id, seed, candidate_id, fold_event_fn)
                        for fold_id in range(k_fold)
                    ]
                else:
                    fold_scores = parallel(
                        delayed(_cv_score_fold)(
                            X, y, method, base_train_cfg, params, init_fn,
                            folds, fold_id, seed, candidate_id, fold_event_fn,
                        )
                        for fold_id in range(k_fold)
                    )

                fold_scores_arr = np.asarray(fold_scores, dtype=float)
                if np.all(np.isfinite(fold_scores_arr)):
                    mean_score = float(np.mean(fold_scores_arr))
                    std_score = float(np.std(fold_scores_arr))
                else:
                    mean_score = float(np.inf)
                    std_score = float(np.inf)
                table.append(
                    {
                        "params": dict(params),
                        "mean_score": mean_score,
                        "std_score": std_score,
                        "fold_scores": fold_scores,
                    }
                )
                if progress_fn is not None:
                    progress_fn(candidate_id, params, table[-1])

    best = min(table, key=lambda row: row["mean_score"])
    return dict(best["params"]), table


# =============================================================================
# Save / load helpers
# =============================================================================


def save_result(obj: Any, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_result(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def plot_history(history: TrainHistory) -> None:
    """Small convenience plotter; imported lazily to keep simulations lightweight."""
    import matplotlib.pyplot as plt

    ncols = 2 if history.error else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    if ncols == 1:
        axes = [axes]
    axes[0].plot(history.loss)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Iteration")
    if history.error:
        axes[1].plot(history.error)
        axes[1].set_title("Relative error")
        axes[1].set_xlabel("Iteration")
    plt.tight_layout()
    plt.show()


__all__ = [
    "TuckerState",
    "TrainConfig",
    "DebugConfig",
    "TrainHistory",
    "METHODS",
    "unfold",
    "fold",
    "mode_dot",
    "multi_mode_dot",
    "mat_sqrt",
    "mat_invsqrt",
    "loss_and_score",
    "support_cover_rate",
    "compute_tucker_geometry",
    "compute_update_direction",
    "sparsify_step",
    "train",
    "sparse_hooi_init",
    "cv_select",
    "save_result",
    "load_result",
    "plot_history",
]
