"""Bounded, robust nonlinear least squares in plain NumPy: Levenberg-Marquardt with iteratively reweighted residuals.

Product code may not import SciPy at run time (docs/ARCHITECTURE.md section 13.3), so the places that fit a small
nonlinear model - camera calibration above all - use this module instead of ``scipy.optimize.least_squares``. The
interface deliberately mirrors SciPy's (``fun``, ``x0``, ``jac``, ``bounds``, ``loss``, ``f_scale``, ``x_scale``,
``ftol`` / ``xtol`` / ``gtol``, ``max_nfev``; result fields ``x``, ``cost``, ``fun``, ``jac``, ``grad``, ``nfev``,
``status``, ``message``, ``success``) so that code and tests read alike. It is meant for dense problems with a
handful to a few dozen parameters.

Maths in brief
==============

**Problem.** Minimise ``C(x) = 1/2 sum_i c^2 rho_i((r_i(x) / c)^2)`` subject to ``lo <= x <= hi``, with residuals
``r: R^n -> R^m``, a scale ``c`` (``f_scale``, in units of the residuals) and a loss per row. Rows outside
``loss_mask`` (for example prior rows) always use the plain quadratic::

    linear   rho(z) = z                            rho'(z) = 1
    soft_l1  rho(z) = 2 (sqrt(1 + z) - 1)          rho'(z) = 1 / sqrt(1 + z)
    huber    rho(z) = z            (z <= 1)        rho'(z) = 1
                    = 2 sqrt(z) - 1  (z > 1)               = 1 / sqrt(z)
    cauchy   rho(z) = log(1 + z)                   rho'(z) = 1 / (1 + z)

so that every loss equals ``r^2 / 2`` for small residuals (``C`` is SciPy's ``cost``).

**Iteratively reweighted residuals.** All four losses are concave in ``z``: at the current residuals the tangent
``rho(z0) + rho'(z0) (z - z0)`` bounds ``rho`` from above. Replacing ``rho`` by its tangent turns the robust problem
into an ordinary weighted one with weights ``w_i = rho'(z_i)``; lowering that weighted sum of squares lowers the
robust cost at least as much (majorise-minimise), and the two share the gradient ``grad C = J^T W r``. Every outer
iteration therefore works with ``J_w = W^1/2 J`` and ``r_w = W^1/2 r``, the weights frozen at the current residuals,
while acceptance of a step is always judged on the true robust cost. (The second-order loss term ``2 rho'' z`` that
SciPy adds following Triggs et al. is left out on purpose: it can make the model Hessian indefinite exactly where
outliers are being down-weighted, and the plain reweighting cannot.)

**Levenberg-Marquardt step.** In variables scaled by ``D`` (``x_scale``; ``"jac"`` uses the running maximum of the
column norms of ``J_w``, as in Moré 1978) the damped Gauss-Newton step solves ``(A^T A + lam I) d = -A^T r_w`` with
``A = J_w D^-1``. One thin SVD ``A = U S V^T`` per Jacobian gives every trial step in closed form,
``d(lam) = -V diag(s / (s^2 + lam)) U^T r_w``, so a rejected step costs one residual evaluation and no factorisation.
Singular values below ``rcond * s_max`` are treated as zero: no step is ever taken along a direction the data do not
determine. The damping follows Nielsen (1999): with the gain ratio ``q = (C(x) - C(x + p)) / (m(0) - m(p))``, ``m``
the weighted quadratic model, a step is accepted for ``q > 1e-4`` and ``lam`` is multiplied by
``max(1/3, 1 - (2 q - 1)^3)``; otherwise ``lam`` grows by ``nu`` and ``nu`` doubles. The first damping is
``damping * max diag(A^T A)``.

**Box bounds: projection with an active set.** A variable that sits on a bound while the gradient pushes it outward
is frozen for the step (its column is left out of ``A``). The step of the others is projected onto the box, and its
predicted reduction ``m(0) - m(p)`` is evaluated for the projected step ``p`` itself, so the gain ratio stays
honest. Frozen variables are exactly those that cannot move downhill, so as ``lam`` grows the step turns into the
projected steepest-descent direction, which is feasible and decreases the cost: the iteration cannot stall on a
bound. The active set is re-evaluated at every iteration, so a variable leaves its bound as soon as the gradient
points inside. Bounds are reached exactly; there is no reparametrisation that would distort the covariance.

**Convergence** (MINPACK conventions). ``gtol``: the largest cosine between a free column of ``J_w`` and ``r_w`` is
at most ``gtol`` (scale free, and zero at any constrained stationary point); ``ftol``: the actual and the predicted
relative reductions of the cost of a step are both at most ``ftol``; ``xtol``: a step shorter than
``xtol * (xtol + |D x|)``; otherwise the run stops after ``max_nfev`` residual evaluations. Evaluations made for a
numerical Jacobian are counted separately (``njev``), as in SciPy.

**Covariance.** At the solution, ``cov = (J_w^T J_w)^+`` is formed from the SVD of the column-equilibrated ``J_w``
with the same ``rcond``. It is the parameter covariance when the residuals are whitened (divided by their standard
deviations) and the robust weights are taken as fixed. ``residual_variance = sum(w r^2) / (m - rank)`` estimates the
actual residual scale in those units; :attr:`LsqResult.scaled_covariance` multiplies by it. Parameters on an active
bound are included as if they were free (a local, conditional statement; see ``active_mask``).
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

_LOG = logging.getLogger(__name__)

LossName = Literal["linear", "soft_l1", "huber", "cauchy"]
#: A loss given as a function of ``z = (r / f_scale)^2`` returning ``rho(z)`` and ``rho'(z)`` as its first two rows
#: (SciPy's three-row callables, which add ``rho''``, are accepted unchanged).
LossCallable = Callable[[np.ndarray], "np.ndarray | tuple[np.ndarray, ...]"]
JacMethod = Literal["2-point", "3-point"]

#: Names of the built-in losses.
LOSSES: tuple[str, ...] = ("linear", "soft_l1", "huber", "cauchy")

#: Status codes of :class:`LsqResult` (SciPy's numbering; ``-1`` = the problem became non-finite).
STATUS_MESSAGES: dict[int, str] = {
    -1: "The residuals or the Jacobian became non-finite.",
    0: "The maximum number of function evaluations is exceeded.",
    1: "`gtol` termination condition is satisfied.",
    2: "`ftol` termination condition is satisfied.",
    3: "`xtol` termination condition is satisfied.",
    4: "Both `ftol` and `xtol` termination conditions are satisfied.",
}
_REASONS = {-1: "nonfinite", 0: "max_nfev", 1: "gtol", 2: "ftol", 3: "xtol", 4: "ftol+xtol"}

_EPS = float(np.finfo(np.float64).eps)
_ACCEPT = 1e-4  # smallest gain ratio of an accepted step
_LAMBDA_MIN = 1e-300
_LAMBDA_MAX = 1e300


# --------------------------------------------------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------------------------------------------------
@dataclass(slots=True)
class LsqResult:
    """Solution and diagnostics of :func:`least_squares` (field names follow ``scipy.optimize.OptimizeResult``)."""

    x: np.ndarray  #: float64[n] solution
    cost: float  #: robust cost ``1/2 sum c^2 rho((r / c)^2)`` at ``x``
    fun: np.ndarray  #: float64[m] residuals at ``x``
    jac: np.ndarray  #: float64[m, n] Jacobian of the residuals at ``x`` (unweighted)
    grad: np.ndarray  #: float64[n] gradient of ``cost`` at ``x``
    optimality: float  #: largest cosine between a free column of ``J_w`` and ``r_w`` (the ``gtol`` measure)
    active_mask: np.ndarray  #: int8[n]: -1 on the lower bound, +1 on the upper bound, 0 inside
    weights: np.ndarray  #: float64[m] robust (IRLS) row weights ``rho'(z)`` at ``x``
    covariance: np.ndarray  #: float64[n, n] ``(J_w^T J_w)^+`` at ``x`` (whitened residuals, fixed weights)
    rank: int  #: numerical rank of ``J_w`` (column-equilibrated, cut-off ``rcond``)
    singular_values: np.ndarray  #: float64[k] of the column-equilibrated ``J_w``, descending
    residual_variance: float  #: ``sum(w r^2) / (m - rank)``, 1 when the whitening of the residuals is right
    nfev: int  #: residual evaluations (excluding those made for numerical Jacobians)
    njev: int  #: Jacobian evaluations
    nit: int  #: iterations (one Jacobian and one step search each)
    status: int  #: see :data:`STATUS_MESSAGES`
    reason: str  #: short form of the status: gtol, ftol, xtol, ftol+xtol, max_nfev, nonfinite
    message: str
    success: bool  #: ``status > 0``
    initial_cost: float
    damping: float  #: final Levenberg-Marquardt damping ``lam`` (in scaled variables)
    cost_history: list[float] = field(default_factory=list)  #: cost at the start and after every accepted step

    @property
    def condition_number(self) -> float:
        """Largest over smallest singular value of the column-equilibrated ``J_w``; inf when numerically singular
        (a singular value fell below the ``rcond`` cut-off, i.e. ``rank`` is below the number of parameters)."""
        s = self.singular_values
        if s.size == 0 or self.rank < s.size or s[-1] <= 0.0:
            return math.inf
        return float(s[0] / s[-1])

    @property
    def scaled_covariance(self) -> np.ndarray:
        """``covariance * residual_variance``: the covariance when the residual scale is estimated from the fit."""
        return self.covariance * self.residual_variance


# --------------------------------------------------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------------------------------------------------
def loss_function(loss: LossName | LossCallable, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(rho(z), rho'(z))`` of a named loss, or of a callable that returns them as its first two rows."""
    z = np.asarray(z, dtype=np.float64)
    if callable(loss):
        out = loss(z)
        return np.asarray(out[0], dtype=np.float64), np.asarray(out[1], dtype=np.float64)
    if loss == "linear":
        return z.copy(), np.ones_like(z)
    if loss == "soft_l1":
        t = np.sqrt(1.0 + z)
        return 2.0 * (t - 1.0), 1.0 / t
    if loss == "huber":
        big = z > 1.0
        sq = np.sqrt(np.where(big, z, 1.0))
        return np.where(big, 2.0 * sq - 1.0, z), np.where(big, 1.0 / sq, 1.0)
    if loss == "cauchy":
        return np.log1p(z), 1.0 / (1.0 + z)
    raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES} or a callable")


class _Objective:
    """Robust cost and IRLS weights of a residual vector."""

    __slots__ = ("loss", "c2", "mask", "robust")

    def __init__(self, loss: LossName | LossCallable, f_scale: float, mask: np.ndarray | None, m: int) -> None:
        if not callable(loss) and loss not in LOSSES:
            raise ValueError(f"unknown loss {loss!r}; expected one of {LOSSES} or a callable")
        self.loss = loss
        self.c2 = float(f_scale) ** 2
        self.robust = callable(loss) or loss != "linear"
        if mask is None:
            self.mask = np.ones(m, dtype=bool)
        else:
            self.mask = np.asarray(mask, dtype=bool).reshape(-1)
            if self.mask.size != m:
                raise ValueError(f"loss_mask has {self.mask.size} entries for {m} residuals")

    def __call__(self, r: np.ndarray) -> tuple[float, np.ndarray]:
        """``(cost, weights)`` for residuals ``r``."""
        if not self.robust:
            return 0.5 * float(r @ r), np.ones(r.size)
        z = r * r / self.c2
        rho = z.copy()
        w = np.ones(r.size)
        rho_m, w_m = loss_function(self.loss, z[self.mask])
        rho[self.mask] = rho_m
        w[self.mask] = np.maximum(np.nan_to_num(w_m, nan=0.0, posinf=0.0), 0.0)
        return 0.5 * self.c2 * float(np.sum(rho)), w


# --------------------------------------------------------------------------------------------------------------------
# Numerical Jacobian
# --------------------------------------------------------------------------------------------------------------------
def numerical_jacobian(
    fun: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    f0: np.ndarray | None = None,
    method: JacMethod = "2-point",
    bounds: tuple[np.ndarray | float, np.ndarray | float] = (-np.inf, np.inf),
    rel_step: float | np.ndarray | None = None,
    *,
    vectorized: bool = False,
) -> np.ndarray:
    """Finite-difference Jacobian ``[m, n]`` of ``fun`` at ``x``, never evaluating outside ``bounds``.

    ``"2-point"`` takes forward differences (backward where the upper bound is too close), ``"3-point"`` central
    differences, falling back to the one-sided three-point formula next to a bound. The step of variable ``j`` is
    ``rel_step * max(1, |x_j|)`` with the default ``rel_step`` ``eps^(1/2)`` resp. ``eps^(1/3)``, shrunk when the box
    is narrower. With ``vectorized=True``, ``fun`` takes ``[k, n]`` and returns ``[k, m]`` and all perturbed points are
    evaluated in one call. ``f0`` (the residuals at ``x``) saves one evaluation for ``"2-point"``.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size
    lo = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (n,))
    hi = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (n,))
    if method not in ("2-point", "3-point"):
        raise ValueError(f"unknown finite-difference method {method!r}")
    three = method == "3-point"
    if rel_step is None:
        rel_step = _EPS ** (1.0 / 3.0) if three else _EPS**0.5
    h = np.broadcast_to(np.asarray(rel_step, dtype=np.float64), (n,)) * np.maximum(1.0, np.abs(x))
    up, down = hi - x, x - lo
    # Direction of each difference: central where both sides have room, otherwise the side with room for the full
    # step(s), otherwise the roomier side with a shortened step. ``reach`` = number of steps taken in one direction.
    if three:
        central = (up >= h) & (down >= h)
        forward = ~central & ((up >= 2.0 * h) | ((down < 2.0 * h) & (up >= down)))
        reach = np.where(central, 1.0, 2.0)
        room = np.where(central, np.minimum(up, down), np.where(forward, up, down))
    else:
        central = np.zeros(n, dtype=bool)
        forward = (up >= h) | ((down < h) & (up >= down))
        reach = np.ones(n)
        room = np.where(forward, up, down)
    h = np.minimum(h, room / reach)  # stay inside the box (h = 0 for a variable fixed by its bounds)
    sign = np.where(forward | central, 1.0, -1.0)
    h = np.abs((x + sign * h) - x)  # exactly representable steps

    pts: list[np.ndarray] = []
    for j in range(n):
        if h[j] == 0.0:
            continue
        e = np.zeros(n)
        if central[j]:
            e[j] = h[j]
            pts += [x + e, x - e]
        else:
            e[j] = sign[j] * h[j]
            pts += [x + e, x + 2.0 * e] if three else [x + e]
    if vectorized:
        vals = np.asarray(fun(np.array(pts)), dtype=np.float64) if pts else np.zeros((0, 0))
        evals = [vals[i] for i in range(len(pts))]
    else:
        evals = [np.asarray(fun(p), dtype=np.float64).reshape(-1) for p in pts]
    need_f0 = not three or not central.all()
    if need_f0 and f0 is None:
        f0 = np.asarray(fun(x[None, :])[0] if vectorized else fun(x), dtype=np.float64).reshape(-1)
    m = evals[0].size if evals else (f0.size if f0 is not None else 0)
    jac = np.zeros((m, n))
    k = 0
    for j in range(n):
        if h[j] == 0.0:
            continue
        if central[j]:
            jac[:, j] = (evals[k] - evals[k + 1]) / (2.0 * h[j])
            k += 2
        elif three:
            jac[:, j] = sign[j] * (-3.0 * f0 + 4.0 * evals[k] - evals[k + 1]) / (2.0 * h[j])
            k += 2
        else:
            jac[:, j] = sign[j] * (evals[k] - f0) / h[j]
            k += 1
    return jac


# --------------------------------------------------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------------------------------------------------
def _on_bounds(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, rtol: float) -> tuple[np.ndarray, np.ndarray]:
    """Variables within ``rtol * max(1, |bound|)`` of a finite lower / upper bound."""
    with np.errstate(invalid="ignore"):
        at_lo = np.isfinite(lo) & (x - lo <= rtol * np.maximum(1.0, np.abs(lo)))
        at_hi = np.isfinite(hi) & (hi - x <= rtol * np.maximum(1.0, np.abs(hi)))
    return at_lo, at_hi


def _free_mask(x: np.ndarray, g: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Variables that may move: not on a bound with the gradient pushing them out of the box."""
    at_lo, at_hi = _on_bounds(x, lo, hi, 1e-12)
    return ~((at_lo & (g > 0.0)) | (at_hi & (g < 0.0)))


def _orthogonality(g: np.ndarray, col: np.ndarray, rnorm: float, free: np.ndarray) -> float:
    """MINPACK's gtol measure: the largest |cos| between a free column of ``J_w`` and ``r_w``."""
    sel = free & (col > 0.0)
    if not sel.any() or rnorm <= 0.0:
        return 0.0
    return float(np.max(np.abs(g[sel]) / (col[sel] * rnorm)))


def _active(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, rtol: float) -> np.ndarray:
    """SciPy's ``active_mask``: -1 / +1 for variables on their lower / upper bound, 0 otherwise."""
    at_lo, at_hi = _on_bounds(x, lo, hi, rtol)
    mask = np.zeros(x.size, dtype=np.int8)
    mask[at_lo] = -1
    mask[at_hi] = 1
    return mask


def least_squares(
    fun: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray | float | list[float],
    jac: Callable[[np.ndarray], np.ndarray] | JacMethod = "2-point",
    bounds: tuple[np.ndarray | float, np.ndarray | float] = (-np.inf, np.inf),
    *,
    loss: LossName | LossCallable = "linear",
    f_scale: float = 1.0,
    loss_mask: np.ndarray | None = None,
    x_scale: Literal["jac"] | float | np.ndarray = "jac",
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    max_nfev: int | None = None,
    diff_step: float | np.ndarray | None = None,
    vectorized: bool = False,
    damping: float = 1e-3,
    rcond: float | None = None,
) -> LsqResult:
    """Minimise ``1/2 sum c^2 rho((r_i(x) / c)^2)`` subject to ``bounds`` (see the module docstring for the method).

    Parameters
    ----------
    fun:
        Residuals ``r(x)``, float64 ``[m]`` for ``x [n]`` (or ``[k, m]`` for ``x [k, n]`` with ``vectorized=True``).
        Non-finite residuals at a trial point make the solver back off; at ``x0`` they are an error.
    x0:
        Starting point; it is projected onto the box.
    jac:
        Callable returning the Jacobian ``[m, n]`` at ``x``, or ``"2-point"`` / ``"3-point"`` finite differences
        (:func:`numerical_jacobian`, which respects the bounds).
    bounds:
        ``(lower, upper)``, scalars or arrays ``[n]``; ``+-inf`` for none. Equal bounds fix a variable.
    loss, f_scale:
        Robust loss (``"linear"``, ``"soft_l1"``, ``"huber"``, ``"cauchy"`` or a callable of ``z``) and its scale
        ``c``: residuals well below ``c`` count quadratically, larger ones are progressively discounted.
    loss_mask:
        bool ``[m]``: rows that use ``loss``; the others are plain squares (e.g. Gaussian prior rows). ``None`` = all.
    x_scale:
        Characteristic size of each variable (scalar or ``[n]``), or ``"jac"`` for the inverse running maximum of the
        column norms of the weighted Jacobian. The damping and ``xtol`` act on ``x / x_scale``.
    ftol, xtol, gtol:
        Termination tolerances (MINPACK meaning, see the module docstring); 0 disables a test.
    max_nfev:
        Maximum number of residual evaluations (default ``100 * n``).
    diff_step:
        Relative finite-difference step (default: ``eps^(1/2)`` / ``eps^(1/3)``).
    vectorized:
        ``fun`` accepts a batch of points; numerical Jacobians are then evaluated in one call.
    damping:
        Initial damping relative to the largest diagonal entry of the scaled normal matrix (1e-3: trust the
        Gauss-Newton step from a good start; use 1 for a poor start).
    rcond:
        Relative cut-off for small singular values (default ``eps * max(m, n)``).

    Returns
    -------
    LsqResult
        Solution, robust cost, residuals, Jacobian, gradient, IRLS weights, covariance and the run diagnostics
        (``nit``, ``nfev``, ``njev``, ``status`` / ``reason`` / ``message``, ``cost_history``).

    Raises
    ------
    ValueError
        For inconsistent bounds, tolerances, scales or losses, or non-finite residuals at ``x0``.
    """
    x = np.atleast_1d(np.asarray(x0, dtype=np.float64)).astype(np.float64, copy=True)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("x0 must be a non-empty 1-D array")
    n = x.size
    lo = np.broadcast_to(np.asarray(bounds[0], dtype=np.float64), (n,)).copy()
    hi = np.broadcast_to(np.asarray(bounds[1], dtype=np.float64), (n,)).copy()
    if np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or np.any(lo > hi):
        raise ValueError("each lower bound must be <= its upper bound")
    if not f_scale > 0.0:
        raise ValueError("f_scale must be positive")
    if min(ftol, xtol, gtol) < 0.0:
        raise ValueError("tolerances must be >= 0")
    if not damping > 0.0:
        raise ValueError("damping must be positive")
    jac_scale = isinstance(x_scale, str)
    if jac_scale:
        if x_scale != "jac":
            raise ValueError("x_scale must be 'jac', a positive scalar or a positive array")
        d_fixed = np.ones(n)
    else:
        xs = np.broadcast_to(np.asarray(x_scale, dtype=np.float64), (n,))
        if not np.all(np.isfinite(xs) & (xs > 0.0)):
            raise ValueError("x_scale must be positive and finite")
        d_fixed = 1.0 / xs
    if isinstance(jac, str) and jac not in ("2-point", "3-point"):
        raise ValueError(f"jac must be a callable, '2-point' or '3-point', not {jac!r}")
    max_nfev = 100 * n if max_nfev is None else int(max_nfev)
    if max_nfev < 1:
        raise ValueError("max_nfev must be >= 1")
    np.clip(x, lo, hi, out=x)

    def residuals(xv: np.ndarray) -> np.ndarray:
        out = fun(xv[None, :])[0] if vectorized else fun(xv)
        return np.asarray(out, dtype=np.float64).reshape(-1)

    def jacobian(xv: np.ndarray, rv: np.ndarray) -> np.ndarray:
        if callable(jac):
            out = np.asarray(jac(xv), dtype=np.float64)
        else:
            out = numerical_jacobian(fun, xv, rv, jac, (lo, hi), diff_step, vectorized=vectorized)
        return out.reshape(rv.size, n)

    r = residuals(x)
    m = r.size
    if m == 0:
        raise ValueError("fun returned no residuals")
    if not np.all(np.isfinite(r)):
        raise ValueError("the residuals are not finite at the starting point")
    objective = _Objective(loss, f_scale, loss_mask, m)
    cost, w = objective(r)
    rc = _EPS * max(m, n) if rcond is None else float(rcond)
    initial_cost = cost
    history = [cost]
    nfev, njev, nit = 1, 1, 0
    J = jacobian(x, r)
    status: int | None = None if np.all(np.isfinite(J)) else -1
    d_run: np.ndarray | None = None
    lam = -1.0  # set from the first Jacobian
    nu = 2.0

    while status is None:
        sw = np.sqrt(w)
        jw = J * sw[:, None]
        rw = r * sw
        g = jw.T @ rw
        col = np.sqrt(np.einsum("ij,ij->j", jw, jw))
        if jac_scale:
            if d_run is None:
                d_run = np.where(col > 0.0, col, 1.0)
            else:
                d_run = np.maximum(d_run, col)
            d = d_run
        else:
            d = d_fixed
        free = _free_mask(x, g, lo, hi)
        rnorm = float(np.sqrt(rw @ rw))
        if rnorm == 0.0 or _orthogonality(g, col, rnorm, free) <= gtol:
            status = 1
            break
        a = jw[:, free] / d[free]
        try:
            u, s, vt = np.linalg.svd(a, full_matrices=False)
        except np.linalg.LinAlgError:
            status = -1
            break
        s_eff = np.where(s > rc * (s[0] if s.size else 0.0), s, 0.0)
        beta = u.T @ rw
        if lam < 0.0:
            diag_max = float(np.max(np.einsum("ij,ij->j", a, a))) if a.size else 1.0
            lam = damping * (diag_max if diag_max > 0.0 else 1.0)
        x_norm = float(np.linalg.norm(d * x))
        x_lim = xtol * (xtol + x_norm)
        accepted = False
        while True:
            with np.errstate(divide="ignore", invalid="ignore"):
                coef = np.where(s_eff > 0.0, s_eff * beta / (s_eff * s_eff + lam), 0.0)
            step = np.zeros(n)
            step[free] = -(vt.T @ coef) / d[free]
            x_new = np.clip(x + step, lo, hi)
            p = x_new - x
            jp = jw @ p
            pred = -float(g @ p) - 0.5 * float(jp @ jp)
            step_norm = float(np.linalg.norm(d * step))  # the unprojected step decides convergence in x
            if not pred > 0.0:
                # The (projected) step promises no decrease: shorten it without spending an evaluation.
                if step_norm <= x_lim or lam >= _LAMBDA_MAX:
                    status = 3
                    break
                lam = min(lam * nu, _LAMBDA_MAX)
                nu *= 2.0
                continue
            r_new = residuals(x_new)
            nfev += 1
            if not np.all(np.isfinite(r_new)):
                lam = min(lam * nu, _LAMBDA_MAX)
                nu *= 2.0
                if nfev >= max_nfev:
                    status = 0
                    break
                continue
            cost_new, w_new = objective(r_new)
            act = cost - cost_new
            ratio = act / pred
            cost_old = cost
            if ratio > _ACCEPT:
                accepted = True
                x, r, cost, w = x_new, r_new, cost_new, w_new
                history.append(cost)
                lam = max(lam * max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3), _LAMBDA_MIN)
                nu = 2.0
                step_norm = float(np.linalg.norm(d * p))
            else:
                lam = min(lam * nu, _LAMBDA_MAX)
                nu *= 2.0
            f_conv = abs(act) <= ftol * cost_old and pred <= ftol * cost_old and ratio <= 2.0
            x_conv = step_norm <= x_lim
            if f_conv and x_conv:
                status = 4
            elif f_conv:
                status = 2
            elif x_conv:
                status = 3
            elif nfev >= max_nfev:
                status = 0
            if status is not None or accepted:
                break
        nit += 1
        if accepted:
            J = jacobian(x, r)
            njev += 1
            if not np.all(np.isfinite(J)):
                status = -1

    # ---- diagnostics at the solution
    sw = np.sqrt(w)
    jw = J * sw[:, None]
    rw = r * sw
    g = jw.T @ rw
    col = np.sqrt(np.einsum("ij,ij->j", jw, jw))
    free = _free_mask(x, g, lo, hi)
    optimality = _orthogonality(g, col, float(np.sqrt(rw @ rw)), free)
    cov = np.full((n, n), np.nan)
    sv = np.zeros(0)
    rank = 0
    if np.all(np.isfinite(jw)):
        eq = np.where(col > 0.0, col, 1.0)
        try:
            _, sv, vt = np.linalg.svd(jw / eq, full_matrices=False)
            keep = sv > rc * (sv[0] if sv.size else 0.0)
            rank = int(keep.sum())
            vk = vt[keep].T / sv[keep]
            cov = (vk @ vk.T) / np.outer(eq, eq)
        except np.linalg.LinAlgError:
            pass
    res_var = float(rw @ rw) / max(m - rank, 1)
    assert status is not None
    message = STATUS_MESSAGES[status]
    if status <= 0:
        _LOG.debug("least_squares stopped without convergence: %s (nfev=%d)", message, nfev)
    return LsqResult(
        x=x, cost=float(cost), fun=r, jac=J, grad=g, optimality=optimality,
        active_mask=_active(x, lo, hi, max(xtol, 1e-10)), weights=w, covariance=cov, rank=rank, singular_values=sv,
        residual_variance=res_var, nfev=nfev, njev=njev, nit=nit, status=status, reason=_REASONS[status],
        message=message, success=status > 0, initial_cost=float(initial_cost), damping=float(max(lam, 0.0)),
        cost_history=history,
    )


__all__ = [
    "LOSSES", "STATUS_MESSAGES", "LossName", "LossCallable", "JacMethod", "LsqResult", "loss_function",
    "numerical_jacobian", "least_squares",
]
