"""Tests of posekiosk.geometry._lsq, the NumPy Levenberg-Marquardt solver that replaces SciPy at run time.

Every problem has a known answer: a closed form (linear least squares, its covariance), a classic test function
(Rosenbrock), a brute-force enumeration (bounded linear least squares over all active sets), a Monte-Carlo ensemble
(covariance of a nonlinear fit) or, as a development-only reference, ``scipy.optimize.least_squares``.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from posekiosk.geometry._lsq import LOSSES, STATUS_MESSAGES, least_squares, loss_function, numerical_jacobian


# ------------------------------------------------------------------------------------------------------------ problems
def rosenbrock(x: np.ndarray) -> np.ndarray:
    return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])


def rosenbrock_jac(x: np.ndarray) -> np.ndarray:
    return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])


def decay_problem(seed: int = 0, n: int = 30, sigma: float = 0.02):
    """``y = a exp(-k t) + c`` sampled with Gaussian noise; residuals are whitened (divided by sigma)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0, n)
    truth = np.array([2.0, 1.3, 0.5])
    y = truth[0] * np.exp(-truth[1] * t) + truth[2] + rng.normal(0.0, sigma, n)

    def fun(p: np.ndarray) -> np.ndarray:
        return (p[0] * np.exp(-p[1] * t) + p[2] - y) / sigma

    def jac(p: np.ndarray) -> np.ndarray:
        e = np.exp(-p[1] * t)
        return np.stack((e, -p[0] * t * e, np.ones_like(t)), axis=1) / sigma

    return fun, jac, truth


def line_with_outliers(seed: int = 3, n: int = 80, frac: float = 0.25, sigma: float = 0.1):
    """A straight line with Gaussian noise and a block of one-sided gross outliers (they bias plain least squares)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, n)
    y = 1.5 + 0.8 * t + rng.normal(0.0, sigma, n)
    bad = rng.choice(n, size=int(frac * n), replace=False)
    y[bad] += rng.uniform(2.0, 6.0, bad.size)

    def fun(p: np.ndarray) -> np.ndarray:
        return p[0] + p[1] * t - y

    return fun, np.array([1.5, 0.8]), bad


# ----------------------------------------------------------------------------------------------------- closed forms
def test_linear_problem_matches_the_normal_equations_and_their_covariance():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(40, 4)) * np.array([1.0, 10.0, 0.1, 3.0])  # badly scaled columns
    x_true = np.array([0.5, -1.0, 4.0, 2.0])
    b = a @ x_true + rng.normal(0.0, 0.1, 40)
    x_ref = np.linalg.lstsq(a, b, rcond=None)[0]
    default = least_squares(lambda x: a @ x - b, np.zeros(4), jac=lambda x: a)
    assert default.success and default.nit <= 4 and np.allclose(default.x, x_ref, rtol=1e-6, atol=1e-8)
    res = least_squares(lambda x: a @ x - b, np.zeros(4), jac=lambda x: a, ftol=1e-15, xtol=1e-15, gtol=1e-15)
    assert res.success and res.status in (1, 2, 3, 4) and res.nit <= 8
    assert np.allclose(res.x, x_ref, rtol=1e-11, atol=1e-12)
    r = a @ x_ref - b
    assert res.cost == pytest.approx(0.5 * float(r @ r), rel=1e-12)
    assert np.allclose(res.covariance, np.linalg.inv(a.T @ a), rtol=1e-8)
    assert res.rank == 4 and math.isfinite(res.condition_number)
    assert res.residual_variance == pytest.approx(float(r @ r) / (40 - 4), rel=1e-9)
    assert np.allclose(res.scaled_covariance, res.covariance * res.residual_variance)
    assert np.allclose(res.grad, a.T @ r, atol=1e-8) and np.all(res.active_mask == 0)
    assert np.all(res.weights == 1.0) and res.message == STATUS_MESSAGES[res.status]


@pytest.mark.parametrize("jac", [rosenbrock_jac, "2-point", "3-point"], ids=["analytic", "2-point", "3-point"])
def test_rosenbrock_converges_with_analytic_and_numerical_jacobians(jac):
    res = least_squares(rosenbrock, [-1.2, 1.0], jac=jac)
    assert res.success and res.reason in ("gtol", "ftol", "xtol", "ftol+xtol")
    assert np.allclose(res.x, [1.0, 1.0], atol=1e-8) and res.cost < 1e-16
    assert res.nfev < 60 and res.njev <= res.nfev and res.nit >= res.njev - 1
    history = np.array(res.cost_history)
    assert history[0] == res.initial_cost == pytest.approx(12.1) and history[-1] == res.cost
    assert np.all(np.diff(history) < 0.0)  # every accepted step lowers the cost


def test_numerical_and_analytic_jacobians_give_the_same_nonlinear_fit():
    fun, jac, truth = decay_problem()
    exact = least_squares(fun, [1.0, 1.0, 0.0], jac=jac)
    for method in ("2-point", "3-point"):
        approx = least_squares(fun, [1.0, 1.0, 0.0], jac=method)
        assert np.allclose(approx.x, exact.x, rtol=1e-6, atol=1e-8)
        assert np.allclose(approx.covariance, exact.covariance, rtol=1e-4)
    assert np.all(np.abs(exact.x - truth) < 4.0 * np.sqrt(np.diag(exact.covariance)))


def test_covariance_matches_the_scatter_of_repeated_fits():
    # Monte Carlo: the predicted covariance of a whitened nonlinear fit must describe the actual spread of the
    # estimates over independent noise draws (to sampling accuracy, 200 draws -> about 10 % on a variance).
    estimates, predicted = [], []
    for seed in range(200):
        fun, jac, truth = decay_problem(seed, n=25, sigma=0.05)
        res = least_squares(fun, truth * 1.2, jac=jac)
        assert res.success
        estimates.append(res.x)
        predicted.append(res.covariance)
    est = np.array(estimates)
    emp = np.cov(est.T)
    mean_pred = np.mean(predicted, axis=0)
    ratio = np.diag(emp) / np.diag(mean_pred)
    assert np.all((ratio > 0.75) & (ratio < 1.3)), ratio
    corr_emp = emp / np.sqrt(np.outer(np.diag(emp), np.diag(emp)))
    corr_pred = mean_pred / np.sqrt(np.outer(np.diag(mean_pred), np.diag(mean_pred)))
    assert np.allclose(corr_emp, corr_pred, atol=0.1)
    assert np.all(np.abs(est.mean(axis=0) - truth) < 3.0 * np.sqrt(np.diag(emp) / len(est)) + 1e-3)


# ---------------------------------------------------------------------------------------------------- robust losses
def test_loss_functions_are_quadratic_near_zero_and_consistent():
    z = np.linspace(0.0, 30.0, 3001)
    zi = np.linspace(0.013, 29.0, 400)  # interior points (none exactly on Huber's kink at z = 1)
    for name in LOSSES:
        rho, drho = loss_function(name, z)
        assert rho[0] == 0.0 and drho[0] == pytest.approx(1.0)
        assert np.all(np.diff(rho) > 0.0) and np.all(drho > 0.0) and np.all(drho <= 1.0)
        numeric = (loss_function(name, zi + 1e-6)[0] - loss_function(name, zi - 1e-6)[0]) / 2e-6
        assert np.allclose(numeric, loss_function(name, zi)[1], atol=1e-7)  # rho' is the derivative of rho
        assert np.all(np.diff(drho) <= 1e-15)  # concave in z: the IRLS tangent majorises the loss
    rho, drho = loss_function("huber", np.array([1.0 - 1e-12, 1.0 + 1e-12]))
    assert np.allclose(rho, 1.0) and np.allclose(drho, 1.0)  # continuous at the kink
    rho, _ = loss_function("cauchy", np.array([3.0]))
    assert rho[0] == pytest.approx(math.log(4.0))
    custom_rho, custom_drho = loss_function(lambda q: (2.0 * q, np.full_like(q, 2.0), np.zeros_like(q)), z[:3])
    assert np.allclose(custom_rho, 2.0 * z[:3]) and np.allclose(custom_drho, 2.0)
    with pytest.raises(ValueError):
        loss_function("tukey", z)


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy"])
def test_robust_losses_reject_gross_outliers(loss):
    fun, truth, bad = line_with_outliers()
    plain = least_squares(fun, [0.0, 0.0])
    robust = least_squares(fun, [0.0, 0.0], loss=loss, f_scale=0.1)
    assert robust.success
    assert abs(plain.x[0] - truth[0]) > 0.5  # one-sided outliers drag the plain fit
    assert np.all(np.abs(robust.x - truth) < np.array([0.08, 0.012]))
    good = np.setdiff1d(np.arange(80), bad)
    assert robust.weights[bad].max() < 0.2 and np.median(robust.weights[good]) > 0.6
    # the reported cost is SciPy's: 1/2 sum c^2 rho((r / c)^2)
    rho, drho = loss_function(loss, (robust.fun / 0.1) ** 2)
    assert robust.cost == pytest.approx(0.5 * 0.01 * float(rho.sum()), rel=1e-12)
    assert np.allclose(robust.weights, drho)
    assert np.allclose(robust.grad, robust.jac.T @ (drho * robust.fun), atol=1e-9)


def test_loss_mask_keeps_prior_rows_quadratic():
    # Data rows want x = 0 (one of them a gross outlier); a prior row wants x = 2. Only the data rows are robust.
    data = np.array([0.0, 0.1, -0.1, 0.05, 25.0])
    c = 1.0

    def fun(x: np.ndarray) -> np.ndarray:
        return np.concatenate((x[0] - data, [0.8 * (x[0] - 2.0)]))

    def cost(x: np.ndarray, robust_prior: bool) -> np.ndarray:  # brute-force reference on a grid of x values
        r = x[:, None] - data[None, :]
        total = 0.5 * c * c * np.log1p((r / c) ** 2).sum(axis=1)
        prior = 0.8 * (x - 2.0)
        return total + (0.5 * c * c * np.log1p((prior / c) ** 2) if robust_prior else 0.5 * prior**2)

    grid = np.linspace(-1.0, 3.0, 400001)
    mask = np.array([True] * 5 + [False])
    tight = dict(ftol=1e-14, xtol=1e-14, gtol=1e-14)  # the default ftol leaves x uncertain to about sqrt(ftol)
    masked = least_squares(fun, [1.0], loss="cauchy", f_scale=c, loss_mask=mask, **tight)
    unmasked = least_squares(fun, [1.0], loss="cauchy", f_scale=c, **tight)
    assert masked.x[0] == pytest.approx(grid[np.argmin(cost(grid, False))], abs=2e-5)
    assert unmasked.x[0] == pytest.approx(grid[np.argmin(cost(grid, True))], abs=2e-5)
    assert masked.weights[-1] == 1.0 and masked.weights[4] < 0.01 and unmasked.weights[-1] < 1.0
    assert masked.x[0] > unmasked.x[0] + 0.05  # a quadratic prior is not discounted when it disagrees
    with pytest.raises(ValueError):
        least_squares(fun, [1.0], loss="cauchy", loss_mask=mask[:-1])


# ------------------------------------------------------------------------------------------------------------ bounds
def test_bounded_rosenbrock_stops_on_the_bound_with_kkt_conditions():
    res = least_squares(rosenbrock, [2.0, 2.0], jac=rosenbrock_jac, bounds=([-np.inf, 1.5], np.inf))
    assert res.success and res.x[1] == 1.5 and list(res.active_mask) == [0, -1]
    # with x1 = 1.5 fixed the first coordinate solves g(x) = 400 x (x^2 - 1.5) - 2 (1 - x) = 0 (Newton reference)
    root = 1.2
    for _ in range(50):
        root -= (400.0 * root * (root * root - 1.5) - 2.0 * (1.0 - root)) / (400.0 * (3.0 * root * root - 1.5) + 2.0)
    assert res.x[0] == pytest.approx(root, abs=1e-7)
    x0 = res.x[0]
    # KKT: the gradient vanishes along the free variable and pushes out of the box on the bound (multiplier
    # 100 (1.5 - x0^2) > 0)
    assert abs(res.grad[0]) < 1e-5 and res.grad[1] > 0.05
    assert res.grad[1] == pytest.approx(100.0 * (1.5 - x0 * x0), rel=1e-6)
    assert res.optimality < 1e-6


def _bvls_brute_force(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Bounded linear least squares by enumerating every active set (exact for a convex problem)."""
    best, best_cost = None, math.inf
    n = a.shape[1]
    for state in itertools.product((-1, 0, 1), repeat=n):
        x = np.where(np.array(state) < 0, lo, np.where(np.array(state) > 0, hi, 0.0))
        free = np.array(state) == 0
        if free.any():
            x[free] = np.linalg.lstsq(a[:, free], b - a[:, ~free] @ x[~free], rcond=None)[0]
        if np.all(x >= lo - 1e-12) and np.all(x <= hi + 1e-12):
            cost = float(np.sum((a @ x - b) ** 2))
            if cost < best_cost:
                best, best_cost = x, cost
    assert best is not None
    return best


def test_bounded_linear_problems_match_brute_force_active_sets():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(25):
        a = rng.normal(size=(12, 3))
        b = rng.normal(size=12) * 3.0
        lo = rng.uniform(-1.0, 0.0, 3)
        hi = lo + rng.uniform(0.2, 1.5, 3)
        ref = _bvls_brute_force(a, b, lo, hi)
        res = least_squares(lambda x: a @ x - b, rng.uniform(lo, hi), jac=lambda x: a, bounds=(lo, hi))
        assert res.success
        assert np.allclose(res.x, ref, atol=1e-7), (res.x, ref)
        assert np.all(res.x >= lo) and np.all(res.x <= hi)
        hits += int(np.any(res.active_mask != 0))
    assert hits >= 15  # most of these problems have active bounds at the solution


def test_starting_points_on_or_outside_the_bounds():
    def fun(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] - 2.0, x[1] + 1.0])

    res = least_squares(fun, [0.0, 0.0], bounds=([0.0, 0.0], [5.0, 5.0]))  # x0 leaves its bound, x1 stays on it
    assert np.allclose(res.x, [2.0, 0.0]) and list(res.active_mask) == [0, -1]
    res = least_squares(fun, [9.0, -9.0], bounds=([0.0, -5.0], [5.0, 5.0]))  # projected into the box first
    assert np.allclose(res.x, [2.0, -1.0], atol=1e-10) and np.all(res.active_mask == 0)
    res = least_squares(fun, [1.0, 3.0], bounds=([0.0, 3.0], [5.0, 3.0]))  # equal bounds fix x1
    assert res.x[1] == 3.0 and res.x[0] == pytest.approx(2.0)


# --------------------------------------------------------------------------------------------- degenerate problems
def test_rank_deficient_problem_moves_only_where_the_data_constrain():
    def fun(x: np.ndarray) -> np.ndarray:
        s = x[0] + x[1]
        return np.array([s - 2.0, 2.0 * (s - 2.0)])

    res = least_squares(fun, [5.0, -1.0], jac=lambda x: np.array([[1.0, 1.0], [2.0, 2.0]]))
    assert res.success and np.allclose(res.x, [4.0, -2.0], atol=1e-9)  # no motion along the null space (1, -1)
    assert res.rank == 1 and math.isinf(res.condition_number) and np.all(np.isfinite(res.covariance))
    assert np.allclose(res.covariance @ np.array([1.0, -1.0]), 0.0, atol=1e-9)  # pseudo-inverse


def test_non_finite_trial_points_make_the_solver_back_off():
    calls = []

    def fun(x: np.ndarray) -> np.ndarray:
        calls.append(float(x[0]))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.array([1.0 / np.sqrt(x[0]) - 1.0 / math.sqrt(2.0)])

    res = least_squares(fun, [10.0], jac="2-point")  # the first Gauss-Newton step lands at x < 0 (NaN)
    assert min(calls) < 0.0
    assert res.success and res.x[0] == pytest.approx(2.0, rel=1e-6)
    with pytest.raises(ValueError):
        least_squares(fun, [-1.0])  # a non-finite start is an error


def test_evaluation_budget_ends_the_run_without_success():
    res = least_squares(rosenbrock, [-1.2, 1.0], jac=rosenbrock_jac, max_nfev=4)
    assert res.status == 0 and not res.success and res.reason == "max_nfev" and res.nfev == 4
    assert res.cost <= res.initial_cost and "maximum number" in res.message
    assert res.cost == res.cost_history[-1] and np.allclose(res.fun, rosenbrock(res.x))  # the best point so far


def test_zero_residual_start_needs_no_iteration():
    res = least_squares(lambda x: x - 1.0, [1.0, 1.0])
    assert res.success and res.nit == 0 and res.cost == 0.0 and res.nfev == 1


# ------------------------------------------------------------------------------------------------ numerical Jacobian
def test_numerical_jacobian_respects_the_box_and_is_accurate():
    lo, hi = np.array([0.0, -1.0]), np.array([1.0, 1.0])

    def fun(x: np.ndarray) -> np.ndarray:
        assert np.all(x >= lo) and np.all(x <= hi), "evaluated outside the box"
        return np.array([math.exp(x[0]) + x[1] ** 3, math.sin(x[1]) * x[0] ** 2])

    def exact(x: np.ndarray) -> np.ndarray:
        return np.array([[math.exp(x[0]), 3.0 * x[1] ** 2], [2.0 * x[0] * math.sin(x[1]), math.cos(x[1]) * x[0] ** 2]])

    # on the upper bounds (backward differences), on the lower bounds (forward), inside, and closer to a bound
    # than one step (a shortened one-sided step)
    for x in (np.array([1.0, 1.0]), np.array([0.0, -1.0]), np.array([0.5, 0.2]), np.array([1.0 - 1e-9, 0.2])):
        for method, tol in (("2-point", 2e-7), ("3-point", 1e-9)):
            jac = numerical_jacobian(fun, x, None, method, (lo, hi))
            assert np.allclose(jac, exact(x), rtol=tol, atol=tol), (method, x)
    fixed = numerical_jacobian(fun, np.array([0.5, 0.2]), None, "3-point", ([0.5, -1.0], [0.5, 1.0]))
    assert np.all(fixed[:, 0] == 0.0)  # a variable pinned by equal bounds has no derivative to take


def test_vectorized_residuals_give_the_same_fit_in_fewer_calls():
    fun, _, _ = decay_problem(seed=4)
    batches = []

    def fun_batch(p: np.ndarray) -> np.ndarray:
        batches.append(p.shape)
        return np.stack([fun(row) for row in p])

    scalar = least_squares(fun, [1.0, 1.0, 0.0], jac="3-point")
    batched = least_squares(fun_batch, [1.0, 1.0, 0.0], jac="3-point", vectorized=True)
    assert np.allclose(batched.x, scalar.x, rtol=1e-12) and batched.nfev == scalar.nfev
    assert all(len(s) == 2 for s in batches) and max(s[0] for s in batches) == 6  # all 2n points in one call


# ---------------------------------------------------------------------------------------------------- input checks
def test_invalid_arguments_are_rejected():
    def fun(x: np.ndarray) -> np.ndarray:
        return x - 1.0

    bad_calls = [
        dict(bounds=([1.0], [0.0])),
        dict(loss="tukey"),
        dict(f_scale=0.0),
        dict(x_scale="auto"),
        dict(x_scale=-1.0),
        dict(jac="5-point"),
        dict(ftol=-1.0),
        dict(max_nfev=0),
        dict(damping=0.0),
    ]
    for kwargs in bad_calls:
        with pytest.raises(ValueError):
            least_squares(fun, [0.5], **kwargs)
    with pytest.raises(ValueError):
        least_squares(fun, np.zeros((2, 2)))
    with pytest.raises(ValueError):
        least_squares(lambda x: np.zeros(0), [0.0])


def test_fixed_variable_scaling_also_converges():
    fun, jac, _ = decay_problem(seed=2)
    auto = least_squares(fun, [1.0, 1.0, 0.0], jac=jac)
    fixed = least_squares(fun, [1.0, 1.0, 0.0], jac=jac, x_scale=np.array([1.0, 0.5, 0.2]))
    assert fixed.success and np.allclose(fixed.x, auto.x, rtol=1e-6)


# ------------------------------------------------------------------------------------------ reference (development)
def test_agrees_with_scipy_on_bounded_robust_problems():
    so = pytest.importorskip("scipy.optimize")  # development-only reference; never imported by product code
    rng = np.random.default_rng(11)
    for trial in range(12):
        fun, jac, truth = decay_problem(seed=100 + trial, n=40, sigma=0.03)
        loss = ("linear", "soft_l1", "huber", "cauchy")[trial % 4]
        lo = np.array([0.0, 0.0, -1.0])
        hi = np.array([5.0, 5.0, truth[2] - 0.05 if trial % 3 == 0 else 2.0])  # an active bound in every third
        x0 = rng.uniform([0.5, 0.5, -0.5], [3.0, 3.0, 0.4])
        ours = least_squares(fun, x0, jac=jac, bounds=(lo, hi), loss=loss, f_scale=2.0, ftol=1e-12, xtol=1e-12,
                             gtol=1e-12)
        ref = so.least_squares(fun, x0, jac=jac, bounds=(lo, hi), loss=loss, f_scale=2.0, ftol=1e-12, xtol=1e-12,
                               gtol=1e-12)
        assert ours.success
        assert ours.cost <= ref.cost * (1.0 + 1e-9) + 1e-12
        sig = np.sqrt(np.diag(ours.covariance))
        assert np.all(np.abs(ours.x - ref.x) < 1e-4 * sig + 1e-9), (trial, ours.x, ref.x)
        assert list(ours.active_mask) == list(ref.active_mask)
