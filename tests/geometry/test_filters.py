"""Tests of posekiosk.geometry.filters against analytic results, independent reference code and invariants."""
from __future__ import annotations

import math
import tracemalloc

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from posekiosk.geometry.filters import (
    DebouncedBool,
    Ema,
    Hysteresis,
    KalmanPredictor,
    OneEuroFilter,
    RobustMax,
    cutoff_alpha,
    cv_steady_state,
    ema_alpha,
    ema_update,
    half_life_alpha,
)

DT = 1.0 / 30.0


# ------------------------------------------------------------------------------------------------------------ helpers
def one_euro_reference(xs, ts, min_cutoff, beta, d_cutoff):
    """Scalar One-Euro filter as in the reference implementation of Casiez et al. (derivative of raw samples)."""
    out, x_hat, dx_hat, t_prev, x_prev = [], None, 0.0, None, None
    for x, t in zip(xs, ts, strict=True):
        if x_hat is None:
            x_hat, dx_hat = float(x), 0.0
        else:
            dt = t - t_prev
            a_d = dt / (dt + 1.0 / (2.0 * math.pi * d_cutoff))
            dx_hat += a_d * ((x - x_prev) / dt - dx_hat)
            fc = min_cutoff + beta * abs(dx_hat)
            a = dt / (dt + 1.0 / (2.0 * math.pi * fc))
            x_hat += a * (x - x_hat)
        t_prev, x_prev = t, float(x)
        out.append(x_hat)
    return np.array(out)


def traced_peak(fn, repeats: int) -> int:
    """Peak additional traced memory (bytes) while calling ``fn`` ``repeats`` times after a warm-up."""
    for _ in range(3):
        fn()
    tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        for _ in range(repeats):
            fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak - base


# ------------------------------------------------------------------------------------------------------ alpha helpers
def test_alpha_helpers_closed_forms():
    assert math.isclose(ema_alpha(0.25, 0.25), 1.0 - math.exp(-1.0), rel_tol=1e-12)
    assert ema_alpha(0.1, 0.0) == 1.0 and ema_alpha(0.0, 0.3) == 0.0
    assert math.isclose(half_life_alpha(2.0, 2.0), 0.5, rel_tol=1e-12)
    fc = 1.7
    assert math.isclose(cutoff_alpha(DT, fc), DT / (DT + 1.0 / (2.0 * math.pi * fc)), rel_tol=1e-12)
    # array forms agree with the scalar forms and broadcast
    dts = np.array([0.01, 0.05, 0.2])
    assert np.allclose(ema_alpha(dts, 0.1), [ema_alpha(float(d), 0.1) for d in dts])
    assert np.allclose(cutoff_alpha(dts, fc), [cutoff_alpha(float(d), fc) for d in dts])
    assert np.allclose(half_life_alpha(dts, 0.05), 1.0 - 2.0 ** (-dts / 0.05))
    # both discretisations approach dt / tau for dt << tau
    tau = 1.0 / (2.0 * math.pi * fc)
    assert math.isclose(ema_alpha(1e-5, tau), cutoff_alpha(1e-5, fc), rel_tol=1e-3)
    state = np.array([0.0, 10.0])
    assert ema_update(state, np.array([1.0, 0.0]), 0.25) is state and np.allclose(state, [0.25, 7.5])


# ----------------------------------------------------------------------------------------------------------------- EMA
def test_ema_step_response_is_exact_for_irregular_timestamps():
    rng = np.random.default_rng(1)
    tau = 0.3
    ema = Ema((3,), tau_s=tau)
    ema.update(np.zeros(3), 0.0)
    t = 0.0
    for _ in range(40):
        t += float(rng.uniform(0.005, 0.12))  # irregular frame intervals
        y = ema.update(np.ones(3), t)
        assert np.allclose(y, 1.0 - math.exp(-t / tau), atol=2e-6)  # analytic step response, any sampling


def test_ema_weights_missing_samples_and_echo():
    ema = Ema((2,), tau_s=0.1)
    # nothing usable yet: the raw input is echoed and nothing is initialised
    y = ema.update(np.array([5.0, np.nan]), 0.0, weight=np.array([0.0, 1.0]))
    assert np.allclose(y, [5.0, 0.0]) and not ema.initialised.any()
    ema.update(np.array([1.0, 2.0]), 0.1)
    assert ema.initialised.all() and np.allclose(ema.value, [1.0, 2.0])
    # weight 0 and NaN are ignored; half weight moves half as far as full weight
    y = ema.update(np.array([100.0, np.nan]), 0.2, weight=np.array([0.0, 1.0]))
    assert np.allclose(y, [1.0, 2.0])
    a = ema_alpha(0.2, 0.1)  # element 0 last accepted a sample at t = 0.1 -> its own dt is 0.2 at t = 0.3
    y = ema.update(np.array([2.0, 3.0]), 0.3, weight=np.array([0.5, 1.0]))
    assert math.isclose(float(y[0]), 1.0 + 0.5 * a, rel_tol=1e-5)
    assert math.isclose(float(y[1]), 2.0 + a, rel_tol=1e-5)
    assert not y.flags.writeable
    ema.reset(np.array([True, False]))
    assert list(ema.initialised) == [False, True]
    scalar = Ema(tau_s=0.0)  # tau = 0 passes the input through; 0-d shape works
    scalar.update(3.0, 0.0)
    assert float(scalar.update(7.0, 0.1)) == 7.0


# ------------------------------------------------------------------------------------------------------------ One-Euro
@pytest.mark.parametrize("beta", [0.0, 0.02])
def test_one_euro_matches_reference_on_irregular_timestamps(beta):
    rng = np.random.default_rng(2)
    n = 300
    ts = np.cumsum(rng.uniform(0.02, 0.06, size=n))
    xs = 80.0 * np.sin(1.3 * ts) + 15.0 * np.sin(7.0 * ts) + rng.normal(0.0, 1.5, size=n)
    f = OneEuroFilter((), min_cutoff=0.9, beta=beta, d_cutoff=1.3)
    got = np.array([float(f.update(np.float32(x), float(t))) for x, t in zip(xs, ts, strict=True)])
    ref = one_euro_reference(xs.astype(np.float32), ts, 0.9, beta, 1.3)
    assert np.allclose(got, ref, atol=2e-3)


def test_one_euro_noise_reduction_matches_first_order_theory():
    # With beta = 0 the filter is a first-order low-pass; white noise variance shrinks by alpha / (2 - alpha).
    rng = np.random.default_rng(3)
    fc = 1.0
    f = OneEuroFilter((2000,), min_cutoff=fc, beta=0.0)
    ys = []
    for i in range(700):
        y = f.update(rng.normal(0.0, 2.0, size=2000).astype(np.float32), i * DT)
        if i >= 200:
            ys.append(y.copy())
    a = cutoff_alpha(DT, fc)
    measured = float(np.var(np.stack(ys)))
    assert math.isclose(measured, 4.0 * a / (2.0 - a), rel_tol=0.03)


def test_one_euro_fast_motion_has_little_lag():
    # A ramp at 2 body heights / s: the adaptive cut-off must keep the lag far below that of the rest cut-off.
    speed, scale = 2.0 * 700.0, 700.0
    adaptive = OneEuroFilter((), min_cutoff=1.0, beta=3.0)
    plain = OneEuroFilter((), min_cutoff=1.0, beta=0.0)
    for i in range(90):
        x = np.float32(speed * i * DT)
        ya = float(adaptive.update(x, i * DT, speed_scale=scale))
        yp = float(plain.update(x, i * DT, speed_scale=scale))
    lag_plain = speed * 89 * DT - yp
    lag_adaptive = speed * 89 * DT - ya
    assert math.isclose(lag_plain, speed / (2.0 * math.pi * 1.0), rel_tol=0.02)  # steady-state lag v * tau
    # the cut-off has risen to f_min + beta * (2 body heights / s) = 7 Hz, and the lag has shrunk accordingly
    assert math.isclose(lag_adaptive, speed / (2.0 * math.pi * 7.0), rel_tol=0.02)
    assert math.isclose(float(adaptive.velocity), speed, rel_tol=1e-3)  # the speed estimate is unbiased by lag


def test_one_euro_low_confidence_samples_do_not_drag():
    rng = np.random.default_rng(4)
    f = OneEuroFilter((6, 2), conf_lo=0.2, conf_hi=0.5, vector_speed=True)
    truth = rng.uniform(100.0, 900.0, size=(6, 2)).astype(np.float32)
    conf = np.ones(6, dtype=np.float32)
    t = 0.0
    for _ in range(30):
        t += DT
        f.update(truth, t, conf)
    before = f.value.copy()
    # Landmarks 0-2: garbage far away with confidence at or below the gate -> exactly no effect, however long.
    # Landmarks 3-5: one garbage frame with a mid-gate confidence -> dragged, but less than at full confidence.
    garbage = truth + 400.0
    full = OneEuroFilter((6, 2), conf_lo=0.2, conf_hi=0.5, vector_speed=True)
    full.update(truth, t, conf)
    conf_mixed = np.array([0.0, 0.1, 0.2, 0.35, 0.35, 0.35], dtype=np.float32)
    t += DT
    y = f.update(garbage, t, conf_mixed)
    y_full = full.update(garbage, t, conf)
    drag_mid = np.linalg.norm(y[3:] - truth[3:], axis=1)
    drag_full = np.linalg.norm(y_full[3:] - truth[3:], axis=1)
    assert np.all(drag_mid > 1.0) and np.all(drag_mid < 0.55 * drag_full)
    for _ in range(5):
        t += DT
        y = f.update(garbage + 100.0, t, conf_mixed)
    assert np.array_equal(y[:3], before[:3])
    assert np.array_equal(f.velocity[:3], np.zeros((3, 2), np.float32))
    assert np.allclose(f.age(t)[:3], 6 * DT, atol=1e-9)
    # After the garbage the gated landmarks continue from where they were, with no transient.
    t += DT
    y = f.update(truth, t, conf)
    assert np.allclose(y[:3], truth[:3], atol=1e-3) and np.allclose(f.velocity[:3], 0.0, atol=1e-3)


def test_one_euro_reacquisition_after_long_gap_has_no_jump_artefact():
    rng = np.random.default_rng(5)
    sigma = 1.0
    f = OneEuroFilter((1, 2), min_cutoff=1.0, beta=0.01, reset_gap_s=0.4, vector_speed=True)
    a = np.array([[100.0, 100.0]], dtype=np.float32)
    b = np.array([[420.0, 260.0]], dtype=np.float32)
    one, zero = np.ones(1, np.float32), np.zeros(1, np.float32)
    t, err_before = 0.0, []
    for i in range(90):
        t += DT
        y = f.update(a + rng.normal(0.0, sigma, size=(1, 2)).astype(np.float32), t, one)
        if i >= 30:
            err_before.append(y - a)
    for _ in range(30):  # one second without a usable sample (garbage coordinates, zero confidence)
        t += DT
        y = f.update(rng.uniform(0.0, 1000.0, size=(1, 2)).astype(np.float32), t, zero)
    assert np.allclose(y, f.value) and np.linalg.norm(y - a) < 3.0 * sigma  # held, not dragged
    t += DT
    first = b + rng.normal(0.0, sigma, size=(1, 2)).astype(np.float32)
    y = f.update(first, t, one)
    assert np.array_equal(y, first)  # no sweep from the stale position: the element restarts at the sample
    assert np.array_equal(f.velocity, np.zeros((1, 2), np.float32))  # ... and no derivative spike
    err_after = []
    for _ in range(60):
        t += DT
        y = f.update(b + rng.normal(0.0, sigma, size=(1, 2)).astype(np.float32), t, one)
        err_after.append(y - b)
        assert np.abs(f.velocity).max() < 60.0
    # Smoothing right after re-acquisition is as good as in steady state (a spike would let the noise through).
    assert np.std(np.stack(err_after)) < 1.5 * np.std(np.stack(err_before))

    # Contrast: a naive per-frame filter that merely skips the bad frames sees a huge derivative.
    xs = np.concatenate([np.full(60, 100.0), np.full(60, 420.0)])
    naive = one_euro_reference(xs, np.arange(120) * DT, 1.0, 0.01, 1.0)
    assert np.max(np.abs(np.diff(naive))) / DT > 1000.0


def test_one_euro_short_gap_uses_true_elapsed_time():
    # Constant velocity, three frames dropped: the derivative must stay near the true speed (no spike, no stall).
    speed = 300.0
    f = OneEuroFilter((), min_cutoff=1.0, beta=0.01, reset_gap_s=0.4)
    t = 0.0
    for _ in range(120):
        t += DT
        f.update(np.float32(speed * t), t, 1.0)
    v_before = float(f.velocity)
    lag_before = speed * t - float(f.value)
    for _ in range(3):
        t += DT
        f.update(np.float32(-5000.0), t, 0.0)
    assert float(f.age(t)) == pytest.approx(3 * DT, rel=1e-6)
    t += DT
    f.update(np.float32(speed * t), t, 1.0)
    assert math.isclose(v_before, speed, rel_tol=1e-3)
    assert math.isclose(float(f.velocity), speed, rel_tol=1e-3)  # difference over the true 4-frame interval
    assert speed * t - float(f.value) < 1.5 * lag_before  # the larger alpha of the longer step limits the extra lag
    for _ in range(60):
        t += DT
        f.update(np.float32(speed * t), t, 1.0)
    assert math.isclose(speed * t - float(f.value), lag_before, rel_tol=0.01)


def test_one_euro_vector_speed_is_isotropic():
    speed = 400.0

    def lag(direction, vector_speed):
        f = OneEuroFilter((1, 2), min_cutoff=1.0, beta=0.004, vector_speed=vector_speed)
        d = np.asarray(direction, dtype=np.float64) / np.linalg.norm(direction)
        for i in range(120):
            p = (speed * i * DT * d)[None].astype(np.float32)
            y = f.update(p, i * DT)
        return float(np.linalg.norm(p - y))

    assert math.isclose(lag((1.0, 0.0), True), lag((1.0, 1.0), True), rel_tol=1e-3)
    assert math.isclose(lag((1.0, 0.0), True), lag((0.3, -2.0), True), rel_tol=1e-3)
    assert abs(lag((1.0, 0.0), False) - lag((1.0, 1.0), False)) > 0.05 * lag((1.0, 0.0), False)


def test_one_euro_speed_scale_makes_tuning_resolution_independent():
    rng = np.random.default_rng(6)
    n = 120
    ts = np.arange(n) * DT
    xs = (300.0 * np.sin(2.0 * ts) + rng.normal(0.0, 1.0, size=n)).astype(np.float32)
    small = OneEuroFilter(())
    large = OneEuroFilter(())
    per_element = OneEuroFilter((2,))
    for x, t in zip(xs, ts, strict=True):
        ys = float(small.update(x, float(t), speed_scale=500.0))
        yl = float(large.update(np.float32(4.0 * x), float(t), speed_scale=2000.0))
        yp = per_element.update(np.array([x, 4.0 * x], np.float32), float(t), speed_scale=np.array([500.0, 2000.0]))
        assert math.isclose(yl, 4.0 * ys, rel_tol=1e-4, abs_tol=1e-2)
        assert np.allclose(yp, [ys, yl], rtol=1e-4, atol=1e-2)


def test_one_euro_shapes_validation_and_time_anomalies():
    f = OneEuroFilter((4, 2))
    x = np.arange(8, dtype=np.float32).reshape(4, 2)
    y = f.update(x, 1.0, np.array([1.0, 1.0, 0.0, 1.0], np.float32))
    assert y.shape == (4, 2) and not y.flags.writeable
    assert list(f.initialised[:, 0]) == [True, True, False, True]
    assert np.array_equal(y[2], x[2])  # never initialised: echoes the raw input
    with pytest.raises(ValueError):
        f.update(np.zeros((3, 2), np.float32), 1.1)
    with pytest.raises(ValueError):
        f.update(x, 1.1, np.ones(3, np.float32))
    with pytest.raises(ValueError):
        f.update(x, math.nan)
    # a duplicate or slightly earlier time stamp is ignored; a far backwards jump restarts the elements
    before = f.value.copy()
    f.update(x + 50.0, 1.0)
    f.update(x + 50.0, 0.9)
    assert np.array_equal(f.value[[0, 1, 3]], before[[0, 1, 3]])
    f.update(x + 50.0, -100.0)
    assert np.array_equal(f.value, x + 50.0) and np.all(f.last_time == -100.0)
    # NaN samples are missing data, never poison the state
    g = OneEuroFilter((2,))
    g.update(np.array([1.0, 2.0], np.float32), 0.0)
    g.update(np.array([np.nan, np.inf], np.float32), DT)
    assert np.array_equal(g.value, np.array([1.0, 2.0], np.float32))
    g.reset()
    assert not g.initialised.any()
    with pytest.raises(ValueError):
        OneEuroFilter((2,), min_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter((), vector_speed=True)


def test_filters_are_deterministic_and_allocation_light():
    rng = np.random.default_rng(7)
    n = 4096
    xy = rng.normal(0.0, 300.0, size=(n, 2)).astype(np.float32)
    conf = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    full_array = xy.nbytes  # one full-size float32 temporary

    def run(make):
        obj, step = make()
        return [step(obj, i).copy() for i in range(5)]

    def make_euro():
        return OneEuroFilter((n, 2), vector_speed=True), lambda f, i: f.update(xy + i, i * DT, conf, speed_scale=700.0)

    def make_kalman():
        def step(k, i):
            k.update(xy + i, i * DT, conf, scale=700.0)
            return k.predict(i * DT + 0.08)

        return KalmanPredictor((n, 2), vector_speed=True), step

    for make in (make_euro, make_kalman):
        a, b = run(make), run(make)
        assert all(np.array_equal(p, q) for p, q in zip(a, b, strict=True))

    clock = iter(range(10_000))
    euro = OneEuroFilter((n, 2), vector_speed=True)
    assert traced_peak(lambda: euro.update(xy, next(clock) * DT, conf, speed_scale=700.0), 40) < full_array // 4
    ema = Ema((n, 2), tau_s=0.2)
    assert traced_peak(lambda: ema.update(xy, next(clock) * DT, conf), 40) < full_array // 4
    kal = KalmanPredictor((n, 2))

    def kalman_step():
        t = next(clock) * DT
        kal.update(xy, t, conf, scale=700.0)
        kal.predict(t + 0.08)

    assert traced_peak(kalman_step, 40) < full_array // 4
    hyst = Hysteresis(0.7, 0.6, enter_dwell_s=0.1, shape=(n,))
    values = conf.astype(np.float64)
    assert traced_peak(lambda: hyst.update(values, next(clock) * DT), 40) < n // 4
    rmax = RobustMax(64, 0.0, 2.0, bins=128)
    samples = rng.uniform(0.2, 1.0, size=64)
    assert traced_peak(lambda: rmax.update(samples), 40) < 64 * 128 * 8 // 2  # no [channels, bins] temporaries


# --------------------------------------------------------------------------------------------------- Kalman predictor
def test_cv_steady_state_matches_riccati_solution():
    for dt, q, sigma in [(DT, 2.4, 0.004), (1.0 / 15.0, 50.0, 0.5), (0.02, 1e4, 2.0)]:
        r = sigma**2
        f_mat = np.array([[1.0, dt], [0.0, 1.0]])
        h_mat = np.array([[1.0, 0.0]])
        q_mat = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
        prior = solve_discrete_are(f_mat.T, h_mat.T, q_mat, np.array([[r]]))  # steady a-priori covariance
        gain = prior @ h_mat.T / (prior[0, 0] + r)
        post = prior - gain @ h_mat @ prior
        alpha, beta, p11, p12, p22 = cv_steady_state(dt, q, sigma)
        assert math.isclose(alpha, gain[0, 0], rel_tol=1e-8) and math.isclose(beta, gain[1, 0] * dt, rel_tol=1e-8)
        assert np.allclose([p11, p12, p22], [post[0, 0], post[0, 1], post[1, 1]], rtol=1e-7)
    with pytest.raises(ValueError):
        cv_steady_state(0.0, 1.0, 1.0)


def test_kalman_matches_textbook_matrix_filter():
    # Independent reference: the matrix form of the same model, one scalar track, irregular dt, varying R and weights.
    rng = np.random.default_rng(21)
    q, scale, lo, hi = 3.0, 40.0, 0.2, 0.6
    kp = KalmanPredictor((), accel_psd=q, meas_sigma=0.01, init_speed_sigma=2.0, conf_lo=lo, conf_hi=hi,
                         reset_gap_s=10.0)
    h_mat = np.array([[1.0, 0.0]])
    x = p_mat = None
    t = t_prev = 0.0
    for i in range(200):
        t += float(rng.uniform(0.01, 0.09))
        z = np.float32(30.0 * math.sin(0.7 * t) + rng.normal(0.0, 0.5))
        conf = float(rng.uniform(0.0, 1.0))
        sigma = float(rng.uniform(0.2, 1.5))
        w = min(max((conf - lo) / (hi - lo), 0.0), 1.0)
        kp.update(z, t, conf, sigma=sigma, scale=scale)
        if w <= 0.0:
            continue  # the reference skips the sample as well (its state stays at t_prev)
        r = sigma**2 / max(w, 1e-6)
        if x is None:
            x, p_mat = np.array([[float(z)], [0.0]]), np.diag([r, (2.0 * scale) ** 2])
        else:
            dt = t - t_prev
            f_mat = np.array([[1.0, dt], [0.0, 1.0]])
            q_mat = q * scale**2 * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
            x, p_mat = f_mat @ x, f_mat @ p_mat @ f_mat.T + q_mat
            gain = p_mat @ h_mat.T / (p_mat[0, 0] + r)
            x = x + gain * (float(z) - x[0, 0])
            p_mat = (np.eye(2) - gain @ h_mat) @ p_mat
        t_prev = t
        assert math.isclose(float(kp.value), x[0, 0], rel_tol=1e-5, abs_tol=1e-4), i
        assert math.isclose(float(kp.velocity), x[1, 0], rel_tol=1e-4, abs_tol=1e-3), i
        var_p, var_v = kp.variances  # (confidence weights pass through float32, hence the 1e-5)
        assert math.isclose(float(var_p), p_mat[0, 0], rel_tol=1e-5) and math.isclose(float(var_v), p_mat[1, 1], rel_tol=1e-5)
    assert math.isclose(float(kp.predict_sigma(t + 0.1)), math.sqrt(
        p_mat[0, 0] + 0.2 * p_mat[0, 1] + 0.01 * p_mat[1, 1] + q * scale**2 * 0.1**3 / 3.0), rel_tol=1e-5)


def test_kalman_reaches_the_steady_state_of_an_alpha_beta_filter():
    q, sigma, scale = 2.4, 0.004, 650.0
    kp = KalmanPredictor((3,), accel_psd=q, meas_sigma=sigma)
    for i in range(400):
        kp.update(np.zeros(3, np.float32), i * DT, scale=scale)
    _, _, p11, _, p22 = cv_steady_state(DT, q, sigma)
    var_p, var_v = kp.variances
    assert np.allclose(var_p, p11 * scale**2, rtol=1e-6) and np.allclose(var_v, p22 * scale**2, rtol=1e-6)
    assert np.allclose(kp.predict_sigma(399 * DT), math.sqrt(p11) * scale, rtol=1e-5)


def test_kalman_extrapolates_constant_velocity_exactly_with_irregular_timestamps():
    rng = np.random.default_rng(8)
    p0 = rng.normal(0.0, 300.0, size=(5, 2))
    vel = rng.normal(0.0, 400.0, size=(5, 2))
    kp = KalmanPredictor((5, 2), accel_psd=50.0, meas_sigma=0.5)
    t = 0.0
    for _ in range(150):
        t += float(rng.uniform(0.015, 0.07))
        kp.update((p0 + vel * t).astype(np.float32), t)
    assert np.allclose(kp.velocity, vel, rtol=1e-3, atol=0.05)
    for horizon in (0.0, 0.05, 0.1):
        assert np.allclose(kp.predict(t + horizon), p0 + vel * (t + horizon), atol=0.05)
    out = np.empty((5, 2), dtype=np.float32)
    assert kp.predict(t + 0.05, out=out) is out and np.allclose(out, p0 + vel * (t + 0.05), atol=0.05)
    # the horizon is clamped: asking far ahead stops at max_horizon_s
    assert np.allclose(kp.predict(t + 10.0), p0 + vel * (t + kp.max_horizon_s), atol=0.1)
    # asking for the past returns the filtered position (no backward extrapolation)
    assert np.allclose(kp.predict(t - 1.0), kp.value, atol=1e-4)


def test_kalman_prediction_compensates_latency_on_noisy_curved_motion():
    rng = np.random.default_rng(9)
    radius, omega, sigma, horizon = 150.0, 2.0, 1.0, 0.1  # 300 px/s on a circle, 100 ms look-ahead

    def pos(t):
        return np.array([radius * math.cos(omega * t), radius * math.sin(omega * t)])

    kp = KalmanPredictor((2,), accel_psd=3e5, meas_sigma=sigma, vector_speed=True)
    err_pred, err_hold = [], []
    for i in range(400):
        t = i * DT
        z = pos(t) + rng.normal(0.0, sigma, size=2)
        kp.update(z.astype(np.float32), t)
        if i > 60:
            truth = pos(t + horizon)
            err_pred.append(np.linalg.norm(kp.predict(t + horizon) - truth))
            err_hold.append(np.linalg.norm(z - truth))  # what is drawn without compensation
    rms_pred = math.sqrt(np.mean(np.square(err_pred)))
    rms_hold = math.sqrt(np.mean(np.square(err_hold)))
    assert rms_hold > 25.0 and rms_pred < 0.3 * rms_hold


def test_kalman_gating_uncertainty_growth_and_reacquisition():
    rng = np.random.default_rng(10)
    kp = KalmanPredictor((2, 2), accel_psd=1e4, meas_sigma=1.0, reset_gap_s=0.4, max_horizon_s=1.0)
    vel = np.array([[120.0, -60.0], [0.0, 0.0]])
    t = 0.0
    for _ in range(90):
        t += DT
        kp.update((vel * t + rng.normal(0.0, 1.0, size=(2, 2))).astype(np.float32), t, np.ones(2, np.float32))
    value, velocity, sig0 = kp.value.copy(), kp.velocity.copy(), kp.predict_sigma(t)
    t_seen = t
    for _ in range(6):  # element 0 loses confidence, garbage coordinates arrive
        t += DT
        kp.update(np.full((2, 2), 1e4, np.float32), t, np.array([0.0, 0.0], np.float32))
    assert np.array_equal(kp.value, value) and np.array_equal(kp.velocity, velocity)  # garbage ignored entirely
    assert np.all(kp.predict_sigma(t) > 2.0 * sig0)  # uncertainty grows while coasting
    assert np.allclose(kp.predict(t)[0], value[0] + velocity[0] * (t - t_seen), atol=1e-3)  # coasts on its velocity
    # short gap: the track continues without a reset and stays on the motion
    t += DT
    kp.update((vel * t).astype(np.float32), t, np.ones(2, np.float32))
    assert np.allclose(kp.velocity[0], vel[0], atol=15.0) and np.allclose(kp.value[0], vel[0] * t, atol=1.5)
    # long gap: re-initialised at the new sample with zero velocity, so the prediction cannot fling the point
    for _ in range(20):
        t += DT
        kp.update(np.zeros((2, 2), np.float32), t, np.zeros(2, np.float32))
    t += DT
    far = np.array([[900.0, 900.0], [-500.0, 300.0]], np.float32)
    kp.update(far, t, np.ones(2, np.float32))
    assert np.array_equal(kp.value, far) and np.array_equal(kp.velocity, np.zeros((2, 2), np.float32))
    assert np.array_equal(kp.predict(t + 0.2), far)
    kp.reset(np.array([True, False]))
    assert list(kp.initialised[:, 0]) == [False, True] and np.isinf(kp.predict_sigma(t)[0]).all()


def test_kalman_velocity_shrink_keeps_a_held_pose_still_but_follows_motion():
    rng = np.random.default_rng(11)
    horizon = 0.1
    plain = KalmanPredictor((300, 2), accel_psd=3e5, meas_sigma=1.0, vector_speed=True)
    shrunk = KalmanPredictor((300, 2), accel_psd=3e5, meas_sigma=1.0, vector_speed=True, velocity_shrink=2.0)
    p_plain, p_shrunk = [], []
    for i in range(80):
        z = rng.normal(0.0, 1.0, size=(300, 2)).astype(np.float32)  # a held pose: truth is 0
        for k, acc in ((plain, p_plain), (shrunk, p_shrunk)):
            k.update(z, i * DT)
            if i >= 30:
                acc.append(k.predict(i * DT + horizon).copy())
    jitter_plain, jitter_shrunk = float(np.std(np.stack(p_plain))), float(np.std(np.stack(p_shrunk)))
    assert jitter_plain > 2.0  # plain extrapolation amplifies the measurement noise of 1 px ...
    assert jitter_shrunk < 0.55 * jitter_plain  # ... the shrink removes most of that
    # A moving point is extrapolated by the documented factor g = |v|^2 / (|v|^2 + s^2 var(v)), which tends to 1.
    for speed_factor, min_gain in ((1.0, 0.85), (6.0, 0.995)):
        mover = KalmanPredictor((1, 2), accel_psd=3e5, meas_sigma=1.0, vector_speed=True, velocity_shrink=2.0)
        vel = speed_factor * np.array([[500.0, -300.0]])
        for i in range(80):
            mover.update((vel * i * DT).astype(np.float32), i * DT)
        var_v = mover.variances[1]
        gain = float(np.sum(vel**2) / (np.sum(vel**2) + 4.0 * np.sum(var_v)))
        assert min_gain < gain < 1.0
        moved = mover.predict(79 * DT + horizon) - mover.value
        assert np.allclose(moved, gain * vel * horizon, rtol=2e-3, atol=0.02)


def test_kalman_measurement_sigma_and_scale_semantics():
    # A landmark with a larger sigma is trusted less; scale rescales process and default measurement noise.
    kp = KalmanPredictor((2,), accel_psd=10.0, meas_sigma=1.0)
    kp.update(np.zeros(2, np.float32), 0.0, sigma=1.0)
    y = kp.update(np.full(2, 10.0, np.float32), DT, sigma=np.array([1.0, 10.0], np.float32))
    # prior variance 1 (+ tiny process noise): gain 1 / (1 + 1) against 1 / (1 + 100)
    assert float(y[0]) == pytest.approx(5.0, abs=0.02) and float(y[1]) == pytest.approx(10.0 / 101.0, abs=0.01)
    a = KalmanPredictor((), accel_psd=2.4, meas_sigma=0.004)
    b = KalmanPredictor((), accel_psd=2.4, meas_sigma=0.004)
    rng = np.random.default_rng(12)
    for i in range(60):
        x = float(rng.normal())
        ya = float(a.update(np.float32(x), i * DT, scale=1.0))
        yb = float(b.update(np.float32(300.0 * x), i * DT, scale=300.0))
        assert math.isclose(yb, 300.0 * ya, rel_tol=1e-4, abs_tol=1e-3)
    with pytest.raises(ValueError):
        KalmanPredictor((2,), accel_psd=-1.0)


# ------------------------------------------------------------------------------------------------------------ RobustMax
def brute_force_quantile(xs, ws, half_life, p):
    """Exponentially forgetting weighted quantile computed directly from the whole stream (lower empirical quantile)."""
    xs, ws = np.asarray(xs, float), np.asarray(ws, float)
    later = np.concatenate([np.cumsum(ws[::-1])[::-1][1:], [0.0]])  # weight accepted after each sample
    eff = ws * 2.0 ** (-later / half_life)
    order = np.argsort(xs)
    cum = np.cumsum(eff[order])
    return xs[order][np.searchsorted(cum, p * cum[-1])]


def test_robustmax_matches_brute_force_forgetting_quantile():
    rng = np.random.default_rng(13)
    n, half_life, bins = 700, 90.0, 128
    streams = np.stack(
        [
            rng.uniform(0.2, 1.4, size=n),
            0.2 + 1.2 * rng.beta(5.0, 1.5, size=n),
            np.where(rng.uniform(size=n) < 0.3, rng.normal(1.2, 0.03, size=n), rng.normal(0.5, 0.1, size=n)),
            np.abs(np.cos(np.linspace(0.0, 25.0, n))) * 1.1 + rng.normal(0.0, 0.01, size=n),
        ],
        axis=1,
    )
    weights = rng.uniform(0.2, 1.0, size=streams.shape)
    for p in (0.9, 0.95, 0.5):
        est = RobustMax(4, 0.0, 1.6, quantile=p, half_life=half_life, bins=bins, gate_rel=None)
        for x, w in zip(streams, weights, strict=True):
            out = est.update(x, w)
        truth = [brute_force_quantile(streams[:, c], weights[:, c], half_life, p) for c in range(4)]
        assert np.allclose(out, truth, atol=1.5 * 1.6 / bins)
        assert np.allclose(est.quantile(p), out, atol=1e-6)
    total = [np.sum(weights[:, c] * 2.0 ** (-(weights[:, c].sum() - np.cumsum(weights[:, c])) / half_life)) for c in range(4)]
    assert np.allclose(est.effective_count, total, rtol=1e-9)
    assert np.allclose(est.count, weights.sum(axis=0), rtol=1e-12)


def test_robustmax_is_exact_for_a_constant_stream():
    est = RobustMax(3, 0.0, np.array([1.0, 2.0, 4.0]), bins=32)  # values chosen away from bin centres and edges
    values = np.array([0.4137, 1.7311, 0.0611])
    for _ in range(40):
        out = est.update(values)
    assert np.allclose(out, values, atol=1e-6)
    assert np.allclose(est.quantile(0.2), values, atol=1e-6)


def test_robustmax_recovers_a_segment_length_from_foreshortened_projections():
    rng = np.random.default_rng(14)
    length = np.array([0.42, 0.25, 0.31])
    est = RobustMax(3, 0.4 * length, 1.8 * length, quantile=0.9, half_life=300.0)
    for i in range(900):
        tilt = np.radians(70.0) * np.sin(2.0 * np.pi * i / np.array([200.0, 260.0, 150.0]))  # out-of-plane swing
        proj = length * np.abs(np.cos(tilt)) * (1.0 + rng.normal(0.0, 0.01, size=3))
        out = est.update(proj)
    # The 90th percentile of |cos| for this swing is 0.982: the estimate sits just below the true length and,
    # unlike a plain maximum, does not ride on the noise.
    assert np.all(out > 0.965 * length) and np.all(out < 1.005 * length)
    top = RobustMax(3, 0.4 * length, 1.8 * length, quantile=0.97, half_life=300.0)
    for i in range(900):
        tilt = np.radians(70.0) * np.sin(2.0 * np.pi * i / np.array([200.0, 260.0, 150.0]))
        top.update(length * np.abs(np.cos(tilt)))
    assert np.allclose(top.estimate, length, rtol=0.005)


def test_robustmax_rejects_gross_outliers_but_follows_a_persistent_change():
    rng = np.random.default_rng(15)
    n = 1500
    clean = 1.0 - 0.1 * rng.uniform(size=n)  # true 90th percentile: 0.99
    is_outlier = rng.uniform(size=n) < 0.12
    is_outlier[:30] = False
    dirty = np.where(is_outlier, 2.0 + rng.uniform(size=n), clean)
    gated = RobustMax(1, 0.0, 4.0, half_life=200.0, bins=256)
    ungated = RobustMax(1, 0.0, 4.0, half_life=200.0, bins=256, gate_rel=None)
    flagged = np.zeros(n, dtype=bool)
    for i in range(n):
        gated.update(dirty[i])
        ungated.update(dirty[i])
        flagged[i] = bool(gated.rejected[0])
    assert np.array_equal(flagged, is_outlier)  # exactly the outliers were rejected
    assert abs(float(gated.estimate[0]) - 0.99) < 0.01
    assert float(ungated.estimate[0]) > 1.5  # 12 % contamination breaks an ungated 90th percentile
    # A persistent change is not an outlier: after `gate_patience` rejections the new level is let in.
    est = RobustMax(1, 0.0, 4.0, half_life=100.0, gate_patience=8)
    for _ in range(300):
        est.update(1.0)
    history = [float(est.update(1.5)[0]) for _ in range(40)]
    assert history[7] == pytest.approx(1.0, abs=1e-6) and history[-1] == pytest.approx(1.5, abs=1e-6)
    assert int(np.argmax(np.array(history) > 1.25)) <= 8 + 17


def test_robustmax_forgetting_dynamics_follow_the_weight_shares():
    half_life = 100.0
    est = RobustMax(1, 0.0, 4.0, quantile=0.9, half_life=half_life, gate_rel=None)
    for _ in range(3000):
        est.update(1.0)
    # Step up: the new level needs a weight share of 1 - p = 0.1, i.e. log2(1 / 0.9) half-lives = 15.2 samples.
    up = [float(est.update(1.5)[0]) for _ in range(20)]
    assert up[14] == pytest.approx(1.0, abs=1e-6) and up[15] == pytest.approx(1.5, abs=1e-6)
    for _ in range(3000):
        est.update(1.5)
    # Step down: the old level must decay to a share below 0.1, i.e. log2(10) half-lives = 332.2 samples.
    down = [float(est.update(1.0)[0]) for _ in range(340)]
    assert down[331] == pytest.approx(1.5, abs=1e-6) and down[332] == pytest.approx(1.0, abs=1e-6)


def test_robustmax_prior_shrinkage_confidence_and_missing_samples():
    est = RobustMax(3, 0.0, 1.0, prior=np.array([0.3, 0.3, 0.3]), prior_weight=20.0)
    assert np.allclose(est.estimate, 0.3) and np.all(est.confidence == 0.0)
    for n in range(1, 61):
        # channel 0: full-weight samples, channel 1: no sample (weight 0), channel 2: no sample (NaN)
        out = est.update(np.array([0.4, 0.9, np.nan]), np.array([1.0, 0.0, 1.0]))
        assert math.isclose(float(out[0]), (n * 0.4 + 20.0 * 0.3) / (n + 20.0), rel_tol=1e-6)
    assert np.allclose(out[1:], 0.3) and np.allclose(est.count, [60.0, 0.0, 0.0])
    assert float(est.confidence[0]) == pytest.approx(60.0 / 80.0) and float(est.confidence[1]) == 0.0
    no_prior = RobustMax(2, 0.0, 1.0)
    assert np.isnan(no_prior.estimate).all()
    no_prior.update(np.array([0.5, np.nan]))
    assert float(no_prior.estimate[0]) == pytest.approx(0.5) and np.isnan(no_prior.estimate[1])
    est.reset(np.array([True, False, False]))
    assert np.allclose(est.estimate, 0.3) and est.count[0] == 0.0
    # out-of-range samples saturate at the range limits instead of being lost
    sat = RobustMax(1, 0.2, 0.8, gate_rel=None)
    for _ in range(5):
        sat.update(5.0)
    assert float(sat.estimate[0]) == pytest.approx(0.8)
    for bad in ({"quantile": 1.0}, {"half_life": 0.0}, {"prior_weight": 1.0}, {"bins": 2}):
        with pytest.raises(ValueError):
            RobustMax(1, 0.0, 1.0, **bad)
    with pytest.raises(ValueError):
        RobustMax(1, 1.0, 1.0)


def test_robustmax_low_sample_discount_protects_against_long_foreshortened_holds():
    length = 0.45

    def run(**kwargs):
        est = RobustMax(1, 0.1, 0.9, quantile=0.9, half_life=300.0, **kwargs)
        for _ in range(60):  # two seconds of in-plane presentation
            est.update(length)
        for _ in range(600):  # twenty seconds folded forward: the segment points at the camera
            est.update(0.3 * length)
        return float(est.estimate[0])

    assert run() == pytest.approx(0.3 * length, rel=1e-3)  # plain forgetting quantile erodes (documented)
    assert run(low_ratio=0.7, low_weight=0.05) == pytest.approx(length, rel=1e-3)


# --------------------------------------------------------------------------------------------- hysteresis and debounce
def test_hysteresis_thresholds_and_dead_band():
    h = Hysteresis(0.7, 0.6)
    seq = [0.5, 0.65, 0.7, 0.65, 0.61, 0.6, 0.59, 0.65, 0.69, 0.7]
    out = [bool(h.update(v, i * 0.1)) for i, v in enumerate(seq)]
    assert out == [False, False, True, True, True, True, False, False, False, True]
    assert bool(h.rose) and not bool(h.fell)
    assert not h.update(math.nan, 2.0).flags.writeable and bool(h.state)  # NaN: no information, state held


def test_hysteresis_dwell_times_use_real_timestamps():
    h = Hysteresis(0.7, 0.6, enter_dwell_s=0.2, exit_dwell_s=0.4)
    # enter: the value must stay at or above 0.7 for 0.2 s (irregular frame times)
    for t, v, expect in [(0.00, 0.9, False), (0.07, 0.9, False), (0.13, 0.65, False), (0.20, 0.9, False),
                         (0.31, 0.9, False), (0.40, 0.9, True)]:
        assert bool(h.update(v, t)) is expect, t
    assert float(h.time_in_state(0.55)) == pytest.approx(0.15)
    # exit: a dip shorter than 0.4 s is forgiven, a longer one is not
    for t, v, expect in [(1.00, 0.3, True), (1.30, 0.3, True), (1.35, 0.65, True), (1.40, 0.3, True),
                         (1.70, 0.3, True), (1.80, 0.3, False)]:
        assert bool(h.update(v, t)) is expect, t
    assert bool(h.fell)
    # a dwell of exactly n frame intervals is honoured despite floating-point time stamps
    g = Hysteresis(0.5, 0.5, enter_dwell_s=0.2)
    states = [bool(g.update(1.0, i * 0.1)) for i in range(4)]
    assert states == [False, False, True, True]


def test_hysteresis_low_active_and_vectorised():
    # "grounded" when the foot height is at most 3 cm, "lifted" again above 6 cm
    h = Hysteresis(0.03, 0.06, shape=(3,), initial=False)
    assert list(h.update(np.array([0.02, 0.05, 0.10]), 0.0)) == [True, False, False]
    assert list(h.rose) == [True, False, False]
    assert list(h.update(np.array([0.05, 0.02, 0.05]), 0.1)) == [True, True, False]
    assert list(h.update(np.array([0.07, 0.06, 0.01]), 0.2)) == [False, True, True]
    assert list(h.fell) == [True, False, False] and list(h.rose) == [False, False, True]
    assert np.allclose(h.time_in_state(0.5), [0.3, 0.4, 0.3])
    h.reset(True)
    assert h.state.all() and np.isinf(h.time_in_state(1.0)).all()
    with pytest.raises(ValueError):
        h.update(np.zeros(2), 0.3)
    with pytest.raises(ValueError):
        Hysteresis(1.0, 0.0, enter_dwell_s=-1.0)


def test_debounced_bool_filters_glitches_in_both_directions():
    d = DebouncedBool(on_delay_s=0.2, off_delay_s=0.3, shape=(2,))
    raw0 = [0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0]  # a one-frame glitch each way
    raw1 = [1] * 15
    out = [d.update(np.array([bool(a), bool(b)]), i * 0.1).copy() for i, (a, b) in enumerate(zip(raw0, raw1, strict=True))]
    out0 = [bool(o[0]) for o in out]
    #        t: 0     0.1    0.2    0.3    0.4    0.5   0.6   0.7   0.8   0.9   1.0   1.1   1.2   1.3    1.4
    assert out0 == [False, False, False, False, False, True, True, True, True, True, True, True, True, False, False]
    assert [bool(o[1]) for o in out] == [False, False] + [True] * 13
    scalar = DebouncedBool(0.0, 0.0)
    assert bool(scalar.update(True, 0.0)) and not bool(scalar.update(False, 0.01))
