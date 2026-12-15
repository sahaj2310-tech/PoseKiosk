"""Temporal filters for landmark streams, scalar signals and decisions.

Everything here is a small, deterministic, allocation-light state machine: state and scratch buffers are allocated once
in the constructor and updated in place, so the classes can sit in the per-frame path of the engine. Arrays returned by
``update`` / ``value`` are **read-only views of internal state** - copy them if they must outlive the next update.
Time stamps are real times in seconds (for an :class:`posekiosk.core.types.Observation` use ``obs.t_capture_ns * 1e-9``);
no class assumes a fixed frame rate.

Maths in brief
==============

**Low-pass with real time stamps.** A first-order low-pass with time constant ``tau`` sampled after ``dt`` seconds is
``y += alpha (x - y)``. Two discretisations are provided: the exact one, ``alpha = 1 - exp(-dt / tau)``
(:func:`ema_alpha`), and the backward-Euler form used by the One-Euro filter, ``alpha = dt / (dt + tau)`` with
``tau = 1 / (2 pi f_c)`` (:func:`cutoff_alpha`). Both tend to ``dt / tau`` for ``dt << tau`` and to 1 for ``dt >> tau``,
so irregular frame intervals and gaps are handled without special cases.

**One-Euro filter** (Casiez, Roussel, Vogel, CHI 2012). For every element::

    dx_raw  = (x - x_prev) / dt                      finite difference of consecutive accepted raw samples
    dx_hat += alpha(dt, f_d) * (dx_raw - dx_hat)     low-passed derivative
    f_c     = f_min + beta * |dx_hat| / speed_scale  speed-adaptive cut-off
    x_hat  += alpha(dt, f_c) * (x - x_hat)

Slow motion is smoothed hard (cut-off ``f_min``), fast motion is passed with little lag (cut-off grows with speed).
The derivative is taken between raw samples, as in the authors' reference implementation, so ``dx_hat`` is an
unbiased speed estimate (differencing against the filtered value, as in the paper's listing, inflates it by the
filter lag). Extensions made here:

* *per-element time.* Every element carries the time stamp of its last accepted sample; ``dt`` is that element's own
  elapsed time. A landmark that was not usable for a few frames therefore gets a correct finite-difference derivative
  (no velocity spike) and a correspondingly larger ``alpha`` when it comes back.
* *confidence gating.* A confidence ``c`` is mapped to a weight ``w = clip((c - c_lo) / (c_hi - c_lo), 0, 1)``.
  The position smoothing factor is multiplied by ``w`` and the derivative smoothing factor by the smaller weight of
  the two samples that form the difference. With ``w = 0`` the sample is ignored completely (estimate, derivative
  and time stamp untouched): low-confidence samples cannot drag the estimate.
* *re-acquisition.* If an element has had no usable sample for longer than ``reset_gap_s`` its stale value says
  nothing about the present, so the element is re-initialised at the new sample with zero derivative. This avoids
  both artefacts of a naive filter: the slow sweep from the stale position and the derivative spike that would open
  the cut-off (and fling a predictor) for the following frames.
* *isotropic speed.* For arrays of points the cut-off can be driven by the Euclidean norm of the derivative over the
  last axis, so smoothing does not depend on the direction of motion relative to the image axes.
* ``speed_scale`` (for example the person's height in pixels) makes ``beta`` independent of image resolution and
  subject distance.

**Constant-velocity Kalman predictor.** Independent state ``(p, v)`` per element, continuous white-noise-acceleration
model with power spectral density ``q`` (units^2 / s^3)::

    predict:  p <- p + v dt                              P11 <- P11 + 2 dt P12 + dt^2 P22 + q dt^3 / 3
                                                         P12 <- P12 + dt P22 + q dt^2 / 2
                                                         P22 <- P22 + q dt
    update:   S = P11 + r / w,  K1 = P11 / S,  K2 = P12 / S,  y = z - p
              p <- p + K1 y,  v <- v + K2 y
              P11 <- (1 - K1) P11,  P12 <- (1 - K1) P12,  P22 <- P22 - K2 P12

``r`` is the measurement variance and ``w`` the confidence weight (a low confidence inflates ``r``). Because the
process noise is integrated over the true ``dt`` the filter is consistent under irregular sampling, and uncertainty
grows by itself while an element is not observed. In steady state at a fixed rate this is exactly an alpha-beta filter
with ``alpha = K1`` and ``beta = K2 dt`` (:func:`cv_steady_state`). Extrapolation for latency compensation is
``p(t) = p + g v (t - t_p)`` with the horizon clamped to ``max_horizon_s``; ``g = |v|^2 / (|v|^2 + s^2 P22)`` is an
optional significance shrink (``s = velocity_shrink``) that suppresses the extrapolation of velocity that is
indistinguishable from noise, so a held pose is not made jittery by the prediction.

**RobustMax** estimates a high quantile of a stream per channel. It keeps an exponentially forgetting histogram
``h[c, k]`` over a fixed value range. A sample of weight ``w`` first decays the channel by ``2 ** (-w / half_life)``
and then adds ``w`` to its bin (forgetting is driven by accepted evidence, not by wall-clock time, so an unobserved
channel keeps its estimate). The ``p``-quantile is read from the cumulative histogram; inside the bin that contains
it the mass is modelled as uniform with the bin's own first two moments, which makes the read-out exact for a constant
stream and accurate to a small fraction of the bin width otherwise. A quantile is inherently insensitive to the
*magnitude* of outliers; the explicit gate additionally removes their *count*: once a channel is established, samples
above ``estimate * (1 + gate_rel) + gate_abs`` are rejected, unless they persist for more than ``gate_patience``
consecutive samples (then the stream has really changed and they are let in). Dynamics for quantile ``p``: after a
step up the estimate follows as soon as the new level holds a share ``1 - p`` of the weight (about
``-log2(p)`` half-lives, 0.15 for ``p = 0.9``); after a step down it only follows once the old level has decayed to a
share below ``1 - p`` (about ``-log2(1 - p)`` half-lives, 3.3 for ``p = 0.9``). This fast-up / slow-down asymmetry is
what a length estimate from projections needs (a projection can only be shorter than the true length). Samples far
below the estimate can be discounted further (``low_ratio`` / ``low_weight``) because they say nothing about the
maximum.

**Hysteresis / debounce.** A two-state switch that turns on when the input has satisfied the enter condition
continuously for ``enter_dwell_s`` and turns off when it has satisfied the exit condition continuously for
``exit_dwell_s``; between the two thresholds nothing changes and pending transitions are cancelled.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np

_LOG = logging.getLogger(__name__)

_TWO_PI = 2.0 * math.pi
_LN2 = math.log(2.0)


# --------------------------------------------------------------------------------------------------------------------
# Smoothing factors
# --------------------------------------------------------------------------------------------------------------------
def ema_alpha(dt: float | np.ndarray, tau: float | np.ndarray) -> float | np.ndarray:
    """Smoothing factor ``1 - exp(-dt / tau)`` of a first-order low-pass with time constant ``tau`` (seconds).

    Exact for a piecewise-constant input, hence valid for any ``dt``. ``tau <= 0`` gives 1 (no smoothing).
    """
    if isinstance(dt, (int, float)) and isinstance(tau, (int, float)):
        if tau <= 0.0:
            return 1.0
        return -math.expm1(-max(float(dt), 0.0) / float(tau))
    dt_a = np.maximum(np.asarray(dt, dtype=np.float64), 0.0)
    tau_a = np.asarray(tau, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = -np.expm1(-dt_a / tau_a)
    return np.where(tau_a > 0.0, a, 1.0)


def cutoff_alpha(dt: float | np.ndarray, cutoff_hz: float | np.ndarray) -> float | np.ndarray:
    """Smoothing factor ``dt / (dt + 1 / (2 pi f_c))`` of the One-Euro low-pass with cut-off ``cutoff_hz``."""
    if isinstance(dt, (int, float)) and isinstance(cutoff_hz, (int, float)):
        x = _TWO_PI * max(float(cutoff_hz), 0.0) * max(float(dt), 0.0)
        return x / (x + 1.0)
    x = _TWO_PI * np.maximum(np.asarray(cutoff_hz, dtype=np.float64), 0.0) * np.maximum(np.asarray(dt, np.float64), 0.0)
    return x / (x + 1.0)


def half_life_alpha(dt: float | np.ndarray, half_life: float | np.ndarray) -> float | np.ndarray:
    """Smoothing factor ``1 - 2 ** (-dt / half_life)``: after ``half_life`` the old value weighs one half."""
    if isinstance(dt, (int, float)) and isinstance(half_life, (int, float)):
        return ema_alpha(dt, float(half_life) / _LN2)
    return ema_alpha(dt, np.asarray(half_life, dtype=np.float64) / _LN2)


def ema_update(state: np.ndarray, x: np.ndarray | float, alpha: np.ndarray | float) -> np.ndarray:
    """In-place exponential moving average step ``state += alpha * (x - state)``; returns ``state``.

    Convenience for one-off use (it allocates the innovation as a temporary); the filter classes below are
    allocation-free.
    """
    step = np.subtract(x, state)
    np.multiply(step, alpha, out=step, casting="unsafe")
    np.add(state, step, out=state, casting="unsafe")
    return state


def _as_shape(shape: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def _readonly(a: np.ndarray) -> np.ndarray:
    v = a.view()
    v.flags.writeable = False
    return v


# --------------------------------------------------------------------------------------------------------------------
# Shared plumbing: per-element time stamps, validity and re-acquisition masks
# --------------------------------------------------------------------------------------------------------------------
class _TimedArrayFilter:
    """Base of the array filters: every element has its own time stamp, weight and (re)initialisation logic."""

    def __init__(self, shape: int | Sequence[int], reset_gap_s: float, min_dt_s: float) -> None:
        self.shape: tuple[int, ...] = _as_shape(shape)
        if reset_gap_s <= 0.0:
            raise ValueError("reset_gap_s must be positive (use math.inf to disable re-initialisation)")
        self.reset_gap_s = float(reset_gap_s)
        self.min_dt_s = float(min_dt_s)
        s = self.shape
        self._t = np.full(s, -np.inf, dtype=np.float64)  # time of the last accepted sample per element
        self._init = np.zeros(s, dtype=bool)
        self._w = np.ones(s, dtype=np.float32)  # weight of the current sample
        self._xs = np.zeros(s, dtype=np.float32)  # sanitised current sample
        self._dt64 = np.zeros(s, dtype=np.float64)
        self._abs64 = np.zeros(s, dtype=np.float64)
        self._dt = np.ones(s, dtype=np.float32)  # elapsed time per element (1 where no regular update happens)
        self._valid = np.zeros(s, dtype=bool)
        self._fresh = np.zeros(s, dtype=bool)  # (re)initialise from this sample
        self._upd = np.zeros(s, dtype=bool)  # regular recursive update
        self._tb = np.zeros(s, dtype=bool)
        self._t_last = -math.inf  # time of the most recent update call
        # Scratch for weights given for the leading dimensions only: shape -> (float32, bool, broadcastable view).
        self._wbufs: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # ------------------------------------------------------------------ helpers
    def _expand(self, a: np.ndarray | float) -> np.ndarray:
        """Align an array given for the leading dimensions (e.g. ``conf[L]`` for values ``[L, 2]``) for broadcasting."""
        arr = np.asarray(a, dtype=np.float32)
        if arr.ndim == 0 or arr.shape == self.shape:
            return arr
        if arr.shape != self.shape[: arr.ndim]:
            raise ValueError(f"per-element array of shape {arr.shape} does not match the leading dims of {self.shape}")
        return arr.reshape(arr.shape + (1,) * (len(self.shape) - arr.ndim))

    def _weight_scratch(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Scratch buffers of the shape of ``arr`` (a per-element array given for the leading dimensions)."""
        bufs = self._wbufs.get(arr.shape)
        if bufs is None:
            if arr.shape != self.shape[: arr.ndim]:
                raise ValueError(
                    f"per-element array of shape {arr.shape} does not match the leading dims of {self.shape}"
                )
            fbuf = np.zeros(arr.shape, dtype=np.float32)
            view = fbuf.reshape(arr.shape + (1,) * (len(self.shape) - arr.ndim))
            bufs = (fbuf, np.zeros(arr.shape, dtype=bool), view)
            self._wbufs[arr.shape] = bufs
        return bufs

    def _set_weight(self, weight: np.ndarray | float | None) -> None:
        """Write explicit weights in ``[0, 1]`` (``None`` = 1) to ``self._w``."""
        if weight is None:
            self._w.fill(1.0)
            return
        arr = np.asarray(weight, dtype=np.float32)
        if arr.ndim == 0:
            self._w.fill(min(max(float(arr), 0.0), 1.0))
            return
        # Computed at the array's own shape and then copied: broadcasting inside a ufunc would allocate a buffer.
        fbuf, _, view = self._weight_scratch(arr)
        np.clip(arr, 0.0, 1.0, out=fbuf)
        np.copyto(self._w, view)

    def _set_conf_weight(self, conf: np.ndarray | float | None, lo: float, hi: float) -> None:
        """Map confidences to weights with the linear gate ``lo .. hi`` and write them to ``self._w``."""
        if conf is None:
            self._w.fill(1.0)
            return
        arr = np.asarray(conf, dtype=np.float32)
        if arr.ndim == 0:
            c = float(arr)
            self._w.fill(min(max((c - lo) / (hi - lo), 0.0), 1.0) if hi > lo else float(c >= lo))
            return
        fbuf, bbuf, view = self._weight_scratch(arr)
        if hi > lo:
            np.subtract(arr, lo, out=fbuf)
            np.multiply(fbuf, 1.0 / (hi - lo), out=fbuf)
            np.clip(fbuf, 0.0, 1.0, out=fbuf)
        else:
            np.greater_equal(arr, lo, out=bbuf)
            np.copyto(fbuf, bbuf)
        np.copyto(self._w, view)

    def _begin(self, x: np.ndarray, t_s: float) -> np.ndarray:
        """Classify the elements of sample ``x`` taken at ``t_s``. ``self._w`` must already hold the weights.

        Fills ``_xs`` (sample with non-finite entries replaced by 0), ``_fresh``, ``_upd`` and ``_dt``; returns ``_xs``.
        """
        t = float(t_s)
        if not math.isfinite(t):
            raise ValueError("time stamp must be finite")
        x = np.asarray(x)
        if x.shape != self.shape:
            raise ValueError(f"expected an array of shape {self.shape}, got {x.shape}")
        self._t_last = t
        valid, fresh, upd, tb, dt64 = self._valid, self._fresh, self._upd, self._tb, self._dt64
        np.isfinite(x, out=valid)
        np.copyto(self._xs, x, casting="unsafe")
        np.logical_not(valid, out=tb)
        np.copyto(self._xs, 0.0, where=tb)
        np.greater(self._w, 0.0, out=tb)  # NaN weights compare False and are thereby ignored
        np.logical_and(valid, tb, out=valid)
        np.subtract(t, self._t, out=dt64)  # +inf for elements that never had a sample
        # Re-initialise: never initialised, or silent for longer than the gap, or the clock jumped far backwards.
        np.abs(dt64, out=self._abs64)
        np.greater(self._abs64, self.reset_gap_s, out=fresh)
        np.logical_not(self._init, out=tb)
        np.logical_or(fresh, tb, out=fresh)
        np.logical_and(fresh, valid, out=fresh)
        # Regular update: initialised, time moved forward, within the gap.
        np.greater(dt64, self.min_dt_s, out=upd)
        np.logical_and(upd, valid, out=upd)
        np.logical_not(fresh, out=tb)
        np.logical_and(upd, tb, out=upd)
        self._dt.fill(1.0)
        np.copyto(self._dt, dt64, where=upd, casting="unsafe")
        return self._xs

    # ------------------------------------------------------------------ public state
    @property
    def initialised(self) -> np.ndarray:
        """bool[shape]: elements that have received at least one usable sample (read-only view)."""
        return _readonly(self._init)

    @property
    def last_time(self) -> np.ndarray:
        """float64[shape]: time stamp of the last accepted sample per element (``-inf`` if none; read-only view)."""
        return _readonly(self._t)

    def age(self, t_s: float) -> np.ndarray:
        """Seconds since the last accepted sample of every element at time ``t_s`` (``inf`` if none). New array."""
        return np.subtract(float(t_s), self._t)


# --------------------------------------------------------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------------------------------------------------------
class Ema(_TimedArrayFilter):
    """Exponential moving average of an array with real time stamps and optional per-element weights.

    ``value += w * (1 - exp(-dt / tau_s)) * (x - value)`` with ``dt`` the element's own time since its last accepted
    sample. The first usable sample initialises an element; weights of 0 and non-finite samples are ignored.
    Elements without any usable sample so far echo the (finite) raw input.
    """

    def __init__(
        self,
        shape: int | Sequence[int] = (),
        tau_s: float = 0.25,
        *,
        reset_gap_s: float = math.inf,
        min_dt_s: float = 1e-6,
    ) -> None:
        super().__init__(shape, reset_gap_s, min_dt_s)
        if tau_s < 0.0:
            raise ValueError("tau_s must be >= 0")
        self.tau_s = float(tau_s)
        self._x = np.zeros(self.shape, dtype=np.float32)
        self._a = np.zeros(self.shape, dtype=np.float32)
        self._e = np.zeros(self.shape, dtype=np.float32)
        self._x_view = _readonly(self._x)

    def update(self, x: np.ndarray | float, t_s: float, weight: np.ndarray | float | None = None) -> np.ndarray:
        """Feed sample ``x`` (shape ``shape``) taken at ``t_s`` seconds; returns the filtered array (read-only view).

        ``weight`` in ``[0, 1]`` scales the smoothing factor; it may be given for the leading dimensions only.
        """
        self._set_weight(weight)
        xs = self._begin(np.asarray(x), t_s)
        fresh, upd, tb = self._fresh, self._upd, self._tb
        np.logical_not(self._init, out=tb)
        np.copyto(self._x, xs, where=tb)  # echo until the first usable sample
        np.copyto(self._x, xs, where=fresh)
        np.copyto(self._t, self._t_last, where=fresh)
        np.logical_or(self._init, fresh, out=self._init)
        if upd.any():
            a, e = self._a, self._e
            if self.tau_s > 0.0:
                np.multiply(self._dt, -1.0 / self.tau_s, out=a)
                np.expm1(a, out=a)
                np.negative(a, out=a)
            else:
                a.fill(1.0)
            np.multiply(a, self._w, out=a)
            np.subtract(xs, self._x, out=e)
            np.multiply(e, a, out=e)
            np.add(self._x, e, out=self._x, where=upd)
            np.copyto(self._t, self._t_last, where=upd)
        return self._x_view

    @property
    def value(self) -> np.ndarray:
        """Current filtered value (read-only view of internal state)."""
        return self._x_view

    def reset(self, mask: np.ndarray | None = None) -> None:
        """Forget all elements, or those selected by the boolean ``mask`` (given for the leading dimensions)."""
        m = slice(None) if mask is None else np.broadcast_to(self._expand(mask) > 0, self.shape)
        self._init[m] = False
        self._t[m] = -np.inf
        self._x[m] = 0.0


# --------------------------------------------------------------------------------------------------------------------
# One-Euro filter
# --------------------------------------------------------------------------------------------------------------------
class OneEuroFilter(_TimedArrayFilter):
    """Speed-adaptive low-pass (One-Euro) over an array of values with confidence gating and real time stamps.

    Typical use for landmarks::

        f = OneEuroFilter((NUM_LANDMARKS, 2), vector_speed=True)
        xy_smooth = f.update(obs.xy, obs.t_capture_ns * 1e-9, obs.conf, speed_scale=person_height_px)

    Parameters
    ----------
    shape:
        Shape of the filtered array, e.g. ``(L, 2)``.
    min_cutoff:
        Cut-off frequency at rest in Hz (lower = smoother, more lag for slow motion).
    beta:
        Cut-off slope in Hz per (unit / second) of filtered speed, after division by ``speed_scale``. The default
        assumes speeds expressed in body heights per second, i.e. ``speed_scale`` = person height in the units of
        ``x``. With raw pixels and ``speed_scale = 1`` use a much smaller value (around 0.005 - 0.02).
    d_cutoff:
        Cut-off of the derivative low-pass in Hz.
    conf_lo, conf_hi:
        Confidence gate: weight 0 at or below ``conf_lo``, 1 at or above ``conf_hi``, linear in between
        (``conf_hi == conf_lo`` gives a hard gate at ``conf >= conf_lo``). Samples with weight 0 are ignored for
        that element.
    reset_gap_s:
        An element that had no usable sample for longer than this is re-initialised at the next usable sample
        (value = sample, derivative = 0) instead of being filtered from its stale value.
    vector_speed:
        If true the cut-off of all components along the last axis is driven by the Euclidean norm of their filtered
        derivative (isotropic smoothing of points); if false every scalar is filtered independently.
    min_dt_s:
        Samples whose time stamp is not at least this much later than the element's last accepted sample are ignored.

    Elements that never received a usable sample echo the (finite) raw input; check :attr:`initialised`.
    """

    def __init__(
        self,
        shape: int | Sequence[int],
        *,
        min_cutoff: float = 1.2,
        beta: float = 3.0,
        d_cutoff: float = 1.0,
        conf_lo: float = 0.15,
        conf_hi: float = 0.45,
        reset_gap_s: float = 0.4,
        vector_speed: bool = False,
        min_dt_s: float = 1e-4,
    ) -> None:
        super().__init__(shape, reset_gap_s, min_dt_s)
        if min_cutoff <= 0.0 or d_cutoff <= 0.0 or beta < 0.0:
            raise ValueError("min_cutoff and d_cutoff must be > 0 and beta >= 0")
        if conf_hi < conf_lo:
            raise ValueError("conf_hi must be >= conf_lo")
        if vector_speed and len(self.shape) == 0:
            raise ValueError("vector_speed needs at least one axis")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.conf_lo = float(conf_lo)
        self.conf_hi = float(conf_hi)
        self.vector_speed = bool(vector_speed)
        s = self.shape
        self._x = np.zeros(s, dtype=np.float32)
        self._dx = np.zeros(s, dtype=np.float32)
        self._xp = np.zeros(s, dtype=np.float32)  # previous accepted raw sample
        self._wp = np.zeros(s, dtype=np.float32)  # ... and its weight
        self._e = np.zeros(s, dtype=np.float32)
        self._r = np.zeros(s, dtype=np.float32)
        self._a = np.zeros(s, dtype=np.float32)
        self._n = np.zeros(s[:-1] + (1,), dtype=np.float32) if self.vector_speed else None
        self._x_view = _readonly(self._x)
        self._dx_view = _readonly(self._dx)

    def update(
        self,
        x: np.ndarray,
        t_s: float,
        conf: np.ndarray | float | None = None,
        *,
        speed_scale: float | np.ndarray = 1.0,
    ) -> np.ndarray:
        """Feed one sample and return the filtered array (read-only view of internal state).

        Parameters
        ----------
        x:
            Array of shape ``shape``. Non-finite entries are treated as missing.
        t_s:
            Capture time of the sample in seconds.
        conf:
            Optional confidence in ``[0, 1]``, either of shape ``shape`` or for the leading dimensions only
            (``[L]`` for values ``[L, 2]``). ``None`` means full confidence.
        speed_scale:
            Divides speeds before they drive the cut-off (scalar or broadcastable to ``shape``); pass a
            characteristic length such as the person's height in pixels to make ``beta`` resolution independent.
        """
        self._set_conf_weight(conf, self.conf_lo, self.conf_hi)
        xs = self._begin(x, t_s)
        fresh, upd, tb = self._fresh, self._upd, self._tb
        np.logical_not(self._init, out=tb)
        np.copyto(self._x, xs, where=tb)  # echo until the first usable sample
        np.copyto(self._x, xs, where=fresh)
        np.copyto(self._dx, 0.0, where=fresh)
        np.copyto(self._xp, xs, where=fresh)
        np.copyto(self._wp, self._w, where=fresh)
        np.copyto(self._t, self._t_last, where=fresh)
        np.logical_or(self._init, fresh, out=self._init)
        if not upd.any():
            return self._x_view
        e, r, a, dt, w = self._e, self._r, self._a, self._dt, self._w
        np.subtract(xs, self._xp, out=r)
        np.divide(r, dt, out=r)  # raw derivative between consecutive accepted samples
        # derivative low-pass: alpha_d = min(w, w_prev) dt / (dt + tau_d)
        np.add(dt, 1.0 / (_TWO_PI * self.d_cutoff), out=a)
        np.divide(dt, a, out=a)
        np.minimum(w, self._wp, out=e)
        np.multiply(a, e, out=a)
        np.subtract(r, self._dx, out=r)
        np.multiply(r, a, out=r)
        np.add(self._dx, r, out=self._dx, where=upd)
        # speed -> cut-off; r is reused for the speed
        if self._n is not None:
            np.multiply(self._dx, self._dx, out=r)
            np.sum(r, axis=-1, keepdims=True, out=self._n)
            np.sqrt(self._n, out=self._n)
            r[...] = self._n
        else:
            np.abs(self._dx, out=r)
        if isinstance(speed_scale, (int, float)):
            np.multiply(r, self.beta * _TWO_PI / max(float(speed_scale), 1e-12), out=r)
        else:
            np.divide(r, np.maximum(self._expand(speed_scale), 1e-12), out=r)
            np.multiply(r, self.beta * _TWO_PI, out=r)
        np.add(r, self.min_cutoff * _TWO_PI, out=r)  # 2 pi f_c
        # alpha = w * (2 pi f_c dt) / (2 pi f_c dt + 1)
        np.multiply(r, dt, out=r)
        np.add(r, 1.0, out=a)
        np.divide(r, a, out=a)
        np.multiply(a, w, out=a)
        np.subtract(xs, self._x, out=e)  # innovation
        np.multiply(e, a, out=e)
        np.add(self._x, e, out=self._x, where=upd)
        np.copyto(self._xp, xs, where=upd)
        np.copyto(self._wp, w, where=upd)
        np.copyto(self._t, self._t_last, where=upd)
        return self._x_view

    # ------------------------------------------------------------------ state
    @property
    def value(self) -> np.ndarray:
        """Current filtered value (read-only view of internal state)."""
        return self._x_view

    @property
    def velocity(self) -> np.ndarray:
        """Low-passed derivative in units per second (read-only view of internal state)."""
        return self._dx_view

    def reset(self, mask: np.ndarray | None = None) -> None:
        """Forget all elements, or those selected by the boolean ``mask`` (given for the leading dimensions)."""
        m = slice(None) if mask is None else np.broadcast_to(self._expand(mask) > 0, self.shape)
        self._init[m] = False
        self._t[m] = -np.inf
        for a in (self._x, self._dx, self._xp, self._wp):
            a[m] = 0.0


# --------------------------------------------------------------------------------------------------------------------
# Constant-velocity Kalman predictor
# --------------------------------------------------------------------------------------------------------------------
def cv_steady_state(dt: float, accel_psd: float, meas_sigma: float) -> tuple[float, float, float, float, float]:
    """Steady state of the constant-velocity Kalman filter at a fixed sample interval.

    Returns ``(alpha, beta, p11, p12, p22)``: the equivalent alpha-beta gains (``alpha = K1``, ``beta = K2 * dt``) and
    the a-posteriori covariance entries, obtained by iterating the Riccati recursion of the module docstring to
    convergence.
    """
    if dt <= 0.0 or accel_psd <= 0.0 or meas_sigma <= 0.0:
        raise ValueError("dt, accel_psd and meas_sigma must be positive")
    q, r = float(accel_psd), float(meas_sigma) ** 2
    p11, p12, p22 = r, 0.0, r / (dt * dt)
    k1 = k2 = 0.0
    for _ in range(200_000):
        a11 = p11 + dt * (2.0 * p12 + dt * p22) + q * dt**3 / 3.0
        a12 = p12 + dt * p22 + 0.5 * q * dt * dt
        a22 = p22 + q * dt
        s = a11 + r
        k1, k2 = a11 / s, a12 / s
        n11, n12, n22 = (1.0 - k1) * a11, (1.0 - k1) * a12, a22 - k2 * a12
        done = abs(n11 - p11) <= 1e-15 * n11 and abs(n22 - p22) <= 1e-15 * n22
        p11, p12, p22 = n11, n12, n22
        if done:
            break
    return k1, k2 * dt, p11, p12, p22


class KalmanPredictor(_TimedArrayFilter):
    """Constant-velocity Kalman filter per element with extrapolation to a future time stamp.

    Used for latency compensation: feed landmarks at capture time, ask for them at display time::

        kp = KalmanPredictor((NUM_LANDMARKS, 2), vector_speed=True, velocity_shrink=1.0)
        kp.update(obs.xy, t_capture, obs.conf, sigma=obs.sigma_px, scale=person_height_px)
        xy_now = kp.predict(t_display)

    Parameters
    ----------
    shape:
        Shape of the tracked array.
    accel_psd:
        Power spectral density ``q`` of the white acceleration noise in (units / scale)^2 / s^3. A practical choice
        is ``a_rms**2 * tau_a`` with ``a_rms`` the RMS acceleration of the motion and ``tau_a`` its correlation
        time. The default (about 4 body heights / s^2 for 0.15 s) suits limb motion when ``scale`` is the person's
        height.
    meas_sigma:
        Default measurement standard deviation in units / scale, used when ``update`` gets no ``sigma``.
    init_speed_sigma:
        Standard deviation of the unknown velocity at (re)initialisation, in units / scale per second.
    conf_lo, conf_hi:
        Confidence gate as in :class:`OneEuroFilter`; a weight ``w`` divides the measurement variance by ``w``.
    reset_gap_s:
        Elements without a usable sample for longer than this are re-initialised (velocity 0) at the next one.
    max_horizon_s:
        Extrapolation never runs further than this beyond an element's last accepted sample.
    velocity_shrink:
        ``s`` of the significance shrink ``g = |v|^2 / (|v|^2 + s^2 var(v))`` applied to the velocity when
        extrapolating; 0 disables it (pure constant-velocity prediction).
    vector_speed:
        Evaluate the shrink on the Euclidean norm over the last axis (points) instead of per scalar.
    """

    def __init__(
        self,
        shape: int | Sequence[int],
        *,
        accel_psd: float = 2.4,
        meas_sigma: float = 0.004,
        init_speed_sigma: float = 1.0,
        conf_lo: float = 0.15,
        conf_hi: float = 0.45,
        reset_gap_s: float = 0.4,
        max_horizon_s: float = 0.25,
        velocity_shrink: float = 0.0,
        vector_speed: bool = False,
        min_dt_s: float = 1e-4,
    ) -> None:
        super().__init__(shape, reset_gap_s, min_dt_s)
        if accel_psd <= 0.0 or meas_sigma <= 0.0 or init_speed_sigma <= 0.0:
            raise ValueError("accel_psd, meas_sigma and init_speed_sigma must be positive")
        if conf_hi < conf_lo:
            raise ValueError("conf_hi must be >= conf_lo")
        if max_horizon_s < 0.0 or velocity_shrink < 0.0:
            raise ValueError("max_horizon_s and velocity_shrink must be >= 0")
        if vector_speed and len(self.shape) == 0:
            raise ValueError("vector_speed needs at least one axis")
        self.accel_psd = float(accel_psd)
        self.meas_sigma = float(meas_sigma)
        self.init_speed_sigma = float(init_speed_sigma)
        self.conf_lo = float(conf_lo)
        self.conf_hi = float(conf_hi)
        self.max_horizon_s = float(max_horizon_s)
        self.velocity_shrink = float(velocity_shrink)
        self.vector_speed = bool(vector_speed)
        s = self.shape
        self._p, self._v = (np.zeros(s, dtype=np.float64) for _ in range(2))
        self._p11, self._p12, self._p22 = (np.zeros(s, dtype=np.float64) for _ in range(3))
        self._q = np.zeros(s, dtype=np.float64)  # process-noise PSD in raw units (kept for predict_sigma)
        self._r = np.zeros(s, dtype=np.float64)
        self._s1, self._s2, self._s3, self._s4, self._s5, self._s6, self._s7 = (
            np.zeros(s, dtype=np.float64) for _ in range(7)
        )
        self._z64 = np.zeros(s, dtype=np.float64)  # float64 copies: mixed-dtype ufuncs would allocate cast buffers
        self._w64 = np.zeros(s, dtype=np.float64)
        self._sc64 = np.zeros(s, dtype=np.float64)
        self._out = np.zeros(s, dtype=np.float32)
        self._pos = np.zeros(s, dtype=np.float32)
        self._out_view = _readonly(self._out)
        self._pos_view = _readonly(self._pos)

    # ------------------------------------------------------------------ update
    def update(
        self,
        z: np.ndarray,
        t_s: float,
        conf: np.ndarray | float | None = None,
        *,
        sigma: np.ndarray | float | None = None,
        scale: float | np.ndarray = 1.0,
    ) -> np.ndarray:
        """Feed a measurement taken at ``t_s`` seconds; returns the filtered positions (read-only float32 view).

        Parameters
        ----------
        z:
            Measurement array of shape ``shape``; non-finite entries are treated as missing.
        conf:
            Optional confidence, full shape or leading dimensions only.
        sigma:
            Optional measurement standard deviation in the units of ``z`` (e.g. ``obs.sigma_px``), full shape or
            leading dimensions only. Default: ``meas_sigma * scale``.
        scale:
            Characteristic length in the units of ``z`` (e.g. the person's height in pixels). Process noise, the
            default measurement noise and the initial velocity uncertainty are expressed relative to it.
        """
        self._set_conf_weight(conf, self.conf_lo, self.conf_hi)
        self._begin(z, t_s)
        fresh, upd, tb = self._fresh, self._upd, self._tb
        r, q, zs, w = self._r, self._q, self._z64, self._w64
        s1, s2, s3, s4, s5, s6, s7 = self._s1, self._s2, self._s3, self._s4, self._s5, self._s6, self._s7
        np.copyto(zs, self._xs)
        np.copyto(w, self._w)
        np.maximum(w, 1e-6, out=w)
        # scale -> process noise q and initial velocity variance (s7), both in raw units
        if isinstance(scale, (int, float)):
            sc2 = float(scale) ** 2
            q.fill(self.accel_psd * sc2)
            s7.fill(self.init_speed_sigma**2 * sc2)
            r.fill(self.meas_sigma**2 * sc2)
        else:
            sc = self._sc64
            np.copyto(sc, self._expand(scale))
            np.multiply(sc, sc, out=sc)
            np.multiply(sc, self.accel_psd, out=q)
            np.multiply(sc, self.init_speed_sigma**2, out=s7)
            np.multiply(sc, self.meas_sigma**2, out=r)
        # measurement variance r / w
        if sigma is not None:
            if isinstance(sigma, (int, float)):
                r.fill(float(sigma) ** 2)
            else:
                np.copyto(r, self._expand(sigma))
                np.multiply(r, r, out=r)
        np.maximum(r, 1e-18, out=r)
        np.divide(r, w, out=r)
        # echo until the first usable sample / (re)initialise
        np.logical_not(self._init, out=tb)
        np.copyto(self._p, zs, where=tb)
        if fresh.any():
            np.copyto(self._p, zs, where=fresh)
            np.copyto(self._v, 0.0, where=fresh)
            np.copyto(self._p11, r, where=fresh)
            np.copyto(self._p12, 0.0, where=fresh)
            np.copyto(self._p22, s7, where=fresh)
            np.copyto(self._t, self._t_last, where=fresh)
            np.logical_or(self._init, fresh, out=self._init)
        if upd.any():
            dt = self._dt64
            np.logical_not(upd, out=tb)
            np.copyto(dt, 0.0, where=tb)
            # predicted covariance: a11 -> s1, a12 -> s2, a22 -> s3
            np.multiply(dt, self._p22, out=s4)  # dt P22
            np.add(self._p12, s4, out=s2)  # P12 + dt P22
            np.add(self._p12, s2, out=s1)  # 2 P12 + dt P22
            np.multiply(s1, dt, out=s1)
            np.add(s1, self._p11, out=s1)
            np.multiply(q, dt, out=s3)  # q dt
            np.multiply(s3, dt, out=s4)  # q dt^2
            np.multiply(s4, dt, out=s5)  # q dt^3
            np.multiply(s5, 1.0 / 3.0, out=s5)
            np.add(s1, s5, out=s1)  # a11
            np.multiply(s4, 0.5, out=s4)
            np.add(s2, s4, out=s2)  # a12
            np.add(self._p22, s3, out=s3)  # a22
            # gains: K1 -> s5, K2 -> s4
            np.add(s1, r, out=s4)  # S
            np.divide(s1, s4, out=s5)
            np.divide(s2, s4, out=s4)
            # predicted position -> s6, innovation y -> r (r is not needed any more)
            np.multiply(self._v, dt, out=s6)
            np.add(s6, self._p, out=s6)
            np.subtract(zs, s6, out=r)
            # covariance update
            np.multiply(s4, s2, out=s7)  # K2 a12
            np.subtract(s3, s7, out=self._p22, where=upd)
            np.subtract(1.0, s5, out=s7)  # 1 - K1
            np.multiply(s7, s1, out=self._p11, where=upd)
            np.multiply(s7, s2, out=self._p12, where=upd)
            # state update
            np.multiply(s5, r, out=s7)  # K1 y
            np.add(s6, s7, out=self._p, where=upd)
            np.multiply(s4, r, out=s7)  # K2 y
            np.add(self._v, s7, out=self._v, where=upd)
            np.copyto(self._t, self._t_last, where=upd)
        np.copyto(self._pos, self._p, casting="unsafe")
        return self._pos_view

    # ------------------------------------------------------------------ prediction
    def _horizon(self, t_s: float) -> np.ndarray:
        h = self._s1
        np.subtract(float(t_s), self._t, out=h)
        np.clip(h, 0.0, self.max_horizon_s, out=h)
        np.logical_not(self._init, out=self._tb)
        np.copyto(h, 0.0, where=self._tb)
        return h

    def predict(self, t_s: float, out: np.ndarray | None = None) -> np.ndarray:
        """Positions extrapolated to time ``t_s`` (seconds).

        Each element is advanced from its own last accepted sample by ``clip(t_s - t_last, 0, max_horizon_s)`` with
        its (optionally shrunk) velocity. Returns ``out`` if given, otherwise a read-only view of an internal float32
        buffer that is overwritten by the next call.
        """
        h = self._horizon(t_s)
        v = self._s2
        np.copyto(v, self._v)
        if self.velocity_shrink > 0.0:
            num, den = self._s3, self._s4
            np.multiply(self._v, self._v, out=num)
            np.multiply(self._p22, self.velocity_shrink**2, out=den)
            if self.vector_speed:
                num[...] = num.sum(axis=-1, keepdims=True)
                den[...] = den.sum(axis=-1, keepdims=True)
            np.add(den, num, out=den)
            np.maximum(den, 1e-300, out=den)
            np.divide(num, den, out=num)
            np.multiply(v, num, out=v)
        np.multiply(v, h, out=v)
        np.add(v, self._p, out=v)
        if out is None:
            np.copyto(self._out, v, casting="unsafe")
            return self._out_view
        np.copyto(out, v, casting="unsafe")
        return out

    def predict_sigma(self, t_s: float) -> np.ndarray:
        """One-sigma position uncertainty of an unshrunk :meth:`predict` at ``t_s`` (new float32 array; ``inf`` if no state)."""
        h = self._horizon(t_s)
        var = self._p11 + h * (2.0 * self._p12 + h * self._p22) + self._q * h**3 / 3.0
        sig = np.sqrt(np.maximum(var, 0.0))
        return np.where(self._init, sig, np.inf).astype(np.float32)

    # ------------------------------------------------------------------ state
    @property
    def value(self) -> np.ndarray:
        """Filtered positions at each element's last accepted sample (read-only float32 view)."""
        return self._pos_view

    @property
    def velocity(self) -> np.ndarray:
        """Velocity estimate in units per second (new float32 array)."""
        return self._v.astype(np.float32)

    @property
    def variances(self) -> tuple[np.ndarray, np.ndarray]:
        """Position variance ``P11`` and velocity variance ``P22`` per element (new float64 arrays)."""
        return self._p11.copy(), self._p22.copy()

    def reset(self, mask: np.ndarray | None = None) -> None:
        """Forget all elements, or those selected by the boolean ``mask`` (given for the leading dimensions)."""
        m = slice(None) if mask is None else np.broadcast_to(self._expand(mask) > 0, self.shape)
        self._init[m] = False
        self._t[m] = -np.inf
        for a in (self._p, self._v, self._p11, self._p12, self._p22, self._pos):
            a[m] = 0.0


# --------------------------------------------------------------------------------------------------------------------
# RobustMax: exponentially forgetting high quantile with outlier rejection
# --------------------------------------------------------------------------------------------------------------------
class RobustMax:
    """Online estimate of a high quantile per channel with exponential forgetting and outlier rejection.

    Intended for personalising segment lengths from scale-corrected projected lengths: a projection can only be
    shorter than the true length, so the upper edge of the stream is the quantity of interest, and a high quantile
    is its robust stand-in (see the module docstring for the maths and the dynamics).

    Parameters
    ----------
    channels:
        Number of independent channels ``C``.
    lo, hi:
        Value range covered by the histogram, scalars or arrays ``[C]`` (for a segment length a range such as
        ``0.4 .. 1.8`` times the anthropometric prior). Samples outside are clipped to the range, so the estimate
        saturates at the limits.
    quantile:
        The quantile ``p`` to track, in ``(0, 1)``.
    half_life:
        Forgetting half-life in accepted samples (weights count fractionally).
    bins:
        Histogram bins per channel.
    prior, prior_weight:
        Optional prior value per channel and its weight in pseudo-samples. The reported estimate is
        ``(n q + prior_weight * prior) / (n + prior_weight)`` with ``n`` the total weight accepted so far, i.e. it
        starts at the prior and converges to the data quantile ``q``.
    gate_rel, gate_abs:
        Upper outlier gate ``estimate * (1 + gate_rel) + gate_abs``; ``gate_rel=None`` disables the gate.
    gate_min_count:
        The gate (and the low-sample discount) only act once a channel has accepted this much weight.
    gate_patience:
        Number of consecutive over-gate samples that are rejected before the gate yields.
    low_ratio, low_weight:
        Samples below ``low_ratio * estimate`` have their weight multiplied by ``low_weight`` (default: disabled).
        Use it to stop long, strongly foreshortened holds from eroding the estimate; the price is a slower
        correction of an estimate that is too high.
    """

    def __init__(
        self,
        channels: int,
        lo: float | np.ndarray,
        hi: float | np.ndarray,
        *,
        quantile: float = 0.9,
        half_life: float = 300.0,
        bins: int = 128,
        prior: float | np.ndarray | None = None,
        prior_weight: float = 0.0,
        gate_rel: float | None = 0.25,
        gate_abs: float = 0.0,
        gate_min_count: float = 10.0,
        gate_patience: int = 8,
        low_ratio: float = 0.0,
        low_weight: float = 1.0,
    ) -> None:
        if channels < 1 or bins < 4:
            raise ValueError("channels must be >= 1 and bins >= 4")
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must be in (0, 1)")
        if half_life <= 0.0:
            raise ValueError("half_life must be positive")
        if prior is None and prior_weight > 0.0:
            raise ValueError("prior_weight > 0 needs a prior")
        if prior_weight < 0.0 or not 0.0 <= low_weight <= 1.0:
            raise ValueError("prior_weight must be >= 0 and low_weight in [0, 1]")
        c, k = int(channels), int(bins)
        self.channels = c
        self.bins = k
        self.quantile_p = float(quantile)
        self.half_life = float(half_life)
        self.prior_weight = float(prior_weight)
        self.gate_rel = None if gate_rel is None else float(gate_rel)
        self.gate_abs = float(gate_abs)
        self.gate_min_count = float(gate_min_count)
        self.gate_patience = int(gate_patience)
        self.low_ratio = float(low_ratio)
        self.low_weight = float(low_weight)
        self._lo = np.broadcast_to(np.asarray(lo, dtype=np.float64), (c,)).copy()
        self._hi = np.broadcast_to(np.asarray(hi, dtype=np.float64), (c,)).copy()
        if not np.all(self._hi > self._lo):
            raise ValueError("hi must be greater than lo for every channel")
        self._width = (self._hi - self._lo) / k
        self._inv_width = 1.0 / self._width
        self._prior = None if prior is None else np.broadcast_to(np.asarray(prior, np.float64), (c,)).copy()
        self._decay_rate = -_LN2 / self.half_life
        # Histogram storage. The true weight of bin (c, k) is hist[c, k] * gain[c]: forgetting only multiplies the
        # per-channel gain, so an update touches one bin per channel instead of decaying the whole table. A row is
        # renormalised (rare) when its gain has dropped below _GAIN_MIN, which also keeps rows comparable in scale.
        self._hist = np.zeros((c, k), dtype=np.float64)
        self._m1 = np.zeros((c, k), dtype=np.float64)  # sum of w * d, d = offset from the bin centre
        self._m2 = np.zeros((c, k), dtype=np.float64)  # sum of w * d^2
        self._hist_flat = self._hist.reshape(-1)
        self._m1_flat = self._m1.reshape(-1)
        self._m2_flat = self._m2.reshape(-1)
        self._cum_flat = np.zeros(c * k, dtype=np.float64)  # running sum over all rows, row after row
        self._gain = np.ones(c, dtype=np.float64)
        self._row_off = np.arange(c, dtype=np.intp) * k
        self._row_end = self._row_off + (k - 1)
        self._starts = np.zeros(c, dtype=np.float64)
        self._n_seen = np.zeros(c, dtype=np.float64)  # total accepted weight (never decays)
        self._rej_run = np.zeros(c, dtype=np.int64)
        self._rejected = np.zeros(c, dtype=bool)
        self._q = np.full(c, np.nan, dtype=np.float64)  # data quantile
        self._est = np.full(c, np.nan, dtype=np.float64)
        self._est32 = np.full(c, np.nan, dtype=np.float32)
        self._est_view = _readonly(self._est32)
        self._refresh()

    _GAIN_MIN = 1e-3

    # ------------------------------------------------------------------ update
    def update(self, x: np.ndarray | float, weight: np.ndarray | float | None = None) -> np.ndarray:
        """Feed one sample per channel; returns the current estimate ``float32[C]`` (read-only view).

        ``weight`` in ``[0, 1]`` (default 1) is the sample's evidence; 0 or a non-finite ``x`` means "no sample for
        this channel". Rejected outliers are reported by :attr:`rejected`.
        """
        c = self.channels
        x = np.broadcast_to(np.asarray(x, dtype=np.float64), (c,))
        if weight is None:
            w = np.ones(c, dtype=np.float64)
        else:
            w = np.broadcast_to(np.asarray(weight, dtype=np.float64), (c,))
            w = np.clip(np.where(np.isfinite(w), w, 0.0), 0.0, 1.0)
        valid = np.isfinite(x) & (w > 0.0)
        est = self._est
        established = (self._n_seen >= self.gate_min_count) & np.isfinite(est)
        est_safe = np.where(established, est, 0.0)
        x_safe = np.where(valid, x, 0.0)
        if self.gate_rel is not None:
            over = valid & established & (x_safe > est_safe * (1.0 + self.gate_rel) + self.gate_abs)
            self._rej_run[valid & ~over] = 0
            self._rej_run[over] += 1
            np.logical_and(over, self._rej_run <= self.gate_patience, out=self._rejected)
        else:
            self._rejected.fill(False)
        accept = valid & ~self._rejected
        if self.low_ratio > 0.0 and self.low_weight != 1.0:
            low = accept & established & (x_safe < self.low_ratio * est_safe)
            w = np.where(low, w * self.low_weight, w)
        w = np.where(accept, w, 0.0)
        if not accept.any():
            return self._est_view
        gain = self._gain
        gain *= np.exp(self._decay_rate * w)  # forgetting: all earlier weight of the channel shrinks
        inc = w / gain
        xc = np.clip(np.where(accept, x_safe, self._lo), self._lo, self._hi)
        k = np.minimum(((xc - self._lo) * self._inv_width).astype(np.intp), self.bins - 1)
        d = xc - (self._lo + (k + 0.5) * self._width)
        flat = self._row_off + k  # one bin per channel, so the indices are unique
        self._hist_flat[flat] += inc
        self._m1_flat[flat] += inc * d
        self._m2_flat[flat] += inc * d * d
        self._n_seen += w
        if gain.min() < self._GAIN_MIN:
            self._renormalise()
        self._refresh()
        return self._est_view

    def _renormalise(self) -> None:
        """Fold small gains back into their rows and drop weight that has decayed to nothing."""
        for ch in np.flatnonzero(self._gain < self._GAIN_MIN):
            g = float(self._gain[ch])
            row = self._hist[ch]
            row *= g
            self._m1[ch] *= g
            self._m2[ch] *= g
            dead = row < 1e-12
            row[dead] = 0.0
            self._m1[ch][dead] = 0.0
            self._m2[ch][dead] = 0.0
            self._gain[ch] = 1.0

    def _quantile_into(self, p: float, out: np.ndarray) -> None:
        cum, hist = self._cum_flat, self._hist_flat
        np.cumsum(hist, out=cum)  # one running sum over all channels; rows are separated by their start offsets
        ends = cum[self._row_end]
        starts = self._starts
        starts[1:] = ends[:-1]
        total = ends - starts
        target = p * total
        # first bin of each row whose cumulative weight reaches the target
        k = np.clip(np.searchsorted(cum, starts + target, side="left") - self._row_off, 0, self.bins - 1)
        flat = self._row_off + k
        h_k = hist[flat]
        has = (h_k > 0.0) & (total > 0.0)
        h_safe = np.where(has, h_k, 1.0)
        frac = np.clip((target - (cum[flat] - h_k - starts)) / h_safe, 0.0, 1.0)
        # Uniform mass model inside the bin with the bin's own mean and variance (exact for a constant stream).
        mu = self._m1_flat[flat] / h_safe
        var = np.maximum(self._m2_flat[flat] / h_safe - mu * mu, 0.0)
        half_bin = 0.5 * self._width
        half = np.minimum(np.sqrt(3.0 * var), half_bin)
        centre = self._lo + (k + 0.5) * self._width
        q = centre + np.clip(mu + (2.0 * frac - 1.0) * half, -half_bin, half_bin)
        np.copyto(out, np.where(has, q, np.nan))

    def _refresh(self) -> None:
        self._quantile_into(self.quantile_p, self._q)
        have = np.isfinite(self._q)
        if self._prior is not None:
            n, pw = self._n_seen, self.prior_weight
            q = np.where(have, self._q, self._prior)
            self._est[:] = np.where(have, (n * q + pw * self._prior) / np.maximum(n + pw, 1e-300), self._prior)
        else:
            self._est[:] = self._q
        np.copyto(self._est32, self._est, casting="unsafe")

    # ------------------------------------------------------------------ state
    @property
    def estimate(self) -> np.ndarray:
        """Current estimate ``float32[C]`` (read-only view); ``NaN`` for channels without data and without prior."""
        return self._est_view

    @property
    def count(self) -> np.ndarray:
        """Total accepted weight per channel since the last reset (new float64 array)."""
        return self._n_seen.copy()

    @property
    def effective_count(self) -> np.ndarray:
        """Weight currently held by the forgetting histogram per channel (saturates near ``half_life / ln 2``)."""
        return self._hist.sum(axis=1) * self._gain

    @property
    def confidence(self) -> np.ndarray:
        """``n / (n + k)`` in ``[0, 1)``, ``n`` = accepted weight, ``k = max(prior_weight, gate_min_count, 1)``."""
        k = max(self.prior_weight, self.gate_min_count, 1.0)
        return (self._n_seen / (self._n_seen + k)).astype(np.float32)

    @property
    def rejected(self) -> np.ndarray:
        """bool[C]: channels whose sample in the last :meth:`update` was rejected by the outlier gate (view)."""
        return _readonly(self._rejected)

    def quantile(self, p: float) -> np.ndarray:
        """Any other quantile ``p`` of the forgetting distribution (new float32 array, no prior applied)."""
        if not 0.0 < p < 1.0:
            raise ValueError("p must be in (0, 1)")
        out = np.empty(self.channels, dtype=np.float64)
        self._quantile_into(float(p), out)
        return out.astype(np.float32)

    def reset(self, mask: np.ndarray | None = None) -> None:
        """Forget everything, or the channels selected by the boolean ``mask``."""
        m = slice(None) if mask is None else np.asarray(mask, dtype=bool)
        self._hist[m] = 0.0
        self._m1[m] = 0.0
        self._m2[m] = 0.0
        self._gain[m] = 1.0
        self._n_seen[m] = 0.0
        self._rej_run[m] = 0
        self._rejected[m] = False
        self._refresh()


# --------------------------------------------------------------------------------------------------------------------
# Two-state switches with dwell times
# --------------------------------------------------------------------------------------------------------------------
class _DwellSwitch:
    """Boolean state per element that flips after the flip condition has held continuously for a dwell time."""

    def __init__(self, shape: int | Sequence[int], on_dwell_s: float, off_dwell_s: float, initial: bool) -> None:
        if on_dwell_s < 0.0 or off_dwell_s < 0.0:
            raise ValueError("dwell times must be >= 0")
        self.shape: tuple[int, ...] = _as_shape(shape)
        # Compared with a 1 ns tolerance so that a dwell of exactly n frame intervals is not missed by rounding.
        self._on_dwell = max(float(on_dwell_s) - 1e-9, 0.0)
        self._off_dwell = max(float(off_dwell_s) - 1e-9, 0.0)
        s = self.shape
        self._state = np.full(s, bool(initial), dtype=bool)
        self._since = np.full(s, np.nan, dtype=np.float64)  # start of the pending transition (NaN = none)
        self._changed = np.full(s, -np.inf, dtype=np.float64)  # time of the last transition
        self._rose = np.zeros(s, dtype=bool)
        self._fell = np.zeros(s, dtype=bool)
        self._cond = np.zeros(s, dtype=bool)
        self._on = np.zeros(s, dtype=bool)
        self._off = np.zeros(s, dtype=bool)
        self._tb = np.zeros(s, dtype=bool)
        self._el = np.zeros(s, dtype=np.float64)
        self._dw = np.zeros(s, dtype=np.float64)
        self._state_view = _readonly(self._state)
        self._rose_view = _readonly(self._rose)
        self._fell_view = _readonly(self._fell)

    def _advance(self, t_s: float) -> np.ndarray:
        """Advance with the conditions already written to ``self._on`` / ``self._off``."""
        t = float(t_s)
        if not math.isfinite(t):
            raise ValueError("time stamp must be finite")
        state, since, cond, tb = self._state, self._since, self._cond, self._tb
        np.copyto(cond, self._on)
        np.copyto(cond, self._off, where=state)  # the condition that would flip each element
        np.isnan(since, out=tb)
        np.logical_and(tb, cond, out=tb)
        np.copyto(since, t, where=tb)  # a transition starts to be pending
        np.logical_not(cond, out=tb)
        np.copyto(since, np.nan, where=tb)  # condition broken: cancel
        np.subtract(t, since, out=self._el)
        self._dw.fill(self._on_dwell)
        np.copyto(self._dw, self._off_dwell, where=state)
        np.greater_equal(self._el, self._dw, out=tb)  # NaN compares False
        np.logical_and(tb, cond, out=tb)
        np.logical_xor(state, tb, out=state)
        np.logical_and(tb, state, out=self._rose)
        np.logical_not(state, out=cond)
        np.logical_and(tb, cond, out=self._fell)
        np.copyto(self._changed, t, where=tb)
        np.copyto(since, np.nan, where=tb)
        return self._state_view

    @property
    def state(self) -> np.ndarray:
        """Current state, ``bool[shape]`` (read-only view; 0-d for a scalar switch)."""
        return self._state_view

    @property
    def rose(self) -> np.ndarray:
        """Elements that switched on in the last update (read-only view)."""
        return self._rose_view

    @property
    def fell(self) -> np.ndarray:
        """Elements that switched off in the last update (read-only view)."""
        return self._fell_view

    def time_in_state(self, t_s: float) -> np.ndarray:
        """Seconds since the last transition of every element (``inf`` if it never changed). New array."""
        return np.subtract(float(t_s), self._changed)

    def reset(self, state: bool | np.ndarray = False) -> None:
        """Force the state (one value for all elements, or an array of shape ``shape``) and cancel pending transitions."""
        np.copyto(self._state, np.asarray(state, dtype=bool))
        self._since.fill(np.nan)
        self._changed.fill(-np.inf)
        self._rose.fill(False)
        self._fell.fill(False)


class Hysteresis(_DwellSwitch):
    """Schmitt trigger with minimum dwell times, vectorised over an array of channels.

    The state turns on when the value has satisfied the enter condition continuously for ``enter_dwell_s`` and turns
    off when it has satisfied the exit condition continuously for ``exit_dwell_s``. With ``enter >= exit`` (a "high
    is active" signal such as a score) the conditions are ``value >= enter`` and ``value < exit``; with
    ``enter < exit`` (a "low is active" signal such as a distance or a height) they are ``value <= enter`` and
    ``value > exit``. Values in the dead band, and ``NaN``, leave the state unchanged and cancel a pending transition.
    Dwell times are measured between the time stamps of the samples that satisfy the condition.
    """

    def __init__(
        self,
        enter: float,
        exit: float,
        *,
        enter_dwell_s: float = 0.0,
        exit_dwell_s: float = 0.0,
        shape: int | Sequence[int] = (),
        initial: bool = False,
    ) -> None:
        super().__init__(shape, enter_dwell_s, exit_dwell_s, initial)
        self.enter = float(enter)
        self.exit = float(exit)
        self._high_active = self.enter >= self.exit

    def update(self, value: np.ndarray | float, t_s: float) -> np.ndarray:
        """Feed value(s) of shape ``shape`` at time ``t_s`` seconds; returns the state (read-only bool view)."""
        v = np.asarray(value)
        if v.shape != self.shape:
            raise ValueError(f"expected shape {self.shape}, got {v.shape}")
        if self._high_active:
            np.greater_equal(v, self.enter, out=self._on)
            np.less(v, self.exit, out=self._off)
        else:
            np.less_equal(v, self.enter, out=self._on)
            np.greater(v, self.exit, out=self._off)
        return self._advance(t_s)


class DebouncedBool(_DwellSwitch):
    """Debounced boolean: follows its input only after the input has been stable for a delay.

    The output turns true once the input has been true continuously for ``on_delay_s`` and false once it has been
    false continuously for ``off_delay_s``. Vectorised over ``shape``.
    """

    def __init__(
        self,
        on_delay_s: float = 0.1,
        off_delay_s: float = 0.1,
        *,
        shape: int | Sequence[int] = (),
        initial: bool = False,
    ) -> None:
        super().__init__(shape, on_delay_s, off_delay_s, initial)

    def update(self, flag: np.ndarray | bool, t_s: float) -> np.ndarray:
        """Feed raw flag(s) of shape ``shape`` at time ``t_s`` seconds; returns the debounced state (bool view)."""
        f = np.asarray(flag, dtype=bool)
        if f.shape != self.shape:
            raise ValueError(f"expected shape {self.shape}, got {f.shape}")
        np.copyto(self._on, f)
        np.logical_not(f, out=self._off)
        return self._advance(t_s)


__all__ = [
    "ema_alpha", "cutoff_alpha", "half_life_alpha", "ema_update", "Ema", "OneEuroFilter", "cv_steady_state",
    "KalmanPredictor", "RobustMax", "Hysteresis", "DebouncedBool",
]
