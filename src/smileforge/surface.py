"""Natural spline evaluation and continuous-time interpolation of normalized
calls."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import erf, isfinite, sqrt
from typing import SupportsFloat

import numpy as np
from scipy.special import log_ndtr

from .exact import basis_coefficients, certify, certify_gaps, validate_grid

_LOG_SQRT2PI = 0.5 * np.log(2 * np.pi)


class Basis:
  def __init__(self, grid):
    self.z = np.asarray(grid)
    _, _, den, rows = basis_coefficients(grid)
    n = len(grid) - 1
    p = np.array([[x / den for x in row] for row in rows]).reshape(n, 4, n)
    # Add a linear exterior polynomial on each side, relative to its endpoint.
    coeff = np.zeros((n + 2, 4, n))
    coeff[1:-1] = p
    coeff[0, :2] = p[0, :2]
    coeff[-1, 0] = p[-1].sum(0)
    coeff[-1, 1] = np.array([0, 1, 2, 3]) @ p[-1]
    self.base = np.r_[self.z[0], self.z]
    self.inv = 1 / np.pad(np.diff(self.z), 1, mode="edge")
    self.c = coeff

  def at(self, z, second=False):
    i = np.searchsorted(self.z, z, side="right")
    v = self.inv[i][..., None]
    t = (z - self.base[i])[..., None] * v
    a, b, c, d = np.moveaxis(self.c[i], -2, 0)
    value = ((d * t + c) * t + b) * t + a
    deriv = ((3 * d * t + 2 * c) * t + b) * v
    if second:
      return value, deriv, (6 * d * t + 2 * c) * v * v
    return value, deriv


@lru_cache(maxsize=32)
def basis(grid):
  return Basis(grid)


def _log_time_value(k, w):
  """Log Black price of the OTM side in forward units, by put-call symmetry."""
  if np.any(w <= 0) or not np.all(np.isfinite(w)):
    raise FloatingPointError("Unrepresentable total variance")
  x = np.abs(k)
  v = np.sqrt(w)
  hi = log_ndtr(-x / v + v / 2)
  lo = x + log_ndtr(-x / v - v / 2)
  if not np.all(lo < hi):
    raise FloatingPointError("Black time value lost to cancellation")
  return np.minimum(k, 0) + hi + np.log(-np.expm1(lo - hi))


def _invert(k, tv, lo, hi, iterations=60):
  """Total variance in [lo, hi] whose log time value is tv.

  The log time value increases in w, with derivative
  phi(d1) / (2 sqrt(w) C(|k|, w)), and is concave in w (checked numerically
  for |k| <= 30, 1e-4 <= w <= 20). Newton steps from the lower end then
  climb monotonically to the root, quadratically near it. Steps are clipped
  to the bracket, which shrinks around the root, so the result stays in
  [lo, hi] whatever the shape. Iteration stops once no point moves by more
  than 1e-12 relative."""
  x, shift = np.abs(k), np.minimum(k, 0)
  w = lo
  for _ in range(iterations):
    v = np.sqrt(w)
    value = _log_time_value(k, w)
    under = value < tv
    lo, hi = np.where(under, w, lo), np.where(under, hi, w)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
      d1 = v / 2 - x / v
      log_slope = -0.5 * d1 * d1 - np.log(2 * v) - _LOG_SQRT2PI
      step = (value - tv) / np.exp(log_slope - (value - shift))
    new = np.clip(np.where(np.isfinite(step), w - step, w), lo, hi)
    done = np.all(np.abs(new - w) <= 1e-12 * w)
    w = new
    if done:
      break
  return w


@dataclass(frozen=True, slots=True, init=False)
class Surface:
  """Only certified parameter tuples can construct an instance.

  Normalized prices are in units of discounted forward. Supported terms
  start at zero and end at the final knot. No extrapolation after that.

  Between adjacent slices, total variance is linear in time at fixed k
  where the density of every such mixture is proven nonnegative
  (certify_gaps); linear[i] says so for the gap between times[i] and
  times[i+1]. A gap without that proof blends normalized calls instead
  (Gatheral-Jacquier Lemma 5.1), which needs no further proof. The
  optional `linear` argument, one flag per gap (all True by default),
  says which gaps to try: a gap flagged False blends calls without the
  proof, which saves its cost where slices are close enough for the
  blend.
  """

  times: tuple[float, ...]
  parameters: tuple[tuple[float, ...], ...]
  grid: tuple[float, ...]
  linear: tuple[bool, ...]

  def __init__(
    self,
    times: Iterable[SupportsFloat],
    parameters: Iterable[Iterable[SupportsFloat]],
    grid: Iterable[SupportsFloat],
    linear: Iterable[bool] | None = None,
  ):
    # Any sequences or arrays are accepted; they are stored as float tuples.
    grid = validate_grid(grid)
    times = tuple(map(float, times))
    p = tuple(tuple(map(float, r)) for r in parameters)
    if (
      not times
      or len(p) != len(times)
      or not all(isfinite(t) and t > 0 for t in times)
      or any(l >= r for l, r in pairwise(times))
    ):
      raise ValueError(
        "Expected one row per positive, strictly increasing maturity"
      )
    try_gaps = (True,) * (len(p) - 1) if linear is None else tuple(linear)
    if len(try_gaps) != len(p) - 1:
      raise ValueError("Expected one interpolation flag per gap")
    certify(grid, p)
    linear = tuple(
      bool(want) and certify_gaps(grid, p[i : i + 2])[0] is None
      for i, want in enumerate(try_gaps)
    )
    object.__setattr__(self, "grid", grid)
    object.__setattr__(self, "linear", linear)
    object.__setattr__(self, "times", times)
    object.__setattr__(self, "parameters", p)

  def _at(self, i, k):
    a, *b = self.parameters[i]
    return a * a * (1 + basis(self.grid).at(k / a)[0] @ b)

  def _slice(self, t, k):
    if not 0 < t <= self.times[-1] or not np.isfinite(k).all():
      raise ValueError("Use finite k and 0 < T <= last expiry")
    i = int(np.searchsorted(self.times, t))
    right = self._at(i, k)
    if t == self.times[i]:
      return right, None, None
    if i == 0:
      return right * (t / self.times[0]), None, None
    left = self._at(i - 1, k)
    if self.linear[i - 1]:
      u = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
      return (1 - u) * left + u * right, None, None
    alpha = self.weight(t, i)
    if not np.isfinite(alpha):
      raise FloatingPointError("Time outside representable interpolation range")
    # Within rounding of an expiry the weight saturates: use that slice.
    if alpha <= 0:
      return left, None, None
    if alpha >= 1:
      return right, None, None
    tv = np.logaddexp(
      np.log1p(-alpha) + _log_time_value(k, left),
      np.log(alpha) + _log_time_value(k, right),
    )
    return left, right, tv

  def weight(self, t, i):
    """Strike-independent weight of expiry i at T_{i-1} < t < T_i, in a gap
    that blends normalized calls.

    Blend normalized calls as in Gatheral-Jacquier (2014, Lemma 5.1), with
    alpha matching the ATM call c(theta) = erf(sqrt(theta/8)) at theta(t),
    the ATM total variance a^2 linear in t. Their weight is linear in
    sqrt(theta), which is only nearly ATM-consistent; it is the short-maturity
    limit of this one. Any weight increasing from 0 to 1 in t keeps the
    surface arbitrage-free. Equal ATM variances fall back to linear time
    weights."""
    u = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
    lo, hi = self.parameters[i - 1][0] ** 2, self.parameters[i][0] ** 2

    def c(theta):
      return erf(sqrt(theta / 8))

    if not hi > lo or not c(hi) > c(lo):
      return u
    return (c(lo + u * (hi - lo)) - c(lo)) / (c(hi) - c(lo))

  def call(self, t, k):
    """C / (discount * forward), with k = log(K/F(T))."""
    k = np.asarray(k, dtype=float)
    if not np.isfinite(k).all():
      raise ValueError("Expected finite log-forward strikes")
    intrinsic = -np.expm1(np.minimum(k, 0))
    if t == 0:
      return intrinsic
    w, _, tv = self._slice(t, k)
    return intrinsic + np.exp(tv if tv is not None else _log_time_value(k, w))

  def otm(self, t, k):
    """Out-of-the-money normalized price: P / (discount * forward) for k < 0,
    C / (discount * forward) for k >= 0. Computed in log space, so it keeps
    its relative precision in the wings, where call minus intrinsic cancels."""
    k = np.asarray(k, dtype=float)
    if t == 0:
      return np.zeros_like(k)
    w, _, tv = self._slice(t, k)
    return np.exp(tv if tv is not None else _log_time_value(k, w))

  def iv(self, t, k):
    """Black IV, in decimals. In a gap that blends normalized calls, invert
    the blended call."""
    k = np.asarray(k, dtype=float)
    lo, hi, tv = self._slice(t, k)
    if hi is not None:
      lo = _invert(k, tv, np.minimum(lo, hi), np.maximum(lo, hi))
    if not np.all(np.isfinite(lo)) or np.any(lo <= 0):
      raise FloatingPointError("Cannot represent total variance at this point")
    return np.sqrt(lo / t)
