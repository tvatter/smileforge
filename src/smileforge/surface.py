"""Certified surfaces: spline slices at the expiries and continuous-time
interpolation of normalized calls between them."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from math import erf, isfinite, sqrt
from typing import SupportsFloat

import numpy as np
from scipy.special import log_ndtr

from .exact import certify
from .family import Family, Natural, family_of

_LOG_SQRT2PI = 0.5 * np.log(2 * np.pi)
# Newton step budget of _invert; it stops earlier once the steps vanish.
_NEWTON_STEPS = 60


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


def _invert(k, tv, lo, hi):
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
  for _ in range(_NEWTON_STEPS):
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


def _strikes(t, k):
  """k as an array, once t is checked to be one maturity and k finite."""
  if np.ndim(t):
    raise ValueError("Expected a single maturity: call once per maturity")
  k = np.asarray(k, dtype=float)
  if not np.isfinite(k).all():
    raise ValueError("Expected finite log-forward strikes")
  return k


@dataclass(frozen=True, slots=True, init=False)
class Surface:
  """Only certified parameter tuples can construct an instance.

  Each row is a slice w(k) = a^2 f(k/a) of the spline family (family.py);
  a knot grid means LSCW's natural spline, family.Natural(grid).
  Normalized prices are in units of discounted forward. Supported terms
  start at zero and end at the final expiry. No extrapolation after that.
  """

  times: tuple[float, ...]
  parameters: tuple[tuple[float, ...], ...]
  family: Family

  def __init__(
    self,
    times: Iterable[SupportsFloat],
    parameters: Iterable[Iterable[SupportsFloat]],
    family: Family | Iterable[SupportsFloat],
  ):
    # Any sequences or arrays are accepted; they are stored as float tuples.
    family = family_of(family)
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
    certify(family, p)
    object.__setattr__(self, "family", family)
    object.__setattr__(self, "times", times)
    object.__setattr__(self, "parameters", p)

  # Pickling and copying rebuild through the constructor, so a copy is
  # certified again; a state applied to an instance is certified first.
  def __reduce__(self):
    return type(self), (self.times, self.parameters, self.family)

  def __getstate__(self):
    return self.times, self.parameters, self.family

  def __setstate__(self, state):
    Surface.__init__(self, *state)

  @property
  def grid(self) -> tuple[float, ...]:
    """The knot grid of a natural-spline (LSCW) surface, family.knots.

    Other families have no grid: for them it raises AttributeError, as a
    grid means the natural spline wherever a family is expected
    (Surface(times, parameters, surface.grid) is then the same surface)."""
    if not isinstance(self.family, Natural):
      name = type(self.family).__name__
      raise AttributeError(
        f"Only a Natural family has a grid, not {name}; use family.knots"
      )
    return self.family.knots

  def _at(self, i, k):
    a, *b = self.parameters[i]
    family = self.family
    return a * a * (family.constant + family.at(k / a)[0] @ b)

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

  def atm(self, i):
    """ATM total variance theta = w(0) = a^2 f(0) of slice i, from the
    family's float evaluation; positive on a certified surface. For LSCW's
    natural spline f(0) = 1, and theta = a^2."""
    a, *b = self.parameters[i]
    f0 = float(self.family.constant + self.family.at(np.zeros(1))[0][0] @ b)
    return a**2 * f0

  def weight(self, t, i):
    """Strike-independent weight of expiry i at T_{i-1} < t < T_i.

    Blend normalized calls as in Gatheral-Jacquier (2014, Lemma 5.1), with
    alpha matching the ATM call c(theta) = erf(sqrt(theta/8)) at theta(t),
    the ATM total variance theta = a^2 f(0) (atm) linear in t, whatever the
    family: the blend's ATM call is then the call of the interpolated ATM
    variance. Their weight is linear in sqrt(theta), which is only nearly
    ATM-consistent; it is the short-maturity limit of this one. Any weight
    increasing from 0 to 1 in t keeps the surface arbitrage-free. ATM
    variances that do not increase fall back to linear time weights."""
    u = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
    lo, hi = self.atm(i - 1), self.atm(i)

    def c(theta):
      return erf(sqrt(theta / 8))

    if not hi > lo or not c(hi) > c(lo):
      return u
    return (c(lo + u * (hi - lo)) - c(lo)) / (c(hi) - c(lo))

  def call(self, t, k):
    """C / (discount * forward), with k = log(K/F(T))."""
    k = _strikes(t, k)
    intrinsic = -np.expm1(np.minimum(k, 0))
    if t == 0:
      return intrinsic
    w, _, tv = self._slice(t, k)
    return intrinsic + np.exp(tv if tv is not None else _log_time_value(k, w))

  def otm(self, t, k):
    """Out-of-the-money normalized price: P / (discount * forward) for k < 0,
    C / (discount * forward) for k >= 0. Computed in log space, so it keeps
    its relative precision in the wings, where call minus intrinsic cancels."""
    k = _strikes(t, k)
    if t == 0:
      return np.zeros_like(k)
    w, _, tv = self._slice(t, k)
    return np.exp(tv if tv is not None else _log_time_value(k, w))

  def iv(self, t, k):
    """Black IV, in decimals. Between maturities invert the normalized call."""
    k = _strikes(t, k)
    lo, hi, tv = self._slice(t, k)
    if hi is not None:
      lo = _invert(k, tv, np.minimum(lo, hi), np.maximum(lo, hi))
    if not np.all(np.isfinite(lo)) or np.any(lo <= 0):
      raise FloatingPointError("Cannot represent total variance at this point")
    return np.sqrt(lo / t)
