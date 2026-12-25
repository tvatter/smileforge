"""Certified surfaces: spline slices at the expiries and, between them, the
average of the two total volatilities along rays from the origin."""

from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise
from math import exp, expm1, isfinite, log1p, sqrt
from typing import SupportsFloat

import numpy as np
from scipy.special import log_ndtr

from .exact import certify
from .family import Family, Natural, family_of

# The steps of _average: those before it keeps a bracket (three are typical
# on market data, one call in thirty takes more than four), and all of them
# (at most 30 on 20,000 random pairs of wiggly slices).
_FREE, _STEPS = 4, 200


def _log_time_value(k, w):
  """Log Black price of the OTM side in forward units, by put-call symmetry."""
  if not ((w > 0) & (w < np.inf)).all():
    raise FloatingPointError("Unrepresentable total variance")
  x = np.abs(k)
  v = np.sqrt(w)
  ray, half = x / v, v / 2
  hi = log_ndtr(half - ray)
  lo = x + log_ndtr(-half - ray)
  if not (lo < hi).all():
    raise FloatingPointError("Black time value lost to cancellation")
  return np.minimum(k, 0) + hi + np.log(-np.expm1(lo - hi))


def _pieces(family, rows):
  """What a Surface evaluates between its expiries: the knots, the levels,
  the ATM total variances and the table of the slices. The total variance
  w = a^2 f of a slice is a cubic of z = k/a on each piece: its left wing,
  its cells and its right wing. A column of the table is one piece, those of
  a slice after those of the one before: the knot on its left (the first one
  for the left wing) and the coefficients of w in z less this knot, from the
  values and slopes of f at the knots."""
  z, rows = np.array(family.knots), np.array(rows)
  a, shapes = rows[:, 0], rows[:, 1:].T
  f, m = family.at(np.r_[0, z])  # at the money, then at the knots
  w = (a * a * (family.constant + f @ shapes)).T
  m = (a * a * (m @ shapes)).T
  theta, w, m = w[:, 0].tolist(), w[:, 1:], m[:, 1:]
  h = np.diff(z)
  r = np.diff(w) / h
  c = np.zeros((5, len(rows), len(z) + 1))
  c[0] = np.r_[z[0], z]
  c[1], c[2] = np.c_[w[:, 0], w], np.c_[m[:, 0], m]
  c[3, :, 1:-1] = (3 * r - 2 * m[:, :-1] - m[:, 1:]) / h
  c[4, :, 1:-1] = (m[:, :-1] + m[:, 1:] - 2 * r) / h**2
  return z, a, theta, c.reshape(5, -1)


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
  a knot grid means LSCW's natural spline, natural.Natural(grid).
  Normalized prices are in units of discounted forward. Supported terms
  start at zero and end at the final expiry. No extrapolation after that.

  Between two expiries, the total volatility V = sqrt(w) is averaged along
  rays: at the points of the two slices with the same k/V, and at the same
  k/V, it is (1 - u) V_0 + u V_1, with one weight u for all strikes
  (`weight`). Before the first expiry it is the same average with V_0 = 0,
  which keeps the smile's shape: w(t, k) = s w_1(k / sqrt(s)), s = t / T_1.
  """

  times: tuple[float, ...]
  parameters: tuple[tuple[float, ...], ...]
  family: Family
  _pieces: tuple = field(init=False, repr=False, compare=False)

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
    object.__setattr__(self, "_pieces", _pieces(family, p))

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

  def _average(self, i, u, x, k):
    """Total variance V^2 at the strikes k of the average along rays of
    slices i - 1 and i, with weight u on slice i. x is (V_1 - V_0)/V at the
    money.

    The ray through (k, V) meets the two smiles at the strikes k V_0/V and
    k V_1/V, that is k s_0 and k s_1 with s_0 = 1 - u x, s_1 = 1 + (1 - u) x
    and x = (V_1 - V_0)/V. Conversely, the rays through the points of the
    two smiles at k s_0 and k s_1 are at the heights V_0/s_0 and V_1/s_1 at
    k, and x is right where these agree: this height is V. On certified
    slices |k|/V increases with |k|, so that s^2/V_i^2 increases with s, and
    s_1^2/V_1^2 - s_0^2/V_0^2 with x. It is at most zero at x = 0, for V_0
    is at most V_1 at each strike, and positive at x = 1/u, where s_0 = 0.
    Newton steps on it start from the x of the money, exact for smiles of
    the same shape. They can cycle where a ray is almost tangent to a smile:
    after a few steps, one that leaves the bracket of the root, or is not
    half as long as the one before, gives way to a bisection. The steps stop
    below 1e-7, or 1e-13 x for a large x, whose rounding can exceed 1e-7, and
    the last one enters the result to first order: the error left is of the
    order of its square."""
    knots, a, _, table = self._pieces
    both = np.array([[i - 1], [i]])
    first, k = both * (len(knots) + 1), k / a[both]
    side, share = np.array([[-u], [1 - u]]), np.array([[u], [1 - u]])
    lo, hi, last = 0, 1 / u, np.inf
    for n in range(_STEPS):
      s = 1 + side * x
      z = k * s
      piece = knots.searchsorted(z, "right") + first
      left, p, q, c, d = table.take(piece, axis=1)
      # w = p + q h + c h^2 + d h^3 at h = z - left, and its slope m.
      h = z - left
      d = d * h
      c = c + d
      m = q + h * c
      w = p + h * m
      m = m + h * (c + d)
      # The inverse squares s^2/w of the heights, and their slopes in x (of
      # the first one, minus the slope).
      r = s / w
      (y0, y1), (d0, d1) = s * r, share * r * (2 - k * m * r)
      gap, slope = y0 - y1, d0 + d1
      step = gap / slope
      size = abs(step)
      done = size < np.maximum(1e-7, 1e-13 * x)
      if done.all():
        return 1 / (y0 - d0 * step)
      if n < _FREE:
        x = np.minimum(np.maximum(x + step, lo), hi)
      else:
        lo, hi = np.where(gap > 0, x, lo), np.where(gap > 0, hi, x)
        x = x + step
        good = done | (lo < x) & (x < hi) & (2 * size <= last)
        x = np.where(good, x, (lo + hi) / 2)
        last = np.where(good, size, np.inf)
    raise FloatingPointError("Cannot interpolate the volatility at a strike")

  def _variance(self, t, k):
    """Total variance at t; on an expiry, that of its slice bit for bit."""
    if not 0 < t <= self.times[-1]:
      raise ValueError("Use 0 < T <= last expiry")
    i = bisect_left(self.times, t)
    if t == self.times[i]:
      return self._at(i, k)
    if i == 0:
      s = t / self.times[0]
      return s * self._at(0, k / sqrt(s))
    u, x = self._money(t, i)
    if u >= 1:  # within rounding of the expiry: a step could divide by 0
      return self._at(i, k)
    return self._average(i, u, x, np.ravel(k)).reshape(np.shape(k))

  def _money(self, t, i):
    """The weight u of slice i at T_{i-1} < t < T_i (weight), and
    (V_1 - V_0)/V at the money for the slices i - 1 and i."""
    (t0, t1), (w0, w1) = self.times[i - 1 : i + 1], map(self.atm, (i - 1, i))
    s = log1p((t - t0) / t0) / log1p((t1 - t0) / t0)
    rise = log1p((w1 - w0) / w0) / 2  # log(V_1 / V_0)
    # V = V_0 exp(s rise) at the money, and u = (V - V_0) / (V_1 - V_0).
    u = expm1(s * rise) / expm1(rise) if rise else s
    return u, expm1(rise) / exp(s * rise)

  def atm(self, i):
    """ATM total variance theta = w(0) = a^2 f(0) of slice i; positive on a
    certified surface. For LSCW's natural spline f(0) = 1, and theta = a^2."""
    return self._pieces[2][i]

  def weight(self, t, i):
    """Weight u of slice i in the averages at T_{i-1} < t < T_i.

    At the money the average is (1 - u) sqrt(theta_{i-1}) + u sqrt(theta_i),
    theta being the ATM total variance (atm): this u makes it the root of
    the theta(t) that is a power of t between the two, so that a constant
    ATM volatility stays constant. Any weight increasing from 0 to 1 in t
    keeps the surface arbitrage-free."""
    return self._money(t, i)[0]

  def call(self, t, k):
    """C / (discount * forward), with k = log(K/F(T))."""
    k = _strikes(t, k)
    intrinsic = -np.expm1(np.minimum(k, 0))
    return intrinsic if t == 0 else intrinsic + self.otm(t, k)

  def otm(self, t, k):
    """Out-of-the-money normalized price: P / (discount * forward) for k < 0,
    C / (discount * forward) for k >= 0. Computed in log space, so it keeps
    its relative precision in the wings, where call minus intrinsic cancels."""
    k = _strikes(t, k)
    if t == 0:
      return np.zeros_like(k)
    return np.exp(_log_time_value(k, self._variance(t, k)))

  def iv(self, t, k):
    """Black IV, in decimals."""
    w = self._variance(t, _strikes(t, k))
    if not ((w > 0) & (w < np.inf)).all():
      raise FloatingPointError("Cannot represent total variance at this point")
    return np.sqrt(w / t)
