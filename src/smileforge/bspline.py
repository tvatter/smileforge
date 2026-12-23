"""Clamped cubic B-spline family: CVI's slice basis with tangent wings.

On knots z_0 < ... < z_{n-1} the clamped knot vector repeats each end knot
four times, which gives n + 2 cubic B-splines in the order of the CVI
package's CVIBasis, so CVI's B-spline weights are this family's parameters.
The B-splines are C2 across interior knots; beyond the end knots each one
continues along its tangent, so a slice is C1 there and its second
derivative may jump at an end knot.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import pairwise
from math import isfinite, lcm
from typing import ClassVar, SupportsFloat

import numpy as np
from scipy.interpolate import BSpline

_DEGREE = 3


@dataclass(frozen=True, slots=True, init=False)
class Clamped:
  """Clamped cubic B-splines on binary64 knots, equal and hashed by them."""

  knots: tuple[float, ...]
  # f(z) is the weighted sum of the basis alone: no constant term.
  constant: ClassVar[int] = 0

  def __init__(self, knots: Iterable[SupportsFloat]):
    z = tuple(map(float, knots))
    if (
      len(z) < 4
      or not all(map(isfinite, z))
      or any(a >= b for a, b in pairwise(z))
    ):
      raise ValueError("Need at least 4 finite, strictly increasing knots")
    object.__setattr__(self, "knots", z)

  def __reduce__(self):
    return type(self), (self.knots,)

  @property
  def size(self) -> int:
    """Parameters per row, level excluded."""
    return len(self.knots) + 2

  def names(self) -> tuple[str, ...]:
    """Column names of a parameter row: level, then the weights."""
    return ("level", *(f"b{r}" for r in range(self.size)))

  def at(self, z, second=False):
    """Value and slope (and curvature if second) of every basis function at
    z: arrays of shape z.shape + (size,). Beyond the end knots each one
    follows its tangent: slope constant, curvature zero."""
    z = np.asarray(z, dtype=float)
    lo, hi = self.knots[0], self.knots[-1]
    end = np.clip(z, lo, hi)
    splines = _splines(self.knots)
    slope = splines[1](end)
    value = splines[0](end) + (z - end)[..., None] * slope
    if not second:
      return value, slope
    inside = ((z >= lo) & (z <= hi))[..., None]
    return value, slope, np.where(inside, splines[2](end), 0.0)

  def exact(self):
    """Exact cubic coefficients of every basis function on every cell, as
    exact.basis_coefficients gives them: (g, ticks, div, rows), knots
    ticks/g, and rows[4*j+p][r]/div the coefficient of t^p,
    t = (z - z_j)/(z_{j+1} - z_j), on cell j of basis function r."""
    return _coefficients(self.knots)


def _vector(z):
  """Clamped knot vector, as CVIBasis builds it."""
  return (z[0],) * _DEGREE + tuple(z) + (z[-1],) * _DEGREE


@lru_cache(maxsize=32)
def _splines(knots):
  # Every basis function at once: identity weights, one column per function.
  b = BSpline(np.array(_vector(knots)), np.eye(len(knots) + 2), _DEGREE, False)
  return b, b.derivative(1), b.derivative(2)


def _linear(a, b, p):
  """(a + b t) p(t) for a polynomial p in t, lowest degree first."""
  out = [a * c for c in p] + [F(0)]
  for i, c in enumerate(p):
    out[i + 1] += b * c
  return out


def _cell(t, j, h):
  """Cox-de Boor in t = (z - t[j+3])/h on knot span j of the clamped
  vector t: the polynomials of the B-splines j, ..., j+3, in that order."""
  m = j + _DEGREE
  base = t[m]
  b = [[F(1)]]
  for d in range(1, _DEGREE + 1):
    nxt = []
    for i in range(m - d, m + 1):
      p = [F(0)] * (d + 1)
      left, right = i - (m - d + 1), i - (m - d)
      # The first term needs B_{i,d-1}, the second B_{i+1,d-1}; both are
      # zero outside the d supported ones, and 0/0 terms are zero.
      if 0 <= left < d and t[i + d] > t[i]:
        s = t[i + d] - t[i]
        q = _linear((base - t[i]) / s, h / s, b[left])
        p = [x + y for x, y in zip(p, q)]
      if right < d and t[i + d + 1] > t[i + 1]:
        s = t[i + d + 1] - t[i + 1]
        q = _linear((t[i + d + 1] - base) / s, -h / s, b[right])
        p = [x + y for x, y in zip(p, q)]
      nxt.append(p)
    b = nxt
  return b


@lru_cache(maxsize=32)
def _coefficients(knots):
  z = tuple(F(x) for x in knots)
  t = _vector(z)
  size = len(z) + 2
  rows = []
  for j, (l, r) in enumerate(pairwise(z)):
    cell = [[F(0)] * size for _ in range(_DEGREE + 1)]
    for i, p in enumerate(_cell(t, j, r - l)):
      for power, c in enumerate(p):
        cell[power][j + i] = c
    rows.extend(cell)
  div = lcm(*(x.denominator for row in rows for x in row))
  g = lcm(*(x.denominator for x in z))
  return (
    g,
    tuple(int(x * g) for x in z),
    div,
    tuple(tuple(int(x * div) for x in row) for row in rows),
  )
