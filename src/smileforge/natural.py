"""Natural cubic spline family: LSCW's slice basis with tangent wings.

On a grid of knots that contains 0, f is the natural spline with f(0) = 1
whose secant slopes on the cells are the parameters: a skew and a curvature for
the two cells next to 0, an outward slope for each of the others. As f'' = 0 at
the end knots, f is C2 there too. The small linear system for a new knot grid
is solved once over the rationals.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import pairwise
from math import isfinite, lcm
from typing import SupportsFloat

import numpy as np


def validate_grid(grid):
  z = tuple(map(float, grid))
  if (
    not all(map(isfinite, z))
    or 0 not in z
    or any(a >= b for a, b in pairwise(z))
  ):
    raise ValueError("Grid must increase strictly and contain zero")
  i = z.index(0)
  if i < 2 or len(z) - i < 3 or z[i + 1] != -z[i - 1]:
    raise ValueError("Need two knots per wing and symmetric nearest knots")
  return z


def parameter_names(grid):
  """Column names of a parameter row: level, then the shape parameters."""
  i = grid.index(0)
  return (
    "level",
    "skew",
    "curv",
    *(
      side + str(j)
      for j in range(1, len(grid))
      for side, count in (("put", i), ("call", len(grid) - 1 - i))
      if j < count
    ),
  )


def _pieces(z, col):
  # Coefficients in t=(z-z_i)/h_i of the basis function of one shape
  # parameter (that parameter 1, the others 0).
  n = len(z)
  i = z.index(0)
  h = [r - l for l, r in pairwise(z)]
  slope = [F(0)] * (n - 1)
  if col == "skew":
    slope[i - 1] = slope[i] = F(1)
  elif col == "curv":
    slope[i - 1], slope[i] = -h[i] / 2, h[i] / 2
  elif col.startswith("put"):
    slope[i - 1 - int(col[3:])] = F(-1)
  else:
    slope[i + int(col[4:])] = F(1)
  y = [F(0)]
  for width, s in zip(h, slope):
    y.append(y[-1] + width * s)
  y = [v - y[i] for v in y]
  # Thomas algorithm for natural second derivatives, with zero endpoints.
  r, u = [F(0)] * n, [F(0)] * n
  for j in range(1, n - 1):
    d = 2 * (h[j - 1] + h[j]) - h[j - 1] * u[j - 1]
    u[j] = h[j] / d
    r[j] = (6 * (slope[j] - slope[j - 1]) - h[j - 1] * r[j - 1]) / d
  for j in range(n - 2, 0, -1):
    r[j] -= u[j] * r[j + 1]
  out = []
  for j, width in enumerate(h):
    c = width**2 * r[j] / 2
    d = width**2 * (r[j + 1] - r[j]) / 6
    out.extend([y[j], y[j + 1] - y[j] - c - d, c, d])
  return out


@lru_cache(maxsize=32)
def basis_coefficients(grid):
  """Exact cubic coefficients of every basis function on every cell.

  Returns (g, ticks, div, rows): knots are ticks/g, and rows[4*j+p][r]/div is
  the coefficient of t^p on cell j of the basis function of shape
  parameter r."""
  z = tuple(F(x) for x in validate_grid(grid))
  cols = [_pieces(z, c) for c in parameter_names(z)[1:]]
  div = lcm(*(x.denominator for col in cols for x in col))
  g = max(x.denominator for x in z)
  rows = tuple(tuple(int(x * div) for x in row) for row in zip(*cols))
  return g, tuple(int(x * g) for x in z), div, rows


class Basis:
  """Float evaluation of the natural-spline basis of a grid, from its exact
  cell coefficients, with tangent continuation beyond the end knots."""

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


@dataclass(frozen=True, slots=True, init=False)
class Natural:
  """LSCW's family: the natural cubic spline on a grid that contains 0,
  parametrized by level, skew, curvature and wing slopes
  (`parameter_names`), with f = 1 + sum_r beta_r phi_r.

  Built from the knot grid itself, Natural(knots), as its repr shows; to
  take either a grid or a family, use family_of."""

  knots: tuple[float, ...]

  def __init__(self, knots: Iterable[SupportsFloat]):
    if hasattr(knots, "exact"):
      raise TypeError(
        f"Natural takes a knot grid, not a {type(knots).__name__} family"
      )
    object.__setattr__(self, "knots", validate_grid(knots))

  @property
  def size(self) -> int:
    return len(self.knots) - 1

  @property
  def constant(self) -> int:
    return 1

  def names(self) -> tuple[str, ...]:
    return parameter_names(self.knots)

  def at(self, z, second=False):
    return basis(self.knots).at(z, second)

  def exact(self):
    return basis_coefficients(self.knots)
