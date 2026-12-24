"""Spline families: the shape f of a slice w(k) = a^2 f(k/a).

A family fixes knots z_0 < ... < z_n and `size` basis functions phi_r,
cubic on each cell, C^1 at the knots and continued beyond the end knots by
their tangents. A parameter row is [a, beta_1, ..., beta_size], the level
a > 0 first, and f = constant + sum_r beta_r phi_r. The certificate
(exact.py) reads a family's exact cell coefficients; Surface, repair and
insert its float evaluation. LSCW's natural spline is `Natural`; CVI's
clamped cubic B-spline is `Clamped` (bspline.py).

A family is hashable and equal by content (it keys the repair's caches,
and surfaces compare it; the proofs are cached on its exact coefficients),
and provides:

- `knots`: the knots z_0 < ... < z_n, floats;
- `size`: parameters per row, the level excluded;
- `constant`: f's constant term, the integer 0 or 1;
- `names()`: the column names of a row, level first;
- `at(z, second=False)`: float matrices (len(z) x size) of the basis
  values and slopes in z (and curvatures if second), tangent beyond the
  end knots;
- `exact()`: (g, ticks, div, rows) as `exact.basis_coefficients` gives
  them: knots ticks/g, and rows[4*j+p][r]/div the coefficient of t^p,
  t = (z - z_j)/(z_{j+1} - z_j), on cell j of phi_r. All integers; it
  should be cached, as the certificate calls it often.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol, SupportsFloat

import numpy as np

from .bspline import Clamped
from .exact import basis_coefficients, parameter_names, validate_grid

__all__ = ["Basis", "Clamped", "Family", "Natural", "basis", "family_of"]

Exact = tuple[int, tuple[int, ...], int, tuple[tuple[int, ...], ...]]


class Family(Protocol):
  """The interface of a spline family; see the module docstring.

  `exact()` and `at()` must describe the same spline, and nothing checks
  that they do. The certificate proves the spline of `exact()`, which it
  checks to be C^1, and never calls `at()`; Surface, repair and insert
  evaluate `at()`. That the two agree is the family's responsibility: a
  family whose `at()` is another spline gets a certificate that says
  nothing about the surface it evaluates. Natural and Clamped are
  consistent: `at()` matches the exact spline to about 2e-14, and
  `exact()` equals, in rationals, the natural splines through the knot
  values that define Natural (tests/test_certificate.py) and the
  B-splines of the Cox-de Boor recursion for Clamped
  (tests/test_bspline.py).
  """

  @property
  def knots(self) -> tuple[float, ...]: ...

  @property
  def size(self) -> int: ...

  @property
  def constant(self) -> int: ...

  def names(self) -> tuple[str, ...]: ...

  def at(self, z: Any, second: bool = False) -> tuple[np.ndarray, ...]: ...

  def exact(self) -> Exact: ...

  def __hash__(self) -> int: ...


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
  (`exact.parameter_names`), with f = 1 + sum_r beta_r phi_r.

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

  def exact(self) -> Exact:
    return basis_coefficients(self.knots)


def family_of(x) -> Family:
  """x itself if it is a family, otherwise Natural(x) for a knot grid."""
  return x if hasattr(x, "exact") else Natural(x)
