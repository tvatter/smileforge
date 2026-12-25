"""Spline families: the shape f of a slice w(k) = a^2 f(k/a).

A family fixes knots z_0 < ... < z_n and `size` basis functions phi_r,
cubic on each cell, C^1 at the knots and continued beyond the end knots by
their tangents. A parameter row is [a, beta_1, ..., beta_size], the level
a > 0 first, and f = constant + sum_r beta_r phi_r. The certificate
(exact.py) reads a family's exact cell coefficients; Surface and repair its
float evaluation. LSCW's natural spline is `Natural` (natural.py); CVI's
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
- `exact()`: (g, ticks, div, rows) as `natural.basis_coefficients` gives
  them: knots ticks/g, and rows[4*j+p][r]/div the coefficient of t^p,
  t = (z - z_j)/(z_{j+1} - z_j), on cell j of phi_r. All integers; it
  should be cached, as the certificate calls it often.
"""

from typing import Any, Protocol

import numpy as np

from .bspline import Clamped
from .natural import Natural, basis

__all__ = ["Clamped", "Family", "Natural", "basis", "family_of"]

Exact = tuple[int, tuple[int, ...], int, tuple[tuple[int, ...], ...]]


class Family(Protocol):
  """The interface of a spline family; see the module docstring.

  `exact()` and `at()` must describe the same spline, and nothing checks
  that they do. The certificate proves the spline of `exact()`, which it
  checks to be C^1, and never calls `at()`; Surface and repair evaluate
  `at()`. That the two agree is the family's responsibility: a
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


def family_of(x) -> Family:
  """x itself if it is a family, otherwise Natural(x) for a knot grid."""
  return x if hasattr(x, "exact") else Natural(x)
