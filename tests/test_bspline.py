"""Clamped cubic B-spline family: exact coefficients against SciPy, continuity,
tangent wings, identity."""

import copy
import pickle
from fractions import Fraction as F
from itertools import pairwise

import numpy as np
import pytest
from scipy.interpolate import BSpline

from smileforge.bspline import Clamped


def asinh_knots(lo, hi, n):
  # Evenly in asinh(z), 0 among them, as CVI's paper knots.
  z = np.sinh(np.linspace(np.arcsinh(lo), np.arcsinh(hi), n))
  z[np.argmin(np.abs(z))] = 0.0
  return z


def random_knots(rng):
  n = int(rng.integers(4, 14))
  z = np.sort(rng.uniform(-4, 3, n) * rng.uniform(0.1, 2))
  return z if np.all(np.diff(z) > 0) else random_knots(rng)


KNOTS = [
  (-1.0, 0.0, 1.0, 2.0),
  (-3.0, -0.5, -0.25, 0.0, 0.25, 1.5),
  tuple(asinh_knots(-3.3, 2.1, 20)),
  tuple(asinh_knots(-12.0, 4.0, 15)),
  *(tuple(random_knots(np.random.default_rng(s))) for s in range(6)),
]


def reference(knots, nu=0):
  """SciPy's B-splines on the clamped vector, one per column."""
  z = np.asarray(knots)
  t = np.r_[[z[0]] * 3, z, [z[-1]] * 3]
  return BSpline(t, np.eye(len(z) + 2), 3, extrapolate=False).derivative(nu)


def polynomials(family):
  """Exact coefficient lists [c0..c3] per cell and basis function."""
  g, ticks, div, rows = family.exact()
  z = [F(x, g) for x in ticks]
  cells = [
    [[F(rows[4 * j + p][r], div) for p in range(4)] for r in range(family.size)]
    for j in range(len(z) - 1)
  ]
  return z, cells


def horner(c, t, nu=0):
  """nu-th derivative in t of sum c[p] t^p."""
  for _ in range(nu):
    c = [p * x for p, x in enumerate(c)][1:]
  out = F(0)
  for x in reversed(c):
    out = out * t + x
  return out


@pytest.mark.parametrize("knots", KNOTS)
def test_exact_format(knots):
  family = Clamped(knots)
  g, ticks, div, rows = family.exact()
  assert all(type(x) is int for x in (g, div, *ticks))
  assert all(type(x) is int for row in rows for x in row)
  assert [F(x, g) for x in ticks] == [F(x) for x in knots]
  assert len(rows) == 4 * (len(knots) - 1)
  assert all(len(row) == family.size for row in rows)
  # Partition of unity, exactly: the weights sum to 1 on every cell.
  for j in range(len(knots) - 1):
    sums = [sum(rows[4 * j + p]) for p in range(4)]
    assert sums == [div, 0, 0, 0]


@pytest.mark.parametrize("knots", KNOTS)
def test_exact_matches_scipy(knots):
  family = Clamped(knots)
  z, cells = polynomials(family)
  for j, (l, r) in enumerate(pairwise(z)):
    h = r - l
    for u in (0.0, 1 / 7, 0.5, 0.9, 1.0):
      x = float(l + F(u) * h)
      t = (F(x) - l) / h
      for nu in range(3):
        ref = reference(knots, nu)(min(x, knots[-1]))
        got = [float(horner(c, t, nu) / h**nu) for c in cells[j]]
        scale = max(1.0, float(np.abs(ref).max()))
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * scale)


def cox_de_boor(t, i, d, x):
  """B_{i,d}(x) on the knot vector t, by the recursion itself, in
  rationals; 0/0 terms are zero, and B_{i,0} is the indicator of
  [t_i, t_{i+1})."""
  if d == 0:
    return F(int(t[i] <= x < t[i + 1]))
  out = F(0)
  if t[i + d] > t[i]:
    out += (x - t[i]) / (t[i + d] - t[i]) * cox_de_boor(t, i, d - 1, x)
  if t[i + d + 1] > t[i + 1]:
    s = t[i + d + 1] - t[i + 1]
    out += (t[i + d + 1] - x) / s * cox_de_boor(t, i + 1, d - 1, x)
  return out


@pytest.mark.parametrize("knots", KNOTS)
def test_exact_matches_cox_de_boor_in_rationals(knots):
  # An independent construction: the B-splines by the Cox-de Boor
  # recursion over the clamped vector of the exact knots, evaluated at
  # rational points of each cell, against exact()'s cell polynomials.
  family = Clamped(knots)
  z, cells = polynomials(family)
  assert z == [F(x) for x in knots]
  t = [z[0]] * 3 + z + [z[-1]] * 3
  for j, (l, r) in enumerate(pairwise(z)):
    for u in (F(0), F(1, 7), F(1, 3), F(1, 2), F(5, 6)):
      x = l + u * (r - l)
      want = [cox_de_boor(t, i, 3, x) for i in range(family.size)]
      assert [horner(c, u) for c in cells[j]] == want


@pytest.mark.parametrize("knots", KNOTS)
def test_c2_across_interior_knots(knots):
  z, cells = polynomials(Clamped(knots))
  for j in range(1, len(z) - 1):
    hl, hr = z[j] - z[j - 1], z[j + 1] - z[j]
    for left, right in zip(cells[j - 1], cells[j]):
      for nu in range(3):
        assert horner(left, F(1), nu) / hl**nu == horner(right, F(0), nu) / (
          hr**nu
        )


@pytest.mark.parametrize("knots", KNOTS)
def test_tangent_wings(knots):
  family = Clamped(knots)
  z, cells = polynomials(family)
  lo, hi = knots[0], knots[-1]
  # Exact end values and slopes, from the outer cells.
  h0, h1 = z[1] - z[0], z[-1] - z[-2]
  start = [(horner(c, F(0)), horner(c, F(0), 1) / h0) for c in cells[0]]
  end = [(horner(c, F(1)), horner(c, F(1), 1) / h1) for c in cells[-1]]
  for side, base, ends in ((-1, lo, start), (1, hi, end)):
    d = side * np.array([0.0, 1e-9, 0.3, 2.0, 50.0])
    v, s, c = family.at(base + d, second=True)
    value = np.array([float(x) for x, _ in ends])
    slope = np.array([float(y) for _, y in ends])
    scale = 1 + np.abs(d)[:, None]
    assert np.all(np.abs(v - value - d[:, None] * slope) <= 1e-12 * scale)
    np.testing.assert_allclose(s, np.broadcast_to(slope, s.shape), atol=1e-12)
    assert np.all(c[1:] == 0)
  # The left end has value 1 on b0 alone, the right end on the last one.
  assert [x for x, _ in start] == [1] + [0] * (family.size - 1)
  assert [x for x, _ in end] == [0] * (family.size - 1) + [1]


@pytest.mark.parametrize("knots", KNOTS)
def test_at_matches_scipy_inside(knots):
  family = Clamped(knots)
  x = np.r_[np.linspace(knots[0], knots[-1], 301), knots]
  out = family.at(x, second=True)
  for nu, got in enumerate(out):
    ref = reference(knots, nu)(x)
    assert np.all(np.abs(got - ref) <= 1e-12 * (1 + np.abs(ref)))
  v, s, c = out
  np.testing.assert_allclose(v.sum(1), 1, rtol=0, atol=1e-14)
  np.testing.assert_allclose(s.sum(1), 0, rtol=0, atol=1e-10)
  np.testing.assert_allclose(c.sum(1), 0, rtol=0, atol=1e-8)


def test_at_shapes():
  family = Clamped(KNOTS[1])
  z = np.linspace(-5, 5, 12).reshape(3, 4)
  v, s = family.at(z)
  assert v.shape == s.shape == (3, 4, family.size)
  assert all(x.shape == (family.size,) for x in family.at(0.1, second=True))
  # The tangent of a partition of unity is one everywhere.
  np.testing.assert_allclose(v.sum(-1), 1, atol=1e-13)


def test_matches_cvi_basis():
  basis = pytest.importorskip("cvi.basis")
  knots = KNOTS[2]
  cvi = basis.CVIBasis(np.array(knots))
  family = Clamped(knots)
  x = np.linspace(knots[0], knots[-1], 201)
  for nu, got in enumerate(family.at(x, second=True)):
    np.testing.assert_allclose(got, cvi.design_matrix(x, nu), atol=1e-12)


def test_identity():
  a = Clamped([-1, 0, 1, 2])
  b = Clamped(np.array([-1.0, 0.0, 1.0, 2.0]))
  assert a == b
  assert hash(a) == hash(b)
  assert len({a, b, Clamped([-1, 0, 1, 3])}) == 2
  assert a != Clamped([-1, 0, 1, 3])
  assert a.knots == (-1.0, 0.0, 1.0, 2.0)
  assert all(type(x) is float for x in b.knots)
  assert a.size == 6
  assert a.constant == 0
  assert a.names() == ("level", "b0", "b1", "b2", "b3", "b4", "b5")
  assert pickle.loads(pickle.dumps(a)) == a
  assert copy.deepcopy(a) == a
  with pytest.raises(AttributeError):
    a.knots = (0.0, 1.0, 2.0, 3.0)  # ty: ignore[invalid-assignment]
  # Equal families share one cached proof table.
  assert a.exact() is b.exact()


@pytest.mark.parametrize(
  "knots",
  [(0, 1, 2), (0, 1, 1, 2), (0, 2, 1, 3), (0, 1, 2, np.nan), (0, 1, 2, np.inf)],
)
def test_rejects_bad_knots(knots):
  with pytest.raises(ValueError, match="knots"):
    Clamped(knots)
