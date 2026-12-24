"""Spline families: the natural spline as a family reproduces the grid path
exactly, and the certificate checks what a family hands it."""

import pickle
from dataclasses import dataclass, replace
from fractions import Fraction as F

import numpy as np
import pytest

from experiments.replay import DATA, FIXTURE_GRID, bars, to_iv
from smileforge import (
  Clamped,
  Natural,
  Rejected,
  Surface,
  Violation,
  certify,
  fit_lscw,
  insert,
  project,
)
from smileforge.exact import (
  basis_coefficients,
  clear_cache,
  parameter_names,
)
from smileforge.family import Basis, family_of
from smileforge.repair import _repair


def replay(panel):
  return np.loadtxt(DATA / f"replay_parameters_{panel}.csv", delimiter=",")


def outcome(family, rows):
  clear_cache()
  try:
    return certify(family, rows)
  except Rejected as e:
    return type(e).__name__, e.check, e.slice, e.k, str(e)


def test_natural_reproduces_the_grid_basis():
  for grid in (FIXTURE_GRID, (-4.0, -1.0, -0.25, 0.0, 0.25, 0.5, 2.0, 8.0)):
    family = Natural(list(grid))
    assert family.knots == grid
    assert family.size == len(grid) - 1
    assert family.constant == 1
    assert family.names() == parameter_names(grid)
    assert family.exact() == basis_coefficients(grid)
    z = np.linspace(grid[0] - 3, grid[-1] + 3, 501)
    for second in (False, True):
      got, want = family.at(z, second), Basis(grid).at(z, second)
      assert len(got) == len(want) == 2 + second
      for x, y in zip(got, want):
        assert x.tobytes() == y.tobytes()
  with pytest.raises(ValueError, match="contain zero"):
    Natural((-1.0, 0.5, 1.0))


def test_families_are_hashable_values():
  one, two = Natural(FIXTURE_GRID), Natural(np.array(FIXTURE_GRID))
  assert one == two
  assert hash(one) == hash(two)
  assert len({one, two, Natural(FIXTURE_GRID[:-1])}) == 2
  assert pickle.loads(pickle.dumps(one)) == one
  assert family_of(one) is one
  assert family_of(FIXTURE_GRID) == one
  with pytest.raises(AttributeError):
    one.knots = ()  # ty: ignore[invalid-assignment] (frozen on purpose)
  # Built from its knots, positionally or by name, as its repr shows.
  assert Natural(knots=FIXTURE_GRID) == one
  assert eval(repr(one)) == one
  with pytest.raises(TypeError, match="knot grid, not a Natural family"):
    Natural(one)  # ty: ignore[invalid-argument-type] (refused on purpose)


def test_certify_same_with_grid_or_family():
  for panel in "abcd":
    rows = replay(panel)
    want = outcome(FIXTURE_GRID, rows)
    assert outcome(Natural(FIXTURE_GRID), rows) == want
  bad = replay("b")[:3].copy()
  bad[1, 0] = 1.02 * bad[2, 0]
  want = outcome(FIXTURE_GRID, bad)
  assert want[0] == "Violation"
  assert outcome(Natural(FIXTURE_GRID), bad) == want
  with pytest.raises(Rejected, match="nonpositive level"):
    certify(Natural(FIXTURE_GRID), [[1.0] * (len(FIXTURE_GRID) - 1)])


def test_surface_insert_and_repair_same_with_grid_or_family():
  s = fit_lscw(to_iv(bars()), slices=0, term_sd=np.inf).surface
  g = s.grid
  assert s.family == Natural(g)
  t = Surface(s.times, s.parameters, Natural(g))
  assert t == s
  assert t.grid == g
  assert pickle.loads(pickle.dumps(t)) == t
  k = np.linspace(-0.5, 0.5, 41)
  for time in (s.times[0] / 2, s.times[2], 0.5 * (s.times[3] + s.times[4])):
    assert s.iv(time, k).tobytes() == t.iv(time, k).tobytes()
  one, two = insert(s, 4), insert(t, 4)
  assert one.rejected
  assert one == two
  x = np.array(s.parameters[3:6])
  x[1] = 0.5 * (x[0] + x[2])
  x[1, 0] = 1.02 * x[2, 0]
  x[:, 0] = np.log(x[:, 0])
  m = len(g)
  metric = np.broadcast_to(np.diag([100.0] + [1.0] * (m - 1)), (3, m, m))
  fixed = [True, False, True]
  y, steps = _repair(g, x, metric, fixed=fixed)
  z, again = _repair(Natural(g), x, metric, fixed=fixed)
  assert steps == again > 0
  assert y.tobytes() == z.tobytes()


def test_repair_can_hold_levels():
  s = fit_lscw(to_iv(bars()), slices=0).surface
  g, m = s.grid, len(s.grid)
  x = np.array(s.parameters[3:6])
  x[1] = 0.5 * (x[0] + x[2])
  x[1, 0] = np.sqrt(0.5 * (x[0, 0] ** 2 + x[2, 0] ** 2))
  x[1, 2] = x[1, 2] - 4.0  # far too little curvature: butterfly fails
  with pytest.raises(Rejected):
    certify(g, x)
  x[:, 0] = np.log(x[:, 0])
  # A metric that couples level and shape: held levels must still not move.
  block = np.eye(m)
  block[0, 1:] = block[1:, 0] = 0.1
  metric = np.broadcast_to(block, (3, m, m))
  y, steps = _repair(g, x, metric, fixed=[True, False, True], fixed_level=True)
  assert steps > 0
  assert y[[0, 2]].tobytes() == x[[0, 2]].tobytes()
  assert y[:, 0].tobytes() == x[:, 0].tobytes()
  y[:, 0] = np.exp(y[:, 0])
  assert certify(g, y)
  with pytest.raises(TypeError, match="bool"):
    _repair(g, x, metric, fixed_level=[True, True, True])
  with pytest.raises(ValueError, match="Expected a metric of shape"):
    _repair(g, x, np.eye(3 * m), fixed_level=True)
  # Holding nothing needs no per-slice metric: the banded factor of a
  # coupled metric (here the identity) is fine, and nothing changes.
  band = np.zeros((m + 1, 3 * m))
  band[0] = 1
  with pytest.raises(ValueError, match="per-slice metric"):
    _repair(g, x, band, fixed_level=True)
  y, steps = _repair(g, x, band)
  z, again = _repair(g, x, band, fixed=[False] * 3)
  assert steps == again > 0
  assert y.tobytes() == z.tobytes()


def test_fit_and_project_take_a_natural_family():
  q = to_iv(bars())
  r = fit_lscw(q, slices=0)
  g = r.surface.grid
  assert fit_lscw(q, grid=Natural(g), slices=0) == r
  p = replay("a")
  t = np.arange(1, len(p) + 1)
  assert project(t, p, Natural(FIXTURE_GRID)) == project(t, p, FIXTURE_GRID)
  family = Clamped((-3.0, -1.0, 0.0, 1.0, 3.0))
  with pytest.raises(ValueError, match="natural-spline grids only"):
    fit_lscw(q, grid=family)
  with pytest.raises(ValueError, match="natural-spline grids only"):
    project(t, p, family)
  # A warm start from another family says so, whatever grid is given.
  row = [1.0] * family.size
  s = Surface(r.surface.times[:2], [[0.1, *row], [0.2, *row]], family)
  for key in ("previous", "start", "prior_center"):
    for grid in (None, g):
      with pytest.raises(ValueError, match="warm start needs a natural"):
        fit_lscw(q, grid=grid, **{key: s})


@dataclass(frozen=True)
class Edited:
  """A natural family whose exact coefficients are edited: the certificate
  must refuse it rather than prove something else."""

  base: Natural
  rows: tuple = ()
  constant: object = 1
  scale: int = 1  # multiplies the exact knots' numerators and denominator
  shift: int = 0  # added to the numerator of the last exact knot

  @property
  def knots(self):
    return self.base.knots

  @property
  def size(self):
    return self.base.size

  def names(self):
    return self.base.names()

  def at(self, z, second=False):
    return self.base.at(z, second)

  def exact(self):
    g, ticks, div, rows = self.base.exact()
    ticks = tuple(t * self.scale for t in ticks)
    ticks = (*ticks[:-1], ticks[-1] + self.shift)
    return g * self.scale, ticks, div, self.rows or rows


def test_certificate_refuses_invalid_families():
  rows = replay("b")[:2]
  base = Natural(FIXTURE_GRID)
  assert certify(Edited(base), rows)
  assert certify(Edited(base, scale=3), rows)  # the same knots, exactly
  exact = list(map(list, base.exact()[3]))
  kink = [r.copy() for r in exact]
  kink[5][0] += 1  # slope of phi_0 at the start of cell 1
  short = [r[:-1] for r in exact]
  for bad, match in [
    (Edited(base, tuple(map(tuple, kink))), "not C1 at knot 1"),
    (Edited(base, tuple(map(tuple, short))), "Invalid spline family"),
    (Edited(base, constant=0.5), "Invalid spline family"),
    (Edited(base, constant=2), "Invalid spline family"),
    # Exact knots other than family.knots, which Surface and repair read.
    (Edited(base, shift=1), "knots differ"),
    (Edited(base, scale=3, shift=-1), "knots differ"),
  ]:
    with pytest.raises(Rejected, match=match):
      certify(bad, rows)
  assert replace(Edited(base), constant=0) != Edited(base)


@dataclass(frozen=True)
class Resized(Edited):
  """An edited family whose size is a float."""

  @property
  def size(self):
    return float(self.base.size)


def test_certificate_refuses_non_integer_entries():
  rows = replay("b")[:2]
  base = Natural(FIXTURE_GRID)
  exact = [list(r) for r in base.exact()[3]]
  i, j = next((i, j) for i, r in enumerate(exact) for j, x in enumerate(r) if x)
  zero = next(
    (i, j) for i, r in enumerate(exact) for j, x in enumerate(r) if not x
  )
  for entry in (float(exact[i][j]), bool(exact[zero[0]][zero[1]])):
    at = (i, j) if isinstance(entry, float) else zero
    # The same number, of the wrong type.
    bad = tuple(
      tuple(entry if (r, c) == at else x for c, x in enumerate(row))
      for r, row in enumerate(exact)
    )
    with pytest.raises(Rejected, match="Invalid spline family"):
      certify(Edited(base, bad), rows)
  with pytest.raises(Rejected, match="Invalid spline family"):
    certify(Resized(base), rows)


# Clamped cubic B-splines (CVI's slice basis) through the same machinery.
def clamped(knots, f):
  """A Clamped family and the least-squares weights of f on it on the knot
  range (exact for a quadratic)."""
  family = Clamped(knots)
  z = np.linspace(knots[0], knots[-1], 61)
  return family, np.linalg.lstsq(family.at(z)[0], f(z), rcond=None)[0]


def test_clamped_surface_certifies_and_inserts():
  family, b = clamped(
    (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0),
    lambda z: 1 + 0.05 * z * z,
  )
  s = Surface([0.25, 0.5], [[0.2, *b], [0.3, *b]], family)
  assert s.family == family
  with pytest.raises(AttributeError, match="Natural"):
    _ = s.grid
  k = np.linspace(-1.5, 1.5, 7)
  w = 0.04 * (1 + 0.05 * (k / 0.2) ** 2)
  inside = abs(k) <= 0.6
  np.testing.assert_allclose(s.iv(0.25, k)[inside], np.sqrt(w / 0.25)[inside])
  assert pickle.loads(pickle.dumps(s)) == s
  r = insert(s, 4)
  assert r.rejected == ()
  assert r.repairs == (0,)
  assert r.surface.family == family
  assert len(r.surface.times) == 6
  assert insert(s, 4, fixed_level=True) == r


@pytest.mark.parametrize(
  ("f", "check"),
  [
    (lambda z: 1 - 0.1 * z * z, "wing"),
    (lambda z: 1 + 0.05 * z * z - 0.4 * np.exp(-4 * z * z), "butterfly"),
  ],
)
def test_clamped_bad_slice_rejected_and_repaired(f, check):
  family, b = clamped((-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0), f)
  with pytest.raises(Rejected) as e:
    Surface([0.25], [[0.2, *b]], family)
  assert e.value.check == check
  x = np.array([[np.log(0.2), *b]])
  m = 1 + family.size
  y, steps = _repair(family, x, np.eye(m)[None], fixed_level=True)
  assert steps > 0
  assert y[0, 0] == x[0, 0]
  y[:, 0] = np.exp(y[:, 0])
  assert Surface([0.25], y, family).family == family


def test_clamped_without_zero_knot_repairs_calendar():
  # Asymmetric knots without zero: nothing may assume LSCW's grid.
  family, one = clamped((-2.5, -1.0, 0.5, 2.0, 3.5), lambda z: 1 + 0.05 * z * z)
  _, two = clamped(family.knots, lambda z: 0.3 + 0.02 * z * z)
  x = np.array([[0.2, *one], [0.3, *two]])
  with pytest.raises(Rejected) as e:
    certify(family, x)
  assert e.value.slice == 1
  x[:, 0] = np.log(x[:, 0])
  m = 1 + family.size
  metric = np.broadcast_to(np.eye(m), (2, m, m))
  y, steps = _repair(family, x, metric, fixed=[True, False], fixed_level=True)
  assert steps > 0
  assert y[0].tobytes() == x[0].tobytes()
  assert y[1, 0] == x[1, 0]
  y[:, 0] = np.exp(y[:, 0])
  assert certify(family, y)


def test_clamped_wing_checks_density_at_the_end_knot():
  # f = 1/8 + z^2/14 on [-3.5, 3.5] is a clamped cubic spline with f'' > 0
  # at the end knots: the end cells pass, but on the wing Q(0) < 0, so the
  # density is negative just beyond the end knot (Q_0 < 0 <= Q_1).
  fam = Clamped((-3.5, -1.0, 0.0, 1.0, 3.5))
  z = np.linspace(-3.5, 3.5, 200)
  beta = np.linalg.lstsq(fam.at(z)[0], 0.125 + z**2 / 14, rcond=None)[0]
  with pytest.raises(Rejected) as e:
    certify(fam, [(0.1, *map(float, beta))])
  assert e.value.check == "wing"


@pytest.mark.parametrize("fixed_level", [True, False])
def test_clamped_repair_fixes_density_at_the_end_knot(fixed_level):
  # The slice above: only Q_0, on the wing side of the end knots, fails.
  # Repair needs a row of its own for it, as the cell rows all pass.
  fam = Clamped((-3.5, -1.0, 0.0, 1.0, 3.5))
  z = np.linspace(-3.5, 3.5, 200)
  beta = np.linalg.lstsq(fam.at(z)[0], 0.125 + z**2 / 14, rcond=None)[0]
  x = np.array([[np.log(0.1), *beta]])
  m = 1 + fam.size
  y, steps = _repair(fam, x, np.eye(m)[None], fixed_level=fixed_level)
  assert steps > 0
  assert (y[0, 0] == x[0, 0]) == fixed_level
  y[:, 0] = np.exp(y[:, 0])
  assert certify(fam, y)


def wing(family, row, right):
  """Why a wing is invalid ("" if it is valid), from the definitions alone:
  the tangent of the end cell, an outward slope in [0, 2/a), and Q with
  f'' = 0, a quadratic in the distance beyond the end knot that is read off
  three exact values. No formula of the wing lemma is used, and so no sign
  convention for the end knot."""
  g, ticks, div, rows = family.exact()
  a, *beta = (F(x) for x in row)
  p = [
    sum(c * b for c, b in zip(r, beta, strict=True)) / div
    for r in (rows[-4:] if right else rows[:4])
  ]
  p[0] += family.constant
  h = F(ticks[-1] - ticks[-2] if right else ticks[1] - ticks[0], g)
  knot = F(ticks[-1] if right else ticks[0], g)
  v = sum(p) if right else p[0]
  slope = (p[1] + 2 * p[2] + 3 * p[3] if right else p[1]) / h
  out = 1 if right else -1

  def q(y):
    z = knot + out * y
    f = v + slope * (z - knot)
    return 4 * (2 * f - z * slope) ** 2 - (4 * f + a * a * f * f) * slope**2

  q0, q1, q2 = q(F(0)), q(F(1)), q(F(2))
  c2 = (q2 - 2 * q1 + q0) / 2
  c1 = q1 - q0 - c2
  assert q(F(7)) == q0 + 7 * c1 + 49 * c2  # a quadratic indeed
  if out * slope < 0:
    return "slope"
  if a * out * slope >= 2:
    return "lee"
  if q0 < 0:
    return "q0"
  return "vertex" if c1 < 0 and c1 * c1 > 4 * c2 * q0 else ""


POSITIVE = (0.5, 1.0, 2.0, 3.5)
NEGATIVE = (-3.5, -2.0, -1.0, -0.5)
ZERO_LEFT = (0.0, 0.5, 1.5, 3.0)
ZERO_RIGHT = (-3.0, -1.5, -0.5, 0.0)


@pytest.mark.parametrize(
  ("knots", "right", "row", "reason"),
  [
    # The first row of each one-sided family passes, but 2v - |knot| m in
    # place of 2v - knot f'(knot) would reject it.
    (POSITIVE, False, (0.09, 0.83, 0.51, 0.59, 0.32, 0.63, 0.76), ""),
    (POSITIVE, False, (0.84, 0.52, 0.5, 0.47, 0.67, 0.73, 0.79), ""),
    (POSITIVE, False, (0.11, 0.23, 0.24, 0.23, 0.24, 0.23, 0.24), "slope"),
    (POSITIVE, False, (1.22, 0.9, 0.42, 0.57, 0.73, 0.44, 0.53), "lee"),
    (POSITIVE, False, (0.22, 1.51, 0.79, 0.74, 1.16, 0.63, 0.63), "q0"),
    (POSITIVE, False, (0.05, 1.34, 0.74, 0.57, 1.04, 1.52, 1.59), "vertex"),
    (NEGATIVE, True, (0.13, 0.55, 0.51, 0.42, 0.7, 0.56, 1.09), ""),
    (NEGATIVE, True, (0.23, 0.17, 0.15, 0.16, 0.17, 0.19, 0.18), "slope"),
    (NEGATIVE, True, (0.67, 3.84, 3.68, 2.8, 3.55, 3.48, 4.92), "lee"),
    (NEGATIVE, True, (0.4, 0.97, 0.79, 0.68, 0.97, 0.75, 1.57), "q0"),
    (NEGATIVE, True, (0.37, 0.67, 0.65, 0.51, 0.7, 0.51, 1.09), "vertex"),
    (ZERO_LEFT, False, (0.2, 1.27, 1.0, 1.24, 1.14, 1.09, 1.23), ""),
    (ZERO_LEFT, False, (0.34, 0.2, 0.21, 0.09, 0.09, 0.19, 0.19), "slope"),
    (ZERO_LEFT, False, (1.44, 1.98, 1.63, 1.32, 1.54, 1.79, 1.99), "lee"),
    (ZERO_LEFT, False, (0.31, 0.81, 0.33, 0.42, 0.76, 0.51, 0.63), "q0"),
    (ZERO_LEFT, False, (0.89, 0.91, 0.62, 0.78, 0.91, 0.77, 0.87), "vertex"),
    (ZERO_RIGHT, True, (0.06, 0.59, 0.45, 0.63, 0.52, 0.42, 0.59), ""),
    (ZERO_RIGHT, True, (0.07, 0.49, 0.43, 0.48, 0.43, 0.5, 0.48), "slope"),
    (ZERO_RIGHT, True, (0.65, 1.24, 1.08, 0.52, 0.8, 0.68, 1.22), "lee"),
    (ZERO_RIGHT, True, (1.4, 0.33, 0.24, 0.24, 0.27, 0.14, 0.36), "q0"),
    (ZERO_RIGHT, True, (1.51, 0.31, 0.3, 0.69, 0.67, 0.42, 0.64), "vertex"),
  ],
)
def test_wings_with_end_knots_on_one_side_of_zero(knots, right, row, reason):
  # The note states the wing lemma for end knots on either side of zero.
  # Clamped does not ask for that: with every knot on one side, one wing
  # crosses the money, and an end knot can be zero itself. The certificate
  # must then decide that wing as the definitions do, on each way to fail.
  family = Clamped(knots)
  assert wing(family, row, right) == reason
  assert wing(family, row, not right) == ""
  if not reason:
    assert certify(family, [row])
    return
  with pytest.raises(Violation) as e:
    certify(family, [row])
  assert e.value.check == "wing"
  assert e.value.k == row[0] * knots[-1 if right else 0]


def test_repair_reads_the_end_cell_at_the_end_knot():
  # In binary64, 0.1 + 3 * ((0.3 - 0.1) / 3) > 0.3: the last node of the
  # last cell would land on the wing, where f'' = 0, while a clamped spline
  # curves on the cell. The repair's rows of Q, its Bernstein coefficients
  # from the values at each cell's nodes, must be the cell's all the same:
  # they reproduce Q / 16 inside each cell.
  from math import comb

  from smileforge.repair import _system

  knots = np.array([-2.0, -1.0, 0.0, 0.1, 0.3])
  assert knots[-2] + 3 * ((knots[-1] - knots[-2]) / 3) > knots[-1]
  fam = Clamped(knots)
  *_, nodes, T, H, J, K = _system(fam)
  assert (nodes >= knots[:-1, None]).all()
  assert (nodes <= knots[1:, None]).all()
  z = np.linspace(knots[0], knots[-1], 400)
  beta = np.linalg.lstsq(fam.at(z)[0], 0.125 + z**2 / 14, rcond=None)[0]
  a = 0.1

  def q16(z, f, d, dd):
    return (
      0.25 * (2 * f - z * d) ** 2
      - (4 * f + a * a * f * f) * d * d / 16
      + 0.5 * f * f * dd
    )

  coefficients = q16(nodes, H @ beta, J @ beta, K @ beta) @ T.T
  t = np.linspace(0.05, 0.95, 19)
  z = knots[:-1, None] + np.diff(knots)[:, None] * t
  q = q16(z, *(m @ beta for m in fam.at(z, second=True)))
  bernstein = np.array(
    [comb(10, j) * t**j * (1 - t) ** (10 - j) for j in range(11)]
  )
  np.testing.assert_allclose(coefficients @ bernstein, q, rtol=0, atol=1e-13)


@dataclass(frozen=True)
class Columns:
  """Some basis functions of a family, as a family of its own."""

  base: Clamped
  keep: tuple

  @property
  def knots(self):
    return self.base.knots

  @property
  def size(self):
    return len(self.keep)

  @property
  def constant(self):
    return self.base.constant

  def names(self):
    return ("level", *(self.base.names()[1 + r] for r in self.keep))

  def at(self, z, second=False):
    return tuple(m[..., list(self.keep)] for m in self.base.at(z, second))

  def exact(self):
    g, ticks, div, rows = self.base.exact()
    return g, ticks, div, tuple(tuple(r[c] for c in self.keep) for r in rows)


def test_cuts_list_edge_rows_only_at_curved_ends():
  from smileforge.repair import _system

  base = Clamped((-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0))
  # B-splines 0-2 curve at the left end knot, size-3 to size-1 at the
  # right one: without the first three, only the right end curves, and
  # only there does the repair have a row for Q at the end knot.
  family = Columns(base, tuple(range(3, base.size)))
  assert _system(base)[0].tolist() == [True, True]
  assert _system(family)[0].tolist() == [False, True]


def test_clamped_certificate_is_sound_on_random_rows():
  # Whenever the certificate accepts a random slice, a dense float check
  # of f > 0 and of the density factor g, on every cell and far into both
  # wings, finds nothing negative. Knot sets with 0 inside, at an end
  # and outside (k = 0 on a wing).
  rng = np.random.default_rng(0)
  far = np.geomspace(1e-9, 1e4, 300)
  for knots in (
    (-2.0, -1.0, 0.0, 1.0, 2.0),
    (-3.0, -0.75, 0.0, 0.5, 2.0),
    (0.25, 0.75, 1.5, 3.0),
    (-2.5, -1.25, -0.5, 0.0),
  ):
    family = Clamped(knots)
    z = np.linspace(knots[0], knots[-1], 41)
    zd = np.r_[np.linspace(knots[0], knots[-1], 4001), z[0] - far, z[-1] + far]
    at = family.at(zd, second=True)
    seen = {True: 0, False: 0}
    for _ in range(60):
      a = rng.uniform(0.05, 0.8)
      smile = 1 + rng.uniform(-0.4, 0.4) * z + rng.uniform(0, 0.15) * z * z
      beta = np.linalg.lstsq(family.at(z)[0], smile, rcond=None)[0]
      noise = rng.choice([0.0, 0.02, 0.1, 0.3])
      beta += rng.normal(scale=noise, size=family.size)
      try:
        certify(family, [[a, *beta]])
      except Rejected:
        seen[False] += 1
        continue
      seen[True] += 1
      f, d, dd = (m @ beta for m in at)
      w, wp, k = a * a * f, a * d, a * zd
      g = (1 - k * wp / (2 * w)) ** 2 - wp**2 / 4 * (1 / w + 0.25) + dd / 2
      assert f.min() > 0
      assert g.min() > -1e-10
    assert min(seen.values()) > 5  # both outcomes, often


def test_insert_makes_a_squared_linear_when_f0_varies():
  # For Clamped, f(0) is a parameter: the inserted slices interpolate a^2
  # linearly in time, as insert's docstring says, so the ATM total
  # variance a^2 f(0) of the inserted slices is not linear in time.
  family, one = clamped(
    (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0),
    lambda z: 1 + 0.05 * z * z,
  )
  _, two = clamped(family.knots, lambda z: 1.6 + 0.05 * z * z)
  s = Surface([0.25, 0.5], [[0.2, *one], [0.3, *two]], family)
  assert s.atm(0) == pytest.approx(0.04)
  assert s.atm(1) == pytest.approx(0.09 * 1.6)
  r = insert(s, 4)
  assert r.rejected == ()
  assert r.repairs == (0,)  # the levels are insert's, not a repair's
  q = r.surface
  t = np.array(q.times)
  u = (t - 0.25) / 0.25
  a = np.array(q.parameters)[:, 0]
  np.testing.assert_allclose(a**2, (1 - u) * 0.04 + u * 0.09, rtol=1e-14)
  theta = np.array([q.atm(i) for i in range(len(t))])
  line = (1 - u) * theta[0] + u * theta[-1]
  assert np.abs(theta - line)[1:-1].min() > 1e-3


class Scaled:
  """The basis of a natural spline times an integer. Its equality looks at
  the knots only, against the interface, which asks for equality by content:
  two scales compare equal."""

  constant = 1

  def __init__(self, base, scale):
    self.base, self.scale = base, scale
    self.knots, self.size = base.knots, base.size

  def names(self):
    return self.base.names()

  def at(self, z, second=False):
    return tuple(self.scale * m for m in self.base.at(z, second))

  def exact(self):
    g, ticks, div, rows = self.base.exact()
    return g, ticks, div, tuple(tuple(self.scale * x for x in r) for r in rows)

  def __hash__(self):
    return hash(self.knots)

  def __eq__(self, other):
    return isinstance(other, Scaled) and self.knots == other.knots


def test_nothing_is_shared_by_families_that_only_compare_equal():
  from smileforge.repair import _system, center_metric

  base = Natural((-2, -1, 0, 1, 2))
  one, forty = Scaled(base, 1), Scaled(base, 40)
  assert one == forty
  shape = (-0.05, 0.2, 0.1, 0.1)
  rows = [(0.3, *shape), (0.4, *shape)]
  # The first family's certificate says nothing about the second one.
  for n in (1, 2):
    assert certify(one, rows[:n])
    with pytest.raises(Violation) as e:
      certify(forty, rows[:n])
    assert e.value.check == "butterfly"
  # So are the repair's matrices: they are those of the family repaired.
  for f in (_system, center_metric):
    got = [f(family) for family in (one, forty)]
    assert not all(np.array_equal(x, y) for x, y in zip(*got))
