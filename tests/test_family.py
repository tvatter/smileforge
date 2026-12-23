"""Spline families: the natural spline as a family reproduces the grid path
exactly, and the certificate checks what a family hands it."""

import pickle
from dataclasses import dataclass, replace

import numpy as np
import pytest

from experiments.replay import DATA, FIXTURE_GRID, bars, to_iv
from smileforge import Natural, Rejected, Surface, certify, fit, refine
from smileforge.exact import (
  basis_coefficients,
  clear_cache,
  parameter_names,
)
from smileforge.family import Basis, family_of
from smileforge.repair import repair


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


def test_surface_refine_and_repair_same_with_grid_or_family():
  s = fit(to_iv(bars()), slices=0, term_sd=np.inf).surface
  g = s.grid
  assert s.family == Natural(g)
  t = Surface(s.times, s.parameters, Natural(g))
  assert t == s
  assert t.grid == g
  assert pickle.loads(pickle.dumps(t)) == t
  k = np.linspace(-0.5, 0.5, 41)
  for time in (s.times[0] / 2, s.times[2], 0.5 * (s.times[3] + s.times[4])):
    assert s.iv(time, k).tobytes() == t.iv(time, k).tobytes()
  one, two = refine(s, 4), refine(t, 4)
  assert one.rejected
  assert one == two
  x = np.array(s.parameters[3:6])
  x[1] = 0.5 * (x[0] + x[2])
  x[1, 0] = 1.02 * x[2, 0]
  x[:, 0] = np.log(x[:, 0])
  m = len(g)
  metric = np.broadcast_to(np.diag([100.0] + [1.0] * (m - 1)), (3, m, m))
  fixed = [True, False, True]
  y, steps = repair(g, x, metric, fixed=fixed)
  z, again = repair(Natural(g), x, metric, fixed=fixed)
  assert steps == again > 0
  assert y.tobytes() == z.tobytes()


def test_repair_can_hold_levels():
  s = fit(to_iv(bars()), slices=0).surface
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
  y, steps = repair(g, x, metric, fixed=[True, False, True], fixed_level=True)
  assert steps > 0
  assert y[[0, 2]].tobytes() == x[[0, 2]].tobytes()
  assert y[:, 0].tobytes() == x[:, 0].tobytes()
  y[:, 0] = np.exp(y[:, 0])
  assert certify(g, y)
  with pytest.raises(ValueError, match="level flag"):
    repair(g, x, metric, fixed_level=[True, False])
  with pytest.raises(ValueError, match="per-slice metric"):
    repair(g, x, np.eye(3 * m), fixed_level=True)


@dataclass(frozen=True)
class Edited:
  """A natural family whose exact coefficients are edited: the certificate
  must refuse it rather than prove something else."""

  base: Natural
  rows: tuple = ()
  constant: object = 1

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
    return g, ticks, div, self.rows or rows


def test_certificate_refuses_invalid_families():
  rows = replay("b")[:2]
  base = Natural(FIXTURE_GRID)
  assert certify(Edited(base), rows)
  exact = list(map(list, base.exact()[3]))
  kink = [r.copy() for r in exact]
  kink[5][0] += 1  # slope of phi_0 at the start of cell 1
  short = [r[:-1] for r in exact]
  for bad, match in [
    (Edited(base, tuple(map(tuple, kink))), "not C1 at knot 1"),
    (Edited(base, tuple(map(tuple, short))), "Invalid spline family"),
    (Edited(base, constant=0.5), "Invalid spline family"),
    (Edited(base, constant=2), "Invalid spline family"),
  ]:
    with pytest.raises(Rejected, match=match):
      certify(bad, rows)
  assert replace(Edited(base), constant=0) != Edited(base)
