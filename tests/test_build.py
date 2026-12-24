"""The generic operations: repair, and the whole sequence to a certified
surface, on slices that neither fit of the library made."""

import numpy as np
import pytest

from experiments.demo import synthetic
from smileforge import (
  Clamped,
  Natural,
  Rejected,
  Surface,
  build_surface,
  certify,
  fit_lscw,
  insert,
  repair,
)
from smileforge.repair import center_metric


def penalized(knots, penalty):
  """One penalized B-spline per expiry, each on its own: the times, the rows
  [level, weights], the family and the quotes."""
  _, quotes, _ = synthetic("event")
  family = Clamped(knots)
  D = penalty * np.diff(np.eye(family.size), 2, axis=0)
  times, rows = np.unique(quotes[:, 0]), []
  for T in times:
    k, iv = quotes[quotes[:, 0] == T, 1:3].T
    a = np.sqrt(T) * np.interp(0, k, iv)
    A = np.r_[family.at(k / a)[0], D]
    y = np.r_[T * iv**2 / a**2, np.zeros(len(D))]
    rows.append([a, *np.linalg.lstsq(A, y, rcond=None)[0]])
  return times, np.array(rows), family, quotes


NEAR = (-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3)


def test_penalized_splines_become_a_certified_surface():
  times, rows, family, quotes = penalized(NEAR, 0.01)
  with pytest.raises(Rejected):
    certify(family, rows)  # as fitted: nothing ties the expiries
  trace = {}
  r = build_surface(times, rows, family, fixed_level=True, trace=trace)
  assert certify(family, r.surface.parameters)
  assert r.repairs > 0
  assert r.fitted.times == tuple(times)
  assert r.insertion is not None
  assert r.insertion.rejected == ()
  assert len(r.surface.times) == 5 * len(times) - 4
  # The levels are data, and the repair stays close to the fit.
  assert [p[0] for p in r.fitted.parameters] == rows[:, 0].tolist()
  t, k, iv, err = quotes.T
  model = np.array([r.surface.iv(T, x) for T, x in zip(t, k)])
  assert np.mean(abs(model - iv) <= 2 * err) > 0.95
  # The sequence is the three operations, one after the other.
  y, steps = repair(family, rows, fixed_level=True)
  by_hand = insert(Surface(times, y, family), fixed_level=True)
  assert steps == r.repairs == trace["repairs"]
  assert by_hand.surface == r.surface
  np.testing.assert_array_equal(trace["fitted"], rows)
  np.testing.assert_array_equal(trace["repaired"], y)
  assert trace["fitted_check"] == "tail order"
  for stage in ("certify_fitted", "repair", "certify_repaired", "insert"):
    assert trace[f"{stage}_ms"] > 0
  # Without inserted slices, and with free levels.
  plain = build_surface(times, rows, family, slices=0)
  assert plain.insertion is None
  assert plain.surface is plain.fitted
  assert certify(family, plain.surface.parameters)


def test_slices_that_run_off_are_rejected():
  # The same quotes on knots far beyond them, with little penalty: the wings
  # go where no repair brings them back, and nothing is published.
  times, rows, family, _ = penalized((-8, *NEAR, 8), 0.001)
  trace = {}
  with pytest.raises(Rejected) as e:
    build_surface(times, rows, family, fixed_level=True, trace=trace)
  assert e.value.check == "wing"
  assert trace["certify_repaired_ms"] > 0
  assert "insert_ms" not in trace


def test_slices_that_certify_are_published_as_they_are():
  # One shape at two levels a billionth apart certifies, but its calendar
  # gap is below the margin of the repair, which alone moves the slices.
  family = Clamped(NEAR)
  shape = 1 + 0.05 * np.r_[-3, NEAR, 3] ** 2.0
  rows = np.array([[0.2, *shape], [0.2 * (1 + 1e-9), *shape]])
  assert certify(family, rows)
  y, steps = repair(family, rows)
  assert steps > 0
  assert (y != rows).any()
  trace = {}
  r = build_surface([0.25, 0.5], rows, family, trace=trace)
  assert r.repairs == trace["repairs"] == 0
  assert np.array(r.fitted.parameters).tobytes() == rows.tobytes()
  assert trace["repaired"].tobytes() == rows.tobytes()
  assert trace["fitted_check"] == ""
  assert "repair_ms" not in trace
  assert "certify_repaired_ms" not in trace
  # A wrong argument is an error all the same.
  with pytest.raises(ValueError, match="Expected a metric of shape"):
    build_surface([0.25, 0.5], rows, family, metric=np.eye(12)[None])
  with pytest.raises(TypeError, match="fixed_level must be a bool"):
    build_surface([0.25, 0.5], rows, family, fixed_level=[True, True])


def test_only_a_rejection_leads_to_a_repair(monkeypatch):
  # Wrong expiries, for one, are not something that a repair can fix.
  times, rows, family, _ = penalized(NEAR, 0.01)

  def never(*args, **kwargs):
    raise AssertionError("repaired")

  monkeypatch.setattr("smileforge.build._proposal", never)
  with pytest.raises(AssertionError, match="repaired"):
    build_surface(times, rows, family)
  with pytest.raises(ValueError, match="strictly increasing maturity"):
    build_surface(times[::-1], rows, family)


def test_default_metric_is_the_one_of_the_inserted_slices():
  times, rows, family, _ = penalized(NEAR, 0.01)
  M = center_metric(family)
  # The squared norm of a change in f, weighted towards the center.
  z = np.linspace(-3, 3, 81)
  weight = np.exp(-0.5 * (z / 1.5) ** 2) + 1e-3
  b = np.random.default_rng(0).normal(size=family.size)
  norm = weight @ (family.at(z)[0] @ b) ** 2
  assert b @ M[1:, 1:] @ b == pytest.approx(norm)
  each = np.repeat(M[None], len(times), axis=0)
  a = build_surface(times, rows, family, slices=0)
  assert a == build_surface(times, rows, family, metric=each, slices=0)
  # Another metric, another repair.
  each = np.repeat(np.eye(1 + family.size)[None], len(times), axis=0)
  assert a != build_surface(times, rows, family, metric=each, slices=0)


def test_repair_takes_and_returns_levels():
  _, rows, family, _ = penalized(NEAR, 0.01)
  before = rows.copy()
  y, steps = repair(family, rows)
  assert steps > 0
  assert certify(family, y)
  np.testing.assert_array_equal(rows, before)
  # What needs no repair comes back bit for bit: a level does not go
  # through its logarithm.
  good = fit_lscw(synthetic("smooth")[1], slices=0).surface
  P = np.array(good.parameters)
  P[:, 1:] = P[0, 1:]
  P[:, 0] = np.sqrt(good.times) / 3
  assert (np.exp(np.log(P[:, 0])) != P[:, 0]).any()
  same, steps = repair(good.grid, P)
  assert steps == 0
  assert same.tobytes() == P.tobytes()
  # Slices held fixed, too.
  fixed = np.arange(len(rows)) % 2 == 0
  y, steps = repair(family, y, fixed=fixed)
  assert steps == 0
  for bad in (-rows, rows * np.nan):
    with pytest.raises(ValueError, match="positive levels"):
      repair(family, bad)
  for bad in (rows[:, :-1], rows[0], rows[:0]):
    with pytest.raises(ValueError, match=f"of {1 + family.size} parameters"):
      repair(family, bad)
  with pytest.raises(ValueError, match="Expected a metric of shape"):
    repair(family, rows, metric=np.eye(1 + family.size)[None])
  with pytest.raises(ValueError, match="one fixed flag per slice"):
    repair(family, rows, fixed=[True])
  # A metric that is not positive definite: the projection has no solution.
  singular = np.zeros((len(rows), 1 + family.size, 1 + family.size))
  with pytest.raises(Rejected) as e:
    repair(family, rows, metric=singular)
  assert e.value.check == "repair"


def test_build_surface_reproduces_lscw():
  # LSCW's raw slices through the generic function, in its own metric up to
  # the coupling of the expiries: another repair, but the same steps after.
  _, quotes, _ = synthetic("event")
  trace = {}
  r = fit_lscw(quotes, trace=trace)
  family = r.surface.family
  assert isinstance(family, Natural)
  s = build_surface(r.fitted.times, trace["repaired"], family)
  assert s.repairs == 0
  assert s.fitted == r.fitted
  assert s.surface == r.surface
  grid = build_surface(r.fitted.times, trace["repaired"], family.knots)
  assert grid.surface == r.surface
