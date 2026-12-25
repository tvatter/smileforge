"""The generic operations, repair and the whole sequence to a certified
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
  coverage_grid,
  fit_lscw,
  repair,
)
from smileforge._repair import center_metric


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
  assert r.surface.times == tuple(times)
  # The levels are data, and the repair stays close to the fit.
  assert [p[0] for p in r.surface.parameters] == rows[:, 0].tolist()
  t, k, iv, err = quotes.T
  model = np.array([r.surface.iv(T, x) for T, x in zip(t, k)])
  assert np.mean(abs(model - iv) <= 2 * err) > 0.95
  # The sequence is a repair and a certificate, one after the other.
  y, steps = repair(family, rows, fixed_level=True)
  assert steps == r.repairs == trace["repairs"]
  assert Surface(times, y, family) == r.surface
  np.testing.assert_array_equal(trace["fitted"], rows)
  np.testing.assert_array_equal(trace["repaired"], y)
  assert trace["fitted_check"] == "tail order"
  for stage in ("certify_fitted", "repair", "certify_repaired"):
    assert trace[f"{stage}_ms"] > 0
  # With free levels.
  free = build_surface(times, rows, family).surface
  assert certify(family, free.parameters)
  assert (np.array(free.parameters)[:, 0] != rows[:, 0]).any()


def test_wings_that_run_off_are_brought_back():
  # P-splines: each expiry on its own, weighted by the errors of its quotes,
  # with a light penalty and its Hessian as metric. Two expiries in three are
  # quoted near the money only, and a wing runs off to f = -3 at the end knot,
  # where the truth is 3.5. The repair would need more than its ten steps if
  # they were limited to a change of 0.7 in each weight.
  quotes = synthetic("sparse")[1]
  family = Clamped(coverage_grid(quotes))
  D = np.sqrt(0.1) * np.diff(np.eye(family.size), 2, axis=0)
  times, rows, metric = np.unique(quotes[:, 0]), [], []
  for T in times:
    k, iv, err = quotes[quotes[:, 0] == T, 1:].T
    a = np.sqrt(np.interp(0, k, T * iv**2))
    sd = 2 * T * iv * err / a**2
    A = np.r_[family.at(k / a)[0] / sd[:, None], D]
    y = np.r_[T * iv**2 / a**2 / sd, np.zeros(len(D))]
    rows.append([a, *np.linalg.lstsq(A, y, rcond=None)[0]])
    M = np.trace(A.T @ A) * np.diag([1, *np.full(family.size, 1e-9)])
    M[1:, 1:] += A.T @ A
    metric.append(M)
  assert np.min(rows) < -3
  s = build_surface(times, rows, family, metric, fixed_level=True).surface
  t, k, iv, err = quotes.T
  model = np.array([s.iv(T, x) for T, x in zip(t, k)])
  assert np.mean(abs(model - iv) <= 2 * err) > 0.95


def test_slices_that_run_off_are_rejected():
  # The event's quotes on knots far beyond them, with next to no penalty: the
  # wings go where no repair brings them back, and nothing is published.
  times, rows, family, _ = penalized((-8, *NEAR, 8), 1e-6)
  trace = {}
  with pytest.raises(Rejected) as e:
    build_surface(times, rows, family, fixed_level=True, trace=trace)
  assert e.value.check == "wing"
  assert trace["certify_repaired_ms"] > 0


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
  assert np.array(r.surface.parameters).tobytes() == rows.tobytes()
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


def test_default_metric_weights_the_center():
  times, rows, family, _ = penalized(NEAR, 0.01)
  M = center_metric(family)
  # The squared norm of a change in f, weighted towards the center.
  z = np.linspace(-3, 3, 81)
  weight = np.exp(-0.5 * (z / 1.5) ** 2) + 1e-3
  b = np.random.default_rng(0).normal(size=family.size)
  norm = weight @ (family.at(z)[0] @ b) ** 2
  assert b @ M[1:, 1:] @ b == pytest.approx(norm)
  each = np.repeat(M[None], len(times), axis=0)
  a = build_surface(times, rows, family)
  assert a == build_surface(times, rows, family, metric=each)
  # Another metric, another repair.
  each = np.repeat(np.eye(1 + family.size)[None], len(times), axis=0)
  assert a != build_surface(times, rows, family, metric=each)


def test_repair_takes_and_returns_levels():
  _, rows, family, _ = penalized(NEAR, 0.01)
  before = rows.copy()
  y, steps = repair(family, rows)
  assert steps > 0
  assert certify(family, y)
  np.testing.assert_array_equal(rows, before)
  # What needs no repair comes back bit for bit: a level does not go
  # through its logarithm.
  good = fit_lscw(synthetic("smooth")[1]).surface
  P = np.array(good.parameters)
  P[:, 1:] = P[0, 1:]
  P[:, 0] = np.sqrt(good.times) / 3
  assert (np.exp(np.log(P[:, 0])) != P[:, 0]).any()
  same, steps = repair(good.grid, P)
  assert steps == 0
  assert same.tobytes() == P.tobytes()
  for bad in (-rows, rows * np.nan):
    with pytest.raises(ValueError, match="positive levels"):
      repair(family, bad)
  for bad in (rows[:, :-1], rows[0], rows[:0]):
    with pytest.raises(ValueError, match=f"of {1 + family.size} parameters"):
      repair(family, bad)
  with pytest.raises(ValueError, match="Expected a metric of shape"):
    repair(family, rows, metric=np.eye(1 + family.size)[None])
  # A metric that is not positive definite: the projection has no solution.
  singular = np.zeros((len(rows), 1 + family.size, 1 + family.size))
  with pytest.raises(Rejected) as e:
    repair(family, rows, metric=singular)
  assert e.value.check == "repair"


def test_build_surface_reproduces_lscw():
  # LSCW's repaired slices through the generic function, by family or grid.
  _, quotes, _ = synthetic("event")
  trace = {}
  r = fit_lscw(quotes, trace=trace)
  family = r.surface.family
  assert isinstance(family, Natural)
  s = build_surface(r.surface.times, trace["repaired"], family)
  assert s.repairs == 0
  assert s.surface == r.surface
  grid = build_surface(r.surface.times, trace["repaired"], family.knots)
  assert grid.surface == r.surface
