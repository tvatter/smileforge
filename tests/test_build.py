"""The generic operations, repair and the whole sequence to a certified
surface, on slices that neither fit of the library made."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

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
from smileforge._repair import PAD, _cuts, _least, center_metric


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
  # where the truth is 3.5.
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


def test_the_repair_of_a_spline_of_total_variance():
  # With level 1, f is the total variance itself, 1e-4 at one day. Only the
  # last two slices cross, at 20% and 19% volatility: the repair must see to
  # them and leave the others where they are.
  times = np.array([1, 2, 7, 30, 90, 91]) / 365
  vol = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.19])
  family = Clamped((-0.6, -0.3, -0.15, -0.05, 0, 0.05, 0.15, 0.3, 0.6))
  k = np.linspace(-0.6, 0.6, 200)
  rows = []
  for w in times * vol**2:
    x = k / np.sqrt(w)
    f = w * (1 - 0.12 * x + 0.04 * x**2 / (1 + 0.2 * abs(x)))
    rows.append([1, *np.linalg.lstsq(family.at(k)[0], f, rcond=None)[0]])
  with pytest.raises(Rejected, match="pair 4, 5"):
    certify(family, rows)
  r = build_surface(times, rows, family)
  assert r.repairs < 5
  atm = [r.surface.iv(T, 0.0) for T in times]
  np.testing.assert_allclose(atm[:4], vol[:4], rtol=6e-3)
  np.testing.assert_allclose(atm, vol, rtol=0.03)


def test_a_repair_does_not_depend_on_the_level():
  # The same slices written with levels 64 times as large: f is 4096 times as
  # small, on knots 64 times as close. The margins of the density, of the
  # calendar order and of the slopes in the wings must follow.
  knots = np.array([-4.0, -2, -1, 0, 1, 2, 4])
  small, large = Clamped(knots), Clamped(knots / 64)
  z = np.linspace(-4, 4, 200)
  f = 0.4 + 0.02 * z**2 - 0.1 * z
  B = small.at(z)[0]
  b = np.linalg.lstsq(B, np.array([f, f - 0.1, 0.9 * f]).T, rcond=None)[0].T
  b[0, 4] += 0.4
  b[1, -1] -= 0.4
  b[2] += 0.5
  b[2, 0] = b[2, 1]  # above the slices before it, but flat on the left
  a = np.array([0.1, 0.105, 0.11])[:, None]
  M = np.eye(1 + small.size)
  M[1:, 1:] = B.T @ B / len(z) + 1e-3 * np.eye(small.size)
  N = M.copy()
  N[1:, 1:] *= 4096**2
  M, N = (np.repeat(x[None], 3, axis=0) for x in (M, N))
  x, steps = repair(small, np.c_[a, b], M, fixed_level=True)
  y, same = repair(large, np.c_[64 * a, b / 4096], N, fixed_level=True)
  assert steps == same > 1
  assert certify(small, x)
  assert certify(large, y)
  np.testing.assert_allclose(4096 * y[:, 1:], x[:, 1:], rtol=1e-9)


def test_slices_that_run_off():
  # The event's quotes on knots far beyond them. With next to no penalty, the
  # weights reach 117, and the repair still brings them back. With less, they
  # reach 9e5: that is beyond repair, and nothing is published.
  times, rows, family, _ = penalized((-8, *NEAR, 8), 1e-6)
  assert np.max(abs(rows)) > 100
  r = build_surface(times, rows, family, fixed_level=True)
  assert certify(family, r.surface.parameters)
  times, rows, family, _ = penalized((-8, *NEAR, 8), 1e-8)
  trace = {}
  with pytest.raises(Rejected) as e:
    build_surface(times, rows, family, fixed_level=True, trace=trace)
  assert e.value.check == "butterfly"
  assert trace["certify_repaired_ms"] > 0


def test_the_shortest_step():
  def check(rows, h, y):
    got = _least(np.array(rows, float).T, np.array(h, float))
    np.testing.assert_allclose(got, y, rtol=1e-10, atol=1e-10)

  # y1 >= 1, y2 >= 2 and a condition that holds; then y1 + y2 >= 2.
  check([[1, 0], [0, 1], [1, 1]], [1, 2, -5], [1, 2])
  check([[1, 1]], [2], [1, 1])
  # Rows that repeat, rescale or follow from the others change nothing.
  check([[1, 0], [1, 0], [3, 0], [0, 1], [1, 1]], [1, 1, 3, 2, 3], [1, 2])
  # A move meets the violated row, and must not break the one that holds.
  check([[1, 0], [-1, 1]], [1, 0], [1, 1])
  # y >= 1 and y <= -2 have no common solution: with the misses s at the price
  # of y^2 + (s / 0.01)^2, y = -1 / (2 + 1e-4), between the two.
  check([[1], [-1]], [1, 2], [-1 / 2.0001])


def test_a_step_that_nothing_can_make_is_rejected(monkeypatch):
  # The one violated row is on a level, which is held.
  def cuts(family, x, pad, history):
    return np.eye(1, x.size), np.ones(1)

  monkeypatch.setattr("smileforge._repair._cuts", cuts)
  family = Clamped(NEAR)
  rows = np.array([[0.2, *np.ones(family.size)]])
  with pytest.raises(Rejected) as e:
    repair(family, rows, fixed_level=True)
  assert e.value.check == "repair"


def test_conditions_on_a_wing_agree():
  # A call wing so steep that v < z m / 2 at the end knot, where f = v with
  # slope m. Free of arbitrage, v > z m / 2: the row of the density there must
  # lead to that side, as the row of the tail does.
  family = Clamped(NEAR)
  z = np.linspace(-3, 3, 61)
  smile = 1 + 0.1 * z**2 + 2 * np.maximum(z - 2, 0) ** 2
  shape = np.linalg.lstsq(family.at(z)[0], smile, rcond=None)[0]
  v, m = (x[0] @ shape for x in family.at(np.array([3.0])))
  assert v < 1.5 * m
  history = {}
  A, _ = _cuts(family, np.array([[np.log(0.2), *shape]]), PAD, history)
  assert history["tail"].tolist() == history["edge"].tolist() == [[False, True]]
  first = sum(int(history[name].sum()) for name in ("pos", "m", "lee"))
  tail, edge = A[first : first + 2, 1:]
  assert tail @ edge > 0.9 * np.linalg.norm(tail) * np.linalg.norm(edge)


@pytest.mark.parametrize("family", [Natural(NEAR), Clamped(NEAR)])
def test_derivatives_of_the_conditions(family):
  # The margins of all conditions on two slices, against central differences.
  rng = np.random.default_rng(4)
  z = np.linspace(-3, 3, 61)
  smile = np.array([1.4 + 0.2 * z**2, 1.7 + 0.3 * z**2]) - family.constant
  x = np.zeros((2, 1 + family.size))
  x[:, 0] = np.log([0.3, 0.47])
  x[:, 1:] = np.linalg.lstsq(family.at(z)[0], smile.T, rcond=None)[0].T
  x[:, 1:] += 0.05 * rng.normal(size=(2, family.size))
  pad = 100  # so wide that every condition counts as violated
  history = {}
  A, _ = _cuts(family, x, pad, history)
  assert all(active.all() for active in history.values())
  assert ("edge" in history) == isinstance(family, Clamped)
  # A row is divided by a size that it takes as given. It is 1, as f > 1 at
  # most knots, but on the last two kinds of rows, where it is a and a^2 of
  # the second slice.
  counts = [history[key].sum() for key in ("slope", "cal")]
  power = np.repeat([0, 1, 2], [len(A) - sum(counts), *counts])

  def margins(step):
    y = x + step.reshape(x.shape)
    _, h = _cuts(family, y, pad, {})
    return (4 * pad - h) * np.exp(power * (y - x)[1, 0])

  e = 1e-5 * np.eye(x.size)
  slopes = np.array([margins(d) - margins(-d) for d in e]).T / 2e-5
  np.testing.assert_allclose(A, slopes, rtol=0, atol=1e-6)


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
  # The integral of the squared change in f, weighted towards the center.
  z = np.linspace(-3, 3, 60_001)
  weight = np.exp(-0.5 * (z / 1.5) ** 2) + 1e-3
  b = np.random.default_rng(0).normal(size=family.size)
  norm = trapezoid(weight * (family.at(z)[0] @ b) ** 2, z)
  assert b @ M[1:, 1:] @ b == pytest.approx(norm, rel=1e-3)
  # No parameter is free, even with knots much closer than those of the wings.
  fine = Clamped((-32, *np.arange(-1, 1.01, 0.125), 32))
  scale = np.linalg.eigvalsh(center_metric(fine)[1:, 1:])
  assert scale[0] > 1e-6 * scale[-1]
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
  same, steps = repair(good.family, P)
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
  # SciPy's nnls would end the process on a metric that is not finite.
  metric = np.repeat(np.eye(1 + family.size)[None], len(rows), axis=0)
  for bad in (np.nan, np.inf):
    metric[0, 0, 0] = bad
    with pytest.raises(ValueError, match="Expected a finite metric"):
      repair(family, rows, metric=metric)
  # A direction that costs nothing, and half of a symmetric matrix.
  metric[0, 0, 0] = 0
  with pytest.raises(ValueError, match="not positive definite") as e:
    repair(family, rows, metric=metric)
  assert not isinstance(e.value, Rejected)
  # A level that is held may cost nothing.
  repair(family, rows, metric=metric, fixed_level=True)
  metric[0, 0, :] = 1
  with pytest.raises(ValueError, match="symmetric"):
    repair(family, rows, metric=metric)


def test_build_surface_reproduces_lscw():
  # LSCW's repaired slices through the generic function.
  _, quotes, _ = synthetic("event")
  trace = {}
  r = fit_lscw(quotes, trace=trace)
  family = r.surface.family
  assert isinstance(family, Natural)
  s = build_surface(r.surface.times, trace["repaired"], family)
  assert s.repairs == 0
  assert s.surface == r.surface
