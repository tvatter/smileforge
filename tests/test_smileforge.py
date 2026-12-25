import importlib
from fractions import Fraction as F
from itertools import pairwise

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import ndtr

import smileforge
from experiments.demo import synthetic
from experiments.replay import DATA, FIXTURE_GRID, bars, to_iv
from smileforge import (
  Clamped,
  Rejected,
  Surface,
  certify,
  coverage_grid,
  fit_lscw,
  insert,
  project,
  repair,
)
from smileforge.build import _central
from smileforge.exact import _density, _segment, _tail, parameter_names
from smileforge.family import basis
from smileforge.fit import _term_step, roughness
from smileforge.repair import STEPS, _repair


def replay(panel="b"):
  return np.loadtxt(DATA / f"replay_parameters_{panel}.csv", delimiter=",")


# Proof
def test_density_integer_identity():
  rng = np.random.default_rng(6)
  for _ in range(100):
    h, g, D, a, ad = map(int, rng.integers(1, 100, 5))
    p = list(map(int, rng.integers(-100, 101, 4)))
    L = int(rng.integers(-80, 50))
    t = F(3, 7)
    Q = _density(p, L, h, g, D, a, ad)
    z = (L + h * t) / g
    f = sum(x * t**i for i, x in enumerate(p)) / D
    d = (p[1] + 2 * p[2] * t + 3 * p[3] * t * t) * g / (D * h)
    dd = (2 * p[2] + 6 * p[3] * t) * g * g / (D * h * h)
    expected = (
      4 * (2 * f - z * d) ** 2
      - (4 * f + F(a, ad) ** 2 * f * f) * d * d
      + 8 * f * f * dd
    )
    assert (
      sum(x * t**i for i, x in enumerate(Q)) == expected * h * h * D**4 * ad**2
    )


def test_calendar_transform_exact():
  for l, r in [(-8, -4), (-3, 1), (4, 7)]:
    knots = [-4, 4]
    pc = [[3, 2, -1, 4]]
    a = 17
    num, den, fac = _segment(knots, pc, a, l, r)
    for t in (F(0), F(1), F(9, 31)):
      s = (l + (r - l) * t + 4) / 8
      if s < 0:
        v = 3 + 2 * s
      elif s > 1:
        v = 8 + 12 * (s - 1)
      else:
        v = 3 + 2 * s - s * s + 4 * s**3
      assert sum(u * t**i for i, u in enumerate(num)) * fac / den == a * a * v


def test_ray_identity():
  rng = np.random.default_rng(35)
  for _ in range(500):
    v, dp, h, z, g, den, a, ad = map(int, rng.integers(1, 40, 8))
    f, s, u, A = F(v, den), F(g * dp, h * den), F(z, g), F(a, ad)
    c = 4 * (2 * f - u * s) ** 2 - (4 * f + A * A * f * f) * s * s
    if c < 0:  # Interior certificate already rejects this endpoint.
      continue
    b = 8 * (2 * f - u * s) - (4 + 2 * A * A * f) * s * s
    ok = 0 <= s * A < 2 and (b >= 0 or 4 * (4 - A * A * s * s) * c >= b * b)
    assert _tail(v, dp, h, z, g, den, a, ad) == ok


def test_between_knots():
  first = [0.2] + [0] * 7
  later = [0.2] + [0] * 5 + [0.08, 0.08]
  s = Surface((1,), [later], FIXTURE_GRID)
  assert s.iv(1, 0.2 * np.array(FIXTURE_GRID)).min() >= 0.2 - 1e-15
  assert s.iv(1, -0.376) < 0.2
  with pytest.raises(Rejected, match="Calendar"):
    Surface((1, 2), [first, later], FIXTURE_GRID)


def test_one_ulp():
  rows = [[0.2] + [0.0] * 7, [np.nextafter(0.2, 0.0)] + [0.0] * 7]
  with pytest.raises(Rejected):
    Surface((0.1, 0.2), rows, FIXTURE_GRID)
  assert certify(FIXTURE_GRID, rows[::-1])


def test_modes():
  assert certify(FIXTURE_GRID, replay())
  with pytest.raises(Rejected, match="tail slopes"):
    certify(FIXTURE_GRID, replay("a"))
  with pytest.raises(Rejected, match="Butterfly"):
    certify(FIXTURE_GRID, replay("d"))
  for pg in "abcd":
    p = replay(pg)
    s, steps = project(np.arange(len(p)) + 1, p, FIXTURE_GRID)
    # Only the certified panel b needs no step, and it comes back as is.
    assert (steps == 0) == (pg == "b")
    if pg == "b":
      np.testing.assert_allclose(s.parameters, p, rtol=1e-15, atol=0)


def test_project_keeps_parameters_that_certify():
  # The same shape at two levels a billionth apart certifies, but its
  # calendar gap is below the margin of the repair, which would move it.
  row = replay()[0]
  p = np.array([row, row])
  p[1, 0] *= 1 + 1e-9
  assert repair(FIXTURE_GRID, p)[1] > 0
  s, steps = project([1, 2], p, FIXTURE_GRID)
  assert steps == 0
  np.testing.assert_array_equal(s.parameters, p)


# Engine
def test_basis_vs_independent_scipy():
  rng = np.random.default_rng(31)
  for grid in (
    (-1.0, -0.5, 0.0, 0.5, 1.0),
    FIXTURE_GRID,
    (-12.0, -8.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0),
    (-2.0, -0.6, 0.0, 0.6, 1.7, 4.0),
  ):
    beta = rng.normal(size=len(grid) - 1)
    z = np.array(grid)
    j = grid.index(0)
    # Recover the slopes independently from the parameter definitions.
    s, c = beta[:2]
    h = z[j + 1]
    put, call = [], []
    for name, b in zip(parameter_names(grid)[3:], beta[2:]):
      (put if name.startswith("put") else call).append(b)
    d = np.array(
      [-x for x in put[::-1]] + [s - h * c / 2, s + h * c / 2] + call
    )
    y = np.r_[0.0, np.cumsum(d * np.diff(z))]
    cs = CubicSpline(z, y - y[j], bc_type="natural")
    k = np.linspace(-6, 6, 237)
    inside = k.clip(z[0], z[-1])
    val, der = basis(grid).at(k)
    np.testing.assert_allclose(
      val @ beta, cs(inside) + (k - inside) * cs(inside, 1), atol=2e-13
    )
    np.testing.assert_allclose(der @ beta, cs(inside, 1), atol=2e-13)


def test_banded():
  rng = np.random.default_rng(48)
  n, d = 7, 8
  r = rng.normal(size=(n, d, d))
  h = r @ r.transpose(0, 2, 1) + np.eye(d)
  x, g = rng.normal(size=(2, n, d))
  w = rng.uniform(1, 6, (n - 1, d))
  w[:, 0] = 0
  _, step = _term_step(x, h.copy(), g.copy(), w)
  D = np.kron(np.diff(np.eye(n), axis=0), np.eye(d))
  R = D.T @ (w.ravel()[:, None] * D)
  H = np.zeros_like(R)
  for j in range(n):
    H[j * d : (j + 1) * d, j * d : (j + 1) * d] = h[j]
  np.testing.assert_allclose(
    step.ravel(),
    np.linalg.solve(H + R, g.ravel() + R @ x.ravel()),
    atol=1e-12,
  )


def test_time_interpolation():
  s = Surface(range(1, 12), replay(), FIXTURE_GRID)
  k = np.log(np.linspace(0.70, 1.30, 1401))
  prev = s.call(0, k)
  for t in np.linspace(0.05, 11, 33):
    c = s.call(t, k)
    assert np.min(c - prev) >= -5e-13
    assert np.min(np.diff(c, 2)) >= -5e-13
    assert np.max(np.diff(c)) <= 5e-13
    assert np.min(c) >= -1e-15
    assert np.max(c) <= 1.0
    prev = c
  for t in (0.4, 2.0, 3.5, 7.96, 11):
    kk = np.linspace(-0.18, 0.21, 26)
    v = np.sqrt(t) * s.iv(t, kk)
    dp = -kk / v + v / 2
    np.testing.assert_allclose(
      s.call(t, kk), ndtr(dp) - np.exp(kk) * ndtr(dp - v), atol=1e-13
    )
  with pytest.raises(ValueError, match="last expiry"):
    s.iv(12.0, 0.0)


def test_evaluators_take_one_maturity_and_finite_strikes():
  s = Surface(range(1, 12), replay(), FIXTURE_GRID)
  for f in (s.iv, s.call, s.otm):
    for t in ([2.0, 3.0], np.array([2.0, 3.0]), np.array([2.0])):
      with pytest.raises(ValueError, match="single maturity"):
        f(t, 0.0)
    for t in (0, 2.5):
      with pytest.raises(ValueError, match="finite log-forward strikes"):
        f(t, [0.0, np.nan])
  assert s.iv(np.float64(2.5), 0.1) == s.iv(2.5, [0.1])[0]
  np.testing.assert_array_equal(s.otm(0, [-0.1, 0.1]), 0)


def test_immutable_snapshot():
  p = replay()
  s = Surface(range(1, 12), p, FIXTURE_GRID)
  p[:] = 0
  assert s.parameters[0][0] > 0.0
  with pytest.raises(AttributeError):
    s.parameters = ()  # ty: ignore[invalid-assignment]


def test_fits_and_warm_start():
  # The default fit puts 99% of the replay quotes within their error.
  q = to_iv(bars())
  r = fit_lscw(q)
  assert r.surface.grid == coverage_grid(q)
  assert r.within_error > 0.99
  # A warm start from a fit moves its fitted rows only a little.
  for k in ("smooth", "event", "sparse", "outliers"):
    _, q, _ = synthetic(k)
    r = fit_lscw(q)
    s = fit_lscw(q, previous=r.surface)
    assert s.surface.grid == r.surface.grid
    moved = np.array(s.fitted.parameters) - np.array(r.fitted.parameters)
    assert abs(moved).max() < 0.02


def test_fit_matches_independent_least_squares():
  # One expiry: no term smoothing, and the quotes stay within the Huber
  # threshold, so the default fit minimizes plain least squares in total
  # variance plus the default priors (sd 0.15 on log level and 3 on the
  # shape around the start, roughness scale 3). scipy solves it directly.
  T = 0.25
  k = 0.5 * np.sqrt(T) * np.linspace(-3.0, 2.5, 30)
  iv = ssvi_iv(T, k) * (1 + 0.003 * np.sin(14 * k))
  r = fit_lscw(np.c_[np.full(30, T), k, iv, np.full(30, 0.002)])
  assert r.repairs == 0
  g = r.surface.grid
  w, err = T * iv**2, 2 * T * iv * 0.002
  start = np.r_[0.5 * np.log(np.interp(0.0, k, w)), np.zeros(len(g) - 1)]
  sd = np.r_[0.15, np.full(len(g) - 1, 3.0)]
  e, V = np.linalg.eigh(roughness(g))
  root = (V * np.sqrt(e.clip(0))).T / 3.0  # root.T @ root = R / 3^2

  def residuals(x):
    a = np.exp(x[0])
    f = 1 + basis(g).at(k / a)[0] @ x[1:]
    return np.r_[(a * a * f - w) / err, (x - start) / sd, root @ x[1:]]

  x = least_squares(residuals, start, method="lm", xtol=1e-15, ftol=1e-15).x
  assert abs(residuals(x)[:30]).max() < 3  # inside the Huber threshold
  a, *beta = r.surface.parameters[0]
  np.testing.assert_allclose([np.log(a), *beta], x, rtol=0, atol=1e-7)


def test_one_sided_expiry_starts_from_the_others():
  # T = 0.5 is quoted on puts only, with a smile: its central variance
  # rate is interpolated in time between the flat 0.2 at T = 0.25 and the
  # flat 0.3 at T = 1, not taken from its nearest quote.
  rows = [[0.25, k, 0.2, 0.01] for k in np.linspace(-0.3, 0.3, 7)]
  rows += [[0.5, k, 0.2 - 0.5 * k, 0.01] for k in np.linspace(-0.9, -0.2, 8)]
  rows += [[1.0, k, 0.3, 0.01] for k in np.linspace(-0.6, 0.6, 9)]
  t, k, iv, _ = np.array(rows).T
  rate = 0.04 + (0.09 - 0.04) * (0.5 - 0.25) / (1 - 0.25)
  central = [0.25 * 0.04, 0.5 * rate, 0.09]
  np.testing.assert_allclose(_central(t, k, t * iv**2), central, rtol=1e-14)
  # A tight prior on the level holds each expiry at its start.
  m = len(coverage_grid(rows))
  r = fit_lscw(rows, prior_sd=[1e-6] + [3.0] * (m - 1), slices=0)
  levels = [p[0] for p in r.surface.parameters]
  np.testing.assert_allclose(levels, np.sqrt(central), rtol=1e-9)


def test_term_scale_grows_with_the_square_root_of_the_gap():
  # Times 4x, IVs and errors halved: the same total variances and errors.
  # With term_sd * sqrt(gap), halving term_sd gives the same fit, bit for
  # bit (every factor is a power of 2); the default term_sd does not.
  q = to_iv(bars())
  q4 = q * [4.0, 1.0, 0.5, 0.5]
  r, r4 = fit_lscw(q), fit_lscw(q4, term_sd=0.35 / 2)
  assert r4.surface.parameters == r.surface.parameters
  assert r4.surface.times == tuple(4 * np.array(r.surface.times))
  moved = np.array(fit_lscw(q4).fitted.parameters) - np.array(
    r.fitted.parameters
  )
  assert abs(moved).max() > 0.01


def test_unsmoothed_fit_is_separate_fits(ssvi_rows):
  # term_sd=inf decouples the expiries: with no repair to couple them,
  # the joint fit is the fit of each expiry on its own.
  q = ssvi_rows
  r = fit_lscw(q, term_sd=np.inf, slices=0)
  assert r.repairs == 0
  g = r.surface.grid
  alone = [
    fit_lscw(q[q[:, 0] == t], grid=g).surface.parameters[0]
    for t in r.surface.times
  ]
  np.testing.assert_allclose(r.surface.parameters, alone, rtol=0, atol=1e-12)
  smooth = np.array(fit_lscw(q, slices=0).surface.parameters)
  assert abs(smooth - alone).max() > 1e-3


def test_invalid_data():
  for q in (
    [[1.0, 0.0, 0.0, 0.1]],
    [[0.1, 0.0, 0.2, 0.0]],
    [[0.1, np.nan, 0.2, 0.1]],
    [],
  ):
    with pytest.raises(
      ValueError, match=r"Expected finite \[T, k, IV, error\]"
    ):
      fit_lscw(q)
  with pytest.raises(ValueError, match="strictly increasing"):
    Surface((0.2, 0.1), replay()[:2], FIXTURE_GRID)
  with pytest.raises(Rejected):
    Surface((0.2,), [[0.4] + [np.nan] * 7], FIXTURE_GRID)


def ssvi_iv(T, k, rho=-0.35):
  """Power-law SSVI with a term structure; meets the Gatheral-Jacquier
  conditions."""
  theta = T * (0.5 - 0.05 * np.sqrt(T)) ** 2
  phi = 1 / np.sqrt(theta * (1 + theta))
  return np.sqrt(
    theta
    / 2
    * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho**2))
    / T
  )


# Insertion


@pytest.fixture(scope="module")
def ssvi_rows():
  times = np.geomspace(14 / 365, 1.5, 6)
  return np.array(
    [
      [T, k, ssvi_iv(T, k), 0.002]
      for T in times
      for k in 0.5 * np.sqrt(T) * np.linspace(-3.0, 2.5, 30)
    ]
  )


@pytest.fixture(scope="module")
def ssvi_surface(ssvi_rows):
  return fit_lscw(ssvi_rows, slices=0).surface


def test_certified_and_closer_to_truth_between_expiries(ssvi_surface):
  s = ssvi_surface
  r = insert(s, 4)
  assert r.rejected == ()
  assert r.expiries == s.times
  assert len(r.surface.times) == len(s.times) + 4 * (len(s.times) - 1)
  k = np.linspace(-0.4, 0.4, 41)
  for T in s.times:  # fitted slices unchanged
    np.testing.assert_allclose(
      r.surface.iv(T, k), s.iv(T, k), rtol=0, atol=1e-12
    )
  T = np.sqrt(s.times[3] * s.times[4])
  k = 0.5 * np.sqrt(T) * np.linspace(-3.0, 2.5, 41)

  def err(q):
    return np.sqrt(np.mean((q.iv(T, k) - ssvi_iv(T, k)) ** 2))

  assert err(r.surface) < 0.5 * err(s)


def test_default_slices_between_expiries(ssvi_rows):
  # By default fit inserts 4 slices at equal steps in each gap. Pin the
  # truth error at the geometric middle of each gap, in bp of IV.
  r = fit_lscw(ssvi_rows)
  T = np.array(r.fitted.times)
  u = np.arange(1, 5) / 5
  inner = (T[:-1, None] + u * np.diff(T)[:, None]).ravel()
  np.testing.assert_array_equal(
    r.surface.times, np.sort(np.r_[T, inner]), strict=True
  )
  errors = []
  for t in np.sqrt(T[:-1] * T[1:]):
    k = 0.5 * np.sqrt(t) * np.linspace(-3.0, 2.5, 41)
    errors.append(
      1e4 * np.mean((r.surface.iv(t, k) - ssvi_iv(t, k)) ** 2) ** 0.5
    )
  pinned = [4.8523, 7.1537, 10.4610, 14.9406, 20.7249]
  np.testing.assert_allclose(errors, pinned, rtol=1e-4)


def test_trivial_cases(ssvi_surface):
  s = ssvi_surface
  r = insert(s, 0)
  assert r.surface is s
  assert (r.rejected, r.checks) == ((), ())
  assert r.repairs == (0,) * (len(s.times) - 1)  # one entry per gap
  one = Surface(s.times[:1], s.parameters[:1], s.grid)
  r = insert(one, 4)
  assert r.surface is one
  assert (r.rejected, r.checks, r.repairs) == ((), (), ())
  # Whole numbers of any type are accepted; bools and fractions are not.
  two = insert(s, 2).surface
  for n in (2.0, np.int64(2), np.float64(2)):
    assert insert(s, n).surface == two
  for bad in (-1, 2.5, np.inf, np.nan, True, np.True_):
    with pytest.raises(ValueError, match="nonnegative integer"):
      insert(s, bad)


def test_repair_holds_fixed_slices():
  s = fit_lscw(to_iv(bars()), slices=0).surface
  g, m = s.grid, len(s.grid)
  x = np.array(s.parameters[3:6])
  x[1] = 0.5 * (x[0] + x[2])
  x[1, 0] = 1.02 * x[2, 0]  # above the later level
  with pytest.raises(Rejected):
    certify(g, x)
  x[:, 0] = np.log(x[:, 0])
  metric = np.broadcast_to(np.diag([100.0] + [1.0] * (m - 1)), (3, m, m))
  y, steps = _repair(g, x, metric, fixed=[True, False, True])
  assert steps > 0
  assert y[[0, 2]].tobytes() == x[[0, 2]].tobytes()
  y[:, 0] = np.exp(y[:, 0])
  assert certify(g, y)
  with pytest.raises(ValueError, match=r"one fixed flag per slice \(3\)"):
    _repair(g, x, metric, fixed=[True, False])
  # A flat fixed slice has zero wing slopes: its own float rows (slopes at
  # least the margin) stay violated, and the free slice cannot move them.
  # The repair stops once the free slice's rows hold, before the budget.
  x = np.array(s.parameters[3:6])
  x[0] = [0.5 * x[2, 0]] + [0.0] * (m - 1)
  x[1] = 0.5 * (x[0] + x[2])
  x[1, 0] = 1.02 * x[2, 0]
  certify(g, x[[0, 2]])
  x[:, 0] = np.log(x[:, 0])
  y, steps = _repair(g, x, metric, fixed=[True, False, True])
  assert 0 < steps < STEPS
  y[:, 0] = np.exp(y[:, 0])
  assert certify(g, y)


@pytest.mark.parametrize("name", ["fit", "repair", "insert"])
def test_function_and_its_module(name):
  # The package exports the function under the module's name.
  module = importlib.import_module(f"smileforge.{name}")
  assert getattr(smileforge, name) is getattr(module, name)


def test_insertion_repairs_rejected_gaps(monkeypatch):
  # Without term smoothing the long replay gaps leave interpolated slices
  # that fail the calendar check; repairing them recovers most gaps.
  s = fit_lscw(to_iv(bars()), slices=0, term_sd=np.inf).surface
  module = importlib.import_module("smileforge.insert")
  monkeypatch.setattr(module, "_repair", lambda g, x, m, **kw: (x, 0))
  plain = insert(s, 4)
  monkeypatch.undo()
  r = insert(s, 4)
  assert plain.rejected
  assert set(plain.checks) == {"calendar"}
  assert len(r.rejected) < len(plain.rejected)
  assert len(r.checks) == len(r.rejected)
  assert all(r.repairs[i] > 0 for i in plain.rejected)
  assert all(
    r.repairs[i] == 0
    for i in range(len(s.times) - 1)
    if i not in plain.rejected
  )
  kept = len(s.times) - 1 - len(r.rejected)
  assert len(r.surface.times) == len(s.times) + 4 * kept


def test_fit_inserts_by_default():
  q = to_iv(bars())
  r, plain = fit_lscw(q), fit_lscw(q, slices=0)
  assert plain.insertion is None
  assert plain.fitted is plain.surface
  assert r.insertion is not None
  assert r.insertion.surface is r.surface
  assert r.fitted.parameters == plain.surface.parameters
  assert r.insertion.expiries == r.fitted.times
  rows = dict(zip(r.surface.times, r.surface.parameters))
  assert [rows[t] for t in r.fitted.times] == list(r.fitted.parameters)
  # Every gap keeps its slices. Where the interpolated slices fail, the
  # repair needs both candidates: the repaired slices pass as they are in
  # gaps 8 and 9, and only with their tails made linear in time again in
  # gaps 1, 4 and 6.
  assert r.insertion.rejected == ()
  assert [i for i, n in enumerate(r.insertion.repairs) if n] == [1, 4, 6, 8, 9]
  assert len(r.surface.times) == len(r.fitted.times) * 5 - 4
  # The repair moves shapes and leaves the ATM variance a^2 of the
  # inserted slices nearly linear in time.
  T, P = np.array(r.surface.times), np.array(r.surface.parameters)
  i = np.arange(len(T)) % 5 != 0  # inserted
  lo, hi = np.flatnonzero(~i)[:-1].repeat(4), np.flatnonzero(~i)[1:].repeat(4)
  u = (T[i] - T[lo]) / (T[hi] - T[lo])
  line = (1 - u) * P[lo, 0] ** 2 + u * P[hi, 0] ** 2
  assert abs(P[i, 0] ** 2 / line - 1).max() < 1e-4
  # A warm start from the published surface uses its rows at the expiries.
  a = fit_lscw(q, previous=r.surface, slices=0).surface
  b = fit_lscw(q, previous=r.fitted, slices=0).surface
  assert a.parameters == b.parameters
  assert fit_lscw(q, slices=1.0).surface == fit_lscw(q, slices=1).surface
  for bad in (-1, 1.5, True):
    with pytest.raises(ValueError, match="nonnegative integer"):
      fit_lscw(q, slices=bad)


def test_expiries_ulps_apart_keep_the_plain_blend():
  # 0.1 + 0.2 is one ulp above 0.3: no slice fits strictly between them.
  rows = [
    [T, k, ssvi_iv(T, k), 0.002]
    for T in (0.1 + 0.2, 0.3, 0.5)
    for k in 0.5 * np.sqrt(T) * np.linspace(-3.0, 2.5, 30)
  ]
  r, plain = fit_lscw(rows), fit_lscw(rows, slices=0)
  assert r.insertion is not None
  assert r.fitted.parameters == plain.surface.parameters
  assert r.insertion.rejected == (0,)
  assert r.insertion.checks == ("spacing",)
  assert r.insertion.repairs == (0, 0)
  T = r.fitted.times
  assert T == (0.3, 0.1 + 0.2, 0.5)
  assert r.surface.times[:2] == T[:2]
  np.testing.assert_allclose(
    r.surface.times[2:-1], np.linspace(T[1], 0.5, 6)[1:-1]
  )
  # The same when other gaps go through the repair: an expiry of the
  # replay quoted twice, one ulp apart.
  q = to_iv(bars())
  twin = q[q[:, 0] == 2].copy()
  twin[:, 0] = np.nextafter(2.0, 3.0)
  r = fit_lscw(np.r_[q, twin]).insertion
  assert r is not None
  assert (r.rejected, r.checks) == ((1,), ("spacing",))
  assert r.repairs[1] == 0
  assert any(r.repairs)


# Default grid and prior
def test_coverage_grid_knots():
  # a = 0.2 at T = 1 and 0.1 at T = 0.25: quoted z in [-2.5, 1.5] and
  # [-9, 2.5]; the extremes round up to the rungs 3, 12 (puts) and 2, 3.
  rows = [[1.0, k, 0.2, 0.01] for k in np.linspace(-0.5, 0.3, 9)]
  rows += [[0.25, k, 0.2, 0.01] for k in np.linspace(-0.9, 0.25, 9)]
  half = (-0.5, 0, 0.5)
  assert coverage_grid(rows) == (-12, -8, -4, -2, -1, *half, 1, 2, 3)
  assert coverage_grid(rows, h=1.0) == (-12, -8, -4, -2, -1, 0, 1, 2, 3)
  assert coverage_grid(rows[:9]) == (-3, -2, -1, *half, 1, 2)
  with pytest.raises(ValueError, match="0 < h"):
    coverage_grid(rows, h=2.0)
  # Puts only at T = 0.25, with a smile: the ATM level comes from the
  # variance rate of T = 1, a = sqrt(0.25 * 0.2^2) = 0.1, so z reaches -9
  # (the nearest quote's IV, 0.35, would give a = 0.175 and z = -5.1).
  puts = [[0.25, k, 0.2 - 0.5 * k, 0.01] for k in np.linspace(-0.9, -0.3, 7)]
  assert coverage_grid(rows[:9] + puts) == (-12, -8, -4, -2, -1, *half, 1, 2)
  # The outer knot is capped at 32: z = -8 / 0.2 = -40 lies beyond it.
  far = [*rows[:9], [1.0, -8.0, 0.2, 0.01]]
  assert coverage_grid(far)[:2] == (-32, -16)
  for bad in (np.nan, np.inf):
    with pytest.raises(ValueError, match="Expected finite"):
      coverage_grid([*rows[:9], [1.0, bad, 0.2, 0.01]])
  with pytest.raises(ValueError, match="IV positive"):
    coverage_grid([*rows[:9], [1.0, 0.1, 0.0, 0.01]])


def test_roughness_is_the_integral_of_curvature():
  rng = np.random.default_rng(12)
  for grid in (
    FIXTURE_GRID,
    (-6.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0),
    (-12.0, -8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
  ):
    z = np.array(grid)
    R = roughness(grid)
    for _ in range(3):
      beta = rng.normal(size=len(grid) - 1)
      # Independent: scipy's natural spline through the knot values, and
      # Gauss-Legendre on each cell (exact for the quadratic integrand).
      cs = CubicSpline(z, basis(grid).at(z)[0] @ beta, bc_type="natural")
      t, wq = np.polynomial.legendre.leggauss(3)
      total = 0.0
      for lo, hi in pairwise(z):
        x = (lo + hi) / 2 + (hi - lo) / 2 * t
        total += (hi - lo) / 2 * wq @ cs(x, 2) ** 2
      np.testing.assert_allclose(beta @ R @ beta, total, rtol=1e-11)
    # A straight line f = 1 + z is not rough: skew 1, curvature 0, outward
    # slopes -1 on the put cells and +1 on the call cells.
    wings = [
      -1.0 if n.startswith("put") else 1.0 for n in parameter_names(grid)[3:]
    ]
    line = np.r_[1.0, 0.0, wings]
    np.testing.assert_allclose(R @ line, 0, atol=1e-12)


def test_default_fit_keeps_one_grid():
  _, q, _ = synthetic("smooth")
  r = fit_lscw(q)
  assert r.surface.grid == coverage_grid(q)
  assert r.insertion is not None
  # Without the far puts the coverage grid would shrink; a warm start
  # keeps the grid of the surface it starts from.
  keep = np.zeros(len(q), bool)
  for t in np.unique(q[:, 0]):
    m = q[:, 0] == t
    o = np.argsort(q[m, 1])
    a = np.sqrt(np.interp(0.0, q[m, 1][o], t * q[m, 2][o] ** 2))
    keep[m] = q[m, 1] / a > -2.5
  near = q[keep]
  assert coverage_grid(near) != r.surface.grid
  for kw in (dict(previous=r.surface), dict(start=r.surface)):
    s = fit_lscw(near, slices=0, **kw).surface
    assert s.grid == r.surface.grid
  with pytest.raises(ValueError, match="matching maturities and grid"):
    fit_lscw(q, grid=FIXTURE_GRID, previous=r.surface)


def test_trace_records_the_stages_and_changes_nothing():
  q = to_iv(bars())
  tr = {}
  r, plain = fit_lscw(q, trace=tr), fit_lscw(q)
  assert r.surface.parameters == plain.surface.parameters
  assert r.surface.times == plain.surface.times
  for s in ("fit", "certify_fitted", "repair", "certify_repaired", "insert"):
    assert tr[f"{s}_ms"] > 0
  for s in ("certify_inserted", "gap_repair", "gap_certify"):
    assert tr[f"{s}_ms"] > 0
  assert tr["fitted_check"] == "butterfly"
  np.testing.assert_array_equal(tr["repaired"], r.fitted.parameters)
  assert tr["fitted"].shape == tr["repaired"].shape
  T, P = tr["inserted"]
  assert len(T) == len(P) == len(r.surface.times)
  # Gaps 1, 4, 6, 8 and 9 fail as interpolated and are repaired
  # (test_fit_inserts_by_default).
  assert not tr["inserted_certified"]
  assert (tr["gaps"], tr["failing"], tr["rescued"], tr["blend"]) == (
    len(r.fitted.times) - 1,
    5,
    5,
    0,
  )


def test_blend_weight_uses_the_atm_variance_of_any_family():
  # One pair of flat slices, w = 0.09 and 0.16, written with the level a
  # and the shape f = b split two ways: the blend between them is the same.
  fam = Clamped((-3.0, -1.0, 0.0, 1.0, 3.0))
  ones = np.ones(fam.size)
  rows = [np.r_[0.3, ones], np.r_[0.4, ones]]
  s = Surface((0.5, 1.0), rows, fam)
  q = Surface(
    (0.5, 1.0), [np.r_[r[0] / np.sqrt(2), 2 * ones] for r in rows], fam
  )
  assert s.atm(0) == pytest.approx(0.09, rel=1e-14)
  assert q.atm(0) == pytest.approx(0.09, rel=1e-14)
  k = np.linspace(-0.5, 0.5, 11)
  for t in (0.6, 0.75, 0.9):
    np.testing.assert_allclose(q.iv(t, k), s.iv(t, k), rtol=1e-12)
  # For LSCW's natural spline f(0) = 1: the ATM variance is a^2 exactly.
  r = fit_lscw(to_iv(bars()), slices=0).surface
  assert all(r.atm(i) == r.parameters[i][0] ** 2 for i in range(len(r.times)))


def test_insert_rejects_a_fixed_level_that_is_not_a_bool():
  s = fit_lscw(to_iv(bars()), slices=0).surface
  with pytest.raises(TypeError):
    insert(s, 4, fixed_level=np.array([True, False]))
  assert insert(s, 1, fixed_level=np.True_).surface.times
