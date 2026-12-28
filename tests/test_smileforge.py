from fractions import Fraction as F
from itertools import pairwise

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.special import ndtr

from experiments.demo import synthetic
from experiments.replay import DATA, FIXTURE_GRID, bars, to_iv
from smileforge import (
  Rejected,
  Surface,
  certify,
  coverage_grid,
  fit_lscw,
  project,
  repair,
)
from smileforge.build import _central
from smileforge.exact import _density, _segment, _tail
from smileforge.lscw import _term_step, roughness
from smileforge.natural import basis, parameter_names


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
  # A warm start from a fit moves its rows only a little.
  for k in ("smooth", "event", "sparse", "outliers"):
    _, q, _ = synthetic(k)
    r = fit_lscw(q)
    s = fit_lscw(q, previous=r.surface)
    assert s.surface.grid == r.surface.grid
    moved = np.array(s.surface.parameters) - np.array(r.surface.parameters)
    assert abs(moved).max() < 0.02


def test_fit_matches_independent_least_squares():
  # One expiry: no term smoothing, and the quotes stay within the Huber
  # threshold, so the default fit minimizes plain least squares in total
  # variance plus the default priors (sd 0.15 on log level and 30 on the
  # shape around the start, roughness scale 1.5). scipy solves it directly.
  T = 0.25
  k = 0.5 * np.sqrt(T) * np.linspace(-3.0, 2.5, 30)
  iv = ssvi_iv(T, k) * (1 + 0.003 * np.sin(14 * k))
  r = fit_lscw(np.c_[np.full(30, T), k, iv, np.full(30, 0.002)])
  assert r.repairs == 0
  g = r.surface.grid
  w, err = T * iv**2, 2 * T * iv * 0.002
  start = np.r_[0.5 * np.log(np.interp(0.0, k, w)), np.zeros(len(g) - 1)]
  sd = np.r_[0.15, np.full(len(g) - 1, 30.0)]
  e, V = np.linalg.eigh(roughness(g))
  root = (V * np.sqrt(e.clip(0))).T / 1.5  # root.T @ root = R / 1.5^2

  def residuals(x):
    a = np.exp(x[0])
    f = 1 + basis(g).at(k / a)[0] @ x[1:]
    return np.r_[(a * a * f - w) / err, (x - start) / sd, root @ x[1:]]

  x = least_squares(residuals, start, method="lm", xtol=1e-15, ftol=1e-15).x
  assert abs(residuals(x)[:30]).max() < 3  # inside the Huber threshold
  a, *beta = r.surface.parameters[0]
  np.testing.assert_allclose([np.log(a), *beta], x, rtol=0, atol=1e-7)


def test_the_default_fit_converges_on_steep_wings():
  # A step moves a shape parameter by 1 at most. The far wings of these
  # smiles, as those of some stocks, have slopes of f above 6.
  z = np.linspace(-30, 30, 80)
  f = 1 + 8 * (np.sqrt(144 + z**2) - 12)
  q = np.concatenate(
    [
      np.c_[np.full(80, T), a * z, a * np.sqrt(f / T), np.full(80, 0.002)]
      for T, a in ((0.02, 0.02), (0.04, 0.025))
    ]
  )
  r = fit_lscw(q)
  assert 6 < r.steps < 30
  assert r.iv_rmse < 0.02
  best = np.array(fit_lscw(q, max_steps=100).surface.parameters)
  np.testing.assert_allclose(r.surface.parameters, best, rtol=0, atol=1e-4)
  assert fit_lscw(q, max_steps=6).iv_rmse > 0.05  # six steps are too few


def test_a_fit_that_overshoots_goes_back():
  # Full Gauss-Newton steps go back and forth for good between two points
  # here: seven quotes on a smile and one far off it.
  k = [-0.18189, -0.17687, -0.17505, -0.07729]
  k += [-0.03515, 0.05012, 0.06018, 0.10341]
  iv = [0.40009, 0.40057, 0.39577, 0.3553, 0.33935, 0.3032, 0.41046, 0.28265]
  error = [0.0161, 0.01536, 0.01509, 0.00549]
  error += [0.00377, 0.00372, 0.00396, 0.00553]
  q = np.c_[np.full(8, 0.02656), k, iv, error]
  r = fit_lscw(q, roughness_sd=3)
  assert r.steps < 30
  best = fit_lscw(q, roughness_sd=3, max_steps=1000)
  assert r.steps == best.steps
  assert r.surface.parameters == best.surface.parameters


def test_tied_expiries_that_overshoot_go_downhill():
  # Damped each on its own, the steps of these expiries point uphill
  # together, and halving them led nowhere.
  q = [
    (0.061, 0.0446, 0.2838, 0.0098),
    (0.061, 0.0447, 0.2813, 0.0098),
    (0.0664, -0.0158, 0.2979, 0.0088),
    (0.0664, -0.009, 0.2889, 0.0087),
    (0.0664, -0.006, 0.288, 0.0087),
    (0.0664, -0.0007, 0.0873, 0.0087),
    (0.0664, 0.0139, 0.2817, 0.0088),
    (0.0664, 0.0278, 0.2833, 0.009),
    (0.0664, 0.0449, 0.2788, 0.0096),
    (0.0692, -0.0274, 0.2615, 0.0081),
    (0.0692, -0.0011, 0.2585, 0.0077),
    (0.0692, 0.0042, 0.26, 0.0078),
    (0.0692, 0.0075, 0.256, 0.0078),
    (0.0692, 0.0341, 0.2522, 0.0083),
    (0.0692, 0.0383, 0.245, 0.0085),
    (0.0692, 0.0535, 0.2458, 0.0092),
    (0.0692, 0.1333, 0.2361, 0.0167),
  ]
  r = fit_lscw(q)
  assert r.steps < 30
  best = fit_lscw(q, max_steps=1000)
  assert r.steps == best.steps
  # No worse than the fit from the smiles of the good quotes.
  good = fit_lscw([x for x in q if x[2] > 0.2])
  again = fit_lscw(q, start=good.surface, prior_center=None)
  np.testing.assert_allclose(
    r.surface.parameters, again.surface.parameters, atol=2e-3
  )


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
  r = fit_lscw(rows, prior_sd=[1e-6] + [3.0] * (m - 1))
  levels = [p[0] for p in r.surface.parameters]
  np.testing.assert_allclose(levels, np.sqrt(central), rtol=1e-9)


def test_term_scale_grows_with_the_square_root_of_the_gap():
  # Times 4x, IVs and errors halved: the same total variances and errors.
  # With term_sd * sqrt(gap), halving term_sd gives the same fit, bit for
  # bit (every factor is a power of 2); the default term_sd does not.
  q = to_iv(bars())
  q4 = q * [4.0, 1.0, 0.5, 0.5]
  r, r4 = fit_lscw(q), fit_lscw(q4, term_sd=0.5 / 2)
  assert r4.surface.parameters == r.surface.parameters
  assert r4.surface.times == tuple(4 * np.array(r.surface.times))
  moved = np.array(fit_lscw(q4).surface.parameters) - np.array(
    r.surface.parameters
  )
  assert abs(moved).max() > 0.01


def test_unsmoothed_fit_is_separate_fits(ssvi_rows):
  # term_sd=inf decouples the expiries: with no repair to couple them,
  # the joint fit is the fit of each expiry on its own.
  q = ssvi_rows
  r = fit_lscw(q, term_sd=np.inf)
  assert r.repairs == 0
  g = r.surface.grid
  alone = [
    fit_lscw(q[q[:, 0] == t], grid=g).surface.parameters[0]
    for t in r.surface.times
  ]
  np.testing.assert_allclose(r.surface.parameters, alone, rtol=0, atol=1e-12)
  smooth = np.array(fit_lscw(q, term_sd=0.1).surface.parameters)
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
    s = fit_lscw(near, **kw).surface
    assert s.grid == r.surface.grid
  with pytest.raises(ValueError, match="matching maturities and grid"):
    fit_lscw(q, grid=FIXTURE_GRID, previous=r.surface)
  with pytest.raises(ValueError, match="matching maturities and grid"):
    fit_lscw(q[q[:, 0] > q[0, 0]], previous=r.surface)  # one expiry fewer


def test_trace_records_the_stages_and_changes_nothing():
  q = to_iv(bars())
  tr = {}
  r, plain = fit_lscw(q, trace=tr), fit_lscw(q)
  assert r.surface.parameters == plain.surface.parameters
  assert r.surface.times == plain.surface.times
  for s in ("fit", "certify_fitted", "repair", "certify_repaired"):
    assert tr[f"{s}_ms"] > 0
  assert tr["fitted_check"] == "butterfly"
  assert tr["repairs"] == r.repairs > 0
  assert tr["times"].tolist() == list(r.surface.times)
  np.testing.assert_array_equal(tr["repaired"], r.surface.parameters)
  assert tr["fitted"].shape == tr["repaired"].shape
  assert (tr["fitted"] != tr["repaired"]).any()
