import importlib
from fractions import Fraction as F
from itertools import pairwise

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

from experiments.demo import synthetic
from experiments.grids import G5, G7, G8, W10
from experiments.replay import DATA, bars, to_iv
from smileforge import (
  Rejected,
  Surface,
  certify,
  coverage_grid,
  fit,
  parameter_names,
  project,
  refine,
)
from smileforge.exact import _density, _segment, _tail
from smileforge.fit import _term_step, roughness
from smileforge.repair import repair
from smileforge.surface import basis


def replay(panel="b"):
  return np.loadtxt(DATA / f"replay_parameters_{panel}.csv", delimiter=",")


# The draft method's prior on G8, for tests that pin its behavior.
LEGACY = dict(grid=G8, prior_sd=[0.15] + [0.5] * 7, roughness_sd=np.inf)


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
  s = Surface((1,), [later], G8)
  assert s.iv(1, 0.2 * np.array(G8)).min() >= 0.2 - 1e-15
  assert s.iv(1, -0.376) < 0.2
  with pytest.raises(Rejected, match="Calendar"):
    Surface((1, 2), [first, later], G8)


def test_one_ulp():
  rows = [[0.2] + [0.0] * 7, [np.nextafter(0.2, 0.0)] + [0.0] * 7]
  with pytest.raises(Rejected):
    Surface((0.1, 0.2), rows, G8)
  assert certify(G8, rows[::-1])


def test_modes():
  assert certify(G8, replay())
  with pytest.raises(Rejected, match="tail slopes"):
    certify(G8, replay("a"))
  with pytest.raises(Rejected, match="Butterfly"):
    certify(G8, replay("d"))
  for pg in "abcd":
    p = replay(pg)
    s, _ = project(np.arange(len(p)) + 1, p, G8)
    assert certify(G8, s.parameters)


# Engine
def test_basis_vs_independent_scipy():
  rng = np.random.default_rng(31)
  for grid in (G5, G7, G8, W10, (-2.0, -0.6, 0.0, 0.6, 1.7, 4.0)):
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
  s = Surface(range(1, 12), replay(), G8)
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


def test_immutable_snapshot():
  p = replay()
  s = Surface(range(1, 12), p, G8)
  p[:] = 0
  assert s.parameters[0][0] > 0.0
  with pytest.raises(AttributeError):
    s.parameters = ()  # ty: ignore[invalid-assignment]


def test_fits_and_warm_start():
  for grid in (G5, G7, G8, W10):
    q = to_iv(bars())
    r = fit(q, grid=grid)
    assert certify(grid, r.surface.parameters)
  for k in ("smooth", "event", "sparse", "outliers"):
    _, q, _ = synthetic(k)
    r = fit(q)
    s = fit(q, previous=r.surface).surface
    assert s.grid == r.surface.grid
    assert certify(s.grid, s.parameters)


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
      fit(q)
  with pytest.raises(ValueError, match="strictly increasing"):
    Surface((0.2, 0.1), replay()[:2], G8)
  with pytest.raises(Rejected):
    Surface((0.2,), [[0.4] + [np.nan] * 7], G8)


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


# Refinement


@pytest.fixture(scope="module")
def ssvi_surface():
  times = np.geomspace(14 / 365, 1.5, 6)
  rows = [
    [T, k, ssvi_iv(T, k), 0.002]
    for T in times
    for k in 0.5 * np.sqrt(T) * np.linspace(-3.0, 2.5, 30)
  ]
  return fit(rows, slices=0).surface


def test_certified_and_closer_to_truth_between_expiries(ssvi_surface):
  s = ssvi_surface
  r = refine(s, 4)
  assert r.rejected == ()
  assert r.expiries == s.times
  assert len(r.surface.times) == len(s.times) + 4 * (len(s.times) - 1)
  assert certify(s.grid, r.surface.parameters)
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


def test_trivial_cases(ssvi_surface):
  s = ssvi_surface
  r = refine(s, 0)
  assert r.surface is s
  assert (r.rejected, r.checks) == ((), ())
  assert r.repairs == (0,) * (len(s.times) - 1)  # one entry per gap
  one = Surface(s.times[:1], s.parameters[:1], s.grid)
  r = refine(one, 4)
  assert r.surface is one
  assert (r.rejected, r.checks, r.repairs) == ((), (), ())
  # Whole numbers of any type are accepted; bools and fractions are not.
  two = refine(s, 2).surface
  for n in (2.0, np.int64(2), np.float64(2)):
    assert refine(s, n).surface == two
  for bad in (-1, 2.5, np.inf, np.nan, True, np.True_):
    with pytest.raises(ValueError, match="nonnegative integer"):
      refine(s, bad)


def test_repair_holds_fixed_slices():
  s = fit(to_iv(bars()), slices=0, **LEGACY).surface
  x = np.array(s.parameters[3:6])
  x[1] = 0.5 * (x[0] + x[2])
  x[1, 0] = 1.02 * x[2, 0]  # above the later level
  with pytest.raises(Rejected):
    certify(G8, x)
  x[:, 0] = np.log(x[:, 0])
  metric = np.broadcast_to(np.diag([100.0] + [1.0] * 7), (3, 8, 8))
  y, steps = repair(G8, x, metric, fixed=[True, False, True])
  assert steps > 0
  assert y[[0, 2]].tobytes() == x[[0, 2]].tobytes()
  y[:, 0] = np.exp(y[:, 0])
  assert certify(G8, y)
  with pytest.raises(ValueError, match="per-slice metric"):
    repair(G8, x, metric, fixed=[True, False])


def test_refinement_repairs_rejected_gaps(monkeypatch):
  # Without term smoothing the long replay gaps leave interpolated slices
  # that fail the calendar check; repairing them recovers most gaps.
  s = fit(to_iv(bars()), slices=0, term_sd=np.inf, **LEGACY).surface
  module = importlib.import_module("smileforge.refine")
  monkeypatch.setattr(module, "repair", lambda g, x, m, **kw: (x, 0))
  plain = refine(s, 4)
  monkeypatch.undo()
  r = refine(s, 4)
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
  assert certify(G8, r.surface.parameters)
  kept = len(s.times) - 1 - len(r.rejected)
  assert len(r.surface.times) == len(s.times) + 4 * kept


def test_fit_refines_by_default():
  q = to_iv(bars())
  r, plain = fit(q), fit(q, slices=0)
  assert plain.refinement is None
  assert plain.fitted is plain.surface
  assert r.refinement is not None
  assert r.refinement.surface is r.surface
  assert r.fitted.parameters == plain.surface.parameters
  assert r.refinement.expiries == r.fitted.times
  rows = dict(zip(r.surface.times, r.surface.parameters))
  assert [rows[t] for t in r.fitted.times] == list(r.fitted.parameters)
  assert len(r.surface.times) > len(r.fitted.times)
  assert certify(r.surface.grid, r.surface.parameters)
  # A warm start from the refined surface uses its rows at the expiries.
  a = fit(q, previous=r.surface, slices=0).surface
  b = fit(q, previous=r.fitted, slices=0).surface
  assert a.parameters == b.parameters
  assert fit(q, slices=1.0).surface == fit(q, slices=1).surface
  for bad in (-1, 1.5, True):
    with pytest.raises(ValueError, match="nonnegative integer"):
      fit(q, slices=bad)


def test_expiries_ulps_apart_keep_the_plain_blend():
  # 0.1 + 0.2 is one ulp above 0.3: no slice fits strictly between them.
  rows = [
    [T, k, ssvi_iv(T, k), 0.002]
    for T in (0.1 + 0.2, 0.3, 0.5)
    for k in 0.5 * np.sqrt(T) * np.linspace(-3.0, 2.5, 30)
  ]
  r, plain = fit(rows), fit(rows, slices=0)
  assert r.refinement is not None
  assert r.fitted.parameters == plain.surface.parameters
  assert r.refinement.rejected == (0,)
  assert r.refinement.checks == ("spacing",)
  assert r.refinement.repairs == (0, 0)
  T = r.fitted.times
  assert T == (0.3, 0.1 + 0.2, 0.5)
  assert r.surface.times[:2] == T[:2]
  np.testing.assert_allclose(
    r.surface.times[2:-1], np.linspace(T[1], 0.5, 6)[1:-1]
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
  for grid in (G8, W10, (-12.0, -8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)):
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
  r = fit(q)
  assert r.surface.grid == coverage_grid(q)
  assert r.refinement is not None
  assert certify(r.surface.grid, r.surface.parameters)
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
    s = fit(near, slices=0, **kw).surface
    assert s.grid == r.surface.grid
  with pytest.raises(ValueError, match="matching maturities and grid"):
    fit(q, grid=G8, previous=r.surface)
