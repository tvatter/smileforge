"""CVI's fit: the program against the paper's formulas and direct derivatives,
its solution against a frozen reference, and the interface."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

import smileforge
from smileforge import (
  Clamped,
  Rejected,
  certify,
  fit,
  fit_cvi,
  fit_lscw,
  repair,
)
from smileforge._repair import center_metric
from smileforge.build import _term_weights
from smileforge.cvi import (
  CENTER,
  LEE,
  LOW,
  TIGHT,
  _clarabel,
  _knots,
  _Program,
)

pytest.importorskip("clarabel", reason="extra cvi not installed")

FIXTURE = Path(__file__).parents[1] / "data/fixtures/cvi_reference.json"
REFERENCE = json.loads(FIXTURE.read_text())["markets"]
KNOTS = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
SMOOTHING, STRIKES = 0.05, 20
TIMES = np.array([0.1, 0.25, 0.5])
# Scales of the term: none, one, one per gap with a jump, one per gap and cell.
JUMP = [[0.02], [np.inf]]
SCALES = np.inf, 0.02, JUMP, np.geomspace(0.01, 0.1, 14).reshape(2, 7)


def quotes_of(market):
  return np.array(market["quotes"], float)  # null becomes NaN


def small(onesided=True, term_sd=np.inf):
  """A program of three expiries, the level of the second above that of the
  third, with its quotes [e, z, mid, bid, ask] in units of f, and anchors."""
  rng = np.random.default_rng(3)
  a = np.array([0.05, 0.13, 0.12])
  e = np.repeat(np.arange(3), 15)
  z = np.tile(np.linspace(-2.9, 1.9, 15), 3)
  mid = 1 - 0.1 * z + 0.1 * z**2 + rng.normal(0, 0.01, 45)
  half = rng.uniform(0.01, 0.05, 45)
  bid, ask = mid - half, mid + half
  if onesided:
    bid[::4], ask[3::8] = np.nan, np.nan
  f = np.array([mid, bid, ask])
  term = _term_weights(term_sd, TIMES, len(KNOTS) - 1)
  program = _Program(Clamped(KNOTS), a, e, z, f, STRIKES, SMOOTHING, term)
  return program, a, e, z, f


def shapes(n=3, seed=0):
  """Random weights of n positive smiles, and random directions."""
  rng = np.random.default_rng(seed)
  z = np.linspace(-3, 2, 60)
  B = Clamped(KNOTS).at(z)[0]
  f = 0.5 + rng.uniform(0.1, 0.4, (n, 1)) * np.sqrt(0.2 + (z - 0.2) ** 2)
  w = np.linalg.lstsq(B, f.T, rcond=None)[0].T
  return w + rng.normal(0, 0.01, w.shape), rng.normal(size=w.shape)


def objective(w, a, e, z, f, smoothing=SMOOTHING, term_sd=np.inf):
  """The paper's objective and the term, from their formulas, one quote and
  one slope at a time."""
  family, total = Clamped(KNOTS), 0.0
  for j in range(len(a)):
    fit = family.at(z)[0] @ w[j]
    rows = [
      (x, m, b, s, a[j] * y)
      for x, m, b, s, y, i in zip(fit, *f, z, e)
      if i == j
    ]
    both = [r for r in rows if np.isfinite(r[2] + r[3])]
    total += np.mean([((x - m) / (s - b)) ** 2 for x, m, b, s, _ in both])
    q = sum((s - b) ** -2 for _, _, b, s, _ in both)
    asks = [(x - s, s, k) for x, _, b, s, k in rows if np.isnan(b)]
    bids = [(b - x, b, k) for x, _, b, s, k in rows if np.isnan(s)]
    for side in filter(None, (asks, bids)):
      std = [a[j] * np.sqrt(v) for _, v, _ in side]
      d1 = [-k / s + s / 2 for (_, _, k), s in zip(side, std)]
      vega = np.exp(-np.square(d1) / 2)
      share = q * vega / vega.sum()
      excess = np.array([max(x, 0) for x, _, _ in side])
      total += np.mean(share * excess**2)
    c = family.at(np.array(KNOTS), second=True)[2] @ w[j]
    total += smoothing * np.abs(np.diff(c)).sum()
  N = np.isfinite(f[2] - f[1]).sum() / len(a)
  slope = np.diff(w @ family.at(np.array(KNOTS))[0].T) / np.diff(KNOTS)
  for (i, j), sd in np.ndenumerate(np.broadcast_to(term_sd, (2, 7))):
    change, gap = slope[i + 1, j] - slope[i, j], TIMES[i + 1] - TIMES[i]
    total += change**2 / (2 * sd**2 * gap) / (2 * N)
  return total


@pytest.mark.parametrize("term_sd", SCALES, ids=["inf", "one", "gap", "cell"])
def test_objective_is_the_papers_and_the_term(term_sd):
  # In the solver's variables, with the bounds on |differences of f''| and
  # the excesses at their least.
  p, a, e, z, f = small(term_sd=term_sd)
  n, size, t = 3, p.family.size, len(KNOTS) - 1
  owner, E, bound = p.excess
  assert len(bound) == np.isnan(f[1:]).sum() > 10
  P = p.P + sp.triu(p.P, 1).T
  c = p.family.at(np.array(KNOTS), second=True)[2]
  for seed in range(3):
    w, _ = shapes(seed=seed)
    excess = np.maximum(np.einsum("ij,ij->i", E, w[owner]) - bound, 0)
    assert (excess > 0).any()
    y = np.r_[w.ravel(), abs(np.diff(w @ c.T)).ravel(), excess]
    assert len(y) == n * (size + t) + len(bound)
    # The rows that define those variables hold there.
    rows = slice(2 * n, 2 * n + 2 * n * t + len(bound))
    assert (p.A @ y - p.b)[rows].max() < 1e-12
    x = (y - p.x0) / p.scale
    value = x @ (P @ x) / 2 + p.q @ x + p.constant
    direct = objective(w, a, e, z, f, term_sd=term_sd)
    assert value == pytest.approx(direct, rel=1e-12)
  # At x0 its gradient is zero, with the square of the total variation in
  # place of it.
  w, D = p.x0[: n * size].reshape(n, size), np.diff(c, axis=0)
  gradient = (p.q / p.scale)[: w.size].reshape(w.shape)
  gradient += 2 * SMOOTHING * w @ D.T @ D
  np.testing.assert_allclose(gradient, 0, atol=1e-6)


def with_center(H, family):
  """The metric of the repair from the Hessian of an expiry's objective."""
  C = center_metric(family)[1:, 1:]
  return H + CENTER * np.trace(H) / np.trace(C) * C


def test_metric_is_the_hessian_of_the_objective():
  p, a, e, z, f = small(term_sd=JUMP)
  w, _ = shapes(seed=1)
  c = np.diff(p.family.at(np.array(KNOTS), second=True)[2], axis=0)
  H = p.metric(w)
  np.testing.assert_array_equal(H[:, 0], np.eye(1 + p.family.size)[[0] * 3])
  h, size = 1e-3, p.family.size
  # Without the total variation, a quadratic in each expiry's weights as
  # long as no quote enters or leaves its bound: exact differences.
  for j in range(3):
    D = np.zeros((size, size))
    for r in range(size):
      for s in range(size):
        for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
          v = w.copy()
          v[j, r] += x * h
          v[j, s] += y * h
          D[r, s] += x * y * objective(v, a, e, z, f, 0, JUMP) / (4 * h * h)
    D = with_center(D + 2 * SMOOTHING * c.T @ c, p.family)
    np.testing.assert_allclose(H[j, 1:, 1:], D, atol=1e-8 * abs(D).max())


def test_density_rows_are_the_papers():
  # Equations (2) to (4) of the paper in its own variables: variance v,
  # s = v'/v*, c = v''/v*, and k.
  p, a, *_ = small()
  anchor = np.array([0.3, 0.25, 0.2])
  T, star = (a / anchor) ** 2, anchor**2
  w, step = shapes()
  M, h = p.density(w)
  M = M[:, : w.size]
  new = w + 0.1 * step
  gap = (h - M @ new.ravel()).reshape(3, STRIKES + 2)
  z = np.linspace(KNOTS[0], KNOTS[-1], STRIKES + 2)[1:-1]
  B, B1, B2 = p.family.at(z, second=True)
  end, slope, _ = p.family.at(np.array(KNOTS)[[0, -1]], second=True)
  for j in range(3):
    k, V, t = a[j] * z, star[j], T[j]
    v, s = V * B @ w[j], B1 @ w[j]
    root = np.sqrt(v * t)
    d1, d2 = (-k + v * t / 2) / root, (-k - v * t / 2) / root
    b0 = V / (2 * v) * s**2 + np.sqrt(V * t) * s
    b0 -= 2 * (1 + d1 * np.sqrt(V / v) * s + d1 * d2 * s**2 * V / (4 * v))
    b1 = V / v * s + np.sqrt(V * t)
    b1 -= 2 * (d1 * np.sqrt(V / v) + d1 * d2 * s * V / (2 * v))
    inner = np.sqrt(V * t) - k / 2 * s * V / v
    b2 = s / v * (-V / (2 * v) * s - 2 * k / (v * t) * inner)
    c = B2 @ new[j]
    bound = b0 + b1 * (B1 @ new[j] - s) + b2 * (V * B @ new[j] - v)
    np.testing.assert_allclose(gap[j, :-2], c - bound, rtol=1e-9)

    # (4) at the first knot, (3) at the last, linearized by a complex step.
    def edge(v, k, sign, V=V, t=t):
      r = np.sqrt(v * t) * np.sqrt(1 + v * t / 4)
      below = np.sqrt(V) * (k**2 - v**2 * t**2 / 4 - v * t)
      return 2 * v * np.sqrt(t) * (k - sign * r) / below

    for i, sign in ((0, -1), (1, 1)):
      k = a[j] * KNOTS[[0, -1][i]]
      v, u = V * end[i] @ w[j], V * end[i] @ new[j]
      by_v = edge(v + 1e-30j, k, sign).imag / 1e-30
      bound = edge(v, k, sign) + by_v * (u - v)
      expected = sign * (bound - slope[i] @ new[j])
      assert gap[j, STRIKES + i] == pytest.approx(expected, rel=1e-9)


def test_density_rows_are_tangent_to_the_density():
  # Independent of the paper: twice the density factor g of Gatheral and
  # Jacquier in total variance and k, its derivative by a complex step.
  p, a, *_ = small()
  w, step = shapes(seed=2)
  M, h = p.density(w)
  M = M[:, : w.size]
  z = np.linspace(KNOTS[0], KNOTS[-1], STRIKES + 2)[1:-1]
  B, B1, B2 = p.family.at(z, second=True)
  scale = a[:, None]

  def g(w):
    k, v = scale * z, scale**2 * (w @ B.T)
    v1, v2 = scale * (w @ B1.T), w @ B2.T
    return (1 - k * v1 / (2 * v)) ** 2 - v1**2 / 4 * (1 / v + 1 / 4) + v2 / 2

  inside = np.arange(3 * (STRIKES + 2)).reshape(3, -1)[:, :-2]
  np.testing.assert_allclose((h - M @ w.ravel())[inside], 2 * g(w), rtol=1e-9)
  slope = 2 * g(w + 1e-30j * step).imag / 1e-30
  np.testing.assert_allclose(-(M @ step.ravel())[inside], slope, rtol=1e-9)
  # At an end knot with f'' = 0, on the bound itself: g = 0 there.
  end, slope = p.ends
  for i, x in enumerate((-KNOTS[0], KNOTS[-1])):
    f = w @ end[i]
    ends = np.arange(3) * (STRIKES + 2) + STRIKES + i
    m = slope[i] @ w.T + (h - M @ w.ravel())[ends]
    v, v1 = a**2 * f, a * m
    g0 = (1 - a * x * v1 / (2 * v)) ** 2 - v1**2 / 4 * (1 / v + 1 / 4)
    np.testing.assert_allclose(g0, 0, atol=1e-12)


def test_other_rows_against_direct_evaluation():
  p, a, *_ = small()
  w, _ = shapes(seed=4)
  y = np.r_[w.ravel(), np.zeros(len(p.x0) - w.size)]
  n, t = 3, len(KNOTS) - 1
  slack = p.b - p.A @ y
  f = [lambda z, j=j: p.family.at(np.asarray(z))[0] @ w[j] for j in range(n)]
  lo, hi = KNOTS[0], KNOTS[-1]
  # Zero curvature at the end knots.
  curve = p.family.at(np.array([lo, hi]), second=True)[2] @ w.T
  np.testing.assert_allclose(-slack[: 2 * n], curve.T.ravel(), rtol=1e-9)
  at = 2 * n + 2 * n * t + len(p.excess[2])
  # Positive variance at the first expiry.
  z = np.linspace(lo, hi, STRIKES)
  np.testing.assert_allclose(slack[at : at + STRIKES], f[0](z), rtol=1e-12)
  at += STRIKES
  m = np.array([[g(lo - 1) - g(lo), g(hi + 1) - g(hi)] for g in f])
  np.testing.assert_allclose(slack[at : at + 2 * n], m.ravel(), rtol=1e-9)
  at += 2 * n
  # Total variance at the same k = log K/F, in units of the later level
  # squared. The second level is above the third: its outer strikes fall
  # beyond the knots of the third, where the variance is linear.
  for j in range(n - 1):
    k = a[j] * z
    if j == 1:
      assert (k / a[2] < lo).any()
      assert (k / a[2] > hi).any()
    order = a[j + 1] ** 2 * f[j + 1](k / a[j + 1]) - a[j] ** 2 * f[j](z)
    got = a[j + 1] ** 2 * slack[at : at + STRIKES]
    np.testing.assert_allclose(got, order, rtol=1e-9, atol=1e-14)
    at += STRIKES
  # Wing slopes of the total variance in k: in order, and at most 2.
  s = a[:, None] * m
  got = slack[at : at + 2 * (n - 1)].reshape(n - 1, 2) * a[1:, None]
  np.testing.assert_allclose(got, np.diff(s, axis=0), rtol=1e-9, atol=1e-14)
  np.testing.assert_allclose(slack[at + 2 * (n - 1) :], LEE - s.ravel())
  assert 1.99 < LEE < 2


@pytest.mark.parametrize("market", REFERENCE, ids=lambda m: m["market"])
def test_fit_matches_the_frozen_reference(market):
  # vol-surface-cvi through cvxpy on the same quotes. In f'' the program is
  # not strictly convex away from the quotes: only the objective and the
  # volatilities at the quotes are determined.
  q, trace = quotes_of(market), {}
  t, k, mid = q[np.lexsort((q[:, 1], q[:, 0]))][:, :3].T
  # Its anchor: the mid IV interpolated at the forward.
  anchor = [np.interp(0.0, k[t == T], mid[t == T]) for T in np.unique(t)]
  r = fit_cvi(q, anchor=anchor, trace=trace)
  assert r.surface.family == Clamped(market["knots"])
  assert trace["objective"] == pytest.approx(market["objective"], rel=1e-7)
  z = r.surface.family.at
  for row, T, weights in zip(
    trace["fitted"], trace["times"], market["weights"]
  ):
    at = z(k[t == T] / row[0])[0]
    iv = row[0] * np.sqrt(at @ row[1:] / T)
    np.testing.assert_allclose(iv, np.sqrt(at @ weights), atol=2e-6)
  assert certify(r.surface.family, r.surface.parameters)


@pytest.mark.parametrize("term_sd", [np.inf, 0.02])
def test_solution_is_optimal(term_sd):
  # Karush-Kuhn-Tucker conditions of the last pass, from the solver's primal
  # and dual vectors: enough for the optimum of a convex program.
  p, *_ = small(term_sd=term_sd)
  _, w = p.solve()
  out, new = p.solve(w)
  assert str(out.status) == "Solved"
  M, h = p.density(w)
  A = sp.vstack([p.A, M]) @ sp.diags_array(p.scale)
  b = np.r_[p.b, h] - sp.vstack([p.A, M]) @ p.x0
  x, slack = np.array(out.x), b - A @ np.array(out.x)
  # The solver sees rows of unit norm.
  dual = np.array(out.z) / np.sqrt((A * A).sum(axis=1))
  assert abs(slack[:6]).max() < 1e-9
  assert slack[6:].min() > -1e-9
  assert dual[6:].min() > -1e-9
  assert abs(dual @ slack) < 1e-7
  gradient = (p.P + sp.triu(p.P, 1).T) @ x + p.q + A.T @ dual
  assert abs(gradient).max() < 1e-7
  # The second pass meets the density conditions that it linearizes.
  assert (h - M[:, : new.size] @ new.ravel()).min() > -1e-8


def test_a_spread_near_zero():
  # The least squares with the residuals as variables: its matrix holds the
  # spreads' ratio, not the square of it, and no change of variables.
  _, a, e, z, f = small(onesided=False)
  f[1:, 20] = f[0, 20] - 1e-9, f[0, 20] + 1e-9
  none = np.zeros((2, len(KNOTS) - 1))
  p = _Program(Clamped(KNOTS), a, e, z, f, STRIKES, SMOOTHING, none)
  _, w = p.solve()
  spread, n, m = f[2] - f[1], len(p.q), len(z)
  spread[20] = TIGHT * np.median(spread[15:30])
  root = 1 / (spread * np.sqrt(15))
  B, at = p.family.at(z)[0], p.family.size * e[:, None]
  X = np.zeros((m, n))
  np.put_along_axis(X, at + np.arange(p.family.size), root[:, None] * B, 1)
  fit = np.c_[X, -np.eye(m)]
  A = sp.vstack([fit, sp.hstack([p.A, sp.csr_array((len(p.b), m))])])
  c = _clarabel()
  cones = [c.ZeroConeT(m + 6), c.NonnegativeConeT(len(p.b) - 6)]
  settings = c.DefaultSettings()
  settings.verbose = False
  P = sp.diags_array(np.r_[np.zeros(n), np.full(m, 2.0)], format="csc")
  cost = np.zeros(n + m)
  cost[w.size : n] = SMOOTHING
  b = np.r_[root * f[0], p.b]
  out = c.DefaultSolver(P, cost, sp.csc_array(A), b, cones, settings).solve()
  assert str(out.status) == "Solved"
  other = np.reshape(out.x[: w.size], w.shape)
  value = np.einsum("ij,ij->i", B, w[e])
  np.testing.assert_allclose(value, np.sum(B * other[e], 1), atol=1e-6)
  assert abs(value - f[0])[20] < 1e-6


def base():
  """Rows [T, k, mid, bid, ask] of three expiries."""
  k = np.linspace(-0.3, 0.25, 12)
  rows = []
  for T in TIMES:
    x = k * np.sqrt(T / 0.25)
    iv = 0.2 - 0.12 * x + 0.35 * x**2
    rows.append(np.c_[np.full(12, T), x, iv, iv - 0.004, iv + 0.004])
  return np.concatenate(rows)


def test_one_sided_quotes_count_beyond_their_side_only():
  q = base()
  at = 12 + 9  # a call quote of the second expiry
  T, k, mid = q[at, :3]
  knots = Clamped([-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4]).knots

  def iv(mid, bid, ask):
    rows = q.copy()
    rows[at, 2:] = mid, bid, ask
    r = fit_cvi(rows, knots=knots, anchor=0.2)
    return float(r.surface.iv(T, k))

  nan = np.nan
  free = iv(nan, nan, mid + 0.05)  # an ask far above binds nothing
  assert iv(nan, mid - 0.05, nan) == pytest.approx(free, abs=1e-6)
  assert free == pytest.approx(mid, abs=0.002)
  low, high = mid - 0.02, mid + 0.02
  assert low < iv(nan, nan, low) < free - 1e-3  # pulled down to an ask
  assert free + 1e-3 < iv(nan, high, nan) < high  # and up to a bid
  # The mid of a one-sided quote moves no fit.
  assert iv(low - 0.01, nan, low) == iv(nan, nan, low)


def test_quotes_outside_given_knots_only_count_above_their_ask():
  q = base()
  knots = (-1.5, -1, -0.5, 0, 0.5, 1, 1.5)
  outside = abs(q[:, 1] / (0.2 * np.sqrt(q[:, 0]))) > 1.5
  assert outside.any()
  ask_only = q.copy()
  ask_only[outside, 2:4] = np.nan
  a, b = (
    fit_cvi(rows, knots=knots, anchor=[0.2] * 3).surface
    for rows in (q, ask_only)
  )
  assert a.family == Clamped(knots)
  assert a.parameters == b.parameters
  # An ask below the fit pulls it down from there.
  at = np.flatnonzero(outside)[-1]
  low = q.copy()
  low[at, 2:] *= 0.9
  c = fit_cvi(low, knots=knots, anchor=0.2).surface
  T, k = q[at, :2]
  assert c.iv(T, k) < a.iv(T, k) - 1e-3


def test_one_input_format_for_both_models():
  q = base()
  four = np.c_[q[:, :3], np.full(len(q), 0.004)]
  same = np.c_[q[:, :3], q[:, 2] - 0.004, q[:, 2] + 0.004]
  r = fit(four, model="cvi")
  assert r.surface.parameters == fit_cvi(same).surface.parameters
  assert r.surface.parameters == fit_cvi(four).surface.parameters
  assert r.within_error == 1
  assert r.max_error_units < 1
  assert r.steps == 2
  s = fit(four)
  assert s.surface == fit(four, model="lscw").surface == fit_lscw(four).surface
  assert type(s) is type(r)
  # With a bid and an ask that are not symmetric, the error is their mean.
  wide = same.copy()
  wide[:, 4] += 0.004
  r = fit_cvi(wide)
  at = [r.surface.iv(T, k) for T, k in q[:, :2]]
  worst = max(abs(np.ravel(at) - q[:, 2])) / 0.006
  assert r.max_error_units == pytest.approx(worst, rel=1e-9)
  # An error at or above the IV leaves no bid: the quote has an ask only.
  four[5, 3], same[5, 3:] = 0.5, (np.nan, q[5, 2] + 0.5)
  r = fit(four, model="cvi")
  assert r.surface == fit_cvi(same).surface
  with pytest.raises(ValueError, match=r"\['cvi', 'lscw'\], not 'ssvi'"):
    fit(four, model="ssvi")
  # An option of the other model.
  with pytest.raises(TypeError, match=r"fit_cvi.*huber"):
    fit(four, model="cvi", huber=2.0)
  with pytest.raises(TypeError, match=r"fit_lscw.*smoothing"):
    fit(four, smoothing=0.1)


def noisy():
  """A market on which every constraint and option acts."""
  q, rng = base(), np.random.default_rng(2)
  q[:, 2:] += rng.normal(0, 0.012, (len(q), 1))
  return q


def test_options_act():
  q = noisy()
  default = fit_cvi(q).surface
  assert fit_cvi(q[np.random.default_rng(0).permutation(36)]).surface == default
  for option, value, other in (
    ("knots", 15, 9),
    ("strikes", 20, 5),
    ("passes", 2, 1),
    ("smoothing", 0.05, 0.5),
    ("term_sd", np.inf, 0.35),
  ):
    assert fit_cvi(q, **{option: value}).surface == default
    assert fit_cvi(q, **{option: other}).surface != default


def test_term_scale_grows_with_the_square_root_of_the_gap():
  # As for fit_lscw: at times 4x and half the IVs the total variances are the
  # same, and so is the fit with half the scale, bit for bit.
  q, later = noisy(), noisy() * [4, 1, 0.5, 0.5, 0.5]
  tied = fit_cvi(q, term_sd=0.2).surface.parameters
  assert fit_cvi(later, term_sd=0.1).surface.parameters == tied
  assert fit_cvi(later, term_sd=0.2).surface.parameters != tied


def test_a_strong_term_gives_all_expiries_one_shape():
  q = base()
  q = q[(q[:, 0] != 0.25) | (q[:, 1] < 0)]  # the second has puts only

  def spread(**options):
    """Of the slopes of f between two knots, over the expiries."""
    s = fit_cvi(q, **options).surface
    knots = np.array(s.family.knots)
    f = np.array(s.parameters)[:, 1:] @ s.family.at(knots)[0].T
    return np.ptp(np.diff(f) / np.diff(knots), axis=0).max()

  assert spread(term_sd=1e-3) < 1e-3
  assert spread() > 0.1


def test_each_pass_is_linearized_at_the_one_before(monkeypatch):
  real, calls, trace = _Program.solve, [], {}

  def solve(self, weights=None):
    out = real(self, weights)
    calls.append((weights, out[1]))
    return out

  monkeypatch.setattr(_Program, "solve", solve)
  fit_cvi(noisy(), passes=3, trace=trace)
  at, solutions = zip(*calls)
  assert at[0] is None
  assert at[1] is solutions[0]
  assert at[2] is solutions[1]
  np.testing.assert_array_equal(trace["fitted"][:, 1:], solutions[2])


def test_repair_in_the_metric_of_the_objective():
  q, trace = noisy(), {}
  r = fit_cvi(q, passes=1, trace=trace)
  assert r.repairs > 0
  # The Hessian, from the paper's formula for quotes with both sides.
  rows, family = trace["fitted"], r.surface.family
  c = np.diff(family.at(np.array(family.knots), second=True)[2], axis=0)
  metric = np.zeros((3, family.size + 1, family.size + 1))
  metric[:, 0, 0] = 1
  for M, level, T in zip(metric, rows[:, 0], trace["times"]):
    _, k, _, bid, ask = q[q[:, 0] == T].T
    B = family.at(k / level)[0] / (ask**2 - bid**2)[:, None] * level**2 / T
    H = 2 * B.T @ B / len(k) + 2 * SMOOTHING * c.T @ c
    M[1:, 1:] = with_center(H, family)
  held, _ = repair(family, rows, metric, fixed_level=True)
  np.testing.assert_allclose(trace["repaired"], held, atol=1e-6)
  np.testing.assert_array_equal(held[:, 0], rows[:, 0])
  for other in (
    repair(family, rows, metric)[0],
    repair(family, rows, fixed_level=True)[0],
  ):
    assert abs(other - held).max() > 1e-4


def test_expiry_with_one_quote(monkeypatch):
  # Three expiries a day apart, quoted far into the puts and off the smile by
  # more than the spread, the last at one strike.
  rng, rows = np.random.default_rng(2), []
  many = np.linspace(-25, 4, 15)
  for days, z in ((33, many), (34, many), (35, np.array([-0.1]))):
    T = days / 365
    iv = 0.16 * np.sqrt(0.7 - 0.36 * z + 0.6 * np.sqrt(z**2 + 0.25))
    half = 0.02 * iv * (1 + abs(z) / 4)
    iv = iv + 1.5 * half * rng.uniform(-1, 1, len(z))
    k = 0.16 * np.sqrt(T) * z
    rows.append(np.c_[np.full(len(z), T), k, iv, iv - half, iv + half])
  q = np.concatenate(rows)

  def moved():
    """The largest change of f at a knot in the repair of the last slice."""
    trace = {}
    r = fit_cvi(q, trace=trace)
    assert r.repairs > 0
    assert certify(r.surface.family, r.surface.parameters)
    B = r.surface.family.at(np.array(r.surface.family.knots))[0]
    return abs(B @ (trace["repaired"] - trace["fitted"])[-1, 1:]).max()

  assert moved() < 0.5
  # With a ridge of 1e-12 instead, the repair swings this slice away.
  monkeypatch.setattr(
    "smileforge.cvi.center_metric", lambda family: np.eye(1 + family.size)
  )
  monkeypatch.setattr("smileforge.cvi.CENTER", 1e-12 * 17)  # 17 weights
  assert moved() > 5


def test_anchor():
  q = base()
  times = np.array([0.1, 0.25, 0.5])

  def anchors(q, **options):
    levels = [row[0] for row in fit_cvi(q, **options).surface.parameters]
    return levels / np.sqrt(times)

  given = [0.19, 0.2, 0.22]
  np.testing.assert_allclose(anchors(q, anchor=given), given)
  # The second expiry is quoted on one side of the forward: its rate is
  # interpolated in time. The mid of a quote without a bid counts.
  q = q[(q[:, 0] != 0.25) | (q[:, 1] > 0)]
  q[abs(q[:, 1]) < 0.02, 3] = np.nan
  T, k, mid = q[:, :3].T
  first, last = (np.interp(0, k[t == T], mid[t == T] ** 2) for t in (0.1, 0.5))
  middle = first + (last - first) * 0.15 / 0.4
  np.testing.assert_allclose(anchors(q) ** 2, [first, middle, last])


def test_default_knots():
  z = np.array([-4.03, -0.3, 0.2, 3.02])
  knots = _knots(z, 15)
  assert len(knots) == 15
  assert knots[0] == np.floor(64 * -4.03) / 64
  assert knots[-1] == np.ceil(64 * 3.02) / 64
  assert np.array_equal(64 * knots, np.round(64 * knots))
  assert 0 in knots
  u = np.arcsinh(knots)
  for side in (u[knots <= 0], u[knots >= 0]):  # evenly, up to the rounding
    assert np.ptp(np.diff(side)) < 2 / 64
  # Quotes on one side: 0 stays inside, and exact multiples stay put.
  assert _knots(np.array([0.5, 3.0]), 10)[[0, -1]].tolist() == [-1, 3]
  r = fit_cvi(base(), knots=9)
  assert len(r.surface.family.knots) == 9
  # One expiry has no calendar rows, and nothing to tie.
  one = fit_cvi(base()[:12])
  assert len(one.surface.times) == 1
  assert fit_cvi(base()[:12], term_sd=0.1).surface == one.surface


def test_failed_program_is_rejected(monkeypatch):
  real, tries = _clarabel(), []

  def ending(*statuses):
    """Clarabel, with the status of each solve replaced."""

    class Solver:
      def __init__(self, *args):
        self.args = args

      def solve(self):
        tries.append(self.args[-1].static_regularization_constant)
        out = real.DefaultSolver(*self.args).solve()
        status = statuses[len(tries) - 1]
        x = np.array(out.x)
        if status == "not finite":
          status, x[0] = "Solved", np.nan
        kept = {c: getattr(out, c) for c in ("obj_val", "solve_time")}
        return SimpleNamespace(status=status, x=x, **kept)

    tries.clear()
    fake = SimpleNamespace(**{**vars(real), "DefaultSolver": Solver})
    monkeypatch.setattr("smileforge.cvi._clarabel", lambda: fake)

  # A pass short of the tolerance is solved again, with more regularization.
  ending("Solved", "AlmostSolved", "Solved")
  assert fit_cvi(base()).steps == 2
  assert tries == [1e-8, 1e-8, 1e-7]
  # Twice is a failed fit, whatever the pass.
  for statuses in (
    ["Solved", "AlmostSolved", "AlmostSolved"],
    ["AlmostSolved", "PrimalInfeasible"],
    ["Solved", "not finite", "not finite"],
  ):
    ending(*statuses)
    with pytest.raises(Rejected, match=statuses[-1]) as e:
      fit_cvi(base())
    assert e.value.check == "solver"
    assert len(tries) == len(statuses)


def test_linearization_at_a_least_variance():
  # A constant f is one with equal weights. At a lower one than LOW, between
  # the end knots and at them, the rows are those at LOW.
  p, *_ = small()
  M, h = p.density(np.full((3, p.family.size), LOW))
  for f in (0.0, -1.0):
    low, bound = p.density(np.full((3, p.family.size), f))
    np.testing.assert_allclose((low - M).toarray(), 0, atol=1e-9)
    np.testing.assert_allclose(bound, h, rtol=1e-12)


def test_trace_changes_nothing():
  trace = {}
  r = fit_cvi(base(), trace=trace)
  assert r.surface == fit_cvi(base()).surface
  assert 0 < trace["solve_ms"] < trace["fit_ms"]
  assert trace["certify_fitted_ms"] > 0
  # These slices certify as fitted: no repair runs.
  assert trace["fitted_check"] == ""
  assert "repair_ms" not in trace
  np.testing.assert_array_equal(trace["repaired"], trace["fitted"])
  # The levels are data: the repair holds them.
  trace = {}
  r = fit_cvi(noisy(), trace=trace)
  assert trace["fitted_check"] != ""
  assert r.repairs > 0
  levels = trace["fitted"][:, 0]
  np.testing.assert_array_equal(trace["repaired"][:, 0], levels)
  assert [row[0] for row in r.surface.parameters] == levels.tolist()


def test_invalid_input():
  q = base()

  columns = ["T", "k", "mid", "bid", "ask"]
  nan = np.nan
  for changes in (
    dict(T=0),
    dict(k=np.inf),
    dict(mid=nan),
    dict(bid=-0.1),
    dict(bid=1.0),
    dict(bid=q[0, 2]),
    dict(ask=q[0, 2]),
    dict(ask=0.01),
    dict(ask=np.inf),
    dict(bid=nan, ask=nan),
  ):
    rows = q.copy()
    for column, value in changes.items():
      rows[0, columns.index(column)] = value
    with pytest.raises(ValueError, match="bid < mid < ask"):
      fit_cvi(rows)
  with pytest.raises(ValueError, match="rows"):
    fit_cvi(q[:, :3])
  with pytest.raises(ValueError, match="IV and error positive"):
    fit_cvi(np.c_[q[:, :3], np.zeros(len(q))])
  asks = q.copy()
  asks[:12, 3] = nan  # an expiry without a bid
  with pytest.raises(ValueError, match="Every expiry needs"):
    fit_cvi(asks)
  with pytest.raises(ValueError, match="error below the IV"):
    fit_cvi(np.c_[q[:, :3], q[:, 2]])
  with pytest.raises(ValueError, match="on the knots"):
    fit_cvi(q, knots=[50, 60, 70, 80])
  with pytest.raises(ValueError, match=r"one per expiry \(3\)"):
    fit_cvi(q, anchor=[0.2, 0.2])
  for options in (
    dict(strikes=0),
    dict(passes=0),
    dict(passes=1.5),
    dict(knots=0),
    dict(knots=[0, 1]),
    dict(anchor=-0.2),
    dict(anchor=nan),
    dict(smoothing=-1),
    dict(term_sd=-0.1),
    dict(term_sd=nan),
    dict(term_sd=np.ones(3)),
  ):
    with pytest.raises(ValueError, match=r".+"):
      fit_cvi(q, **options)
  with pytest.raises(ValueError, match="term scales"):
    fit_cvi(q[:12], term_sd=0)  # even if one expiry has nothing to tie


def test_without_clarabel(monkeypatch):
  monkeypatch.setitem(sys.modules, "clarabel", None)
  with pytest.raises(ImportError, match=r"smileforge\[cvi\]"):
    fit_cvi(base())
  assert smileforge.fit(np.c_[base()[:, :3], np.full(36, 0.004)]).surface
