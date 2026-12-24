"""Audit tests: outcome classes, short end, float vs rational, round trips,
priors."""

import copy
import pickle
from fractions import Fraction as F
from itertools import pairwise

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr

from experiments.demo import synthetic
from experiments.replay import DATA, FIXTURE_GRID, bars, to_iv
from smileforge import (
  Inconclusive,
  Rejected,
  Surface,
  Violation,
  certify,
  coverage_grid,
  fit_lscw,
)
from smileforge.exact import (
  _scan,
  _tail,
  basis_coefficients,
  clear_cache,
  parameter_names,
)
from smileforge.family import basis
from smileforge.surface import _log_time_value


def replay(panel="b"):
  return np.loadtxt(DATA / f"replay_parameters_{panel}.csv", delimiter=",")


def black(k, w):
  """Normalized Black call C/(D F) at log-forward strike k, total variance w."""
  v = np.sqrt(w)
  d1 = -k / v + v / 2
  return ndtr(d1) - np.exp(k) * ndtr(d1 - v)


def density(grid, row, k):
  """Gatheral-Jacquier g(k) of one slice, from the float spline."""
  a, *b = row
  f, d, dd = basis(grid).at(np.asarray(k) / a, second=True)
  f, d, dd = 1 + f @ b, d @ b, dd @ b
  z = k / a
  return (
    (2 * f - z * d) ** 2 / 4
    - (f + a * a * f * f / 4) * d * d / 4
    + f * f * dd / 2
  ) / f**2


# Outcomes
def test_scan_three_outcomes():
  assert _scan([2, -1, 2])[0] is True
  status, t = _scan([1, -3, 1])  # negative at t = 1/2
  assert status is False
  assert t == F(1, 2)
  # 9 (t - 1/3)^2 is nonnegative with a double root off the dyadic grid:
  # no finite subdivision proves it, and no witness exists.
  status, t = _scan([1, -2, 4])
  assert status is None
  assert abs(t - F(1, 3)) < F(1, 2**9)
  assert _scan([0, 2, 1], strict=True)[0] is False


def test_fixture_failures_are_proven():
  with pytest.raises(Violation) as ctx:
    certify(FIXTURE_GRID, replay("a"))
  assert ctx.value.check == "tail order"
  with pytest.raises(Violation) as ctx:
    certify(FIXTURE_GRID, replay("d"))
  assert ctx.value.check == "butterfly"
  k = ctx.value.k
  row = replay("d")[ctx.value.slice]
  assert density(FIXTURE_GRID, row, np.array([k]))[0] < 0


def test_outer_cells_are_checked():
  # Each failure sits in an outer cell only: the last or first merged cell
  # of a pair (calendar), the last cell of a slice (butterfly). Rows pass
  # on their own, and the float spline confirms each witness.
  def w(row, k):
    a, *b = row
    return a * a * (1 + basis(FIXTURE_GRID).at(np.array([k]) / a)[0] @ b)[0]

  pairs = {
    0.37575: [  # in [a_0 z_7, a_1 z_7] = [0.2655, 0.37575]
      [0.118, -0.304, 0.132, 0.018, -0.096, -0.008, 0.116, 0.046],
      [0.167, -0.485, 0.0, -0.046, -0.354, -0.219, 0.036, 0.08],
    ],
    -2.289: [  # in [a_1 z_0, a_0 z_0] = [-2.289, -1.323]
      [0.378, 0.024, -0.001, 0.056, -0.011, -0.012, 0.099, 0.043],
      [0.654, 0.024, -0.001, 0.073, -0.011, -0.526, 0.099, -0.106],
    ],
  }
  for k, rows in pairs.items():
    clear_cache()
    for row in rows:
      certify(FIXTURE_GRID, [row])
    with pytest.raises(Violation) as ctx:
      certify(FIXTURE_GRID, rows)
    assert (ctx.value.check, ctx.value.slice) == ("calendar", 1)
    assert ctx.value.k == pytest.approx(k, rel=0, abs=1e-12)
    assert w(rows[1], k) < w(rows[0], k)
  row = [0.852, 0, 0, 0, 0, 0, 0.75, 0.416]
  with pytest.raises(Violation) as ctx:
    certify(FIXTURE_GRID, [row])
  # The last cell is [a z_6, a z_7] = [1.065, 1.917].
  assert ctx.value.check == "butterfly"
  assert "interval 6" in str(ctx.value)
  assert ctx.value.k == pytest.approx(1.917, rel=0, abs=1e-12)
  assert density(FIXTURE_GRID, row, np.array([1.917]))[0] < 0


def test_invalid_input_is_neither():
  with pytest.raises(Rejected) as ctx:
    certify(FIXTURE_GRID, [[-0.1] + [0] * 7])
  assert not isinstance(ctx.value, (Violation, Inconclusive))


def test_lee_boundary():
  # Scaled tail test with h = g = den = ad = 1 and level a: a*m = 2 is
  # rejected.
  assert not _tail(1, 1, 1, 1, 1, 1, 2, 1)
  assert _tail(4, 1, 1, 1, 1, 1, 1, 1)
  # A steep call wing fails as an exact violation, never as inconclusive.
  row = [0.2] + [0] * 6 + [12.0]
  with pytest.raises(Violation):
    certify(FIXTURE_GRID, [row])


@pytest.mark.parametrize(
  ("rows", "check", "k"),
  [
    ([[1.7e308, 0, 0, 0, 0, 0, -5e-309, 0]], "wing", np.inf),
    ([[1.7e308, 0, 0, 0, 0, 0.5, 0, 0]], "butterfly", -np.inf),
    ([[1.7e308] + [0] * 7, [1e307] + [0] * 7], "calendar", -np.inf),
  ],
)
def test_failure_beyond_binary64_is_still_a_violation(rows, check, k):
  # With a huge level the reported strike a z overflows binary64. The
  # failure must stay a Rejected, which callers catch, located at +-inf.
  clear_cache()
  with pytest.raises(Violation) as ctx:
    certify(FIXTURE_GRID, rows)
  assert (ctx.value.check, ctx.value.k) == (check, k)


def test_surface_refuses_both():
  for rows in (replay("a"), replay("d")):
    with pytest.raises(Rejected):
      Surface(range(1, len(rows) + 1), rows, FIXTURE_GRID)


def test_copies_are_certified_again(monkeypatch):
  good = replay()
  s = Surface(range(1, len(good) + 1), good, FIXTURE_GRID)
  for twin in (pickle.loads(pickle.dumps(s)), copy.copy(s), copy.deepcopy(s)):
    assert twin == s
  # A pickle that carries rejected rows, by its constructor arguments or
  # by its state, never yields a Surface.
  bad = tuple(map(tuple, replay("a")))
  times = tuple(range(1, len(bad) + 1))

  class Forged:
    def __reduce__(self):
      return Surface, (times, bad, FIXTURE_GRID)

  with pytest.raises(Rejected):
    pickle.loads(pickle.dumps(Forged()))
  blank = object.__new__(Surface)
  with pytest.raises(Rejected):
    blank.__setstate__((times, bad, FIXTURE_GRID))
  calls = []
  real = Surface.__init__

  def spy(self, *a):
    calls.append(1)
    real(self, *a)

  monkeypatch.setattr(Surface, "__init__", spy)
  pickle.loads(pickle.dumps(s))
  copy.copy(s)
  assert len(calls) == 2


# Short end
def test_linear_scaling_keeps_density():
  # g for lambda*w is A - lambda*B' - lambda^2*C with C >= 0: concave in
  # lambda, so g >= 0 at lambda = 0 and 1 implies it on [0, 1].
  k = np.linspace(-1.5, 1.5, 3001)
  _, q, _ = synthetic("event")
  fits = [fit_lscw(to_iv(bars())).surface, fit_lscw(q).surface]
  for grid, rows in (
    (FIXTURE_GRID, replay("b")),
    *((s.grid, s.parameters) for s in fits),
  ):
    certify(grid, rows)
    for lam in (1e-4, 0.01, 0.3, 0.7, 1.0):
      a, *b = rows[0]
      f, d, dd = basis(grid).at(k / a, second=True)
      w, w1, w2 = lam * a * a * (1 + f @ b), lam * a * (d @ b), lam * (dd @ b)
      g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 1 / 4) + w2 / 2
      assert g.min() >= -1e-12


def test_short_end_prices():
  s = Surface(range(1, 12), replay("b"), FIXTURE_GRID)
  x = np.linspace(0.6, 1.6, 2001)
  prev = np.maximum(1 - x, 0)
  for t in np.linspace(0.01, 1.0, 25):
    c = s.call(t, np.log(x))
    assert np.min(c - prev) >= -1e-14
    assert np.min(np.diff(c, 2)) >= -1e-13
    prev = c


# Numerics
def test_natural_coefficients_define_the_basis_of_the_note():
  # Cubic on each cell, C^2 at the interior knots, f'' = 0 at the end knots
  # and the note's knot values (a step for the skew, a bump for the
  # curvature, one ramp per wing parameter): these determine a natural
  # spline, so exact equality here is a check independent of its solver.
  for grid in (FIXTURE_GRID, (-2.0, -0.75, 0.0, 0.75, 1.75, 3.0)):
    g, ticks, div, rows = basis_coefficients(grid)
    z = [F(t, g) for t in ticks]
    assert z == [F(x) for x in grid]
    o, n = z.index(F(0)), len(z) - 1
    h = [v - u for u, v in pairwise(z)]
    want = {
      "skew": [z[o + 1] * ((x > 0) - (x < 0)) for x in z],
      "curv": [z[o + 1] ** 2 / 2 * (x != 0) for x in z],
    }
    for r in range(1, o):
      want[f"put{r}"] = [h[o - r - 1] * (j < o - r) for j in range(n + 1)]
    for r in range(1, n - o):
      want[f"call{r}"] = [h[o + r] * (j > o + r) for j in range(n + 1)]
    names = parameter_names(grid)[1:]
    assert set(names) == set(want)
    for r, name in enumerate(names):
      cells = [[F(rows[4 * j + p][r], div) for p in range(4)] for j in range(n)]
      left = [(a, b / w, 2 * c / w**2) for (a, b, c, _), w in zip(cells, h)]
      right = [
        (a + b + c + d, (b + 2 * c + 3 * d) / w, (2 * c + 6 * d) / w**2)
        for (a, b, c, d), w in zip(cells, h)
      ]
      assert [v[0] for v in left] + [right[-1][0]] == want[name], name
      assert right[:-1] == left[1:], name
      assert left[0][2] == right[-1][2] == 0, name


def test_float_matches_rational_spline():
  rng = np.random.default_rng(3)
  g, ticks, div, rows = basis_coefficients(FIXTURE_GRID)
  knots = [F(t, g) for t in ticks]
  for _ in range(20):
    beta = rng.normal(size=len(FIXTURE_GRID) - 1)
    for z in rng.uniform(-5, 4, 25):
      zf = F(float(z))
      j = min(
        max(
          next((i for i, kn in enumerate(knots) if kn > zf), len(knots)) - 1,
          0,
        ),
        len(knots) - 2,
      )
      h = knots[j + 1] - knots[j]
      coef = [
        sum(F(r[i]) * F(float(b)) for i, b in enumerate(beta)) / div
        for r in rows[4 * j : 4 * j + 4]
      ]
      if zf < knots[0] or zf > knots[-1]:
        edge = 0 if zf < knots[0] else 1
        val = sum(coef) if edge else coef[0]
        der = (coef[1] + 2 * coef[2] + 3 * coef[3] if edge else coef[1]) / h
        exact = val + der * (zf - knots[-1 if edge else 0])
      else:
        t = (zf - knots[j]) / h
        exact = ((coef[3] * t + coef[2]) * t + coef[1]) * t + coef[0]
      approx = basis(FIXTURE_GRID).at(np.array([z]))[0][0] @ beta
      assert abs(approx - float(exact)) < 1e-13 * (1 + abs(float(exact)))


def test_iv_price_round_trip():
  s = fit_lscw(to_iv(bars()), term_sd=0.15).surface
  for t in (0.5, 1.0, 2.5, 7.3, 11.0):
    k = np.linspace(-0.25, 0.25, 41)
    iv = s.iv(t, k)
    c = s.call(t, k)
    np.testing.assert_allclose(black(k, t * iv**2), c, rtol=1e-12, atol=1e-15)
    # Independent inversion of the out-of-the-money price, which keeps
    # the information that an in-the-money call loses to rounding.
    np.testing.assert_allclose(
      s.otm(t, k) + np.maximum(-np.expm1(k), 0), c, rtol=1e-15
    )
    for kk, otm, vv in zip(k[::4], s.otm(t, k[::4]), iv[::4]):

      def price(w, kk=kk):
        v = np.sqrt(w)
        d1 = -kk / v + v / 2
        if kk >= 0:
          return ndtr(d1) - np.exp(kk) * ndtr(d1 - v)
        return np.exp(kk) * ndtr(v - d1) - ndtr(-d1)

      with np.errstate(divide="ignore"):
        w = brentq(
          lambda w, otm=otm: np.log(price(w)) - np.log(otm),
          1e-8,
          4.0,
          xtol=1e-18,
          rtol=1e-15,
        )
      assert abs(np.sqrt(w / t) / vv - 1.0) <= 1e-12


def test_times_next_to_an_expiry():
  # One ulp beyond an expiry the weight rounds to 0 or 1: price that slice.
  s = fit_lscw(to_iv(bars()), term_sd=0.15).surface
  k = np.linspace(-0.25, 0.25, 11)
  for T in s.times[1:-1]:
    for t in (np.nextafter(T, 0), np.nextafter(T, 2 * T)):
      np.testing.assert_allclose(s.iv(t, k), s.iv(T, k), rtol=1e-9)


def test_far_wings_stay_in_bounds():
  # Log-space time values keep far wings finite, positive and below bounds.
  s = Surface((0.01,), [[0.01] + [0.0] * 7], FIXTURE_GRID)
  for k in (-5.0, -1.0, 1.0, 5.0):
    c = s.call(0.01, k)
    assert np.isfinite(c)
    assert c >= max(-np.expm1(k), 0.0)
    assert c <= 1.0


# Priors
def test_start_and_prior_separate():
  _, q, _ = synthetic("smooth")
  r = fit_lscw(q, term_sd=0.15)
  both = fit_lscw(q, previous=r.surface, term_sd=0.15).surface
  split = fit_lscw(
    q, start=r.surface, prior_center=r.surface, term_sd=0.15
  ).surface
  assert both.parameters == split.parameters
  cold = fit_lscw(q, term_sd=0.15).surface
  init = fit_lscw(q, start=r.surface, term_sd=0.15).surface
  assert init.parameters != both.parameters
  assert cold.parameters == r.surface.parameters
  with pytest.raises(ValueError, match="not both"):
    fit_lscw(q, previous=r.surface, start=r.surface)


def test_unsmoothed_event_keeps_calendar():
  _, q, _ = synthetic("event")
  n = len(np.unique(q[:, 0]))
  ts = np.full((n - 1, len(coverage_grid(q)) - 1), 0.15)
  ts[n // 2] = np.inf
  # The fit is certified; the infinite entry frees the change in shape
  # across the event gap only.
  free, tied = (fit_lscw(q, term_sd=x, slices=0).surface for x in (ts, 0.15))
  jump = [
    abs(np.diff(np.array(s.parameters)[:, 1:], axis=0)).max(1)
    for s in (free, tied)
  ]
  assert jump[0][n // 2] > 1.1 * jump[1][n // 2]
  np.testing.assert_allclose(jump[0][:2], jump[1][:2], rtol=1e-3)
  one = q[q[:, 0] == q[0, 0]]  # a single expiry: no gap to smooth
  for bad in (None, 0.0, np.nan, [0.15, -1.0]):
    for rows in (q, one):
      with pytest.raises(ValueError, match="term scales"):
        fit_lscw(rows, term_sd=bad)
  # roughness_sd=inf turns the roughness prior off: the limit of large
  # scales, and not the default.
  _, smooth, _ = synthetic("smooth")
  off, big, rough = (
    np.array(fit_lscw(smooth, slices=0, roughness_sd=r).surface.parameters)
    for r in (np.inf, 1e12, 3.0)
  )
  np.testing.assert_allclose(off, big, rtol=0, atol=1e-12)
  assert abs(off - rough).max() > 1e-5
  for bad in (None, np.nan, 0.0, -1.0, [3.0]):
    with pytest.raises(ValueError, match="roughness scale"):
      fit_lscw(q, roughness_sd=bad)


# Cached proofs
def outcome(rows, grid=FIXTURE_GRID):
  try:
    return certify(grid, rows)
  except Rejected as e:
    return type(e).__name__, e.check, e.slice, e.k, str(e)


def test_fixture_outcomes_pinned():
  # Recorded with the certificate before per-slice denominators and caching
  # (one common denominator for all rows): every attribute must match.
  expected = {
    "a": (
      "Violation",
      "tail order",
      5,
      float("inf"),
      "Unordered tail slopes at pair 4, 5",
    ),
    "b": True,
    "c": (
      "Violation",
      "butterfly",
      0,
      -0.1775331542098288,
      "Butterfly condition on interval 0: violated on slice 0 near k=-0.177533",
    ),
    "d": (
      "Violation",
      "butterfly",
      0,
      -0.1775043797637917,
      "Butterfly condition on interval 0: violated on slice 0 near k=-0.177504",
    ),
  }
  for panel, want in expected.items():
    clear_cache()
    assert outcome(replay(panel)) == want
    assert outcome(replay(panel)) == want  # with the cache warm


def test_cached_failures_name_their_position():
  # A failing row or pair reports the index where it sits in this call.
  good, bad = replay("b")[0], replay("d")[0]
  clear_cache()
  certify(FIXTURE_GRID, [good])
  _, check, i, k, text = outcome([good, bad])
  assert (check, i) == ("butterfly", 1)
  assert "on slice 1 near" in text
  assert k == outcome([bad])[3]
  a = replay("a")
  _, check, i, _, text = outcome(a[2:])
  assert (check, i, text) == (
    "tail order",
    3,
    "Unordered tail slopes at pair 2, 3",
  )


def test_cached_and_fresh_agree():
  _, q, _ = synthetic("event")
  s = fit_lscw(q).surface  # with inserted slices
  p = np.array(s.parameters)
  tiny = p.copy()
  tiny[::7, 3] += 1e-300  # huge per-row denominators
  for rows in (p[::5], p[3:20], p[::-1], p, tiny, np.r_[p[:9], p[4:]]):
    certify(s.grid, p)  # warm the cache with every row and pair of p
    warm = outcome(rows, s.grid)
    clear_cache()
    assert outcome(rows, s.grid) == warm
  assert outcome(tiny, s.grid) is True


# Inversion between expiries
def bisect_w(s, t, k):
  """Reference: plain bisection of the blended log time value."""
  lo, hi, tv = s._slice(t, k)
  for _ in range(60):
    mid = 0.5 * (lo + hi)
    under = _log_time_value(k, mid) < tv
    lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
  return 0.5 * (lo + hi)


def test_iv_between_expiries_matches_bisection():
  _, q, _ = synthetic("event")
  for s in (
    fit_lscw(to_iv(bars()), term_sd=0.15, slices=0).surface,
    fit_lscw(q, term_sd=0.15).surface,
  ):
    for i in range(len(s.times) - 1):
      a = s.parameters[i][0]
      k = a * np.linspace(-8.0, 6.0, 701)
      for u in (1e-12, 1e-6, 0.01, 0.5, 0.99, 1 - 1e-6, 1 - 1e-12):
        t = s.times[i] + u * (s.times[i + 1] - s.times[i])
        ref = np.sqrt(bisect_w(s, t, k) / t)
        np.testing.assert_allclose(s.iv(t, k), ref, rtol=3e-13, atol=0)
