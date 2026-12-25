"""The surface between its expiries: total volatility V averaged along rays,
that is at equal y = k/V.

The references do not use surface.py's solver: rays solved in 40-digit
arithmetic on exact slices, and the density of an average from the
derivatives in y of its two slices."""

from bisect import bisect_right
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import pairwise

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from experiments.demo import synthetic
from experiments.replay import DATA, FIXTURE_GRID, bars, to_iv
from smileforge import (
  Clamped,
  Inconclusive,
  Natural,
  Rejected,
  Surface,
  build_surface,
  certify,
  fit_cvi,
  fit_lscw,
  project,
)
from smileforge.exact import _bounded, _exact

KNOTS = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
FAMILIES = [Natural(KNOTS), Clamped(KNOTS)]


def shape(family, f):
  """The parameters of a function f(z) on a family, by least squares on the
  knot range."""
  z = np.linspace(family.knots[0], family.knots[-1], 121)
  y = f(z) - family.constant
  return np.linalg.lstsq(family.at(z)[0], y, rcond=None)[0]


def flat(family):
  """The parameters of f = 1."""
  return np.full(family.size, 1.0 - family.constant)


def panel(name):
  rows = np.loadtxt(DATA / f"replay_parameters_{name}.csv", delimiter=",")
  return project(np.arange(len(rows)) + 1, rows, FIXTURE_GRID)[0]


def quotes(name):
  return to_iv(bars()) if name == "replay" else synthetic(name)[1]


SOURCES = [f"panel {x}" for x in "abcd"]
SOURCES += [
  f"{fit} {q}"
  for fit in ("lscw", "cvi")
  for q in ("replay", "smooth", "event", "sparse", "outliers")
]


@pytest.fixture(scope="module", params=SOURCES)
def fixture_surface(request):
  """The repository's parameter fixtures (repaired, but for b), and both fits
  to its quote fixtures."""
  how, name = request.param.split()
  if how == "panel":
    return panel(name)
  if how == "cvi":
    pytest.importorskip("clarabel")
    return fit_cvi(quotes(name)).surface
  return fit_lscw(quotes(name)).surface


# References
def exact_volatility(s, i):
  """V(k) of slice i, a function of Decimals, from the exact coefficients of
  its family."""
  g, ticks, div, rows = s.family.exact()
  a, *b = map(Decimal, s.parameters[i])
  cells = [sum(r * x for r, x in zip(row, b)) / div for row in rows]

  def v(k):
    x = k / a * g
    j = min(max(bisect_right(ticks, x), 1), len(ticks) - 1) - 1
    p, q, r, c = cells[4 * j : 4 * j + 4]
    t = (x - ticks[j]) / (ticks[j + 1] - ticks[j])
    e = min(max(t, 0), 1)  # beyond the end knots, the tangent
    f = (
      p + e * (q + e * (r + e * c)) + (t - e) * (q + 2 * r * e + 3 * c * e * e)
    )
    return a * (s.family.constant + f).sqrt()

  return v


def average_on_rays(s, i, t, points):
  """Strikes k and total volatilities V at t, between the expiries i - 1 and
  i, on the rays through the points (z = k/a) of slice i - 1, in 40-digit
  arithmetic."""
  with localcontext() as ctx:
    ctx.prec = 40
    one, two = exact_volatility(s, i - 1), exact_volatility(s, i)
    T0, T1 = map(Decimal, s.times[i - 1 : i + 1])
    low, high = one(Decimal(0)), two(Decimal(0))
    # The ATM total variance is a power of time.
    line = (Decimal(t) / T0).ln() / (T1 / T0).ln()
    u = (low * (high / low) ** line - low) / (high - low)
    out = []
    for z in points:
      k0 = Decimal(s.parameters[i - 1][0]) * Decimal(z)
      y = k0 / one(k0)
      # The point k1 = y V_1(k1), by bisection: k/V_1(k) increases.
      lo, hi = sorted((k0, 100 * k0))
      for _ in range(100):
        k1 = (lo + hi) / 2
        lo, hi = (k1, hi) if k1 < y * two(k1) else (lo, k1)
      v = (1 - u) * one(k0) + u * two(k1)
      out.append((float((1 - u) * k0 + u * k1), float(v)))
  return float(u), *np.array(out).T


def jet(s, i, y):
  """v, dv/dy and d2v/dy2 of slice i on the rays y: v(y) = V where k/V = y."""
  a, *b = s.parameters[i]
  T = s.times[i]
  # By bisection: w(k) <= w(0) + 2 |k| bounds the point at y.
  end = y * (2 * abs(y) + np.sqrt(s.atm(i)))
  lo, hi = np.minimum(end, 0), np.maximum(end, 0)
  for _ in range(60):
    k = (lo + hi) / 2
    low = k < y * np.sqrt(T) * s.iv(T, k)
    lo, hi = np.where(low, k, lo), np.where(low, hi, k)
  f, d, dd = (m @ b for m in s.family.at(k / a, second=True))
  v = a * np.sqrt(s.family.constant + f)
  d1 = a * d / (2 * v)  # in k
  d2 = (dd - 2 * d1**2) / (2 * v)
  h = v / (1 - y * d1)  # dk/dy
  return v, h * d1, (h**3 * d2 + 2 * (h * d1) ** 2) / v


def density(y, v, p, q):
  """The density factor g of a smile (positive multiple of the risk-neutral
  density) on the ray y, from its jet: v^2 Psi / (v + y p)^3."""
  h = v + y * p
  psi = h * (1 - p * p / 4) - 2 * p * p / v + q
  return v * v * psi / (h * h * h)


def rays(s, i):
  """Rays through both slices i - 1 and i: their cells and far wings."""
  ends = []
  for j in (i - 1, i):
    k = s.parameters[j][0] * np.array(s.family.knots)[[0, -1]]
    ends += list(k / np.sqrt(s.times[j]) / s.iv(s.times[j], k))
  far = np.geomspace(1e-3, 60, 40)
  return np.r_[
    min(ends) - far[::-1],
    np.linspace(min(ends), max(ends), 201),
    max(ends) + far,
  ]


def least_density(s, weights=(0.01, 0.25, 0.5, 0.75, 0.99)):
  """The least density factor of the averages of adjacent slices."""
  least = np.inf
  for i in range(1, len(s.times)):
    y = rays(s, i)
    one, two = jet(s, i - 1, y), jet(s, i, y)
    assert (one[0] <= two[0] * (1 + 1e-14)).all()  # no calendar arbitrage
    for u in weights:
      x = [(1 - u) * a + u * b for a, b in zip(one, two)]
      least = min(least, density(y, *x).min())
  return least


# Values
def test_rows_at_the_expiries_come_back(fixture_surface):
  s = fixture_surface
  for i, T in enumerate(s.times):
    a, *b = s.parameters[i]
    k = a * np.linspace(-9, 9, 73)
    w = a * a * (s.family.constant + s.family.at(k / a)[0] @ b)
    assert s.iv(T, k).tobytes() == np.sqrt(w / T).tobytes()


def test_average_along_rays_against_exact_slices(fixture_surface):
  s = fixture_surface
  z = s.family.knots
  z = np.r_[1.3 * z[0], np.linspace(z[0], z[-1], 7), 4 * z[-1]]
  for i in range(1, len(s.times), 3):
    T0, T1 = s.times[i - 1 : i + 1]
    for part in (0.001, 0.5, 0.99):
      t = T0 + part * (T1 - T0)
      u, k, v = average_on_rays(s, i, t, z)
      assert s.weight(t, i) == pytest.approx(u, rel=1e-14)
      np.testing.assert_allclose(np.sqrt(t) * s.iv(t, k), v, rtol=4e-15)


# Certified slices that wiggle: at some strikes free Newton steps cycle.
WIGGLES = [
  [0.19, 0.64, 0.56, -0.63, 0.72, -0.14, 0.25, 0.22, 1.0],
  [0.3, -0.17, 0.34, 0.44, 0.11, 0.69, 0.36, 1.04, 0.76],
]


def test_strikes_where_newton_cycles(monkeypatch):
  s = Surface((1, 2), WIGGLES, KNOTS)
  _, k, v = average_on_rays(s, 1, 1.75, np.linspace(-9, 9, 40))
  # In a bracket they settle, and strikes that have settled wait for the
  # others: 10 steps are enough.
  with monkeypatch.context() as m:
    m.setattr("smileforge.surface._STEPS", 15)
    np.testing.assert_allclose(np.sqrt(1.75) * s.iv(1.75, k), v, rtol=1e-14)
  monkeypatch.setattr("smileforge.surface._FREE", 200)
  with pytest.raises(FloatingPointError, match="Cannot interpolate"):
    s.iv(1.75, k)


@pytest.mark.parametrize(
  ("rows", "t", "points"),
  [
    (WIGGLES, 1.1332, (-1.38658, -1.38634)),
    (
      [
        [0.09, 0.03, 0.58, 0.19, -0.22, 0.09, -0.65, 0.33, -0.06],
        [0.16, -0.16, 0.2, 0.42, 0.1, 0.01, 0.25, 0.24, 0.14],
      ],
      1.264,
      (2.01246, 2.01306),
    ),
  ],
)
def test_steps_that_only_nibble_at_the_bracket(monkeypatch, rows, t, points):
  # At these strikes, Newton steps go back and forth between two points next
  # to the ends of the bracket, for ever unless a bisection takes over.
  s = Surface((1, 2), rows, KNOTS)
  _, k, v = average_on_rays(s, 1, t, np.linspace(*points, 9))
  monkeypatch.setattr("smileforge.surface._STEPS", 15)
  np.testing.assert_allclose(np.sqrt(t) * s.iv(t, k), v, rtol=1e-14)


def test_one_ulp_from_an_expiry():
  # The average is the slice of this expiry, up to rounding. Before the last
  # one, its weight is 1, and a step to the end of the bracket would divide
  # by zero there.
  s = Surface((0.3, 1), WIGGLES, KNOTS)
  after, before = np.nextafter(0.3, 1), np.nextafter(1, 0)
  assert s.weight(before, 1) == 1
  k = np.linspace(-3, 3, 121)
  for t, T in ((after, 0.3), (before, 1)):
    np.testing.assert_allclose(s.iv(t, k), s.iv(T, k), rtol=1e-14)


def test_slices_far_apart_on_a_ray():
  # Right after the first expiry, these rays meet the second slice where V is
  # about 1e9 times V on the first one. The steps are in this ratio, whose
  # rounding error alone is above 1e-7.
  rows = [[1e-4, 0, 0, 0, 0], [1, 0.5, 0.5, 0.5, 0.5]]
  s = Surface((1, 2), rows, (-3, -1, 0, 1, 3))
  t, k = 1 + 1e-9, np.arange(20, 101)
  v, u = np.sqrt(t) * s.iv(t, k), s.weight(t, 1)
  one, two = (jet(s, i, k / v)[0] for i in (0, 1))
  np.testing.assert_allclose(v, (1 - u) * one + u * two, rtol=1e-14)


def test_too_few_steps_are_an_error_not_a_wrong_value(monkeypatch):
  s = panel("b")
  monkeypatch.setattr("smileforge.surface._STEPS", 2)
  with pytest.raises(FloatingPointError, match="Cannot interpolate"):
    s.iv(1.5, np.linspace(-1, 1, 21))


@pytest.mark.parametrize("family", FAMILIES)
def test_flat_smiles_stay_flat(family):
  one = flat(family)
  s = Surface((0.25, 1.0), [[0.1, *one], [0.3, *one]], family)
  k = np.linspace(-3, 3, 31)
  for t in (0.1, 0.25, 0.3, 0.7, 1.0):
    # From 0.01 to 0.09 while the time grows by 4: a power, or linear before.
    w = 0.01 * (4 * t) ** (np.log(9) / np.log(4) if t > 0.25 else 1)
    np.testing.assert_allclose(s.iv(t, k), np.sqrt(w / t), rtol=1e-14)


def test_a_slice_twice():
  # With one ATM variance at both expiries, the weight is the limit of those
  # for a small rise: linear in log time. The average is the slice itself.
  s = Surface((1, 8), WIGGLES[:1] * 2, KNOTS)
  k = np.linspace(-1, 1, 21)
  assert s.weight(2, 1) == pytest.approx(1 / 3, rel=1e-15)
  np.testing.assert_allclose(np.sqrt(2) * s.iv(2, k), s.iv(1, k), rtol=1e-14)


@pytest.mark.parametrize("family", FAMILIES)
def test_wing_slopes_are_averaged(family):
  # Far out w = beta |k|, that is V = beta |y|, on each slice: the average
  # has the average slope. Nothing under- or overflows on the way there.
  rows = [
    [a, *shape(family, Polynomial(c))]
    for a, c in ((0.2, [1, -0.2, 0.08]), (0.3, [1.1, -0.1, 0.05]))
  ]
  s = build_surface((0.5, 1), rows, family).surface
  k = np.outer([-1, 1], np.geomspace(1e20, 1e305, 20))
  one, two = (T * s.iv(T, k) ** 2 / abs(k) for T in s.times)
  for t in (0.501, 0.7, 0.999):
    u = s.weight(t, 1)
    w = t * s.iv(t, k) ** 2
    np.testing.assert_allclose(w / abs(k), (1 - u) * one + u * two, rtol=1e-14)


@pytest.mark.parametrize("family", FAMILIES)
def test_mirrored_slices_give_the_mirrored_surface(family):
  smiles = (0.2, [1, -0.2, 0.08]), (0.3, [1.1, -0.1, 0.05])
  rows, back = (
    [
      [a, *shape(family, Polynomial([c, sign * b, d]))]
      for a, (c, b, d) in smiles
    ]
    for sign in (1, -1)
  )
  one, two = (build_surface((0.5, 1), r, family).surface for r in (rows, back))
  k = np.linspace(-2, 2, 41)
  for t in (0.2, 0.5, 0.6, 0.9, 1):
    np.testing.assert_allclose(one.iv(t, k), two.iv(t, -k), rtol=1e-12)


def test_atm_variance_is_a_power_of_time_for_any_family():
  # One pair of flat slices, w = 0.09 and 0.16, written with the level a
  # and the shape f = b split two ways: the same surface.
  family = Clamped((-3.0, -1.0, 0.0, 1.0, 3.0))
  ones = flat(family)
  s = Surface((0.5, 1.0), [[0.3, *ones], [0.4, *ones]], family)
  r = [[a / np.sqrt(2), *(2 * ones)] for a in (0.3, 0.4)]
  q = Surface((0.5, 1.0), r, family)
  assert s.atm(0) == pytest.approx(0.09, rel=1e-14)
  assert q.atm(0) == pytest.approx(0.09, rel=1e-14)
  k = np.linspace(-0.5, 0.5, 11)
  for t in (0.6, 0.75, 0.9):
    np.testing.assert_allclose(q.iv(t, k), s.iv(t, k), rtol=1e-12)
    power = np.log(16 / 9) / np.log(2)
    assert t * s.iv(t, 0.0) ** 2 == pytest.approx(0.09 * (2 * t) ** power)
  # Two expiries with one ATM volatility keep it in between.
  s = Surface((0.5, 1.0), [[0.3, *ones], [0.3 * np.sqrt(2), *ones]], family)
  np.testing.assert_allclose(s.iv(0.7, k), s.iv(0.5, 0.0), rtol=1e-14)
  # For LSCW's natural spline f(0) = 1: the ATM variance is a^2 exactly.
  r = fit_lscw(to_iv(bars())).surface
  assert all(r.atm(i) == r.parameters[i][0] ** 2 for i in range(len(r.times)))


def test_before_the_first_expiry_the_shape_is_kept(fixture_surface):
  s = fixture_surface
  T, k = s.times[0], np.linspace(-1, 1, 41)
  for t in (1e-6 * T, 0.1 * T, 0.9 * T):
    np.testing.assert_allclose(
      s.iv(t, k), s.iv(T, k * np.sqrt(T / t)), rtol=1e-14
    )


def test_a_variance_that_underflows_is_an_error():
  # Not a volatility of zero, nor its price.
  s = Surface((1,), WIGGLES[:1], KNOTS)
  for f in (s.iv, s.otm, s.call):
    with pytest.raises(FloatingPointError, match="represent"):
      f(5e-324, 0)


def test_shapes_of_k_are_kept():
  s = panel("b")
  k = np.linspace(-0.3, 0.3, 12)
  for t in (0.5, 3.0, 3.5):
    for f in (s.iv, s.call, s.otm):
      line = f(t, k)
      assert f(t, k.reshape(3, 4)).tobytes() == line.tobytes()
      assert f(t, k[:0]).shape == (0,)
      assert np.shape(f(t, 0.1)) == ()
    # Newton's steps stop for all strikes together: a value may move by its
    # rounding error with the strikes that it is asked with.
    each = [s.iv(t, x) for x in k]
    np.testing.assert_allclose(each, s.iv(t, k), rtol=1e-14)


def test_error_between_expiries_on_a_known_surface():
  # The truth, power-law SSVI, at the geometric middle of each gap: the error
  # in bp of IV of the default fit. Pinned, to notice a change.
  def truth(T, k, rho=-0.35):
    theta = T * (0.5 - 0.05 * np.sqrt(T)) ** 2
    x = k / np.sqrt(theta * (1 + theta))
    w = theta / 2 * (1 + rho * x + np.sqrt((x + rho) ** 2 + 1 - rho**2))
    return np.sqrt(w / T)

  T = np.geomspace(14 / 365, 1.5, 6)
  z = 0.5 * np.linspace(-3.0, 2.5, 41)
  rows = [[t, k, truth(t, k), 0.002] for t in T for k in np.sqrt(t) * z]
  s = fit_lscw(rows).surface
  errors = []
  for t in np.sqrt(T[:-1] * T[1:]):
    k = np.sqrt(t) * z
    errors.append(1e4 * np.mean((s.iv(t, k) - truth(t, k)) ** 2) ** 0.5)
  pinned = [2.8223, 4.4209, 6.9708, 10.6798, 15.2620]
  np.testing.assert_allclose(errors, pinned, rtol=1e-4)


# No arbitrage
def test_density_on_a_ray_is_the_density_at_the_strike():
  # In rationals, for any jet: k = y V, V_k = p/h and V_kk = (q v - 2 p^2)
  # / h^3 with h = v + y p, in Gatheral's g(k) of w = V^2.
  rng = np.random.default_rng(1)
  for _ in range(200):
    y, v, p, q = (F(int(n), 7) for n in rng.integers(1, 40, 4))
    y, q = y * int(rng.choice([-1, 1])), q * int(rng.choice([-1, 1]))
    h = v + y * p
    if h <= 0:
      continue
    k, d1, d2 = y * v, p / h, (q * v - 2 * p * p) / h**3
    w, w1, w2 = v * v, 2 * v * d1, 2 * d1 * d1 + 2 * v * d2
    g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + F(1, 4)) + w2 / 2
    assert density(y, v, p, q) == g


def test_no_arbitrage_between_the_expiries(fixture_surface):
  assert least_density(fixture_surface) > -1e-10


def prices_are_free(s, n=8):
  """Calls at n dates up to each expiry: nondecreasing in time from the
  intrinsic value on, at most 1, convex and nonincreasing in the strike, up
  to rounding."""
  x = np.linspace(0.2, 3, 561)
  before = np.maximum(1 - x, 0)
  for start, end in pairwise((0, *s.times)):
    for t in np.linspace(start, end, n + 1)[1:]:
      c = s.call(t, np.log(x))
      assert (c - before).min() > -1e-14
      assert c.max() <= 1
      assert np.diff(c).max() < 1e-15
      assert np.diff(c, 2).min() > -1e-14
      before = c
  return True


def test_prices_between_the_expiries(fixture_surface):
  assert prices_are_free(fixture_surface)


@pytest.mark.parametrize("family", FAMILIES)
def test_no_arbitrage_between_random_slices(family):
  # Random pairs, repaired: they sit on the constraints of the certificate.
  # One in three has levels that go up to the bound, a^2 = 24 at the money.
  rng = np.random.default_rng(0)
  kept = moved = high = 0
  for n in range(60):
    a = np.exp(rng.uniform(*np.log((0.03, 2) if n % 3 else (2, 4.7))))
    rows = []
    for level in (a, min(a * np.exp(rng.uniform(0, 0.6)), 4.85)):
      c = np.r_[rng.uniform(-0.4, 0.4), rng.uniform(0, 0.15)]
      noise = rng.normal(scale=rng.choice([0, 0.02, 0.1]), size=family.size)
      # Slopes in k, a f', that the wings can keep below 2.
      size = 1 / max(level, 1)
      b = shape(family, Polynomial([1, *(size * c)])) + size * noise
      rows.append([level, *b])
    try:
      r = build_surface((0.5, 1.0), rows, family)
    except Rejected:
      continue
    kept += 1
    moved += r.repairs > 0
    high += a > 2
    assert least_density(r.surface) > -1e-10
    assert prices_are_free(r.surface, 4)
  assert min(kept, moved) > 30
  assert high > 5


# The bound of the certificate for two slices or more
FINE = Natural((-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0))
PAIR = [
  [4.95, 0.657, 0.269, -0.195, 0.655, 0.013, 0.59, 0.017, 0.432],
  [8.0, 0.307, -0.281, -0.062, 0.298, 0.1, 0.052, 0.107, 0.165],
]


def at_the_money(family, row):
  """The jet of a natural slice on the ray y = 0, where V = a, in rationals."""
  g, ticks, div, rows = family.exact()
  j = ticks.index(0)
  h = F(ticks[j + 1], g)
  a, *b = (F(x) for x in row)
  _, c, d, _ = (
    sum(r * x for r, x in zip(rows[4 * j + p], b)) for p in range(4)
  )
  w1, w2 = a * c / (h * div), 2 * d / (h * h * div)
  d1 = w1 / (2 * a)
  d2 = (w2 - 2 * d1 * d1) / (2 * a)
  return a, a * d1, a * a * d2 + 2 * a * d1 * d1


def refused(family, rows):
  """What certify raises on rows that it accepts one by one."""
  for row in rows:
    assert certify(family, [row])
  with pytest.raises(Inconclusive) as e:
    certify(family, rows)
  assert e.value.check == "interpolation"
  return e.value


def test_the_bound_is_needed():
  # Two slices without arbitrage, in order, and an average of them with a
  # negative density at the money: all in rational arithmetic.
  jets = [at_the_money(FINE, row) for row in PAIR]
  assert all(density(0, *x) > 0 for x in jets)
  half = [(x + y) / 2 for x, y in zip(*jets)]
  assert density(0, *half) < F(-1, 200)
  # The bound is all that the certificate has against the pair.
  e = refused(FINE, PAIR)
  assert (e.slice, e.k) == (0, 0.0)
  assert "w - k w'/2 <= 24 on interval 3: violated" in str(e)
  with pytest.raises(Inconclusive):
    Surface((1, 2), PAIR, FINE)
  with pytest.raises(Inconclusive):
    build_surface((1, 2), PAIR, FINE)


def test_no_larger_bound_would_do():
  # At the money w - k w'/2 = v^2. Take two smiles with zero density there,
  # a little apart in the direction where Psi curves up the most. If v^2 is
  # just above 24, their average has a negative density; just below, it has
  # a positive one.
  def average(v, dv=F(1, 100), p=F(1)):
    dp = (4 * p / v**2 - p / 2) / (v / 2 + 4 / v) * dv
    jets = []
    for x, y in ((v - dv, p - dp), (v + dv, p + dp)):
      jets.append((x, y, 2 * y * y / x - x * (1 - y * y / 4)))
      assert density(0, *jets[-1]) == 0
    return density(0, *((x + y) / 2 for x, y in zip(*jets)))

  assert average(F("4.91")) < 0 < average(F("4.88"))


@pytest.mark.parametrize("family", FAMILIES)
def test_the_bound_is_24(family):
  # On a flat smile w - k w'/2 = a^2.
  one = flat(family)
  assert certify(family, [[4.8, *one], [4.89, *one]])
  e = refused(family, [[4.8, *one], [4.9, *one]])
  assert e.slice == 1
  # One slice has nothing to be averaged with but the smile zero, before its
  # expiry: no bound, and no arbitrage.
  s = Surface((1.0,), [[6.0, *one]], family)
  assert prices_are_free(s)
  s = Surface((1.0,), PAIR[1:], FINE)
  assert prices_are_free(s)


def test_wings_that_start_too_late():
  # Up to the ray where the bound of the steeper slice stops, both slices
  # must meet the bound; from there on, both must be on their wings. The
  # flat slice goes straight on the ray 32, later than that.
  family = Natural((-32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32))
  smile = shape(family, lambda z: 2 * np.sqrt(1 + z * z) - 1).round(3)
  e = refused(family, [[0.1, *flat(family)], [0.2, *smile]])
  assert (e.slice, e.k) == (1, -6.4)
  assert "on the put wing of slice 1 beyond k=-6.4" in str(e)
  # With a wing of its own that rises, the first slice is straight earlier.
  assert certify(family, [[0.1, *smile], [0.2, *smile]])
  # One side is enough.
  for side, name in ((-1, "put"), (1, "call")):
    line = Polynomial([-0.05, 0.95 * side])
    one = shape(family, lambda z, p=line: 1.05 * np.sqrt(1 + z * z) + p(z))
    e = refused(family, [[0.1, *flat(family)], [0.2, *one.round(3)]])
    assert (e.slice, e.k) == (1, side * 6.4)
    assert f"on the {name} wing of slice 1" in str(e)


def test_the_first_of_two_stops_counts():
  # The bound stops on both call wings. On the first one it does so where
  # the rays still meet the second slice in a cell: that is too early, though
  # the second slice meets the bound until both are on their wings.
  rows = [[3.9, 0.2, 0.3, 0.1, 0.2], [4.4, 0.1, 0.1, 0.1, 0.2]]
  e = refused(Natural((-3, -1, 0, 1, 3)), rows)
  assert (e.slice, e.k) == (0, 11.7)
  assert "on the call wing" in str(e)


def test_an_undecided_bound_is_refused():
  # A bump takes w - k w'/2 above 24, by 9e-7 and between two points of the
  # finest subdivision: neither a proof nor a witness.
  row = [4.5795, 1, 1, 1, 1.2, 1, 1]
  e = refused(Clamped((-2, -1, 1, 2)), [row, row])
  assert "on interval 2: unresolved" in str(e)


@pytest.mark.parametrize("side", [-1, 1])
def test_the_bound_in_the_end_cells(side):
  # Flat wings, and a smile that rises above the bound in one end cell only.
  family = Clamped((-2.0, -1.0, 0.0, 1.0, 2.0))
  shape = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0625, 1.0625][::side]
  e = refused(family, [[4.8, *shape], [4.81, *shape]])
  assert (e.slice, e.k) == (0, side * 9.6)
  assert certify(family, [[4.7, *shape], [4.71, *shape]])


def test_the_bound_is_for_adjacent_slices():
  # The flat slice goes straight too late for the last one, but not for the
  # one between them.
  family = Natural((-32, -16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16, 32))

  def smile(a, slope):
    f = shape(family, lambda z: 1 + slope * (np.sqrt(1 + z * z) - 1))
    return [a, *f.round(3)]

  low, flat, middle, steep, last = (
    smile(*x) for x in ((0.05, 0), (0.1, 0), (0.15, 0.25), (0.2, 2), (0.3, 2))
  )
  s = Surface((1, 2, 4), [flat, middle, steep], family)
  assert least_density(s) > 0
  assert prices_are_free(s)
  # Without it, the pair is refused, wherever it stands.
  for rows, i in (([flat, steep, last], 1), ([low, flat, steep], 2)):
    e = refused(family, rows)
    assert (e.slice, e.k) == (i, -6.4)


def test_wings_of_any_slope():
  # Steep wings need no bound, up to the slope 2 that no smile can have.
  family = Natural((-2.0, -1.0, 0.0, 1.0, 2.0))
  smile = [0.0, 0.2, 0.5, 0.5]
  slope = family.at(np.array([2.0]))[1] @ np.array(smile)
  level = 1.99 / slope.item()
  rows = [[level - 0.01, *smile], [level, *smile]]
  s = Surface((1, 2), rows, family)
  assert least_density(s) > 0


def test_a_bound_that_stops_before_the_money():
  # All knots are below the money, and the call wing passes the bound before
  # it gets there: the ray where the bound stops is on the wrong side.
  smile = [1.3125, 1.2292, 1.0958, 1.0125, 0.9979, 1.001, 1.0031]
  rows = [[4.88, *smile], [4.881, *smile]]
  assert all(stop < 0 for _, stop in wings(BELOW, rows))
  e = refused(BELOW, rows)
  assert "on the call wing of slice 1" in str(e)


def test_wings_far_apart():
  # Beyond the bound, the averages of straight wings are free of arbitrage
  # whatever their levels and slopes: here total variances of 0.09 and 18 at
  # the money, then wings whose lines are below zero at the money.
  for grid, rows in (
    (
      (-1.0, -0.5, 0.0, 0.5, 1.0),
      [[0.3, 0.6, 0.0, 0.4, 1.2], [4.24, 0.24, 0.73, 0.16, 0.42]],
    ),
    (
      (-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
      [
        [0.59, -0.01, 0.02, 0.02, -0.01, 0.02, 0.04, 0.09, 0.4],
        [3.25, 0.0, 0.04, 0.02, 0.1, 0.02, 0.29, 0.46, 0.51],
      ],
    ),
  ):
    s = Surface((1, 2), rows, Natural(grid))
    assert least_density(s) > 0


def wings(family, rows, side=1):
  """The wings of the slices as the certificate reads them: put 0, call 1."""
  return [_bounded(_exact(family), tuple(map(float, r)))[side] for r in rows]


# Families whose knots are all above or all below the money: one wing of
# their slices crosses it.
ABOVE = Clamped((0.25, 0.5, 1.0, 2.0, 3.0))
BELOW = Clamped((-3.0, -2.0, -1.0, -0.5, -0.25))


@pytest.mark.parametrize("family", [*FAMILIES, ABOVE, BELOW])
def test_wing_numbers_in_rationals(family):
  # From w = alpha + beta x beyond the end knot, with x = k for calls and
  # x = -k for puts: the square of the ray x/V, with its sign, there and
  # where w - k w'/2 = 24.
  g, ticks, div, coefficients = family.exact()
  middle = Polynomial([-(family.knots[0] + family.knots[-1]) / 2, 1])
  rows = [
    [a, *shape(family, Polynomial([1, c, 0.05])(middle))]
    for a, c in ((0.2, -0.1), (1.0, 0.05), (4.5, 0.02))
  ]
  for row in rows:
    a, *b = (F(x) for x in row)
    for side, j, t in ((0, 0, 0), (1, len(ticks) - 2, 1)):
      p, q, r, c = (
        F(sum(x * y for x, y in zip(m, b)), div)
        for m in coefficients[4 * j : 4 * j + 4]
      )
      sign = 2 * side - 1
      h = F(ticks[j + 1] - ticks[j], g)
      edge = sign * a * F(ticks[j + t], g)
      beta = sign * a * (q + 2 * r * t + 3 * c * t) / h
      w = a * a * (family.constant + p + (q + r + c) * t)
      alpha = w - beta * edge
      assert beta > 0
      stop = (48 - 2 * alpha) / beta
      assert alpha + beta * stop / 2 == 24
      want = [edge * abs(edge) / w, stop**2 / (alpha + beta * stop)]
      assert wings(family, [row], side) == [want]


@pytest.mark.parametrize("family", [ABOVE, BELOW])
def test_slices_with_all_knots_on_one_side(family):
  one, two = (
    [a, *shape(family, Polynomial([1, c, 0.1]))]
    for a, c in ((0.2, -0.1), (0.3, 0.05))
  )
  s = build_surface((0.5, 1.0), [one, two], family).surface
  assert least_density(s) > -1e-10
  assert prices_are_free(s)
  _, k, v = average_on_rays(s, 1, 0.7, np.linspace(-6, 6, 13))
  np.testing.assert_allclose(np.sqrt(0.7) * s.iv(0.7, k), v, rtol=1e-14)
