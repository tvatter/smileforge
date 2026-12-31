"""The surface between its expiries: total variance w linear in time along
rays, that is at equal y = k/sqrt(w).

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

from experiments.benchmark import audit, black
from experiments.benchmark.stages import variance
from experiments.demo import synthetic
from experiments.replay import DATA, FIXTURE, bars, to_iv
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
)

KNOTS = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
NATURAL = Natural(KNOTS)
FAMILIES = [NATURAL, Clamped(KNOTS)]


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
  return build_surface(np.arange(len(rows)) + 1, rows, FIXTURE).surface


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
def exact_variance(s, i):
  """w(k) of slice i, a function of Decimals, from the exact coefficients of
  its family."""
  g, ticks, div, rows = s.family.exact()
  a, *b = map(Decimal, s.parameters[i])
  cells = [sum(r * x for r, x in zip(row, b)) / div for row in rows]

  def w(k):
    x = k / a * g
    j = min(max(bisect_right(ticks, x), 1), len(ticks) - 1) - 1
    p, q, r, c = cells[4 * j : 4 * j + 4]
    t = (x - ticks[j]) / (ticks[j + 1] - ticks[j])
    e = min(max(t, 0), 1)  # beyond the end knots, the tangent
    f = (
      p + e * (q + e * (r + e * c)) + (t - e) * (q + 2 * r * e + 3 * c * e * e)
    )
    return a * a * (s.family.constant + f)

  return w


def average_on_rays(s, i, t, points):
  """Strikes k and total volatilities sqrt(w) at t, between the expiries i - 1
  and i, on the rays through the points (z = k/a) of slice i - 1, in 40-digit
  arithmetic."""
  with localcontext() as ctx:
    ctx.prec = 40
    one, two = exact_variance(s, i - 1), exact_variance(s, i)
    T0, T1 = map(Decimal, s.times[i - 1 : i + 1])
    u = (Decimal(t) - T0) / (T1 - T0)
    out = []
    for z in points:
      k0 = Decimal(s.parameters[i - 1][0]) * Decimal(z)
      y = k0 / one(k0).sqrt()
      # The point k1 = y sqrt(w_1(k1)), by bisection: k/sqrt(w_1) increases.
      lo, hi = sorted((k0, 100 * k0))
      for _ in range(100):
        k1 = (lo + hi) / 2
        lo, hi = (k1, hi) if k1 < y * two(k1).sqrt() else (lo, k1)
      v = ((1 - u) * one(k0) + u * two(k1)).sqrt()
      out.append((float(y * v), float(v)))
  return np.array(out).T


def jet(s, i, y):
  """w, dw/dy and d2w/dy2 of slice i on the rays y: where k/sqrt(w) = y."""
  a, *b = s.parameters[i]
  T = s.times[i]
  # By bisection: w(k) <= w(0) + 2 |k| bounds the point at y.
  end = y * (2 * abs(y) + np.sqrt(T) * s.iv(T, 0.0))
  lo, hi = np.minimum(end, 0), np.maximum(end, 0)
  for _ in range(60):
    k = (lo + hi) / 2
    low = k < y * np.sqrt(T) * s.iv(T, k)
    lo, hi = np.where(low, k, lo), np.where(low, hi, k)
  f, d, dd = (m @ b for m in s.family.at(k / a, second=True))
  v = a * np.sqrt(s.family.constant + f)
  d1 = a * d / (2 * v)  # of v in k
  d2 = (dd - 2 * d1**2) / (2 * v)
  h = v / (1 - y * d1)  # dk/dy
  p, q = h * d1, (h**3 * d2 + 2 * (h * d1) ** 2) / v  # of v in y
  return v * v, 2 * v * p, 2 * (p * p + v * q)


def density(y, w, p, q):
  """The density factor g of a smile (positive multiple of the risk-neutral
  density) on the ray y, from its jet."""
  return 4 * w * w * (q + curved(y, w, p)) / (2 * w + y * p) ** 3


def curved(y, w, p):
  """What the second derivative of w in y must not fall short of, with the
  opposite sign, for a nonnegative density."""
  return (2 * w + y * p) * (1 - p * p / (16 * w)) - 3 * p * p / (2 * w)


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
    assert (one[0] <= two[0] * (1 + 2e-14)).all()  # no calendar arbitrage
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
      k, v = average_on_rays(s, i, t, z)
      np.testing.assert_allclose(np.sqrt(t) * s.iv(t, k), v, rtol=4e-15)


# Certified slices that wiggle: at some strikes free Newton steps cycle.
WIGGLES = [
  [0.19, 0.64, 0.56, -0.63, 0.72, -0.14, 0.25, 0.22, 1.0],
  [0.3, -0.17, 0.34, 0.44, 0.11, 0.69, 0.36, 1.04, 0.76],
]


def test_strikes_where_newton_cycles(monkeypatch):
  s = Surface((1, 2), WIGGLES, NATURAL)
  k, v = average_on_rays(s, 1, 1.75, np.linspace(-9, 9, 40))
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
    (WIGGLES, 1.31616, (-2.00328, -2.00297)),
    (
      [
        [0.09, 0.03, 0.58, 0.19, -0.22, 0.09, -0.65, 0.33, -0.06],
        [0.16, -0.16, 0.2, 0.42, 0.1, 0.01, 0.25, 0.24, 0.14],
      ],
      1.16608,
      (2.3145, 2.3357),
    ),
  ],
)
def test_steps_that_only_nibble_at_the_bracket(monkeypatch, rows, t, points):
  # At these strikes, Newton steps go back and forth between two points next
  # to the ends of the bracket, for ever unless a bisection takes over.
  s = Surface((1, 2), rows, NATURAL)
  k, v = average_on_rays(s, 1, t, np.linspace(*points, 9))
  monkeypatch.setattr("smileforge.surface._STEPS", 15)
  np.testing.assert_allclose(np.sqrt(t) * s.iv(t, k), v, rtol=1e-14)


def test_one_ulp_from_an_expiry():
  # The average is the slice of this expiry, up to rounding. Before the last
  # one, its weight is 1, and the bracket ends where the ray through a strike
  # meets the first smile at the money.
  s = Surface((0.3, 1), WIGGLES, NATURAL)
  after, before = np.nextafter(0.3, 1), np.nextafter(1, 0)
  assert (before - 0.3) / (1 - 0.3) == 1
  k = np.linspace(-3, 3, 121)
  for t, T in ((after, 0.3), (before, 1)):
    np.testing.assert_allclose(s.iv(t, k), s.iv(T, k), rtol=1e-14)


@pytest.mark.parametrize("u", [1e-9, 0.5, 1 - 1e-9])
def test_slices_far_apart_on_a_ray(u):
  # The rays meet the second slice where w is 1e8 times w on the first one,
  # and more. Then 1 - u x has lost half of its digits or more, and a step
  # that is small next to x is not small next to it.
  rows = [[1e-4, 0, 0, 0, 0], [1, 0.5, 0.5, 0.5, 0.5]]
  s = Surface((1, 2), rows, Natural((-3, -1, 0, 1, 3)))
  t, k = 1 + u, np.r_[np.linspace(0.1, 2, 20), np.arange(20, 101)]
  w = t * s.iv(t, k) ** 2
  one, two = (jet(s, i, k / np.sqrt(w))[0] for i in (0, 1))
  np.testing.assert_allclose(w, (2 - t) * one + (t - 1) * two, rtol=2e-14)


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
    w = np.interp(t, (0, 0.25, 1), (0, 0.01, 0.09))
    np.testing.assert_allclose(s.iv(t, k), np.sqrt(w / t), rtol=1e-14)


def test_a_slice_twice():
  # With the same total variances at both expiries, they stay in between.
  s = Surface((1, 8), WIGGLES[:1] * 2, NATURAL)
  k = np.linspace(-1, 1, 21)
  np.testing.assert_allclose(np.sqrt(2) * s.iv(2, k), s.iv(1, k), rtol=1e-14)


@pytest.mark.parametrize("family", FAMILIES)
def test_wing_slopes_between_the_expiries(family):
  # Far out w = beta |k|, that is w = beta^2 y^2, on each slice: the average
  # has the root mean square slope. Nothing under- or overflows on the way.
  rows = [
    [a, *shape(family, Polynomial(c))]
    for a, c in ((0.2, [1, -0.2, 0.08]), (0.3, [1.1, -0.1, 0.05]))
  ]
  s = build_surface((0.5, 1), rows, family).surface
  k = np.outer([-1, 1], np.geomspace(1e20, 1e305, 20))
  one, two = (T * s.iv(T, k) ** 2 / abs(k) for T in s.times)
  for t in (0.501, 0.7, 0.999):
    slope = np.sqrt((2 - 2 * t) * one**2 + (2 * t - 1) * two**2)
    w = t * s.iv(t, k) ** 2
    np.testing.assert_allclose(w / abs(k), slope, rtol=1e-14)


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


def test_atm_variance_is_linear_in_time(fixture_surface):
  s = fixture_surface
  times = np.r_[0, s.times]
  atm = [t and t * s.iv(t, 0.0) ** 2 for t in times]
  for t in np.linspace(0, times[-1], 40)[1:]:
    want = np.interp(t, times, atm)
    assert t * s.iv(t, 0.0) ** 2 == pytest.approx(want, rel=1e-14)


def test_the_level_is_only_a_scale():
  # One pair of slices, with the level a and the shape f split two ways: the
  # same surface.
  family = Clamped((-3.0, -1.0, 0.0, 1.0, 3.0))
  ones = flat(family)
  s = Surface((0.5, 1.0), [[0.3, *ones], [0.4, *ones]], family)
  r = [[a / np.sqrt(2), *(2 * ones)] for a in (0.3, 0.4)]
  q = Surface((0.5, 1.0), r, family)
  k = np.linspace(-0.5, 0.5, 11)
  for t in (0.2, 0.5, 0.75, 0.9):
    np.testing.assert_allclose(q.iv(t, k), s.iv(t, k), rtol=1e-12)


def test_before_the_first_expiry_the_shape_is_kept(fixture_surface):
  s = fixture_surface
  T, k = s.times[0], np.linspace(-1, 1, 41)
  for t in (1e-6 * T, 0.1 * T, 0.9 * T):
    np.testing.assert_allclose(
      s.iv(t, k), s.iv(T, k * np.sqrt(T / t)), rtol=1e-14
    )


def test_a_variance_that_underflows_is_an_error():
  # Not a volatility of zero, nor its price.
  s = Surface((1,), WIGGLES[:1], NATURAL)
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
  pinned = [6.6493, 10.0186, 15.0831, 22.2374, 31.1944]
  np.testing.assert_allclose(errors, pinned, rtol=1e-4)


# No arbitrage
def test_density_on_a_ray_is_the_density_at_the_strike():
  # In rationals, for any jet: k = y v with v = sqrt(w), w_k = p/h and
  # w_kk = (q h - p h') / h^3 with h = dk/dy, in Gatheral's g(k).
  rng = np.random.default_rng(1)
  for _ in range(200):
    y, v, p, q = (F(int(n), 7) for n in rng.integers(1, 40, 4))
    y, q = y * int(rng.choice([-1, 1])), q * int(rng.choice([-1, 1]))
    w, h = v * v, v + y * p / (2 * v)
    if h <= 0:
      continue
    dh = (p + y * q / 2 - y * p * p / (4 * w)) / v
    k, w1, w2 = y * v, p / h, (q * h - p * dh) / h**3
    g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + F(1, 4)) + w2 / 2
    assert density(y, w, p, q) == g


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


def fall(z):
  """A smile that falls by 1 on each side of the money, between |z| = 1 and 2,
  less its value at the money."""
  return NATURAL.at(z)[0] @ (0, 0, 0, 0, -1, -1, 0, 0)


def steepest(family, row):
  """The largest -k w'(k) = -a^2 z f'(z) of a slice, and its z."""
  a, *b = row
  z = np.linspace(family.knots[0], family.knots[-1], 40001)
  x = -a * a * z * (family.at(z)[1] @ b)
  return x.max(), z[x.argmax()]


@pytest.mark.parametrize("family", FAMILIES)
def test_no_arbitrage_between_random_slices(family):
  # Random pairs, repaired: they sit on the constraints of the certificate.
  # One in three falls on both sides by so much that -k w' comes close to the
  # bound of 24.
  rng = np.random.default_rng(0)
  down = shape(family, lambda z: 1 + fall(z)) - flat(family)
  kept = moved = close = 0
  for n in range(60):
    if n % 3:
      a = np.exp(rng.uniform(*np.log((0.03, 2))))
      # Slopes in k, a f', that the wings can keep below 2.
      size = 1 / max(a, 1)
      c = size * np.r_[rng.uniform(-0.4, 0.4), rng.uniform(0, 0.15)]
      b = shape(family, Polynomial([1, *c]))
    else:
      a = np.exp(rng.uniform(*np.log((5, 20))))
      size = 10 / a**2
      b = flat(family) + size * rng.uniform(0.5, 1.2) * down
    rows = []
    for level in (a, a * np.exp(rng.uniform(0, 0.6 if n % 3 else 0.1))):
      noise = rng.normal(scale=rng.choice([0, 0.02, 0.1]), size=family.size)
      rows.append([level, *(b + size * noise)])
    try:
      r = build_surface((0.5, 1.0), rows, family)
    except Rejected:
      continue
    kept += 1
    moved += r.repairs > 0
    close += max(steepest(family, x)[0] for x in r.surface.parameters) > 18
    assert least_density(r.surface) > -1e-10
    assert prices_are_free(r.surface, 4)
  assert min(kept, moved) > 25
  assert close > 5


# The bound of the certificate for two slices or more
def refused(family, rows):
  """What certify raises on rows that it accepts one by one."""
  for row in rows:
    assert certify(family, [row])
  with pytest.raises(Inconclusive) as e:
    certify(family, rows)
  assert e.value.check == "interpolation"
  return e.value


@pytest.mark.parametrize("family", FAMILIES)
def test_the_bound_is_24(family):
  smile = shape(family, lambda z: 1 + fall(z) / 10)
  most, z = steepest(family, [1, *smile])
  low, high = np.sqrt(23.999 / most), np.sqrt(24.001 / most)
  s = Surface((1, 2), [[low, *smile]] * 2, family)
  assert least_density(s) > 0
  e = refused(family, [[low, *smile], [high, *smile]])
  assert e.slice == 1
  assert abs(e.k) == pytest.approx(high * abs(z), rel=0.02)
  assert "Bound -k w' <= 24 on interval" in str(e)
  # One slice has nothing to be averaged with but the smile zero, before its
  # expiry: no bound, and no arbitrage.
  assert prices_are_free(Surface((1,), [[high, *smile]], family))


def test_no_bound_on_levels_and_rising_wings():
  # At the money and where a smile rises, -k w' is not positive: the level is
  # free, and the slope up to 2, which no smile can have.
  family = Natural((-2.0, -1.0, 0.0, 1.0, 2.0))
  smile = [0.0, 0.2, 0.5, 0.5]
  slope = family.at(np.array([2.0]))[1] @ np.array(smile)
  for shape, level in ((np.zeros(4), 30), (smile, 1.99 / slope.item())):
    rows = [[level - 0.01, *shape], [level, *shape]]
    assert least_density(Surface((1, 2), rows, family)) > 0


def test_the_bound_is_needed():
  # Two slices without arbitrage, in order, and an average of them with a
  # negative density. The bound is all that the certificate has against them.
  knots = [-2, -1, -0.5, 0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 2, 3]
  rows = [
    [
      *(10.0306, 0.5682, 0.5678, 0.5206, 0.5657, 0.7382, 0.8426, 0.89, 0.8727),
      *(0.8437, 0.8046, 0.7604, 0.6879, 0.6922, 0.5735, 0.526, 0.5297, 0.5472),
    ],
    [
      *(11.0249, 0.7241, 0.7209, 0.7707, 0.82, 0.9111, 0.9371, 0.9557, 0.9555),
      *(0.9411, 0.9431, 0.9326, 0.89, 0.797, 0.7816, 0.7221, 0.7588, 0.7755),
    ],
  ]
  family = Clamped(knots)
  e = refused(family, rows)
  assert steepest(family, rows[e.slice])[0] > 24
  for f in (Surface, build_surface):
    with pytest.raises(Inconclusive):
      f((1, 2), rows, family)
  y = np.linspace(-1, 3, 401)
  one, two = (jet(Surface((1,), [row], family), 0, y) for row in rows)
  assert min(density(y, *x).min() for x in (one, two)) > 0
  low = min(
    density(y, *[(1 - u) * a + u * b for a, b in zip(one, two)]).min()
    for u in np.linspace(0.1, 0.9, 9)
  )
  assert low < -0.002


@pytest.mark.parametrize("y", [F(1, 2), F(3)])
def test_the_sharp_bound(y):
  # At w = 400 the averages need -k w' <= 24.548 (A(w) in the theorem of
  # docs/paper), little more than 24. Take two smiles with zero density on a
  # ray, a little apart in the direction in which `curved` bends up the most.
  # Just above the sharp bound their average has a negative density.
  def average(most, w=F(400), d=F(1, 1000)):
    s = 2 * w * most / (2 * w + most)  # -y dw/dy where -k w' = most
    p = -s / y
    step = w / p * (48 - 3 * s) / (48 - 2 * s) * d, d
    jets = []
    for sign in (-1, 1):
      x = w + sign * step[0], p + sign * step[1]
      jets.append((*x, -curved(y, *x)))
      assert density(y, *jets[-1]) == 0
    return density(y, *((x + z) / 2 for x, z in zip(*jets)))

  assert average(F("24.549")) < 0 < average(F("24.547"))


def test_an_undecided_bound_is_refused():
  # -k w' passes 24 by 1e-7, between two points of the finest subdivision:
  # neither a proof nor a witness.
  family = NATURAL
  smile = shape(family, lambda z: 1 + fall(z) / 10)
  level = np.sqrt((24 + 1e-7) / steepest(family, [1, *smile])[0])
  e = refused(family, [[level, *smile]] * 2)
  assert "unresolved" in str(e)


# Families whose knots are all above or all below the money: one wing of
# their slices crosses it.
ABOVE = Clamped((0.25, 0.5, 1.0, 2.0, 3.0))
BELOW = Clamped((-3.0, -2.0, -1.0, -0.5, -0.25))


@pytest.mark.parametrize("family", [ABOVE, BELOW])
def test_slices_with_all_knots_on_one_side(family):
  one, two = (
    [a, *shape(family, Polynomial([1, c, 0.1]))]
    for a, c in ((0.2, -0.1), (0.3, 0.05))
  )
  s = build_surface((0.5, 1.0), [one, two], family).surface
  assert least_density(s) > -1e-10
  assert prices_are_free(s)
  k, v = average_on_rays(s, 1, 0.7, np.linspace(-6, 6, 13))
  np.testing.assert_allclose(np.sqrt(0.7) * s.iv(0.7, k), v, rtol=1e-14)


# The usual rule
def test_the_usual_rule_fails_where_rays_do_not():
  # A stock moves by -20% (probability 1/4) or +6.7% before the first expiry
  # and, independently, by -12% (3/5) or +18% between the two, on top of
  # lognormal returns. Both slices are certified and close to the true smiles.
  # Total variance linear in time at the same strike has a density that is
  # clearly negative halfway; along rays it is positive.
  first = [(1 / 4, 0.8), (3 / 4, 16 / 15)]
  both = [
    (p * q, m * n) for p, m in first for q, n in ((0.6, 0.88), (0.4, 1.18))
  ]
  rows = []
  for T, v, law in ((21 / 365, 0.02, first), (42 / 365, 0.03, both)):

    def true(k, v=v, law=law):
      """Prices out of the money and total variances."""
      calls = sum(p * m * black.call(k - np.log(m), v * v) for p, m in law)
      otm = calls - np.maximum(-np.expm1(k), 0)
      return otm, black.implied_w(k, otm)

    k = np.sqrt(true(0.0)[1]) * np.linspace(-4, 3, 81)
    otm, w = true(k)
    k, iv = k[otm > 2e-4], np.sqrt(w / T)[otm > 2e-4]
    rows.append(np.c_[np.full(len(k), T), k, iv, 0.003 * iv])
  grid = np.arange(-4, 3.01, 0.25)
  q = np.concatenate(rows)
  s = fit_lscw(q, grid, term_sd=np.inf, roughness_sd=3).surface
  for T, k, iv, _ in q:
    assert s.iv(T, k) == pytest.approx(iv, abs=0.003)
  k = np.linspace(*rows[0][[0, -1], 1], 2001)
  halfway = [x.mean(axis=0) for x in variance(s, k)]
  assert audit.density(k, *halfway).min() < -0.1
  assert least_density(s) > 0
  assert prices_are_free(s)
