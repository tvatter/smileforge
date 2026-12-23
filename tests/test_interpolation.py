"""Obligation 5: the density of total variance linear in time between two
certified slices, checked against independent rational arithmetic."""

from fractions import Fraction as F
from itertools import pairwise

import numpy as np
import pytest

from experiments.demo import synthetic
from smileforge import Surface, Violation, certify, fit
from smileforge.exact import (
  _aligned,
  _between,
  _beyond,
  _scan2,
  _segment,
  basis_coefficients,
  certify_gaps,
)


def exact_slice(grid, row):
  """w, w', w'' of one row at a rational k, from the rational basis."""
  g, ticks, div, mat = basis_coefficients(grid)
  a, *beta = (F(x) for x in row)
  z = [F(t, g) for t in ticks]
  n = len(z) - 1

  def cell(j, t):  # f, df/dt, d2f/dt2 on cell j
    c = [
      sum(F(r) * b for r, b in zip(mat[4 * j + p], beta)) / div
      for p in range(4)
    ]
    c[0] += 1
    f = c[0] + c[1] * t + c[2] * t * t + c[3] * t**3
    return f, c[1] + 2 * c[2] * t + 3 * c[3] * t * t, 2 * c[2] + 6 * c[3] * t

  def at(k):
    x = k / a
    if x < z[0]:  # tangent line at the first knot
      h = z[1] - z[0]
      f, d, _ = cell(0, F(0))
      f, d, dd = f + d * (x - z[0]) / h, d, 0
    elif x > z[-1]:
      h = z[-1] - z[-2]
      f, d, _ = cell(n - 1, F(1))
      f, d, dd = f + d * (x - z[-1]) / h, d, 0
    else:
      j = min(max(i for i in range(n) if z[i] <= x), n - 1)
      h = z[j + 1] - z[j]
      f, d, dd = cell(j, (x - z[j]) / h)
    # w = a^2 f(k/a): w' = a f'(z), w'' = f''(z), with f' = (df/dt) / h.
    return a * a * f, a * d / h, dd / (h * h)

  return at


def q_exact(w, d, dd, k):
  """16 w^2 g."""
  return (
    4 * (2 * w - k * d) ** 2 - 4 * w * d * d - w * w * d * d + 8 * w * w * dd
  )


def hom_value(q, s, u):
  m, n = len(q) - 1, len(q[0]) - 1
  return sum(
    x * (1 - s) ** (n - i) * s**i * (1 - u) ** (m - j) * u**j
    for j, r in enumerate(q)
    for i, x in enumerate(r)
  )


@pytest.fixture(scope="module")
def pair():
  _, q, _ = synthetic("event")
  s = fit(q, slices=0).surface
  return s.grid, s.parameters[4], s.parameters[5]


def test_interior_identity_exact(pair):
  grid, before, after = pair
  certify(grid, [before, after])
  w0, w1 = exact_slice(grid, before), exact_slice(grid, after)
  ad, den, g, (old, pp, aa, _), (new, pn, an, _) = _aligned(grid, before, after)
  scale, d = ad * g, ad * ad * den
  points = [
    (F(1, 7), F(2, 9)),
    (F(5, 6), F(1, 2)),
    (F(0), F(1)),
    (F(1), F(3, 4)),
  ]
  for l, r in pairwise(sorted(set(old + new))):
    q = _between(
      l, r, scale, d, _segment(old, pp, aa, l, r), _segment(new, pn, an, l, r)
    )
    assert len(q) == 5
    assert len(q[0]) == 11
    ratios = set()
    for s, u in points:
      k = (l + (r - l) * s) / scale
      a, b = w0(k), w1(k)
      expected = q_exact(*((1 - u) * x + u * y for x, y in zip(a, b)), k)
      ratios.add(hom_value(q, s, u) / expected)
    assert len(ratios) == 1
    assert ratios.pop() > 0


def test_wing_identity_exact(pair):
  grid, before, after = pair
  w0, w1 = exact_slice(grid, before), exact_slice(grid, after)
  ad, den, g, (old, pp, aa, _), (new, pn, an, _) = _aligned(grid, before, after)
  scale, d = ad * g, ad * ad * den
  union = sorted(set(old + new))
  for sign, edge in ((-1, union[0]), (1, union[-1])):
    rows = []
    for knots, pieces, a in ((old, pp, aa), (new, pn, an)):
      span = (edge - 1, edge) if sign < 0 else (edge, edge + 1)
      (y0, y1, _, _), h, a2 = _segment(knots, pieces, a, *span)
      rows.append((y0 + y1, -y1, h, a2) if sign < 0 else (y0, y1, h, a2))
    (c0, c1, c2), P1 = _beyond(sign * edge, scale, d, *rows)
    ratios = set()
    for s, u in [(F(0), F(1, 3)), (F(5), F(1, 2)), (F(10**20), F(4, 5))]:
      k = (edge + sign * s) / scale
      sigma = (P1[0] + P1[1] * u) * s
      poly = sum(
        sum(x * u**j for j, x in enumerate(c)) * sigma**i
        for i, c in enumerate((c0, c1, c2))
      )
      a, b = w0(k), w1(k)
      ratios.add(
        poly / q_exact(*((1 - u) * x + u * y for x, y in zip(a, b)), k)
      )
    assert len(ratios) == 1
    assert ratios.pop() > 0


def test_scan2_three_outcomes():
  assert _scan2([[1, 1], [1, 1]])[0] is True
  # Bilinear with one negative corner: that corner is the witness.
  assert _scan2([[1, 1], [1, -1]]) == (False, 1, 1)
  # (2s - 1)^2 + (2u - 1)^2 - 1/4, negative only near the center. The
  # degree-2 ordinates of (2x - 1)^2 are (1, -1, 1).
  e = (1, -1, 1)
  status, s, u = _scan2([[4 * (x + y) - 1 for y in e] for x in e])
  assert status is False
  assert (2 * s - 1) ** 2 + (2 * u - 1) ** 2 < F(1, 4)
  # (3s - 1)^2 + (3u - 1)^2 touches zero off the dyadic grid: no finite
  # subdivision proves it, and there is no witness. The degree-2 ordinates
  # of (3x - 1)^2 are (1, -2, 4).
  t = (1, -2, 4)
  status, s, u = _scan2([[x + y for y in t] for x in t])
  assert status is None
  assert abs(s - F(1, 3)) < F(1, 2**8)
  assert abs(u - F(1, 3)) < F(1, 2**8)


def test_surface_interpolates_variance(pair):
  _, q, _ = synthetic("event")
  s = fit(q, slices=0).surface
  assert all(e is None for e in certify_gaps(s.grid, s.parameters))
  assert all(s.linear)
  k = np.linspace(-0.6, 0.6, 1201)
  for i in range(len(s.times) - 1):
    lo, hi = s.times[i], s.times[i + 1]
    w0, w1 = lo * s.iv(lo, k) ** 2, hi * s.iv(hi, k) ** 2
    for u in (1e-9, 0.3, 0.5, 0.9):
      t = lo + u * (hi - lo)
      v = (t - lo) / (hi - lo)
      np.testing.assert_allclose(
        t * s.iv(t, k) ** 2, (1 - v) * w0 + v * w1, rtol=1e-13
      )
  # Calls stay ordered in time and convex in strike on a fine grid.
  x = np.exp(k)
  prev = np.maximum(1 - x, 0)
  for t in np.linspace(s.times[0] / 2, s.times[-1], 97):
    c = s.call(t, k)
    assert np.min(c - prev) >= -1e-14
    assert np.min(np.diff(c) / np.diff(x)) >= -1 - 1e-12
    assert np.min(np.diff(np.diff(c) / np.diff(x))) >= -1e-12
    prev = c


def test_surface_tries_only_flagged_gaps():
  _, q, _ = synthetic("event")
  s = fit(q, slices=0).surface
  n = len(s.times) - 1
  flags = [i % 2 == 0 for i in range(n)]
  b = Surface(s.times, s.parameters, s.grid, linear=flags)
  assert b.linear == tuple(flags)
  t = 0.5 * (s.times[1] + s.times[2])  # gap 1 blends calls
  k = np.linspace(-0.3, 0.3, 7)
  assert not np.allclose(b.iv(t, k), s.iv(t, k), rtol=1e-6)
  t = 0.5 * (s.times[0] + s.times[1])  # gap 0 is linear in both
  np.testing.assert_array_equal(b.iv(t, k), s.iv(t, k))
  with pytest.raises(ValueError, match="one interpolation flag per gap"):
    Surface(s.times, s.parameters, s.grid, linear=flags[1:])


def test_linear_mixture_of_valid_slices_can_fail():
  # Found by differential evolution: both slices and the pair certify, but
  # halfway in time the linear mixture has negative density near the outer
  # knot of the first slice, where its own density nearly vanishes.
  grid = (-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0)
  rows = [
    [0.08115746, -0.13138909, 0.80627126, 0.6610578, 0.29282849],
    [0.16205609, -0.61996873, 0.81399391, 0.84368935, 0.15458985],
  ]
  rows[0] += [0.7119641, 0.9515871, 1.13472309, 1.51673471]
  rows[1] += [0.87425765, 0.93870613, 1.03217672, 1.38032581]
  assert certify(grid, rows)
  (e,) = certify_gaps(grid, rows)
  assert isinstance(e, Violation)
  assert (e.check, e.slice) == ("interpolation", 1)
  # Independent check of the witness in rational arithmetic.
  w0, w1 = exact_slice(grid, rows[0]), exact_slice(grid, rows[1])
  k, u = F(e.k), F(1, 2)
  mix = ((1 - u) * x + u * y for x, y in zip(w0(k), w1(k)))
  assert q_exact(*mix, k) < 0
  assert q_exact(*w0(k), k) > 0
  assert q_exact(*w1(k), k) > 0
  # The surface blends calls in that gap instead, which stays convex.
  s = Surface((0.5, 1.0), rows, grid)
  assert s.linear == (False,)
  k = np.linspace(-1.0, 1.5, 2001)
  x = np.exp(k)
  for t in (0.6, 0.75, 0.9):
    assert np.min(np.diff(np.diff(s.call(t, k)) / np.diff(x))) >= -1e-12
