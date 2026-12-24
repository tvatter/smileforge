"""Exact proof, in strike alone, that total variance linear in time between two certified slices w0 <= w1 of a
spline family is free of butterfly arbitrage at every time in between.

The theorem of proposal.tex, with r = w1 / w0 and h = 1 - k w' / (2 w): it is enough that, at every strike,
  (1 - 1/r) (h0^2 - h1^2)^+ + (h0 - h1)^2 <= g0 + g1 / r.
Times 16 w0^2 w1^3, this is two polynomial inequalities of degree at most 19 on each cell of the merged
partition (one without the first term, one with it and no positive part), and at most 5 on each wing. Python
integers only, on top of private helpers of smileforge.exact at 5873176.

True is a proof. Anything else says nothing: the condition is sufficient, not necessary."""

from functools import lru_cache
from itertools import pairwise
from math import comb, gcd, lcm

from smileforge.exact import _exact, _scan, _segment, _slice


def _mul(p, q):
  out = [0] * (len(p) + len(q) - 1)
  for i, x in enumerate(p):
    if x:
      for j, y in enumerate(q):
        out[i + j] += x * y
  return out


def _sum(*terms):  # of (factor, polynomial)
  out = [0] * max(len(p) for _, p in terms)
  for c, p in terms:
    for i, x in enumerate(p):
      out[i] += c * x
  return out


def _conditions(W0, W1, den, start, step, kappa):
  """The two polynomials, for w_i = W_i(t) / den at k = (start + step t) / kappa."""
  sides = []
  for W in (W0, W1):
    d = [i * c for i, c in enumerate(W)][1:]
    dd = [i * c for i, c in enumerate(d)][1:] or [0]
    H = _sum((2 * step, W), (-1, _mul([start, step], d)))  # 2 step den w h
    WW = _mul(W, W)
    G = _sum(  # 16 (step den w)^2 g
      (4 * den**2, _mul(H, H)),
      (-(kappa**2), _mul(_sum((4 * den, W), (1, WW)), _mul(d, d))),
      (8 * kappa**2 * den, _mul(WW, dd)),
    )
    sides.append((W, WW, H, G))
  (W0, S0, H0, G0), (W1, S1, H1, G1) = sides
  cross = _sum((1, _mul(H0, W1)), (-1, _mul(H1, W0)))
  first = _sum(
    (1, _mul(G0, _mul(S1, W1))),
    (1, _mul(G1, _mul(S0, W0))),
    (-4 * den**2, _mul(W1, _mul(cross, cross))),
  )
  # (h0^2 - h1^2) (1 - w0 / w1), as cross times its conjugate
  other = _sum((1, _mul(H0, W1)), (1, _mul(H1, W0)))
  rise = _sum((1, W1), (-1, W0))
  second = _sum((1, first), (-4 * den**2, _mul(rise, _mul(cross, other))))
  return first, second


@lru_cache(None)
def _table(n):
  scale = lcm(*(comb(n, j) for j in range(n + 1)))
  return tuple(
    tuple(comb(i, j) * scale // comb(n, j) for j in range(i + 1))
    for i in range(n + 1)
  )


def _on_cell(p):
  return [sum(map(int.__mul__, p, row)) for row in _table(len(p) - 1)]


def _on_ray(p, c):
  """Bernstein coefficients of (1 - t)^n p(c t / (1 - t))."""
  n = len(p) - 1
  scale = lcm(*(comb(n, j) for j in range(n + 1)))
  return [x * c**j * (scale // comb(n, j)) for j, x in enumerate(p)]


def gap_safe(family, before, after, depth=9):
  """True if the condition is proven. Both rows, and the pair, must already be certified."""
  g, ticks, _, _ = _exact(family)
  one, two = _slice(family, before), _slice(family, after)
  ad, den = max(one[1], two[1]), max(one[2], two[2])

  def common(a, d, e, pieces, _):
    a, m = a * (ad // d), den // e
    return [a * z for z in ticks], [[x * m for x in p] for p in pieces], a

  (ks0, p0, a0), (ks1, p1, a1) = common(*one), common(*two)
  kappa, union = ad * g, sorted({*ks0, *ks1})

  def cell(l, r):
    y0, h0, s0 = _segment(ks0, p0, a0, l, r)
    y1, h1, s1 = _segment(ks1, p1, a1, l, r)
    A, B = [s0 * h1 * x for x in y0], [s1 * h0 * x for x in y1]
    M = ad * ad * den * h0 * h1
    q = gcd(*A, *B, M)
    return [x // q for x in A], [x // q for x in B], M // q

  for l, r in pairwise(union):
    A, B, M = cell(l, r)
    q = gcd(l, r - l, kappa)
    for p in _conditions(A, B, M, l // q, (r - l) // q, kappa // q):
      if _scan(_on_cell(p), depth=depth)[0] is not True:
        return None
  for end, sign in ((union[0], -1), (union[-1], 1)):
    A, B, M = cell(*sorted((end, end + sign)))
    # outward from the last breakpoint, in units of 1 / kappa
    A, B = [[sum(x) if sign < 0 else x[0], sign * x[1]] for x in (A[:2], B[:2])]
    for p in _conditions(A, B, M, abs(end), 1, kappa):
      if _scan(_on_ray(p, max(abs(end), 1)), depth=depth)[0] is not True:
        return None
  return True
