"""Exact certificate of the interpolation that is linear in total variance.

Between two certified slices w0 <= w1 of one spline family, take
  w_u(k) = (1 - u) w0(k) + u w1(k),  0 <= u <= 1,  at fixed k = log(K/F).
Calendar order is automatic. On each cell of the merged partition, 16 w^2 g is a polynomial of degree 10 in
the cell coordinate t and 4 in u; on each wing, the coefficients Q0 and Q1 of the note's wing quadratic are
polynomials in u of degree 4 and 3 (Q2 > 0 holds, as slopes average). Nonnegative tensor Bernstein coefficients,
with bisection, prove that every intermediate smile is free of butterfly arbitrage, for every u at once.
Python integers only, on top of smileforge.exact (private helpers of PR #13 at 5873176).

Written independently of `certify_gaps` in pull request 12, which states the same test for the natural spline
and is about 2.4 times faster. The two agree on 229 gaps of 11 surfaces and on the counterexample of the tests.
"""

from itertools import pairwise

from smileforge.exact import _exact, _segment, _slice, _weights


def _add(*ps):
  n = max(map(len, ps))
  m = max(len(r) for p in ps for r in p)
  return [
    [sum(p[i][j] for p in ps if i < len(p) and j < len(p[i])) for j in range(m)]
    for i in range(n)
  ]


def _scale(c, p):
  return [[c * x for x in r] for r in p]


def _mul(p, q):  # p[i][j]: coefficient of u^i t^j
  out = [[0] * (len(p[0]) + len(q[0]) - 1) for _ in range(len(p) + len(q) - 1)]
  for i, r in enumerate(p):
    for k, s in enumerate(q):
      row = out[i + k]
      for j, x in enumerate(r):
        if x:
          for l, y in enumerate(s):
            row[j + l] += x * y
  return out


def _bernstein(p, du, dt):
  p = [r + [0] * (dt + 1 - len(r)) for r in p] + [[0] * (dt + 1)] * (
    du + 1 - len(p)
  )
  rows = [[sum(map(int.__mul__, r, w)) for w in _weights(dt)] for r in p]
  cols = list(zip(*rows))
  return [[sum(map(int.__mul__, c, w)) for c in cols] for w in _weights(du)]


def _halve(
  b,
):  # de Casteljau at 1/2 along the first axis, children scaled by 2^n
  left, right = [], []
  while b:
    s = len(b) - 1
    left.append([x << s for x in b[0]])
    right.append([x << s for x in b[-1]])
    b = [[x + y for x, y in zip(r, q)] for r, q in pairwise(b)]
  return left, right[::-1]


def _positive(b, depth):
  """True: proven; False: a corner is negative (a witness); None: undecided."""
  if min(map(min, b)) >= 0:
    return True
  if min(b[0][0], b[0][-1], b[-1][0], b[-1][-1]) < 0:
    return False
  if not depth:
    return None
  if depth % 2:
    halves = _halve(b)
  else:
    halves = [
      [list(r) for r in zip(*h)] for h in _halve([list(r) for r in zip(*b)])
    ]
  out = [_positive(h, depth - 1) for h in halves]
  return False if False in out else (None if None in out else True)


def linear_gap(family, before, after, depth=12):
  """(verdict, where) for one gap; both rows must already pass exact._slice and exact._pair."""
  g, ticks, _, _ = _exact(family)
  one, two = _slice(family, before), _slice(family, after)
  ad, den = max(one[1], two[1]), max(one[2], two[2])

  def common(a, d, e, pieces, _):
    a, m = a * (ad // d), den // e
    return [a * z for z in ticks], [[x * m for x in p] for p in pieces], a

  (ks0, p0, a0), (ks1, p1, a1) = common(*one), common(*two)
  kappa, union = ad * g, sorted({*ks0, *ks1})

  def cell(l, r):  # w0 and w1 on [l, r] over one denominator M
    y0, h0, s0 = _segment(ks0, p0, a0, l, r)
    y1, h1, s1 = _segment(ks1, p1, a1, l, r)
    return (
      [s0 * h1 * x for x in y0],
      [s1 * h0 * x for x in y1],
      ad * ad * den * h0 * h1,
    )

  for n, (l, r) in enumerate(pairwise(union)):
    A, B, M = cell(l, r)
    W = [A, [y - x for x, y in zip(A, B)]]
    W1 = [[j * c for j, c in enumerate(row)][1:] for row in W]
    W2 = [[j * c for j, c in enumerate(row)][1:] for row in W1]
    d = r - l
    H = _add(_scale(2 * d, W), _scale(-1, _mul([[l, d]], W1)))
    WW, SS = _mul(W, W), _mul(W1, W1)
    P = _add(
      _scale(4 * M * M, _mul(H, H)),
      _scale(-(kappa**2), _mul(_add(_scale(4 * M, W), WW), SS)),
      _scale(8 * M * kappa**2, _mul(WW, W2)),
    )
    v = _positive(_bernstein(P, 4, 10), depth)
    if v is not True:
      return v, ("cell", n)
  for side, l, r in (
    ("put", union[0] - 1, union[0]),
    ("call", union[-1], union[-1] + 1),
  ):
    A, B, M = cell(
      l, r
    )  # affine: one unit 1/kappa of k beyond the outer breakpoint
    edge = [sum(A), sum(B)] if side == "put" else [A[0], B[0]]
    slope = [
      (-1 if side == "put" else 1) * kappa * x for x in (A[1], B[1])
    ]  # outward dw/d|k|, over M
    out = (
      -union[0] if side == "put" else union[-1]
    )  # |k| of the breakpoint, over kappa
    V, S = ([[x], [y - x]] for x, y in (edge, slope))
    U = _add(_scale(2 * kappa, V), _scale(-out, S))  # over kappa M
    S2 = _mul(S, S)
    Q0 = _add(
      _scale(4 * M * M, _mul(U, U)),
      _scale(-(kappa**2), _mul(_add(_scale(4 * M, V), _mul(V, V)), S2)),
    )
    Q1 = _add(
      _scale(8 * M * M, U),
      _scale(-kappa, _mul(_add([[4 * M]], _scale(2, V)), S2)),
    )
    for name, p, deg in (("Q0", Q0, 4), ("Q1", Q1, 3)):
      b = [
        [sum(map(int.__mul__, [r[0] for r in p] + [0] * (deg + 1 - len(p)), w))]
        for w in _weights(deg)
      ]
      v = _positive([row * 2 for row in b], depth)
      if v is not True:
        return v, (side + " wing", name)
  return True, None
