"""Independent all-strike proof for the real spline given by binary64 inputs.

Integers in the inner loops are Python arbitrary-precision integers. The
small linear system for a new knot grid is solved once over the rationals.
Every obligation ends in one of three outcomes. A proof accepts it. An exact
witness, a point where the polynomial in question is negative, raises
Violation. Exhausting the subdivision budget without either raises
Inconclusive. Both are Rejected, and neither may publish a surface.
"""

from bisect import bisect_right
from fractions import Fraction as F
from functools import lru_cache
from itertools import pairwise, zip_longest
from math import comb, gcd, isfinite, lcm
from operator import mul

# Named fixed grids, as used in the benchmark. fit's default instead builds
# a grid from the quotes (smileforge.fit.coverage_grid).
G5 = (-1.25, -0.5, 0.0, 0.5, 1.25)
G7 = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
G8 = (-3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25)
W10 = (-6.0, -3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25, 3.5)
GRIDS = {"G5": G5, "G7": G7, "G8": G8, "W10": W10}


class Rejected(ValueError):
  """A proof obligation failed. Attributes locate it: check names the
  obligation, slice the expiry (or the later one of a pair) and k a witness
  log-forward strike when one is known."""

  def __init__(self, message, check="input", slice=None, k=None):
    super().__init__(message)
    self.check, self.slice, self.k = check, slice, k


class Violation(Rejected):
  """The exact spline violates the obligation at the reported point."""


class Inconclusive(Rejected):
  """The sufficient test ran out of subdivisions without a witness."""


def validate_grid(grid):
  z = tuple(map(float, grid))
  if (
    not all(map(isfinite, z))
    or 0 not in z
    or any(a >= b for a, b in pairwise(z))
  ):
    raise ValueError("Grid must increase strictly and contain zero")
  i = z.index(0)
  if i < 2 or len(z) - i < 3 or z[i + 1] != -z[i - 1]:
    raise ValueError("Need two knots per wing and symmetric nearest knots")
  return z


def parameter_names(grid):
  """Column names of a parameter row: level, then the shape parameters."""
  i = grid.index(0)
  return (
    "level",
    "skew",
    "curv",
    *(
      side + str(j)
      for j in range(1, len(grid))
      for side, count in (("put", i), ("call", len(grid) - 1 - i))
      if j < count
    ),
  )


def _pieces(z, col):
  # Coefficients in t=(z-z_i)/h_i of the basis function of one shape
  # parameter (that parameter 1, the others 0).
  n = len(z)
  i = z.index(0)
  h = [r - l for l, r in pairwise(z)]
  slope = [F(0)] * (n - 1)
  if col == "skew":
    slope[i - 1] = slope[i] = F(1)
  elif col == "curv":
    slope[i - 1], slope[i] = -h[i] / 2, h[i] / 2
  elif col.startswith("put"):
    slope[i - 1 - int(col[3:])] = F(-1)
  else:
    slope[i + int(col[4:])] = F(1)
  y = [F(0)]
  for width, s in zip(h, slope):
    y.append(y[-1] + width * s)
  y = [v - y[i] for v in y]
  # Thomas algorithm for natural second derivatives, with zero endpoints.
  r, u = [F(0)] * n, [F(0)] * n
  for j in range(1, n - 1):
    d = 2 * (h[j - 1] + h[j]) - h[j - 1] * u[j - 1]
    u[j] = h[j] / d
    r[j] = (6 * (slope[j] - slope[j - 1]) - h[j - 1] * r[j - 1]) / d
  for j in range(n - 2, 0, -1):
    r[j] -= u[j] * r[j + 1]
  out = []
  for j, width in enumerate(h):
    c = width**2 * r[j] / 2
    d = width**2 * (r[j + 1] - r[j]) / 6
    out.extend([y[j], y[j + 1] - y[j] - c - d, c, d])
  return out


@lru_cache(maxsize=32)
def basis_coefficients(grid):
  """Exact cubic coefficients of every basis function on every cell.

  Returns (g, ticks, div, rows): knots are ticks/g, and rows[4*j+p][r]/div is
  the coefficient of t^p on cell j of the basis function of shape
  parameter r."""
  z = tuple(F(x) for x in validate_grid(grid))
  cols = [_pieces(z, c) for c in parameter_names(z)[1:]]
  div = lcm(*(x.denominator for col in cols for x in col))
  g = max(x.denominator for x in z)
  rows = tuple(tuple(int(x * div) for x in row) for row in zip(*cols))
  return g, tuple(int(x * g) for x in z), div, rows


def _common(values):
  data = [float(x).as_integer_ratio() for x in values]
  den = max(d for _, d in data)
  return den, [n * (den // d) for n, d in data]


@lru_cache(None)
def _weights(n):
  scale = lcm(*(comb(n, j) for j in range(n + 1)))
  return tuple(
    tuple(comb(i, j) * scale // comb(n, j) for j in range(i + 1))
    for i in range(n + 1)
  )


def _scan(b, strict=False, depth=9, lo=F(0), width=F(1)):
  """Bernstein ordinates b on [lo, lo+width] of [0,1]. Returns (status, t).

  The end ordinates equal the polynomial values, so a negative one (zero
  for strict) is an exact witness. At most 2^depth leaves; no rounding."""
  bound = 1 if strict else 0
  if min(b) >= bound:
    return True, None
  if b[0] < bound:
    return False, lo
  if b[-1] < bound:
    return False, lo + width
  if not depth:
    return None, lo + width / 2
  # De Casteljau subdivision at 1/2. Multiply all child ordinates by 2^n.
  left, right = [], []
  while b:
    left.append(b[0] << (len(b) - 1))
    right.append(b[-1] << (len(b) - 1))
    b = [x + y for x, y in pairwise(b)]
  half = width / 2
  first = _scan(left, strict, depth - 1, lo, half)
  if first[0] is False:
    return first
  second = _scan(right[::-1], strict, depth - 1, lo + half, half)
  if second[0] is False or first[0] is True:
    return second
  return first


def _positive(b, strict=False, depth=9):
  """True if proven, False on a witness, None if unresolved."""
  return _scan(b, strict, depth)[0]


def _cubic(c):
  a, b, d, e = c
  return (3 * a, 3 * a + b, 3 * a + 2 * b + d, 3 * (a + b + d + e))


def _bern3(c, strict=False):
  return _positive(_cubic(c), strict)


class _Failure(Exception):
  """A failed obligation, raised before the caller knows the slice index.
  The text has {i} (and {prev}) placeholders; _located fills them in."""

  def __init__(self, kind, check, text, k):
    super().__init__(text)
    self.kind, self.check, self.text, self.k = kind, check, text, k


def _located(i, proof, *args):
  try:
    return proof(*args)
  except _Failure as e:
    text = e.text.format(i=i, prev=i - 1)
    raise e.kind(text, e.check, i, e.k) from None


def _require(scan, check, message, at):
  status, t = scan
  if status is True:
    return
  kind = Violation if status is False else Inconclusive
  word = "violated" if status is False else "unresolved"
  k = at(t)
  raise _Failure(
    kind, check, f"{message} {word} on slice {{i}} near k={k:.6g}", k
  )


def _mul(a, b):
  out = [0] * (len(a) + len(b) - 1)
  for i, x in enumerate(a):
    for j, y in enumerate(b):
      out[i + j] += x * y
  return out


def _density(p, left, d, g, den, a, ad):
  # z=(left+d*t)/g, f=p(t)/den, level=a/ad.
  # Return coefficients of Q times d^2 den^4 ad^2 > 0.
  b, c, e = p[1], 2 * p[2], 3 * p[3]
  u = [2 * d * p[0] - left * b, d * b - left * c, -left * e, -d * p[3]]
  dp2 = [b * b, 2 * b * c, c * c + 2 * b * e, 2 * c * e, e * e]
  pp = _mul(p, p)
  neg = [a * a * x for x in pp]
  for j in range(4):
    neg[j] += 4 * den * ad * ad * p[j]
  q = [-g * g * x for x in _mul(neg, dp2)]
  for j, v in enumerate(_mul(u, u)):
    q[j] += 4 * den * den * ad * ad * v
  for j, v in enumerate(pp):
    m = 8 * g * g * den * ad * ad * v
    q[j] += m * c
    q[j + 1] += m * (2 * e)
  return q


def _tail(v, dp, h, tick, g, den, a, ad):
  # f_edge=v/den, m=g*dp/(h*den), edge=tick/g, level=a/ad.
  # For y=m*u >= 0 write Q=A*y^2+B*y+C. Clear denominators using
  # positive factors h^2 * ad^2 * den^p, p=2,3,4 respectively.
  m = g * dp
  A = 4 * (h * ad * den) ** 2 - (a * m) ** 2
  if dp < 0 or A <= 0:
    return False
  if dp == 0:
    return True
  u = 2 * v * h - tick * dp
  B = 8 * u * h * (den * ad) ** 2 - (4 * den * ad**2 + 2 * a * a * v) * m * m
  if B >= 0:  # Q(0) already covered by the interior certificate.
    return True
  C = 4 * (u * den * ad) ** 2 - (4 * v * den * ad**2 + (a * v) ** 2) * m * m
  return B * B <= 4 * A * C


def _segment(ks, coeff, a, l, r):
  # Coefficients for w on [l,r] scaled by ad^2 den, in local coordinates.
  # Return numerator and denominator separately to avoid repeated gcds.
  j = bisect_right(ks, l) - 1
  if j < 0:
    lo, hi = ks[:2]
    p = (coeff[0][0], coeff[0][1], 0, 0)
  elif j >= len(coeff):
    lo, hi = ks[-1], 2 * ks[-1] - ks[-2]
    v = coeff[-1]
    p = (sum(v), v[1] + 2 * v[2] + 3 * v[3], 0, 0)
  else:
    lo, hi = ks[j], ks[j + 1]
    p = coeff[j]
  h, x, d = hi - lo, l - lo, r - l
  y0 = ((p[3] * x + p[2] * h) * x + p[1] * h * h) * x + p[0] * h**3
  y1 = ((3 * p[3] * x + 2 * p[2] * h) * x + p[1] * h * h) * d
  y2 = (3 * p[3] * x + p[2] * h) * d * d
  return (y0, y1, y2, p[3] * d**3), h**3, a * a


# Each slice's obligations 1-3 and each adjacent pair's obligation 4 are pure
# functions of the exact rationals that the binary64 inputs denote, so their
# proofs are cached on those inputs: re-certifying a slice or pair already
# proven (in refine, or a surface rebuilt from the same rows) costs a lookup.
# Float keys compare exactly; 0.0 == -0.0 denote the same rational. Only
# proofs are cached: a failed obligation raises and is never stored.


@lru_cache(maxsize=4096)
def _slice(grid, row):
  """Obligations 1-3 for one row. Returns its exact form for the pairs:
  level numerator and denominator, the shape denominator, the cell
  polynomials and the outward edge slopes (both scaled by that
  denominator)."""
  g, ticks, div, mat = basis_coefficients(grid)
  a, ad = row[0].as_integer_ratio()
  bd, b = _common(row[1:])
  den = bd * div
  n = len(grid) - 1
  values = [sum(map(mul, t, b)) for t in mat]
  level = F(a, ad)
  pieces = []
  for j in range(n):
    p = values[4 * j : 4 * j + 4]
    p[0] += den
    pieces.append(tuple(p))

    def at(t, j=j):
      return float(level * (ticks[j] + (ticks[j + 1] - ticks[j]) * t) / g)

    _require(
      _scan(_cubic(p), strict=True),
      "positivity",
      f"Positive variance on interval {j}:",
      at,
    )
    q = _density(p, ticks[j], ticks[j + 1] - ticks[j], g, den, a, ad)
    bern = [sum(map(mul, q, t)) for t in _weights(10)]
    _require(
      _scan(bern), "butterfly", f"Butterfly condition on interval {j}:", at
    )
  left, right = pieces[0], pieces[-1]
  slopes = []
  for side, v, dp, h, tick in [
    ("put", left[0], -left[1], ticks[1] - ticks[0], -ticks[0]),
    (
      "call",
      sum(right),
      right[1] + 2 * right[2] + 3 * right[3],
      ticks[-1] - ticks[-2],
      ticks[-1],
    ),
  ]:
    # Exact: the tail density is a quadratic along the ray. No bisection.
    if not _tail(v, dp, h, tick, g, den, a, ad):
      edge = float(level * (tick if side == "call" else -tick) / g)
      raise _Failure(
        Violation,
        "wing",
        f"Invalid affine {side} wing on slice {{i}} beyond k={edge:.6g}",
        edge,
      )
    slopes.append(dp)
  return a, ad, den, tuple(pieces), tuple(slopes)


def _aligned(grid, before, after):
  """Two rows already proven by _slice, over common denominators.

  Returns (ad, den, g, old, new): k = K / (ad g) for integer K, the level
  numerators over ad and the cell polynomials over den. old and new are
  (knots, pieces, level numerator, outward slopes) of each row."""
  g, ticks, _, _ = basis_coefficients(grid)
  one, two = _slice(grid, before), _slice(grid, after)
  # Bring both rows to common denominators. All of them are powers of two
  # (times the basis divisor), so the larger one is a multiple of each.
  ad, den = max(one[1], two[1]), max(one[2], two[2])

  def common(a, d, e, pieces, slopes):
    a, m = a * (ad // d), den // e
    knots = [a * z for z in ticks]
    pieces = [[x * m for x in p] for p in pieces]
    # The grid factors g/h of each side are common to both rows and cancel.
    return knots, pieces, a, [a * m * s for s in slopes]

  return ad, den, g, common(*one), common(*two)


@lru_cache(maxsize=4096)
def _pair(grid, before, after):
  """Obligation 4 for two adjacent rows, both already proven by _slice."""
  ad, _, g, one, two = _aligned(grid, before, after)
  old, pp, aa, oldslopes = one
  knots, pieces, a, slopes = two
  if any(v < u for u, v in zip(oldslopes, slopes)):
    raise _Failure(
      Violation,
      "tail order",
      "Unordered tail slopes at pair {prev}, {i}",
      float("-inf") if slopes[0] < oldslopes[0] else float("inf"),
    )
  union = sorted(set(old + knots))
  for l, r in pairwise(union):
    u, du, au = _segment(old, pp, aa, l, r)
    v, dv, av = _segment(knots, pieces, a, l, r)
    su, sv = av * du, au * dv
    diff = [su * y - sv * x for x, y in zip(u, v)]

    def at(t, l=l, r=r):
      return float((l + (r - l) * t) / (ad * g))

    _require(
      _scan(_cubic(diff)),
      "calendar",
      "Calendar condition at pair {prev}, {i}:",
      at,
    )
  return True


# Obligation 5: the density between two adjacent slices when total variance
# is linear in time at fixed k, w(k, u) = (1 - u) w_i(k) + u w_{i+1}(k) for
# u in [0, 1]. Polynomials in (s, u) on the unit square are kept in the
# tensor basis (1 - s)^(n - i) s^i (1 - u)^(m - j) u^j, as rows q[j][i]. A
# coefficient there is C(n, i) C(m, j) times the Bernstein ordinate, so it
# has the same sign; products are plain convolutions, and sums need equal
# degrees, raised by multiplying with (1 - s) + s or (1 - u) + u.


def _hom(c):
  """Coefficients in (1 - s)^(n - k) s^k of the power series c, degree n."""
  n = len(c) - 1
  return [
    sum(c[i] * comb(n - i, k - i) for i in range(k + 1)) for k in range(n + 1)
  ]


def _add(a, b):
  return [x + y for x, y in zip_longest(a, b, fillvalue=0)]


def _mul2(a, b):
  out = [[0] * (len(a[0]) + len(b[0]) - 1) for _ in range(len(a) + len(b) - 1)]
  for j, x in enumerate(a):
    for jj, y in enumerate(b):
      o = out[j + jj]
      for i, v in enumerate(_mul(x, y)):
        o[i] += v
  return out


def _comb2(a, p, b, q):
  """a p + b q for polynomials of equal degrees."""
  return [[a * x + b * y for x, y in zip(r, t)] for r, t in zip(p, q)]


def _raise(q, ds, du):
  """The same polynomial in degrees raised by ds in s and du in u."""
  for _ in range(ds):
    q = [[x + y for x, y in zip([0, *r], [*r, 0])] for r in q]
  for _ in range(du):
    q = [_add(x, y) for x, y in zip([[0] * len(q[0]), *q], [*q, []])]
  return q


def _ordinates(q):
  """Bernstein ordinates b[i][j] from rows q[j][i], all scaled by the same
  positive integer."""
  m, n = len(q) - 1, len(q[0]) - 1
  cs, cu = (
    lcm(*(comb(n, i) for i in range(n + 1))),
    lcm(*(comb(m, j) for j in range(m + 1))),
  )
  return [
    [q[j][i] * (cs // comb(n, i)) * (cu // comb(m, j)) for j in range(m + 1)]
    for i in range(n + 1)
  ]


def _nonnegative(q):
  """_scan2 on rows q[j][i], skipped when no coefficient is negative."""
  if min(min(r) for r in q) >= 0:
    return True, None, None
  return _scan2(_ordinates(q))


def _halves(b):
  # De Casteljau at 1/2; both halves are multiplied by 2^(len(b) - 1).
  left, right = [], []
  while b:
    left.append(b[0] << (len(b) - 1))
    right.append(b[-1] << (len(b) - 1))
    b = [x + y for x, y in pairwise(b)]
  return left, right[::-1]


def _scan2(b, depth=9, budget=4096):
  """Tensor Bernstein ordinates b[i][j] on [0, 1]^2. Returns (status, s, u).

  The corner ordinates are polynomial values, so a negative one is an exact
  witness. A box with a negative ordinate is halved along s when that
  ordinate is interior in s and on an edge in u, along u in the opposite
  case, and otherwise along the direction halved less often; at most
  `depth` times along each direction and `budget` boxes in all. A
  negative ordinate on an edge in both directions is a corner. No
  rounding: True proves the polynomial nonnegative on the square."""
  n, m = len(b) - 1, len(b[0]) - 1
  stack = [(b, 0, 0, 0, 0)]  # ordinates, corner (s, u) * 2^depth, splits
  unresolved = None
  one = 1 << depth
  while stack:
    b, s, u, ds, du = stack.pop()
    budget -= 1
    low, i, j = min((x, i, j) for i, r in enumerate(b) for j, x in enumerate(r))
    if low >= 0:
      continue
    ws, wu = one >> ds, one >> du
    for i0, j0 in ((0, 0), (0, m), (n, 0), (n, m)):
      if b[i0][j0] < 0:
        return False, F(s + ws * (i0 // n), one), F(u + wu * (j0 // m), one)
    inner_s, inner_u = 0 < i < n, 0 < j < m
    along_s = inner_s and (not inner_u or ds <= du)
    if (ds if along_s else du) == depth or budget <= 0:
      unresolved = unresolved or (
        F(2 * s + ws, 2 * one),
        F(2 * u + wu, 2 * one),
      )
      continue
    if along_s:
      halves = zip(*map(_halves, zip(*b)))
      for c, child in zip((ws >> 1, 0), list(halves)[::-1]):
        stack.append(([list(r) for r in zip(*child)], s + c, u, ds + 1, du))
    else:
      halves = list(zip(*map(_halves, b)))
      for c, child in zip((wu >> 1, 0), halves[::-1]):
        stack.append((list(child), s, u + c, ds, du + 1))
  if unresolved is None:
    return True, None, None
  return None, *unresolved


def _between(l, r, scale, d, one, two):
  """Q = 16 w^2 g on the cell K in [l, r] of the merged partition, k = K /
  scale, for w = (1 - u) w_i + u w_{i+1}, as rows q[j][i] in the tensor
  basis above, with s the cell coordinate in [0, 1], times a positive
  constant.

  one and two are _segment's (y, h, a2) for each row: its variance on the
  cell is a2 y(s) / (h d). Over the common denominator D = h_i h_{i+1} d,
  w = W / D with W = (1 - u) P + u R, a cubic in s and linear in u. Then
  w' = W_s scale / (L D) and w'' = W_ss scale^2 / (L^2 D) with L = r - l,
  and with G = 2 L W - (l + L s) W_s,
  16 w^2 g L^2 D^4 = 4 D^2 G^2 + scale^2 W (8 D W W_ss - W_s^2 (4 D + W)),
  of degree 10 in s and 4 in u."""
  (p, dp, ap), (q, dq, aq) = one, two
  P = [ap * dq * x for x in p]
  R = [aq * dp * x for x in q]
  D = dp * dq * d
  # Remove common factors: the right side is homogeneous of degree 4 in
  # (W, D) and of degree 2 in (l, L, scale).
  c = gcd(D, *P, *R)
  P, R, D = [x // c for x in P], [x // c for x in R], D // c
  L = r - l
  c = gcd(l, L, scale)
  l, L, scale = l // c, L // c, scale // c

  def parts(x):  # W, G, W_s and W_ss of one row, in the basis above
    return (
      _hom(x),
      _hom(
        [
          2 * L * x[0] - l * x[1],
          L * x[1] - 2 * l * x[2],
          -3 * l * x[3],
          -L * x[3],
        ]
      ),
      _hom([x[1], 2 * x[2], 3 * x[3]]),
      _hom([2 * x[2], 6 * x[3]]),
    )

  # Linear in u, so the rows of each are its values at u = 0 and u = 1.
  W, G, H, S = map(list, zip(parts(P), parts(R)))
  # X = 8 D W W_ss - W_s^2 (4 D + W), degrees (7, 3); Q = 4 D^2 G^2 +
  # scale^2 W X, degrees (10, 4).
  near = [[4 * D * c + x for c, x in zip((1, 3, 3, 1), r)] for r in W]
  X = _comb2(8 * D, _raise(_mul2(W, S), 3, 1), -1, _mul2(_mul2(H, H), near))
  return _comb2(
    4 * D * D, _raise(_mul2(G, G), 4, 2), scale * scale, _mul2(W, X)
  )


def _beyond(edge, scale, d, one, two):
  """Q = 16 w^2 g along an affine wing, beyond the outermost breakpoint of
  the merged partition, for w = (1 - u) w_i + u w_{i+1}.

  one and two are (value, outward slope per unit of K, h, a2) of each row
  at the breakpoint, scaled as in _between, and reflected for the put wing
  (k -> -k leaves g unchanged), so that K = edge + s with s >= 0. Over the
  common denominator D, W = P0 + P1 s with P0 and P1 linear in u, and
  W_ss = 0, so _between's identity with L = 1 and sigma = P1 s reads
    Q = 4 D^2 (E + sigma)^2 - scale^2 P1^2 (P0 + sigma) (4 D + P0 + sigma)
  with E = 2 P0 - edge P1: a quadratic c2 sigma^2 + c1 sigma + c0 whose
  coefficients are polynomials in u of degrees 2, 3 and 4. Returns
  (c0, c1, c2) and P1.

  Both rows passed obligation 3, so their outward slopes in k lie in
  [0, 2), and so do their convex combinations: P1 >= 0 and
  c2 = 4 D^2 - scale^2 P1^2 > 0 for every u. P1 is linear in u, so it
  is either 0 for all u, where Q = 4 D^2 (E + sigma)^2 >= 0 anyway, or
  positive except at one end of [0, 1] at most. Where P1 > 0, sigma
  covers [0, inf) as s does, so by continuity in u, Q >= 0 for all s >= 0
  and u in [0, 1] if and only if c2 sigma^2 + c1 sigma + c0 >= 0 for all
  sigma >= 0 and u in [0, 1]. With sigma = x / (1 - x), x in [0, 1), that
  quadratic times (1 - x)^2 has the Bernstein ordinates (c0, c1 / 2, c2)
  in x: the whole ray, with no truncation, maps to the unit square."""
  (v0, m0, d0, a0), (v1, m1, d1, a1) = one, two
  P0 = [a0 * d1 * v0, a1 * d0 * v1 - a0 * d1 * v0]
  P1 = [a0 * d1 * m0, a1 * d0 * m1 - a0 * d1 * m0]
  D = d0 * d1 * d
  c = gcd(D, *P0, *P1)
  P0, P1, D = [x // c for x in P0], [x // c for x in P1], D // c
  E = [2 * x - edge * y for x, y in zip(P0, P1)]
  S = [scale * scale * x for x in _mul(P1, P1)]
  near = [4 * D + P0[0], P0[1]]
  c0 = _add(
    [4 * D * D * x for x in _mul(E, E)], [-x for x in _mul(_mul(S, P0), near)]
  )
  c1 = _add(
    [8 * D * D * x for x in E],
    [-x for x in _mul(S, [4 * D + 2 * P0[0], 2 * P0[1]])],
  )
  c2 = _add([4 * D * D], [-x for x in S])
  return (c0, c1, c2), P1


def _interpolation(scan, text, at):
  status, s, u = scan
  if status is True:
    return
  kind = Violation if status is False else Inconclusive
  word = "violated" if status is False else "unresolved"
  k = at(s, u)
  raise _Failure(
    kind,
    "interpolation",
    f"{text} {word} between slices {{prev}} and {{i}} near k={k:.6g}, "
    f"u={float(u):.6g}",
    k,
  )


@lru_cache(maxsize=4096)
def _gap(grid, before, after):
  """Obligation 5 for two adjacent rows proven by _slice and _pair: g >= 0
  for w = (1 - u) w_i + u w_{i+1}, for all k and all u in [0, 1]."""
  ad, den, g, (old, pp, aa, _), (new, pn, an, _) = _aligned(grid, before, after)
  scale, d = ad * g, ad * ad * den
  union = sorted(set(old + new))
  for l, r in pairwise(union):

    def at(s, u, l=l, r=r):
      return float((l + (r - l) * s) / scale)

    one, two = _segment(old, pp, aa, l, r), _segment(new, pn, an, l, r)
    q = _between(l, r, scale, d, one, two)
    _interpolation(_nonnegative(q), "Interpolated density", at)
  for sign, edge in ((-1, union[0]), (1, union[-1])):
    rows = []
    for knots, pieces, a in ((old, pp, aa), (new, pn, an)):
      (y0, y1, _, _), h, a2 = _segment(
        knots, pieces, a, *((edge - 1, edge) if sign < 0 else (edge, edge + 1))
      )
      # Value at the edge and outward slope per unit of K, reflected for
      # the put wing.
      rows.append((y0 + y1, -y1, h, a2) if sign < 0 else (y0, y1, h, a2))
    (c0, c1, c2), P1 = _beyond(sign * edge, scale, d, *rows)
    # (1 - x)^2 c0 + x (1 - x) c1 + x^2 c2, each c of degree 4 in u.
    q = list(
      map(list, zip(*(_hom(c + [0] * (5 - len(c))) for c in (c0, c1, c2))))
    )

    def at(x, u, edge=edge, sign=sign, P1=P1):
      m = P1[0] + P1[1] * u
      return float((edge + sign * x / (1 - x) / m if m else edge) / scale)

    _interpolation(_nonnegative(q), "Interpolated wing density", at)
  return True


def clear_cache():
  """Forget cached proofs, e.g. to time the certificate from scratch."""
  _slice.cache_clear()
  _pair.cache_clear()
  _gap.cache_clear()


def certify(grid, parameters):
  """Validate the exact natural spline for the specified binary64 numbers.

  Each row is [level, skew, curv, put1, call1, ...]. The left and right wings
  may have different lengths. The same grid applies to all maturities.
  Raises Violation on an exact counterexample, Inconclusive when a
  sufficient test is unresolved, and Rejected on invalid input. All three
  are Rejected. Caller supplies expiry order.
  """
  grid = validate_grid(grid)
  rows = tuple(tuple(map(float, r)) for r in parameters)
  if not rows or any(
    len(r) != len(grid) or r[0] <= 0 or not all(map(isfinite, r)) for r in rows
  ):
    raise Rejected("Invalid parameters or nonpositive level")
  for i, row in enumerate(rows):
    _located(i, _slice, grid, row)
    if i:
      _located(i, _pair, grid, rows[i - 1], row)
  return True


def certify_gaps(grid, parameters):
  """Obligation 5 for each pair of adjacent rows that certify accepts.

  Between rows i and i+1, total variance linear in time at fixed k keeps
  calendar order (obligation 4), positive variance and the wing bounds
  (convex combinations), but the density is not linear in w. Returns one
  entry per pair: None when g >= 0 is proven for every k and every time
  in between, else the Violation or Inconclusive that rejects it."""
  grid = validate_grid(grid)
  rows = tuple(tuple(map(float, r)) for r in parameters)
  out = []
  for i in range(1, len(rows)):
    try:
      _located(i, _gap, grid, rows[i - 1], rows[i])
    except Rejected as e:
      out.append(e)
    else:
      out.append(None)
  return tuple(out)
