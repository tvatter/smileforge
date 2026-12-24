"""Independent all-strike proof for the real spline given by binary64 inputs.

The spline is a slice w(k) = a^2 f(k/a) of a spline family (family.py): f
a C^1 piecewise cubic on the family's knots with tangent wings, read from
the family's exact cell coefficients. A bare knot grid means LSCW's
natural spline, family.Natural.

Integers in the inner loops are Python arbitrary-precision integers. The
small linear system for a new knot grid is solved once over the rationals.
Every obligation ends in one of three outcomes. A proof accepts it. An exact
witness, a point where the polynomial in question is negative, raises
Violation. Exhausting the subdivision budget without either raises
Inconclusive. Both are Rejected, and neither may publish a surface.

The obligations 1 to 4 are the conditions of static arbitrage on the slices.
Obligation 5, for two slices or more, is a bound that keeps every smile
between two of them free of arbitrage (surface.py; docs/certificate.md).
The slices themselves do not need it: where it fails, the outcome is
Inconclusive.
"""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import chain, pairwise
from math import comb, inf, isfinite, lcm
from operator import mul


class Rejected(ValueError):
  """A proof obligation failed. Attributes locate it: check names the
  obligation, slice the expiry (or the later one of a pair) and k a
  log-forward strike when one is known: a witness of a Violation or of a
  bound that the check "interpolation" needs, or the middle of the
  subinterval a test left unresolved. For a failure on a wing, k is instead
  the end knot where this wing starts, and for unordered tail slopes -inf or
  inf, the side. A strike beyond the binary64 range is also reported as -inf
  or inf."""

  def __init__(self, message, check="input", slice=None, k=None):
    super().__init__(message)
    self.check, self.slice, self.k = check, slice, k


class Violation(Rejected):
  """The exact spline violates the obligation: at the reported point, or
  for a wing, somewhere beyond the reported end knot."""


class Inconclusive(Rejected):
  """A sufficient test failed without a witness against the surface: it ran
  out of subdivisions, or the slices are beyond the bound under which the
  smiles between them are known to be free of arbitrage (the check
  "interpolation")."""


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


def _cubic(c):
  a, b, d, e = c
  return (3 * a, 3 * a + b, 3 * a + 2 * b + d, 3 * (a + b + d + e))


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


def _strike(k):
  # The binary64 nearest to a rational strike, for a report only: no
  # decision reads it. Beyond the binary64 range it is -inf or inf.
  try:
    return float(k)
  except OverflowError:
    return inf if k > 0 else -inf


def _require(scan, check, message, at, witness=Violation):
  # witness: what an exact counterexample to this condition raises.
  status, t = scan
  if status is True:
    return
  kind = witness if status is False else Inconclusive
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


def _u(p, left, d):
  # z=(left+d*t)/g, f=p(t)/den.
  # Return coefficients of 2f - z f' times d den > 0.
  b, c, e = p[1], 2 * p[2], 3 * p[3]
  return [2 * d * p[0] - left * b, d * b - left * c, -left * e, -d * p[3]]


def _density(p, left, d, g, den, a, ad):
  # z=(left+d*t)/g, f=p(t)/den, level=a/ad.
  # Return coefficients of Q times d^2 den^4 ad^2 > 0.
  b, c, e = p[1], 2 * p[2], 3 * p[3]
  u = _u(p, left, d)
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
  # C is Q at the end knot from the wing side. It equals the end cell's Q
  # there only when f'' vanishes at the end knot (natural splines); a
  # clamped spline can have Q(0) < 0 on the wing with Q >= 0 on the cell.
  C = 4 * (u * den * ad) ** 2 - (4 * v * den * ad**2 + (a * v) ** 2) * m * m
  if C < 0:
    return False
  B = 8 * u * h * (den * ad) ** 2 - (4 * den * ad**2 + 2 * a * a * v) * m * m
  if B >= 0:
    return True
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


@dataclass(frozen=True, eq=False, slots=True)
class _Spline:
  """A family's exact coefficients, once checked (_checked). It is equal to
  itself only, and _exact returns the same one for the same coefficients: a
  cache keyed on it never confuses two splines, whatever the families' own
  equality says."""

  g: int
  ticks: tuple
  div: int
  rows: tuple
  constant: int


def _exact(family):
  """The _Spline of the family, from the coefficients that it gives."""
  g, ticks, div, rows = family.exact()
  rows = tuple(map(tuple, rows))
  size, c = family.size, family.constant
  try:
    knots = tuple(family.knots)
  except TypeError:
    knots = None
  # 1 == 1.0 == True, but only the first is an exact entry: the types are
  # a part of the key.
  kinds = frozenset(map(type, chain((g, div, size, c), ticks, *rows)))
  return _checked(g, tuple(ticks), div, rows, size, c, knots, kinds)


@lru_cache(maxsize=32)
def _checked(g, ticks, div, rows, size, c, knots, kinds):
  """The _Spline of these coefficients, once checked to describe a C^1
  piecewise cubic: integers, positive scales, increasing knots equal to
  family.knots, one row per cell coefficient with one entry per
  parameter, and value and slope continuous at the interior knots (a kink
  would put an atom in the density, which the cell and wing tests do not
  see)."""
  n = len(ticks) - 1
  if not (
    kinds == {int}
    and c in (0, 1)
    and g > 0
    and div > 0
    and n >= 1
    and all(l < r for l, r in pairwise(ticks))
    and len(rows) == 4 * n
    and all(len(r) == size for r in rows)
  ):
    raise Rejected("Invalid spline family")
  # The float evaluation (Surface, repair) reads family.knots: they must be
  # the knots proven here, exactly.
  try:
    same = all(
      F(*x.as_integer_ratio()) == F(t, g)
      for x, t in zip(knots, ticks, strict=True)
    )
  except (AttributeError, TypeError, ValueError, OverflowError):
    same = False  # not numbers, not finite, or not as many
  if not same:
    raise Rejected("Spline family knots differ from its exact knots")
  for j in range(1, n):
    h0, h1 = ticks[j] - ticks[j - 1], ticks[j + 1] - ticks[j]
    for r in range(size):
      p = [rows[4 * (j - 1) + e][r] for e in range(4)]
      q0, q1 = rows[4 * j][r], rows[4 * j + 1][r]
      if sum(p) != q0 or (p[1] + 2 * p[2] + 3 * p[3]) * h1 != q1 * h0:
        raise Rejected(f"Spline family not C1 at knot {j}")
  return _Spline(g, ticks, div, rows, c)


def _ends(ticks, pieces):
  """Per side, at its end knot: f=v/den, its outward slope dp/(h*den) in
  ticks, the width h of its cell and its outward coordinate, in ticks."""
  left, right = pieces[0], pieces[-1]
  end = right[1] + 2 * right[2] + 3 * right[3]
  return (
    ("put", left[0], -left[1], ticks[1] - ticks[0], -ticks[0]),
    ("call", sum(right), end, ticks[-1] - ticks[-2], ticks[-1]),
  )


# Each slice's obligations 1-3, each adjacent pair's obligation 4 and each
# slice's part of obligation 5 are pure functions of the family's exact
# coefficients (its _Spline) and of the exact rationals that the binary64
# inputs denote, so their proofs are cached on those: re-certifying a slice
# or pair already proven (in a surface rebuilt from the same rows) costs a
# lookup. Float keys compare exactly; 0.0 == -0.0 denote the same rational.
# Only proofs are cached: a failed obligation raises and is never stored.


@lru_cache(maxsize=4096)
def _slice(spline, row):
  """Obligations 1-3 for one row. Returns its exact form for the pairs:
  level numerator and denominator, the shape denominator, the cell
  polynomials and the outward edge slopes (both scaled by that
  denominator)."""
  g, ticks, div = spline.g, spline.ticks, spline.div
  a, ad = row[0].as_integer_ratio()
  bd, b = _common(row[1:])
  den = bd * div
  n = len(ticks) - 1
  values = [sum(map(mul, t, b)) for t in spline.rows]
  level = F(a, ad)
  pieces = []
  for j in range(n):
    p = values[4 * j : 4 * j + 4]
    p[0] += spline.constant * den
    pieces.append(tuple(p))

    def at(t, j=j):
      return _strike(level * (ticks[j] + (ticks[j + 1] - ticks[j]) * t) / g)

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
  slopes = []
  for side, v, dp, h, tick in _ends(ticks, pieces):
    # Exact: the tail density is a quadratic along the ray. No bisection.
    if not _tail(v, dp, h, tick, g, den, a, ad):
      edge = _strike(level * (tick if side == "call" else -tick) / g)
      raise _Failure(
        Violation,
        "wing",
        f"Invalid affine {side} wing on slice {{i}} beyond k={edge:.6g}",
        edge,
      )
    slopes.append(dp)
  return a, ad, den, tuple(pieces), tuple(slopes)


@lru_cache(maxsize=4096)
def _pair(spline, before, after):
  """Obligation 4 for two adjacent rows, both already proven by _slice."""
  g, ticks = spline.g, spline.ticks
  one, two = _slice(spline, before), _slice(spline, after)
  # Bring both rows to common denominators. All of them are powers of two
  # (times the basis divisor), so the larger one is a multiple of each.
  ad, den = max(one[1], two[1]), max(one[2], two[2])

  def common(a, d, e, pieces, slopes):
    a, m = a * (ad // d), den // e
    knots = [a * z for z in ticks]
    pieces = [[x * m for x in p] for p in pieces]
    # The knot factors g/h of each side are common to both rows and cancel.
    return knots, pieces, a, [a * m * s for s in slopes]

  old, pp, aa, oldslopes = common(*one)
  knots, pieces, a, slopes = common(*two)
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
      return _strike((l + (r - l) * t) / (ad * g))

    _require(
      _scan(_cubic(diff)),
      "calendar",
      "Calendar condition at pair {prev}, {i}:",
      at,
    )
  return True


@lru_cache(maxsize=4096)
def _bounded(spline, row):
  """Obligation 5 on the cells of a row already proven by _slice:
  w - k w'/2 <= 24. Returns what _between needs of the put and the call
  wing, on which w = alpha + beta |k| (beta >= 0): the square of the ray
  |k|/V where it starts, with the sign of the ray, and unless beta = 0 the
  square, with its sign, of the ray where the bound stops, 4 alpha/beta^2
  and beta."""
  g, ticks = spline.g, spline.ticks
  a, ad, den, pieces, _ = _slice(spline, row)
  for j, p in enumerate(pieces):
    d = ticks[j + 1] - ticks[j]
    room = [-a * a * x for x in _u(p, ticks[j], d)]
    room[0] += 48 * d * den * ad * ad

    def at(t, j=j, d=d):
      return _strike(F(a, ad) * (ticks[j] + d * t) / g)

    _require(
      _scan(_cubic(room)),
      "interpolation",
      f"Bound w - k w'/2 <= 24 on interval {j}:",
      at,
      Inconclusive,
    )
  wings = []
  for _, v, dp, h, tick in _ends(ticks, pieces):
    wing = [F(tick * abs(tick) * den, g * g * v)]
    if dp:
      # alpha = A/B, and the bound stops at |k| = (48 - 2 alpha)/beta. At
      # the end knot it holds and w > 0: alpha < 48, even if the wing
      # starts on the other side of the money, where |k| counts as negative.
      A, B, slope = a * a * (v * h - dp * tick), ad * ad * den * h, g * dp
      n = 48 * B - 2 * A
      wing += [
        F(h * den * n * abs(n), (48 * B - A) * (a * slope) ** 2),
        F(4 * den * h * (v * h - dp * tick), slope * slope),
        F(a * slope, ad * h * den),
      ]
    wings.append(wing)
  return wings


def _between(spline, rows):
  """Obligation 5 for rows already proven by _slice: on every ray, two
  adjacent slices either both meet the bound of _bounded or are both on wings
  straight and far enough for the averages of volatility along rays
  (docs/certificate.md)."""
  slices = [_located(i, _bounded, spline, r) for i, r in enumerate(rows)]
  for side, wings in zip(("put", "call"), zip(*slices)):
    if _late(wings) is None:
      continue  # for all slices at once, so for every two of them
    for i, pair in enumerate(pairwise(wings)):
      late = _late(pair)
      if late is not None:
        edge = spline.ticks[-1 if side == "call" else 0]
        k = _strike(F(rows[i + late][0]) * F(edge, spline.g))
        raise Inconclusive(
          "Bound for the smiles between expiries unresolved on the"
          f" {side} wing of slice {i + late} beyond k={k:.6g}",
          "interpolation",
          i + late,
          k,
        )


def _late(wings):
  """The index of the wing where the bound stops first, if the averages of
  these wings of _bounded are not proven free of arbitrage from there on."""
  sloped = [w[1:] for w in wings if len(w) > 1]
  if not sloped:
    return None  # flat wings: the bound of their end knots holds on them
  # Up to the ray of square y all slices meet the bound; from there on all
  # are straight. On a wing with c = 4 alpha/beta^2 and at rays of square y
  # or more, (V'/V)^2 <= 1/(y + c), where V' = dV/d(ray) <= beta or, if
  # c < 0, beta (1 + sqrt(r))/2 with r = y/(y + c), and sqrt(r) is at most
  # (1 + r)/2. The averages are free of arbitrage if the largest of these
  # bounds over the slices have (V'/V)^2 <= 1 - V'^2/4. All of this is
  # weaker for fewer slices.
  y = min(stop for stop, _, _ in sloped)
  s = y + min(c for _, c, _ in sloped)
  if 0 < y >= max(w[0] for w in wings) and s > 0:
    m = max(b * max(1, (3 + y / (y + c)) / 4) for _, c, b in sloped)
    if s * (4 - m * m) >= 4:
      return None
  return next(i for i, w in enumerate(wings) if y in w[1:2])


def clear_cache():
  """Forget cached proofs, e.g. to time the certificate from scratch."""
  _slice.cache_clear()
  _pair.cache_clear()
  _bounded.cache_clear()


def certify(family, parameters):
  """Validate the exact spline slices for the specified binary64 numbers.

  family is a spline family (family.py) or a knot grid, which means LSCW's
  natural spline (family.Natural): rows [level, skew, curv, put1, call1,
  ...], with left and right wings of possibly different lengths. Each row
  is [level, beta_1, ..., beta_size], the level positive. The same family
  applies to all maturities. Raises Violation on an exact counterexample,
  Inconclusive when a sufficient test is unresolved or, with two rows or
  more, when the bound for the smiles between them fails, and Rejected on
  invalid input. All three are Rejected. Caller supplies expiry order.
  """
  # family.py builds on this module, so it is imported on first use.
  from .family import family_of

  family = family_of(family)
  spline = _exact(family)
  rows = tuple(tuple(map(float, r)) for r in parameters)
  if not rows or any(
    len(r) != 1 + family.size or r[0] <= 0 or not all(map(isfinite, r))
    for r in rows
  ):
    raise Rejected("Invalid parameters or nonpositive level")
  for i, row in enumerate(rows):
    _located(i, _slice, spline, row)
    if i:
      _located(i, _pair, spline, rows[i - 1], row)
  if len(rows) > 1:
    _between(spline, rows)
  return True
