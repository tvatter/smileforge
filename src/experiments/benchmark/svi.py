"""Raw SVI smiles without static arbitrage, one expiry at a time.

A raw SVI smile (Gatheral and Jacquier 2014, equation (3.1)) has the total
variance w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)). `fit_svi`
takes two steps.

1. Each expiry on its own: the five parameters that are closest to its quotes
   among those without butterfly arbitrage. They minimize the mean of
   ((w - mid) / h)^2, where h is half the spread of the quote in total variance,
   the weights of CVI (smileforge.cvi). There is no other penalty.
2. Only where two consecutive smiles cross at some strike: the smallest change
   of the smiles that puts them in order at every strike. Its size is the same
   sum with the smiles of step 1 in place of the mid quotes. A smile that need
   not change stays as it is.

The published methods behind it:

- the start of step 1 is the two-step method of De Marco and Martini (Zeliade
  white paper ZWP-0005, 2009): for given m and sigma the variance is linear in
  three parameters, whose best values are explicit. Here a grid of m and sigma
  takes the place of their simplex search, and of its smiles only those without
  butterfly arbitrage count;
- the conditions on the density hold on a grid of strikes, as constraints of a
  sequential quadratic program, as in Ferhati (2020), of whose method we know
  the abstract and the description of Martini and Mingone (2022);
- step 2 is in the place of the penalty for crossings in the recipe of Gatheral
  and Jacquier (2014, Section 5.2), which refits one expiry after the other.
  There the errors of the first smiles add up in the later ones, and here all
  smiles that cross change together.

`certify` does not trust the program. With k - m = sigma (t - 1/t) / 2 the
variance of a smile is a rational function of t > 0, and so is Durrleman's
function g. Hence each condition says that a polynomial in t, or one of two,
is not negative at any t > 0, and `everywhere` decides this in integers, for
the binary64 parameters of the smiles as they are. A surface that fails is an
error, smileforge.Rejected, which is a ValueError.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from functools import cached_property
from itertools import pairwise, zip_longest
from math import comb, inf, lcm
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from smileforge.build import _central
from smileforge.cvi import LEE, _clarabel, _quotes
from smileforge.exact import Inconclusive, Rejected, Violation

from .rules import BOUND, average

# The parameters of an expiry in the program are x = (c, u, v, m, log s), in
# units of its total volatility A at the money: with z = k / A, y = z - m and
# r = sqrt(y^2 + s^2) the variance is A^2 f(z), f = c + (u (r + y) +
# v (r - y)) / 2. So u and v are the slopes of the wings over A.
#
# The conditions hold at these z, and at others that the program adds where
# they fail in between. Their margins are g >= G_MIN, f >= F_MIN, and a variance
# of the next expiry that is higher by a share of O_MIN.
GRID = 0.25 * np.sinh(np.linspace(-1, 1, 321) * np.arcsinh(4e4))
GRID = np.r_[-1e8, GRID, 1e8]  # where only the slopes of the wings count
G_MIN, O_MIN, F_MIN = 2e-3, 3e-4, 1e-3
DONE = 0.7  # the share of a margin that the solution may use up
FLAT = 1e-5  # a slope u or v below it is 0
NARROW = 0.05  # the least s: strikes are not closer than that
# The weight of a violated condition, relative to 1 + the start's objective.
PENALTY = 100
STEPS, TOL = 60, 5e-3  # stop where a step promises less than TOL of the rest
DEPTH = 60  # the most bisections in `everywhere`
FAR = 100.0  # |k| of the end knots, at most


class SVI:
  """A raw SVI smile with the interface of rules.Smile, V = sqrt(w).

  `family.knots` are strikes in units of V(0), on which the checks of rules.py
  build their grids. Beyond the end knots k w' >= 0 and 2 g >= w'' >= 0, the
  condition of the paper's theorem on wings, and V^2 - k V V' increases with
  |k|, up to the precision of a dense grid."""

  def __init__(self, a, b, rho, m, sigma, quoted=None, time=None):
    self.raw = tuple(float(x) for x in (a, b, rho, m, sigma))
    self.time = time
    self.a = self.atm = float(self(np.zeros(1))[0][0])
    ends = self.a * self.family.knots[[0, -1]]
    self.quoted = ends if quoted is None else np.asarray(quoted, float)

  def variance(self, k):
    """w and its first two derivatives in k."""
    a, b, rho, m, sigma = self.raw
    y = np.asarray(k, float) - m
    r = np.hypot(y, sigma)
    w2 = b * sigma * sigma / r**3
    return a + b * (rho * y + r), b * (rho + y / r), w2

  def __call__(self, k, second=False):
    """V and its slope in k, and its second derivative if asked."""
    w, w1, w2 = self.variance(k)
    v = np.sqrt(w)
    p = w1 / (2 * v)
    return (v, p, (w2 / 2 - p * p) / v) if second else (v, p)

  def jet(self, k):
    return self(k, True)

  def g(self, k):
    """Durrleman's function, which has the sign of the density."""
    w, w1, w2 = self.variance(k)
    return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2

  def covers(self, k, v):
    """Whether the strikes k and the rays k / v lie between the quotes."""
    y, ends = k / v, self.quoted / self(self.quoted)[0]
    strikes = (self.quoted[0] <= k) & (k <= self.quoted[1])
    return strikes & (ends[0] <= y) & (y <= ends[1])

  @cached_property
  def family(self):
    *_, m, sigma = self.raw
    s = np.arcsinh((np.array([-FAR, FAR]) - m) / sigma)
    s = np.linspace(*s, 4001)
    k = m + sigma * np.sinh(s)
    _, w1, w2 = self.variance(k)
    out = np.sign(k)
    wing = (k * w1 >= 0) & (2 * self.g(k) >= w2)
    wing &= out * (w1 - k * w2) >= 0
    # The outermost strikes at which one of the three fails.
    fails = np.flatnonzero(~wing)
    first, last = (fails[0], fails[-1]) if len(fails) else (2000, 2000)
    s = np.linspace(s[max(first - 1, 0)], s[min(last + 1, 4000)], 25)
    knots = np.union1d(m + sigma * np.sinh(s), [0.0, m])
    return SimpleNamespace(knots=knots / self.a)


# Exact conditions. A polynomial is the list of its coefficients, lowest first.


def _sum(*ps):
  return [sum(c) for c in zip_longest(*ps, fillvalue=0)]


def _times(*ps):
  out = [Q(1)]
  for p in ps:
    new = [Q(0)] * (len(out) + len(p) - 1)
    for i, x in enumerate(out):
      for j, y in enumerate(p):
        new[i + j] += x * y
    out = new
  return out


def _ordinates(p):
  """The polynomial p(t), t > 0, in the Bernstein basis of s = t / (1 + t) in
  (0, 1), times (1 - s)^n and a positive number that makes them integers."""
  n = len(p) - 1
  b = [Q(c) / comb(n, i) for i, c in enumerate(p)]
  scale = lcm(*(x.denominator for x in b))
  return [int(x * scale) for x in b]


def everywhere(*ps):
  """Whether at every t > 0 at least one of the polynomials ps is >= 0.

  Returns (True, None), (False, t) with a t at which all are negative, 0 or
  inf for one that is as small or as large as one likes, or (None, t) if
  DEPTH bisections around t do not tell. On an interval a polynomial lies
  between its Bernstein ordinates there, and the first and the last of them
  are its values at the ends. No rounding."""
  todo: list = [([_ordinates(p) for p in ps], Q(0), Q(1), DEPTH)]
  while todo:
    bs, lo, hi, depth = todo.pop()
    if any(min(b) >= 0 for b in bs):
      continue
    for end, s in ((0, lo), (-1, hi)):
      if all(b[end] < 0 for b in bs):
        return False, s / (1 - s) if s < 1 else inf
    mid = (lo + hi) / 2
    if not depth:
      return None, mid / (1 - mid)
    left, right = zip(*map(_halves, bs))
    todo += (right, mid, hi, depth - 1), (left, lo, mid, depth - 1)
  return True, None


def _halves(b):
  """The ordinates on the two halves of the interval, times 2^n."""
  left, right = [], []
  while b:
    left.append(b[0] << (len(b) - 1))
    right.append(b[-1] << (len(b) - 1))
    b = [x + y for x, y in pairwise(b)]
  return left, right[::-1]


class _Terms:
  """With k - m = sigma (t - 1/t) / 2 and q = 1 + t^2, the polynomials
  W = t w, K = t k and D = q w' in t. Then w'' = 8 b t^3 / (sigma q^3)."""

  def __init__(self, smile):
    a, b, rho, m, sigma = (Q(x) for x in smile.raw)
    self.bend = [0, 0, 0, 64 * b / sigma]
    self.q, self.t = [1, 0, 1], [0, 1]
    self.W = [b * sigma * (1 - rho) / 2, a, b * sigma * (1 + rho) / 2]
    self.K = [-sigma / 2, m, sigma / 2]
    self.D = [-b * (1 - rho), 0, b * (1 + rho)]
    self.KD = _times(self.K, self.D)  # t q k w'
    # 2 t q (w - k w' / 2), which is 2 t q (V^2 - k V V').
    self.tangent = _sum(_times([2], self.q, self.W), _times([-1], self.KD))

  @cached_property
  def wing(self):
    """16 t^2 q^2 w^2 (g - w'' / 2)."""
    W = self.W
    steep = _times(self.D, self.D, _sum(_times([0, 4], W), _times(W, W)))
    square = _times([4], self.tangent, self.tangent)
    return _sum(square, _times([-1], steep))

  @cached_property
  def density(self):
    """16 t^2 q^3 w^2 g."""
    bend = _times(self.bend, self.W, self.W)
    return _sum(_times(self.q, self.wing), bend)


def _strike(smile, t):
  """The strike of t, for a report only."""
  *_, m, sigma = smile.raw
  if t in (0, inf):
    return inf if t else -inf
  return float(m + sigma * (t - 1 / t) / 2)


def _require(found, check, what, i, smile):
  holds, t = found
  if holds:
    return
  kind, word = (
    (Inconclusive, "unresolved") if holds is None else (Violation, "violated")
  )
  k = _strike(smile, t)
  raise kind(f"{what} {word} on smile {i} near k={k:.6g}", check, i, k)


def _butterfly(i, smile):
  """No butterfly arbitrage at any strike: w > 0 and g >= 0, and slopes of the
  wings below 2, so that calls lose their value at large strikes."""
  a, b, rho, _, sigma = (Q(x) for x in smile.raw)
  if not (sigma > 0 and b >= 0 and abs(rho) <= 1):
    raise Violation(f"No raw SVI smile: {smile.raw}", "input", i)
  if b * (1 + abs(rho)) >= 2:
    raise Violation(f"A slope of smile {i} is not below 2", "wing", i)
  # The least variance is a + b sigma sqrt(1 - rho^2).
  if a <= 0 and a * a >= (b * sigma) ** 2 * (1 - rho * rho):
    raise Violation(f"The variance of smile {i} is not positive", "positive", i)
  found = everywhere(_Terms(smile).density)
  _require(found, "density", "A nonnegative density is", i, smile)


def _ordered(i, lo, hi):
  """w of hi >= w of lo at every strike. In the t of lo, w_hi - w_lo is
  b_hi sqrt((k - m_hi)^2 + sigma_hi^2) - h / t with a polynomial h. So it is
  not negative where h <= 0 or where the square of the first term is at least
  that of the second."""
  T = _Terms(lo)
  a, b, rho, m, sigma = (Q(x) for x in hi.raw)
  y = _sum(T.K, [0, -m])  # t (k - m_hi)
  h = _sum(T.W, [0, -a], _times([-b * rho], y))
  square = _sum(_times(y, y), [0, 0, sigma**2])
  rest = _sum(_times([b * b], square), _times([-1], h, h))
  found = everywhere(rest, _times([-1], h))
  _require(found, "order", "The order in time is", i, lo)


def certify(smiles, ordered=True):
  """Raises smileforge.Rejected unless every smile is free of butterfly
  arbitrage and, if `ordered`, no variance is below that of the smile before,
  both at every strike and for the binary64 parameters as they are."""
  for i, smile in enumerate(smiles):
    _butterfly(i, smile)
  if ordered:
    for i, (lo, hi) in enumerate(pairwise(smiles), 1):
      _ordered(i, lo, hi)


def conditions(smile):
  """The paper's conditions on one smile, each decided at every strike like
  those of `certify`:

  - `volatility`, for averages of V: V^2 - k V V' <= 24, or k w' >= 0 and
    2 g >= w'' >= 0 (rules.conditions says up to which ray a smile and its
    neighbor need the first of the two);
  - `variance`, for averages of V^2: -k w' <= A(w), where
    A(w) = 48 - 4 w + 4 sqrt(w^2 - 12 w + 144);
  - `simple`, the bound -k w' <= 24, which implies the one before."""
  T = _Terms(smile)
  tq = _times(T.t, T.q)
  near = _sum(_times([2 * int(BOUND)], tq), _times([-1], T.tangent))
  # -k w' - 48 + 4 w is over / (t q), and its square is at most
  # 16 (w^2 - 12 w + 144) where it is positive.
  over = _sum(_times([-1], T.KD), _times([4], T.q, T.W), _times([-48], tq))
  root = _sum(_times(T.W, T.W), _times([0, -12], T.W), [0, 0, 144])
  square = _times([16], T.q, T.q, root)
  below = _sum(square, _times([-1], over, over))
  return dict(
    volatility=bool(everywhere(near, T.wing)[0] and everywhere(near, T.KD)[0]),
    variance=bool(everywhere(_times([-1], over), below)[0]),
    simple=bool(everywhere(_sum(T.KD, _times([24], tq)))[0]),
  )


@dataclass(frozen=True)
class Surface:
  """Certified raw SVI smiles, in the order of time."""

  slices: tuple

  @property
  def times(self):
    return tuple(s.time for s in self.slices)

  @property
  def parameters(self):
    return tuple(s.raw for s in self.slices)

  def smiles(self, ends):
    """The smiles with their first and last quoted strikes `ends`."""
    return [SVI(*s.raw, q, s.time) for s, q in zip(self.slices, ends)]

  def otm(self, t, k):
    """Out-of-the-money prices at a time t between the first and the last, for
    the rule `library` of rules_run.py: V averaged along rays, its square at
    the money a power of time."""
    times = np.array(self.times)
    i = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
    lo, hi = self.slices[i - 1 : i + 1]
    s = np.log(t / lo.time) / np.log(hi.time / lo.time)
    return average(lo, hi, s, lo.atm ** (2 - 2 * s) * hi.atm ** (2 * s), k)


@dataclass(frozen=True)
class Result:
  surface: Surface
  steps: int  # quadratic programs
  repairs: int = 0  # expiries that changed because smiles crossed
  alone: tuple = ()  # the smiles before that


# The program.


def _jet(x, z, slopes=False):
  """f and its first two derivatives in z, for parameters x (..., 5), and if
  asked the gradients of all three in x."""
  c, u, v, m, s = np.moveaxis(x, -1, 0)
  y, s2 = z - m, np.exp(2 * s)
  r = np.sqrt(y * y + s2)
  e, b, h = y / r, (u + v) / 2, s2 / r**3
  up, down = (r + y) / 2, (r - y) / 2
  f = c + u * up + v * down
  d1, d2 = (u * (1 + e) - v * (1 - e)) / 2, b * h
  if not slopes:
    return f, d1, d2
  F, D, C = np.empty((3, *f.shape, 5))
  F[..., 0], F[..., 1], F[..., 2] = 1, up, down
  F[..., 3], F[..., 4] = -d1, b * s2 / r
  D[..., 0], D[..., 1], D[..., 2] = 0, (1 + e) / 2, (e - 1) / 2
  D[..., 3], D[..., 4] = -d2, -d2 * y
  C[..., 0], C[..., 1], C[..., 2] = 0, h / 2, h / 2
  C[..., 3], C[..., 4] = 3 * d2 * e / r, d2 * (2 - 3 * s2 / r**2)
  return (f, d1, d2), (F, D, C)


def _bend(x, z):
  """The second derivatives of f in x, (..., 5, 5)."""
  _, u, v, m, s = np.moveaxis(x, -1, 0)
  y, s2, b = z - m, np.exp(2 * s), (u + v) / 2
  r = np.sqrt(y * y + s2)
  B = np.zeros((*r.shape, 5, 5))
  pairs = {
    (1, 3): -(1 + y / r) / 2,
    (2, 3): (1 - y / r) / 2,
    (1, 4): s2 / (2 * r),
    (2, 4): s2 / (2 * r),
    (3, 3): b * s2 / r**3,
    (3, 4): b * y * s2 / r**3,
    (4, 4): b * (2 * s2 / r - s2**2 / r**3),
  }
  for (i, j), value in pairs.items():
    B[..., i, j] = B[..., j, i] = value
  return B


def _density(x, z, A2, slopes=False, least=G_MIN):
  """The condition g >= `least` as a function >= 0, and its gradient if asked.

  It is 2 f / (1 + f) (g - least), which stays bounded where f tends to 0. In
  g the square of 1 - z f' / (2 f) has the sign of its root: without butterfly
  arbitrage the root is positive (Fukasawa 2012), and beyond its zero the
  square would lead the program to smiles that it cannot repair."""
  if slopes:
    (f, d1, d2), (F, D, C) = _jet(x, z, True)
  else:
    f, d1, d2 = _jet(x, z)
  with np.errstate(divide="ignore", invalid="ignore"):
    p, i = 1 - z * d1 / (2 * f), 1 / f + A2 / 4
    g = p * np.abs(p) - d1 * d1 / 4 * i + d2 / 2 - least
    q = 2 * f / (1 + f)
  if not slopes:
    return q * g, f
  p = np.abs(p)
  by_f = q * (p * z * d1 + d1 * d1 / 4) / f**2 + 2 * g / (1 + f) ** 2
  by_d = q * (-p * z / f - d1 / 2 * i)
  by_f, by_d, by_c = (y[..., None] for y in (by_f, by_d, q / 2))
  return (q * g, f), (by_f * F + by_d * D + by_c * C, F)


def _add(n, i, rows):
  """The sums over the rows of each i, from 0 to n - 1."""
  out = np.zeros((n, *rows.shape[1:]))
  np.add.at(out, i, rows)
  return out


class _Program:
  """The objective and the conditions, of which there are three kinds, each a
  table by expiry and point of `grid`: the density, the level f >= F_MIN, and
  the order of an expiry and the next, a table by pair. Only the expiries
  `free` can move. Without pairs, all that they share is `grid`."""

  def __init__(self, quotes):
    T, k, mid, bid, ask = _quotes(quotes)
    seen = np.isfinite(mid)
    T, k, mid, bid, ask = (x[seen] for x in (T, k, mid, bid, ask))
    self.times, first, self.e = np.unique(
      T, return_index=True, return_inverse=True
    )
    self.n, e = len(self.times), self.e
    self.A = np.sqrt(_central(T, k, T * mid**2))
    self.z, unit = k / self.A[e], T / self.A[e] ** 2
    self.y = unit * mid**2
    # Half the spread in units of f. With one side only, its distance to mid.
    half = unit * np.array([ask**2 - mid**2, mid**2 - bid**2])
    half = np.where(np.isfinite(half), half, half[::-1]).mean(axis=0)
    self.w = 1 / (half * np.sqrt(np.bincount(e)[e]))
    lo = np.minimum(np.minimum.reduceat(self.z, first), -1)
    hi = np.maximum(np.maximum.reduceat(self.z, first), 1)
    self.ends = lo, hi
    # Bounds: m within a quoted range from the quotes, s up to ten of them.
    wide, one = hi - lo, np.ones(self.n)
    top = LEE / self.A
    self.low = np.c_[-1e3 * one, 0 * one, 0 * one, lo - wide]
    self.low = np.c_[self.low, np.log(NARROW) * one]
    self.high = np.c_[1e3 * one, top, top, hi + wide, np.log(10 * wide)]
    self.grid, self.free = GRID, np.ones(self.n, bool)
    self.pair(0)

  def pair(self, pairs):
    """Asks for the order in time of the first `pairs` pairs."""
    lo, hi = self.A[:pairs, None], self.A[1:][:pairs, None]
    unit = np.sqrt(lo * hi)
    self.pairs, self.ratio = pairs, (lo / unit, hi / unit)
    return self

  def start(self):
    """The best smile of each expiry over a grid of m and s, among those
    without butterfly arbitrage. Flat ones are, so there always is one."""
    out, coarse = np.zeros((self.n, 5)), GRID[::8]
    for i in range(self.n):
      q = np.flatnonzero(self.e == i)
      q = q[:: max(1, len(q) // 60)]  # enough for a start
      lo, hi = np.arcsinh([self.ends[0][i], self.ends[1][i]])
      m = np.sinh(np.linspace(lo, hi, 17))
      s = np.geomspace(NARROW, 2 * (np.sinh(hi) - np.sinh(lo)), 14)
      m, s = (x.ravel() for x in np.meshgrid(m, s))
      y = self.z[q] - m[:, None]
      r = np.sqrt(y * y + s[:, None] ** 2)
      X = np.stack([np.ones(y.shape), (r + y) / 2, (r - y) / 2], -1)
      X *= self.w[q, None]
      H = X.transpose(0, 2, 1) @ X
      b = X.transpose(0, 2, 1) @ (self.w[q] * self.y[q])
      least = np.full(len(m), np.inf)
      best = np.zeros((len(m), 5))
      # The parameters that are free: the least squares of the others are 0.
      for free in ([0, 1, 2], [0, 2], [0, 1], [0]):
        x = np.c_[np.zeros((len(m), 3)), m, np.log(s)]
        h = H[:, free][:, :, free]
        ridge = 1e-11 * np.trace(h, axis1=1, axis2=2)
        h = h + ridge[:, None, None] * np.eye(len(free))
        x[:, free] = np.linalg.solve(h, b[:, free, None])[..., 0]
        p = x[:, :3]
        cost = np.einsum("ij,ijk,ik->i", p, H, p) - 2 * (p * b).sum(axis=1)
        ok = (p[:, 1:] >= 0).all(axis=1) & (p[:, 1:] <= LEE / self.A[i]).all(1)
        g, f = _density(x[:, None], coarse, self.A[i] ** 2)
        ok &= (np.minimum(g, f - F_MIN) >= 0).all(axis=1) & (cost < least)
        least[ok], best[ok] = cost[ok], x[ok]
      out[i] = best[least.argmin()]
    return self.within(out)

  def within(self, x):
    """x within the bounds, with slopes of 0 in place of those below FLAT:
    nothing could tell which of two such slopes is the larger one."""
    x = np.clip(x, self.low, self.high)
    x[:, 1:3] *= x[:, 1:3] > FLAT
    return x

  def cost(self, x):
    """The objective by expiry, half the mean square of the errors."""
    error = (_jet(x[self.e], self.z)[0] - self.y) * self.w
    return np.bincount(self.e, error**2, self.n) / 2

  def conditions(self, x, slopes=False, grid=None, share=1.0):
    """The three tables, which are >= 0 where the conditions hold with this
    share of their margins, and if asked their gradients in x, for a pair in
    the parameters of both."""
    A2, grid = self.A[:, None] ** 2, self.grid if grid is None else grid
    out = _density(x[:, None], grid, A2, slopes, share * G_MIN)
    (g, f), G = out if slopes else (out, ())
    # The difference of the variances is over that at the money, and over
    # 1 + |z|, so that it tends to that of the slopes.
    order, both, far = 0, [], 1 / (1 + np.abs(grid))
    signs = -1 - share * O_MIN, 1
    for sign, part, r in zip(signs, (x[:-1], x[1:]), self.ratio):
      f1 = _jet(part[: self.pairs, None], grid / r, slopes)
      if slopes:
        f1, (F, *_) = f1
        both.append((sign * r * r * far)[..., None] * F)
      order = order + sign * r * r * far * f1[0]
    tables = g, f - share * F_MIN, order
    return (tables, (*G, np.concatenate(both, axis=-1))) if slopes else tables

  def broken(self, x):
    """By how much the conditions fail: the most by expiry, then by pair. It
    is inf where a variance is not positive."""
    g, f, order = self.conditions(x)
    own = np.where(f > -0.9 * F_MIN, np.minimum(g, f), -np.inf).min(axis=1)
    own[~self.free] = 0
    return np.maximum(-np.r_[own, order.min(axis=1)], 0)

  def missed(self, x):
    """Looks between the points of `grid` for conditions that use up more than
    the share DONE of their margin. Adds the worst place of each row of the
    tables to `grid`, and returns the rows, by expiry and then by pair, whose
    worst place was there before, and all such rows."""
    at = np.arange(4 * len(self.grid) - 3) / 4
    fine = np.arange(len(self.grid)), np.arcsinh(4 * self.grid)
    fine = np.sinh(np.interp(at, *fine)) / 4
    fine[::4] = self.grid
    g, f, order = self.conditions(x, grid=fine, share=1 - DONE)
    own = np.where(f > 0, g, -np.inf)
    own[~self.free] = 0  # nothing can change there
    rows = np.concatenate([own, order])
    j, bad = rows.argmin(axis=1), rows.min(axis=1) < 0
    self.grid = np.union1d(self.grid, fine[j[bad]])
    return bad & (j % 4 == 0), bad

  def moved(self, x, step, f, F):
    """x + step, where c, u and v change once more such that f moves at the
    quotes as its linear approximation says. Smiles far apart in m and s can
    be close to each other, and without this the steps would be tiny."""
    new, e = x + step, self.e
    y, s = self.z - new[e, 3], np.exp(new[e, 4])
    r = np.sqrt(y * y + s * s)
    X = np.stack([np.ones(y.shape), (r + y) / 2, (r - y) / 2], -1)
    X *= self.w[:, None]
    want = (f + np.einsum("ij,ij->i", F, step[e])) * self.w
    want -= np.einsum("ij,ij->i", X, new[e, :3])
    H = _add(self.n, e, X[:, :, None] * X[:, None, :])
    H += 1e-7 * np.trace(H, 0, 1, 2)[:, None, None] * np.eye(3)
    b = _add(self.n, e, X * want[:, None])
    new[:, :3] += np.linalg.solve(H, b[..., None])[..., 0]
    return np.where(self.free[:, None], self.within(new), x)

  def curvature(self, x, active):
    """The part of the Hessian of the Lagrangian that comes from the `active`
    conditions: the rows, the z and the multipliers of each kind."""
    H = np.zeros((self.n, 5, 5))
    (i, z, y), level, order = active
    # For the density, differences of its gradient, which is analytic.
    for a, h in enumerate(1e-5 * np.eye(5)):
      ends = [
        _density(x[i] + t, z, self.A[i] ** 2, True)[1][0] for t in (h, -h)
      ]
      half = _add(self.n, i, (ends[0] - ends[1]) * y[:, None]) / 4e-5
      H[:, a] -= half
      H[:, :, a] -= half
    i, z, y = level
    H -= _add(self.n, i, y[:, None, None] * _bend(x[i], z))
    i, z, y = order
    for side, r in enumerate(self.ratio):
      r = r[i, 0]
      sign = 1 if side else -1 - O_MIN
      c = sign * y * r * r / (1 + np.abs(z))
      bend = c[:, None, None] * _bend(x[i + side], z / r)
      H -= _add(self.n, i + side, bend)
    return H

  def solve(self, x, H, gradient, tables, gradients, radius, weights):
    """The quadratic program of one step within `radius` by expiry, for these
    `tables` of the conditions at x and their `gradients`. It is elastic: it
    can violate the conditions of an expiry and of a pair, by one amount for
    each, at the price `weights`. Returns the step, these amounts and the
    active conditions, as in `curvature`."""
    n, size = self.n, 5 * self.n + len(weights)
    rows, columns, values, bound, found, count = [], [], [], [], [], 0
    for table, slopes, slack in zip(tables, gradients, (0, 0, n)):
      # A step has to mind the lowest dips along the grid, places where the
      # condition fails, and a few more.
      c = np.pad(table, ((0, 0), (1, 1)), constant_values=np.inf)
      dips = (table <= c[:, :-2]) & (table <= c[:, 2:]) & (table < 0.5)
      dips[:, ::4] |= table[:, ::4] < 0
      dips[:, ::32] = True
      if table is not tables[-1]:
        dips &= self.free[:, None]
      i, j = np.nonzero(dips)
      r, width = count + np.arange(len(i)), slopes.shape[-1]
      rows += np.repeat(r, width), r
      columns += (5 * i[:, None] + np.arange(width)).ravel(), 5 * n + slack + i
      # Rows of unit norm, and violations in units of 1 / weights: with them
      # the solver takes fewer iterations.
      slopes = slopes[i, j]
      unit = 1 / np.linalg.norm(slopes, axis=1)
      price = weights[slack + i]
      values += -(unit[:, None] * slopes).ravel(), -unit / price
      bound.append(unit * table[i, j])
      found.append((i, j, unit, price))
      count += len(i)
    values, *at = map(np.concatenate, (values, rows, columns))
    A = sp.csc_array((values, tuple(at)), shape=(count, size))
    P = sp.block_diag(
      [*map(np.triu, H), sp.csc_array((len(weights),) * 2)], format="csc"
    )
    # Without the parameters that cannot move.
    free = np.flatnonzero(np.repeat(self.free, 5))
    kept = np.r_[free, np.arange(5 * n, size)]
    one = sp.eye_array(len(kept), format="csr")
    A = sp.vstack([A[:, kept], one[: len(free)], -one], format="csc")
    P, cost = P[kept][:, kept], np.r_[gradient.ravel(), np.ones(len(weights))]
    reach = radius[:, None] * np.ones(5)
    reach[:, 3] *= np.maximum(1, np.exp(x[:, 4]))  # m, in units of s
    low = np.maximum(self.low - x, -reach).ravel()[free]
    high = np.minimum(self.high - x, reach).ravel()[free]
    b = np.concatenate([*bound, high, -low, np.zeros(len(weights))])
    clarabel = _clarabel()
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    out = clarabel.DefaultSolver(
      P,
      cost[kept],
      A,
      b,
      [clarabel.NonnegativeConeT(len(b))],
      settings,
    ).solve()
    y = np.array(out.x)
    if not np.isfinite(y).all():
      raise Rejected(f"No step of the SVI fit: {out.status}", "solver")
    step = np.zeros((n, 5))
    step.flat[free] = np.clip(y[: len(free)], low, high)
    slack = np.maximum(y[len(free) :], 0) / weights
    active, cuts = [], np.cumsum([len(i) for i, *_ in found])
    for (i, j, unit, price), y in zip(found, np.split(np.array(out.z), cuts)):
      on = unit * y > 1e-6 * price
      active.append((i[on], self.grid[j[on]], (unit * y)[on]))
    return step, slack, active


def _minimize(program, x, group):
  """The parameters after the last step from x, and the number of steps.

  A step minimizes a quadratic model of the objective and of the active
  conditions, the Hessian of the Lagrangian with the absolute values of its
  eigenvalues, within a radius for each expiry. Expiries of one `group` stop
  together, and their step counts if the objective plus the weighted violations
  falls; else the conditions are corrected once by their values after the step,
  and then those where it rose go a third of the way. Conditions that a step
  does not repair get more weight."""
  n, e, pairs = program.n, program.e, program.pairs
  cost, broken = program.cost(x), program.broken(x)
  own = PENALTY * (1 + cost)
  weights = np.r_[own, np.maximum(own[1:], own[:-1])[:pairs]]
  radius, active, count = np.full(n, 0.3), None, 0

  def merit(cost, broken):
    """By expiry, with half of each violation of a pair."""
    out, half = cost + weights[:n] * broken[:n], weights[n:] * broken[n:] / 2
    out[:pairs] += half
    out[1:][:pairs] += half
    return out

  def total(x):
    return np.bincount(group, x)[group]

  while count < STEPS and program.free.any():
    count += 1
    at = x[e]
    (f, *_), (F, *_) = _jet(at, program.z, True)
    error, J = (f - program.y) * program.w, F * program.w[:, None]
    gradient = _add(n, e, J * error[:, None])
    H = J[:, :, None] * J[:, None, :]
    H = _add(
      n, e, H + (error * program.w)[:, None, None] * _bend(at, program.z)
    )
    if active:
      H += program.curvature(x, active)
    d, V = np.linalg.eigh(H)
    d = np.maximum(np.abs(d), 1e-8 * np.abs(d).max(axis=1, keepdims=True))
    H = (V * d[:, None]) @ V.transpose(0, 2, 1)
    tables, slopes = program.conditions(x, True)
    limits = radius, weights
    step, slack, active = program.solve(x, H, gradient, tables, slopes, *limits)
    model = cost + np.einsum("ij,ij->i", gradient, step)
    model += np.einsum("ij,ijk,ik->i", step, H, step) / 2
    now = merit(cost, broken)
    promise = now - merit(model, slack)
    reach, share = np.abs(step).max(axis=1) / radius, np.ones(n)
    for tries in range(6):
      new = program.moved(x, share[:, None] * step, f, F)
      new_cost, new_broken = program.cost(new), program.broken(new)
      gain = now - merit(new_cost, new_broken)
      if not tries:
        small = np.abs(promise) <= 1e-4 * (1 + cost)
        ratio = np.where(small, 1, gain / np.where(small, 1, promise))
      good = total(gain) > 1e-3 * total(promise)
      if good.all():
        break
      if not tries:
        # Once more, with the conditions as they are after this step.
        free, program.free = program.free, program.free & ~good
        both = np.c_[step[:-1], step[1:]][:pairs]
        after = [
          c - np.einsum("ijk,ik->ij", J, d)
          for c, J, d in zip(
            program.conditions(new), slopes, (step, step, both)
          )
        ]
        again, *_ = program.solve(x, H, gradient, after, slopes, *limits)
        step, program.free = np.where(good[:, None], step, again), free
        continue
      share = np.where(~good & (gain <= 1e-3 * promise), share / 3, share)
    x, cost = np.where(good[:, None], new, x), np.where(good, new_cost, cost)
    broken = np.where(np.r_[good, good[:pairs]], new_broken, broken)
    cut = radius * np.minimum(reach, 1) * np.where(share < 1, share, 0.5)
    wider = np.where((ratio > 0.7) & (reach > 0.9), 2 * radius, radius)
    wider = np.where(ratio < 0.25, np.maximum(cut, 1e-3), wider)
    radius = np.where(good, wider, radius / 4)
    stuck = slack > np.maximum(broken / 2, 1e-5)
    weights = np.where(stuck, 2 * weights, weights)
    ready = program.free & (total(promise) < TOL * total(cost + 0.01))
    if ready.any():
      late, bad = program.missed(x)
      failed = bad[:n].astype(float)
      failed[:pairs] += bad[n:]
      program.free &= ~(ready & (total(failed) == 0))
      late &= np.r_[ready, ready[:pairs]]
      weights = np.where(late, 5 * weights, weights)
      broken = program.broken(x)
  return x, count


def _slices(program, x):
  """The parameters x as smiles in the units of the quotes."""
  out = []
  for (c, u, v, m, s), A, T in zip(x.tolist(), program.A, program.times):
    b, rho = A * (u + v) / 2, (u - v) / (u + v) if u + v > 0 else 0.0
    out.append(SVI(A * A * c, b, rho, A * m, A * np.exp(s), time=float(T)))
  return out


def crossings(smiles):
  """The i for which the variances of smiles i and i + 1 cross somewhere."""
  out = []
  for i, (lo, hi) in enumerate(pairwise(smiles)):
    try:
      _ordered(i, lo, hi)
    except Rejected:
      out.append(i)
  return out


def fit_svi(quotes, ordered=True):
  """Raw SVI smiles for quotes [T, k, mid IV, bid IV, ask IV], as in fit_cvi,
  free of butterfly arbitrage and ordered in time at every strike (module
  docstring). Raises smileforge.Rejected if `certify` finds that they are not.

  Without `ordered` it stops after the first step: the smiles may cross."""
  program = _Program(quotes)
  n = program.n
  first, steps = _minimize(program, program.start(), np.arange(n))
  alone = _slices(program, first)
  certify(alone, False)
  if not ordered or not crossings(alone):
    return Result(Surface(tuple(alone)), steps, 0, tuple(alone))
  # From here the objective is the change at the quotes, in half-spreads.
  program.y = _jet(first[program.e], program.z)[0]
  program.free[:] = True
  x, more = _minimize(program.pair(n - 1), first, np.zeros(n, int))
  smiles = _slices(program, x)
  for i, old in enumerate(alone):  # back to step 1 where the order allows it
    if not crossings([*smiles[max(i - 1, 0) : i], old, *smiles[i + 1 : i + 2]]):
      smiles[i] = old
  certify(smiles)
  changed = sum(new is not old for new, old in zip(smiles, alone))
  return Result(Surface(tuple(smiles)), steps + more, changed, tuple(alone))


def fit_jointly(quotes):
  """For comparison only: all expiries in one program, which has the order in
  time as a condition from the start."""
  program = _Program(quotes)
  program.pair(program.n - 1)
  x, steps = _minimize(program, program.start(), np.zeros(program.n, int))
  smiles = _slices(program, x)
  certify(smiles)
  return Result(Surface(tuple(smiles)), steps)
