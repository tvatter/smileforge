"""Rules for the smile between two expiries, written from their definitions.

A smile is the total volatility V(k) = sigma(k) sqrt(T) of one expiry at the
log-strike k = log(K/F). A rule takes the smiles of two adjacent expiries, the
at-the-money total variance at a date between them, which comes from the
clock, and strikes. It returns out-of-the-money prices in units of the
discounted forward. That variance sets the weight of every rule, so all of
them agree at the money and only the shape of the smile tells them apart:

- rays: V averaged at equal k / V, along the rays from the origin of the
  (k, V) plane; rays-variance and rays-log average V^2 and log V there;
- strike: V^2 averaged at equal k, total variance linear in time;
- shape: V^2 / V(0)^2 averaged at equal k / V(0), the weight linear in
  log V(0);
- d1 and d2: V averaged at equal d1 or d2, two kinds of fixed delta;
- quantiles: strikes averaged at equal risk-neutral probability;
- blend: calls averaged at equal strike.

`conditions` checks what the theorem on the rule `rays` asks of two smiles,
and `violations` looks for a negative density or a calendar violation of its
averages on a dense grid. `densities` gives the least density, over all
weights, of every rule that averages V at a common coordinate. `Lines` is a
smile without a model: the quotes joined by straight lines.

Nothing here comes from smileforge.Surface, so that the two can be compared:
this module reads the fitted parameters and evaluates the spline basis.
"""

from bisect import bisect_left
from functools import cached_property, partial

import numpy as np
from scipy.ndimage import median_filter
from scipy.special import ndtr

from . import black

WIDE = 1e4  # bracket of every log-strike solved for
BOUND = 24.0  # the theorem's bound on V^2 - k V V'
WEIGHTS = (0.1, 0.3, 0.5, 0.7, 0.9)  # the averages that `violations` checks


class Smile:
  """Total volatility V(k) = a sqrt(f(k/a)) of a slice w(k) = a^2 f(k/a).

  `quoted` holds the first and the last strike of the quotes behind it, the
  end knots if not given."""

  def __init__(self, family, row, quoted=None):
    self.family = family
    self.a, self.b = float(row[0]), np.asarray(row[1:], float)
    self.atm = float(self(np.zeros(1))[0][0])
    ends = self.a * np.asarray(family.knots)[[0, -1]]
    self.quoted = ends if quoted is None else np.asarray(quoted, float)

  def __call__(self, k, second=False):
    """V and its slope in k, and its second derivative if asked."""
    f, d, *c = self.family.at(np.asarray(k, float) / self.a, second)
    v = np.sqrt(self.family.constant + f @ self.b)
    p = d @ self.b / (2 * v)
    if not second:
      return self.a * v, p
    return self.a * v, p, (c[0] @ self.b / 2 - p * p) / (v * self.a)

  @cached_property
  def cells(self):
    """The knots, and f as a cubic on each cell between them and a straight
    line outside: the base points and the coefficients, lowest first."""
    z = np.asarray(self.family.knots)
    f, d = (x @ self.b for x in self.family.at(z))
    f = f + self.family.constant
    h = np.diff(z)
    m = np.diff(f) / h
    c = (3 * m - 2 * d[:-1] - d[1:]) / h, (d[:-1] + d[1:] - 2 * m) / h**2
    c = [np.r_[0, x, 0] for x in c]
    return z, np.r_[z[0], z], np.array([np.r_[f[0], f], np.r_[d[0], d], *c])

  def jet(self, k):
    """V and its first two derivatives in k: `self(k, True)`, faster and
    equal up to rounding."""
    z, base, c = self.cells
    i = np.searchsorted(z, k / self.a, side="right")
    t, (c0, c1, c2, c3) = k / self.a - base[i], c[:, i]
    v = np.sqrt(((c3 * t + c2) * t + c1) * t + c0)
    p = ((3 * c3 * t + 2 * c2) * t + c1) / (2 * v)
    return self.a * v, p, (3 * c3 * t + c2 - p * p) / (v * self.a)


def _increasing(y):
  """The positions that are left when the fewest entries of y go so that the
  others increase: its longest increasing subsequence."""
  # For each length, the least last entry of such a subsequence so far.
  ends, last, before = [], [], []
  for i, x in enumerate(y):
    j = bisect_left(ends, x)
    before.append(last[j - 1] if j else -1)
    ends[j : j + 1], last[j : j + 1] = [x], [i]
  keep = [last[-1]]
  while before[keep[-1]] >= 0:
    keep.append(before[keep[-1]])
  return keep[::-1]


class Lines:
  """The smile without a model: the total volatilities v at the log-strikes k
  joined by straight lines, and constant beyond the last ones.

  A ray has to meet it once, so k / V must increase. With 25 quotes or more, v
  is replaced by its running median over five strikes; then the fewest quotes
  go that stand in the way."""

  def __init__(self, k, v):
    k, v = np.array(sorted(zip(k, v))).T
    if len(k) >= 25:
      v = median_filter(v, 5, mode="nearest")
    keep = _increasing(k / v)
    self.k, self.v = k[keep], v[keep]
    self.slopes = np.r_[0, np.diff(self.v) / np.diff(self.k), 0]
    self.atm = float(np.interp(0, self.k, self.v))

  def __call__(self, k):
    """V and its slope in k."""
    side = np.searchsorted(self.k, k, side="right")
    return np.interp(k, self.k, self.v), self.slopes[side]

  def covers(self, k, v):
    """Whether the strikes k and the rays k / v lie between the quotes."""
    y, ends = k / v, self.k / self.v
    strikes = (self.k[0] <= k) & (k <= self.k[-1])
    return strikes & (ends[0] <= y) & (y <= ends[-1])


def root(fun, x, lo, hi):
  """Zeros of increasing functions, one per entry, in the bracket [lo, hi].

  Newton steps from x; the middle of the bracket where a step leaves it or
  is more than half the step before the last, which ends any cycle. fun(x)
  returns values and slopes."""
  lo, hi = np.full(np.shape(x), lo), np.full(np.shape(x), hi)
  last = before = hi - lo
  for _ in range(200):
    y, d = fun(x)
    lo, hi = np.where(y <= 0, x, lo), np.where(y >= 0, x, hi)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
      new = x - y / d
      good = (new >= lo) & (new <= hi) & (np.abs(new - x) <= before / 2)
    new = np.where(good, new, (lo + hi) / 2)
    before, last = last, np.abs(new - x)
    if np.all(last <= 1e-13 * (1 + np.abs(x))):
      return new
    x = new
  raise ArithmeticError("The root did not converge")


def strike_at(smile, x, k, lam=0.0):
  """Log-strikes where k / V + lam V = x, searched from k."""

  def fun(k):
    v, p, *_ = smile(k)
    return k / v + lam * v - x, (1 - k * p / v) / v + lam * p

  return root(fun, k, -WIDE, WIDE)


def weight(lo, hi, x, u):
  """The weight of hi in the average x of lo and hi, or u if they agree."""
  return (x - lo) / (hi - lo) if hi - lo > 1e-9 * abs(hi) else u


def average(lo, hi, u, level, k, lam=0.0, power=1):
  """V^power (log V for power 0) averaged at equal k / V + lam V.

  lam = 0 are the rays, lam = -1/2 is -d1 and lam = 1/2 is -d2."""

  def g(v):
    return np.log(v) if power == 0 else v**power

  def mean(v0, v1):
    x = (1 - s) * g(v0) + s * g(v1)
    return np.exp(x) if power == 0 else x ** (1 / power)

  def at(k0):
    """The coordinate of the first smile's strike k0, and V there of the
    average, with their slopes in k0."""
    v0, p0 = lo(k0)
    x, dx = k0 / v0 + lam * v0, (1 - k0 * p0 / v0) / v0 + lam * p0
    k1 = strike_at(hi, x, k0 * hi.atm / lo.atm, lam)
    v1, p1 = hi(k1)
    v = mean(v0, v1)
    d1 = p1 * dx / ((1 - k1 * p1 / v1) / v1 + lam * p1)
    dv = (1 - s) * (v0 / v) ** (power - 1) * p0
    return x, dx, v, dv + s * (v1 / v) ** (power - 1) * d1

  def fun(k0):
    x, dx, v, dv = at(k0)
    return v * (x - lam * v) - k, dv * (x - 2 * lam * v) + v * dx

  a = np.sqrt(level)
  zero = np.zeros(1)
  ends = [g(q(strike_at(q, lam * a, zero, lam))[0][0]) for q in (lo, hi)]
  s = weight(*ends, g(a), u)
  k0 = root(fun, k * lo.atm / a, -WIDE, WIDE)
  return black.otm(k, at(k0)[2] ** 2)


def strike(lo, hi, u, level, k):
  s = weight(lo.atm**2, hi.atm**2, level, u)
  return black.otm(k, (1 - s) * lo(k)[0] ** 2 + s * hi(k)[0] ** 2)


def shape(lo, hi, u, level, k):
  a = np.sqrt(level)
  s = weight(np.log(lo.atm), np.log(hi.atm), np.log(a), u)
  f0, f1 = ((q(k * q.atm / a)[0] / q.atm) ** 2 for q in (lo, hi))
  return black.otm(k, level * ((1 - s) * f0 + s * f1))


def blend(lo, hi, u, level, k):
  c0, c1, c = (black.call(0.0, w) for w in (lo.atm**2, hi.atm**2, level))
  s = weight(c0, c1, c, u)
  o0, o1 = (black.otm(k, q(k)[0] ** 2) for q in (lo, hi))
  return (1 - s) * o0 + s * o1


def digital(smile, k):
  """Risk-neutral probability of a price above the strike, -dC/dK."""
  v, p = smile(k)
  d2 = -k / v - v / 2
  return ndtr(d2) - np.exp(-d2 * d2 / 2) / black.SQRT2PI * p


def quantiles(lo, hi, u, level, k):
  """The call at K is the least (1 - s) C0(K0) + s C1(K1) over the strikes
  with (1 - s) K0 + s K1 = K, reached where the two digitals agree."""

  def split(s, K):
    a, b = np.zeros(K.shape), K / (1 - s)
    for _ in range(50):
      K0 = (a + b) / 2
      k0 = np.log(K0)
      k1 = np.log(np.maximum((K - (1 - s) * K0) / s, 1e-300))
      low = digital(hi, k1) < digital(lo, k0)
      a, b = np.where(low, K0, a), np.where(low, b, K0)
    return k0, k1

  def atm(s):
    k0, k1 = split(s, np.ones(1))
    c0, c1 = black.call(k0, lo(k0)[0] ** 2), black.call(k1, hi(k1)[0] ** 2)
    slope = c1 - c0 + digital(hi, k1) * (np.exp(k1) - np.exp(k0))
    return (1 - s) * c0 + s * c1 - black.call(0.0, level), slope

  s = weight(lo.atm**2, hi.atm**2, level, u)
  if hi.atm**2 - lo.atm**2 > 1e-9 * hi.atm**2 and 0 < s < 1:
    s = float(root(atm, np.array([s]), 0.0, 1.0)[0])
  if not 0 < s < 1:
    return black.otm(k, (lo if s <= 0 else hi)(k)[0] ** 2)
  k0, k1 = split(s, np.exp(k))
  w0, w1 = lo(k0)[0] ** 2, hi(k1)[0] ** 2
  call = (1 - s) * black.call(k0, w0) + s * black.call(k1, w1)
  put = (1 - s) * black.put(k0, w0) + s * black.put(k1, w1)
  return np.where(k < 0, put, call)


RULES = {
  "rays": average,
  "rays-variance": partial(average, power=2),
  "rays-log": partial(average, power=0),
  "strike": strike,
  "shape": shape,
  "d1": partial(average, lam=-0.5),
  "d2": partial(average, lam=0.5),
  "quantiles": quantiles,
  "blend": blend,
}


def _wing(smile, side):
  """Of the straight wing w = al + be |k| beyond the end knot: al, be, the
  ray |y| where it starts and the one up to which V^2 - k V V' <= BOUND."""
  knot = smile.family.knots[-1 if side > 0 else 0]
  k = np.array([knot * smile.a])
  v, p = (float(x[0]) for x in smile(k))
  be = max(2 * v * p * side, 0.0)
  al = v * v - be * abs(k[0])
  start = abs(k[0]) / v
  # On the wing, V^2 - k V V' = al + be |k| / 2.
  if be <= 1e-12:
    return al, be, start, np.inf if al <= BOUND else start
  stop = max(2 * (BOUND - al) / be, abs(k[0]))
  return al, be, start, stop / np.sqrt(al + be * stop)


def _largest(smile, k):
  """The largest V^2 - k V V' over the strikes k."""
  v, p = smile(k)
  return float((v * v - k * v * p).max())


def reaches(lo, hi, near):
  """The largest V^2 - k V V' of both smiles, over two sets of rays: up to
  the last one on which a smile is not straight yet (`reach`), and between the
  quotes of both (`reach_quoted`, nan without such a ray). `near` is that
  between the end knots: beyond them V^2 - k V V' only grows."""

  def rays(ends):
    return np.array([k / q(k)[0] for q, k in zip((lo, hi), ends)]).T

  first, last = rays(
    [q.a * np.asarray(q.family.knots)[[0, -1]] for q in (lo, hi)]
  )
  y = np.array([first.min(), last.max()])
  reach = max(
    near, *(_largest(q, strike_at(q, y, y * q.atm)) for q in (lo, hi))
  )
  first, last = rays([q.quoted for q in (lo, hi)])
  y = np.array([first.max(), last.min()])
  if y[0] > y[1]:
    return dict(reach=reach, reach_quoted=np.nan)
  inside = []
  for q in (lo, hi):
    k, z = strike_at(q, y, y * q.atm), q.a * np.asarray(q.family.knots)
    k = np.r_[np.linspace(*k, 801), z[(z > k[0]) & (z < k[1])]]
    inside.append(_largest(q, k))
  return dict(reach=reach, reach_quoted=max(inside))


def conditions(lo, hi):
  """What the theorem asks of two smiles, each free of butterfly arbitrage
  and ordered, for every average along rays to be so.

  At each ray either both have V^2 - k V V' <= BOUND, or both are on a
  straight wing w = al + be |k| there and, with |y| the ray where the first
  one passes the bound, (y^2 + 4 min al / be^2)(1 - m^2/4) >= 1, m a bound on
  the slopes of V in y from there on. Returns `near`, the largest
  V^2 - k V V' between the end knots; `start`, the least of |y| over the ray
  where both wings are straight; `far`, the least left side of the last
  inequality; whether all hold (`ok`); and what `reaches` adds to `near`."""
  near = 0.0
  for q in (lo, hi):
    z = np.asarray(q.family.knots)
    k = q.a * np.union1d(np.linspace(z[0], z[-1], 801), z)
    near = max(near, _largest(q, k))
  start = far = np.inf
  for side in (-1, 1):
    al, be, edge, stop = np.array([_wing(q, side) for q in (lo, hi)]).T
    y = stop.min()
    if not np.isfinite(y):
      continue
    start = min(start, y / edge.max())
    s = be > 1e-12
    if not s.any():
      continue
    ratio = 4 * al[s] / be[s] ** 2
    r = np.sqrt(np.maximum(1 + ratio / y**2, 1e-300))
    m = np.maximum(be[s] * (1 + r) / (2 * r), be[s]).max()
    far = min(far, (y**2 + ratio.min()) * (1 - m * m / 4))
  ok = near <= BOUND and start >= 1 and far >= 1
  out = dict(near=near, start=start, far=far, ok=bool(ok))
  return out | reaches(lo, hi, near)


def on_rays(smile, y):
  """V and its first two derivatives in y = k / V, at the rays y."""
  k = strike_at(smile, y, y * smile.atm)
  v, v1, v2 = smile(k, second=True)
  y1 = (1 - k * v1 / v) / v
  y2 = (-2 * v1 - k * v2 + 2 * k * v1 * v1 / v) / v**2
  p = v1 / y1
  return v, p, (v2 - p * y2) / y1**2


def density(v, p, q, y):
  """Durrleman's g of the smile with the jet (v, p, q) of V in y: the
  risk-neutral density has its sign."""
  P = v + y * p
  psi = P * (1 - p * p / 4) - 2 * p * p / v + q
  return psi * v**2 / P**3


def violations(lo, hi):
  """The least g of the averages along rays, over WEIGHTS and a dense grid
  of rays on the knots and far into both wings, and the least V1 - V0."""
  rays = []
  for q in (lo, hi):
    z = np.asarray(q.family.knots)
    far = np.geomspace(1, 60, 160)
    z = np.r_[np.linspace(z[0], z[-1], 1601), z - 1e-9, z + 1e-9]
    z = np.r_[z, q.family.knots[0] * far, q.family.knots[-1] * far]
    rays.append(q.a * z / q(q.a * z)[0])
  y = np.unique(np.concatenate(rays))
  a, b = on_rays(lo, y), on_rays(hi, y)
  g = min(
    float(density(*((1 - u) * s + u * t for s, t in zip(a, b)), y).min())
    for u in WEIGHTS
  )
  return dict(g=g, order=float((b[0] - a[0]).min()))


# The rules that average V^power (log V for power 0) at a common coordinate x:
# k / V + lam V, or the strike for lam None, which `shape` takes in units of
# V(0).
AVERAGES = {
  "rays": (0.0, 1),
  "rays-variance": (0.0, 2),
  "rays-log": (0.0, 0),
  "strike": (None, 2),
  "shape": (None, 2),
  "d1": (-0.5, 1),
  "d2": (0.5, 1),
}


def _mean(s, a, b, power):
  if power == 0:
    return a ** (1 - s) * b**s
  return ((1 - s) * a**power + s * b**power) ** (1 / power)


def _jets(smile, k, lam, unit):
  """The coordinate x at the strikes k, and V / unit there with its first two
  derivatives in x."""
  v, p, c = smile.jet(k)
  if lam is None:
    return k / unit, v / unit, p, c * unit
  r = k * p / v
  x1 = (1 - r) / v + lam * p
  x2 = (2 * p * (r - 1) - k * c) / v**2 + lam * c
  p = p / x1
  return k / v + lam * v, v, p, (c - p * x2) / x1**2


def _averaged(s, a, b, lam, power, units):
  """Strike, V and Durrleman's g of the average with the weight s of the
  second smile, from the `_jets` a and b of both at one x. g is -inf where
  the strike of the average does not increase with x."""
  h = _mean(s, a[1], b[1], power)
  # The derivatives of h^power / power, or log h, are affine in the weight.
  d1 = d2 = 0.0
  for u, (_, v, p, c) in ((1 - s, a), (s, b)):
    m = u * v ** (power - 1.0)
    d1, d2 = d1 + m * p, d2 + m * (c + (power - 1) * p * p / v)
  m = h ** (power - 1.0)
  p = d1 / m
  c, x = d2 / m - (power - 1) * p * p / h, a[0]
  if lam is None:
    unit = _mean(s, *units, 0)
    k, v, c, up = unit * x, unit * h, c / unit, True
  else:
    v, k = h, h * (x - lam * h)
    slope = v + (x - 2 * lam * v) * p
    bend = 2 * p * (1 - lam * p) + (x - 2 * lam * v) * c
    up = slope > 0
    slope = np.where(up, slope, np.nan)
    p = p / slope
    c = (c - p * bend) / slope**2
  g = (1 - k * p / v) ** 2 - (v * p) ** 2 / 4 + v * c
  return k, v, np.where(up, g, -np.inf)


def _least(lo, hi, lam, power, units):
  """For one rule of AVERAGES: the least g over all weights and strikes, its
  strike over V(0), and whether the two strikes averaged there lie between
  the quotes of their smiles."""
  pair = (lo, units[0]), (hi, units[1])
  grids = []  # strikes on the knots, between them and far into both wings
  for q in (lo, hi):
    z = np.asarray(q.family.knots)
    cells = np.interp(np.arange(32 * len(z) - 31) / 32, np.arange(len(z)), z)
    far = np.geomspace(1, 60, 100)
    z = np.r_[cells, z - 1e-9, z + 1e-9, z[0] * far, z[-1] * far]
    grids.append(q.a * np.unique(z))
  own = [_jets(q, k, lam, c)[0] for (q, c), k in zip(pair, grids)]

  def strikes(x):
    if lam is None:
      return [x * c for c in units]
    starts = [np.interp(x, *table) for table in zip(own, grids)]
    return [strike_at(q.jet, x, k, lam) for q, k in zip((lo, hi), starts)]

  def jets(x):
    return [_jets(q, k, lam, c) for (q, c), k in zip(pair, strikes(x))]

  def average(s, jets):
    return _averaged(s, *jets, lam, power, units)

  # All x that both smiles reach.
  ends = [_jets(q, np.array([-WIDE, WIDE]), lam, c)[0] for q, c in pair]
  (a0, b0), (a1, b1) = ends
  x = np.unique(np.concatenate(own))
  x = x[(x >= max(a0, a1)) & (x <= min(b0, b1))]
  s, table = np.linspace(0, 1, 33)[:, None], jets(x)
  g = average(s, table)[2]
  # Zoom in on the lowest dips along x.
  low = np.r_[np.inf, g.min(axis=0), np.inf]
  i = np.flatnonzero((low[1:-1] <= low[:-2]) & (low[1:-1] <= low[2:]))
  i = i[np.argsort(low[i + 1])[:8]]
  each, t = np.arange(len(i)), np.linspace(-1, 1, 9)
  w, y = s[g[:, i].argmin(axis=0), 0], x[i]
  sides = y - x[np.maximum(i - 1, 0)], x[np.minimum(i + 1, len(x) - 1)] - y
  step = np.where(t < 0, *(side[:, None] for side in sides)) * t
  for shrink in 0.25 ** np.arange(4):
    ws = np.clip(w[:, None] + shrink / 32 * t, 0, 1)
    ys = y[:, None] + shrink * step
    k, _, g = average(ws[:, :, None], jets(ys[:, None]))
    m, n = np.unravel_index(g.reshape(len(i), -1).argmin(axis=1), (9, 9))
    w, y, k, g = ws[each, m], ys[each, n], k[each, m, n], g[each, m, n]
  j = g.argmin()
  at, v, _ = average(w[j], table)
  inside = [
    q.quoted[0] <= k <= q.quoted[1]
    for q, k in zip((lo, hi), strikes(y[j : j + 1]))
  ]
  return float(g[j]), float(k[j] / v[np.abs(at).argmin()]), bool(all(inside))


def densities(lo, hi):
  """For every rule in AVERAGES: `g_`, the least g of its averages over all
  weights and strikes, far into both wings, and -inf if one of them is no
  function of the strike; `z_`, the place of this least g, as a strike over
  the V(0) of the average; and `quoted_`, whether the two strikes averaged
  there lie between the quotes of their smiles.

  The search takes 33 weights and a grid of strikes, then zooms in on the
  lowest dips."""
  out = {}
  for rule, (lam, power) in AVERAGES.items():
    units = (lo.atm, hi.atm) if rule == "shape" else (1.0, 1.0)
    names = (f"{part}_{rule}" for part in ("g", "z", "quoted"))
    out |= zip(names, _least(lo, hi, lam, power, units))
  return out
