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
averages on a dense grid.

Nothing here comes from smileforge.Surface, so that the two can be compared:
this module reads the fitted parameters and evaluates the spline basis.
"""

from functools import partial

import numpy as np
from scipy.special import ndtr

from . import black

WIDE = 1e4  # bracket of every log-strike solved for
BOUND = 24.0  # the theorem's bound on V^2 - k V V'
WEIGHTS = (0.1, 0.3, 0.5, 0.7, 0.9)  # the averages that `violations` checks


class Smile:
  """Total volatility V(k) = a sqrt(f(k/a)) of a slice w(k) = a^2 f(k/a)."""

  def __init__(self, family, row):
    self.family = family
    self.a, self.b = float(row[0]), np.asarray(row[1:], float)
    self.atm = float(self(np.zeros(1))[0][0])

  def __call__(self, k, second=False):
    """V and its slope in k, and its second derivative if asked."""
    f, d, *c = self.family.at(np.asarray(k, float) / self.a, second)
    v = np.sqrt(self.family.constant + f @ self.b)
    p = d @ self.b / (2 * v)
    if not second:
      return self.a * v, p
    return self.a * v, p, (c[0] @ self.b / 2 - p * p) / (v * self.a)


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
    v, p = smile(k)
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


def conditions(lo, hi):
  """What the theorem asks of two smiles, each free of butterfly arbitrage
  and ordered, for every average along rays to be so.

  At each ray either both have V^2 - k V V' <= BOUND, or both are on a
  straight wing w = al + be |k| there and, with |y| the ray where the first
  one passes the bound, (y^2 + 4 min al / be^2)(1 - m^2/4) >= 1, m a bound on
  the slopes of V in y from there on. Returns `near`, the largest
  V^2 - k V V' between the end knots; `start`, the least of |y| over the ray
  where both wings are straight; `far`, the least left side of the last
  inequality; and whether all hold (`ok`)."""
  near = 0.0
  for q in (lo, hi):
    z = np.asarray(q.family.knots)
    k = q.a * np.union1d(np.linspace(z[0], z[-1], 801), z)
    v, p = q(k)
    near = max(near, float((v * v - k * v * p).max()))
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
  return dict(near=near, start=start, far=far, ok=bool(ok))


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
