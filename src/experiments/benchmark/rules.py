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
- white: log V^2 averaged at equal k / sqrt(t), the weight linear in log t
  (White 2012);
- d1 and d2: V averaged at equal d1 or d2, two kinds of fixed delta;
- greater: the greater of the first V and a multiple of the second one at
  equal k;
- quantiles: strikes averaged at equal risk-neutral probability;
- blend: calls averaged at equal strike;
- normal: the volatility B of a price with normal instead of lognormal moves
  averaged at equal (K - F) / B, along the rays of the (K, B) plane;
- implicit: one implicit time step of a local volatility model, from the
  first smile toward the second and stopped on the way (Andreasen and Huge
  2011);
- diffusion: a local volatility that depends on the strike and is constant in
  time between the two expiries;
- bass: the martingale between the two that is closest to a Brownian motion.

The last three have a time of their own: they are taken at the date at which
they have the variance asked for. A rule that does not converge raises an
ArithmeticError or returns nan.

`conditions` checks what the theorem on the rule `rays` asks of two smiles,
and `violations` looks for a negative density of its averages on a dense grid.
`densities` gives the least density, over all weights, of every rule that
averages V at a common coordinate, and for the two whose total variance can
fall in time at a fixed strike, how fast it does. The smiles of a fit can have
arbitrage of their own. Both functions leave out the places where they do, so
that what they find comes from the rule. The reports count what lies between
the quotes of both smiles, which `conditions` and `densities` give as well.
`Lines` is a smile without a model: the quotes joined by straight lines.

Nothing here comes from smileforge.Surface, so that the two can be compared:
this module reads the fitted parameters and evaluates the spline basis.
"""

from bisect import bisect_left
from functools import cached_property, lru_cache, partial

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.ndimage import median_filter
from scipy.optimize import brentq
from scipy.special import erfcx, ndtr, ndtri_exp

from . import black

WIDE = 1e4  # bracket of every log-strike solved for
BOUND = 24.0  # the theorem's bound on V^2 - k V V'
WEIGHTS = (0.1, 0.3, 0.5, 0.7, 0.9)  # the averages that `violations` checks


def volatility(smile, k):
  """V, and zero at the strikes where the variance is negative (Smile.domain):
  there the options are worth their intrinsic value, their least price."""
  v = smile(k)[0]
  return np.where(np.isnan(v), 0.0, v)


class Smile:
  """Total volatility V(k) = a sqrt(f(k/a)) of a slice w(k) = a^2 f(k/a).

  `quoted` holds the first and the last strike of the quotes behind it, the
  end knots if not given, and `time` is that of its expiry on the clock of the
  fit, which only the rule `white` needs."""

  def __init__(self, family, row, quoted=None, time=None):
    self.family, self.time = family, time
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
  def domain(self):
    """The nearest strikes below and above the money at which the variance is
    zero, or -inf and inf. The program of CVI allows a negative one between the
    strikes of its constraints, and there the smile has no volatility."""
    z, base, c = self.cells
    zeros = [
      x.real + b
      for b, lo, hi, p in zip(base, np.r_[-np.inf, z], np.r_[z, np.inf], c.T)
      for x in np.roots(p[::-1])
      if not x.imag and lo <= x.real + b <= hi
    ]
    x = self.a * np.array([-np.inf, *zeros, np.inf])
    return x[x < 0].max(), x[x > 0].min()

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

  domain = -np.inf, np.inf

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
  x = np.clip(x, lo, hi)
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


def strike_at(smile, x, k, lam=0.0, ends=None):
  """Log-strikes where k / V + lam V = x, searched from k between `ends`, by
  default those of `around`."""

  def fun(k):
    v, p, *_ = smile(k)
    return k / v + lam * v - x, (1 - k * p / v) / v + lam * p

  return root(fun, k, *(ends or around(smile)))


def around(smile):
  """The bracket of the strikes on the rays of a smile: its part around the
  money, up to where it has no volatility (Smile.domain)."""
  first, last = smile.domain
  return max(-WIDE, first * (1 - 1e-9)), min(WIDE, last * (1 - 1e-9))


def quoted_rays(smile):
  """The first and the last ray k / V between the quotes of a smile. V falls to
  zero towards an end of its domain. If that lies between the quotes, they meet
  every ray on that side, and the end is -inf or inf."""
  with np.errstate(invalid="ignore"):
    first, last = smile.quoted / smile(smile.quoted)[0]
  low, high = smile.domain
  if smile.quoted[0] <= low:
    first = -np.inf
  return first, np.inf if smile.quoted[1] >= high else last


def shared_rays(lo, hi):
  """The rays between the quotes of both smiles, from the first to the last, or
  None if there are none."""
  (a, b), (c, d) = quoted_rays(lo), quoted_rays(hi)
  first, last = max(a, c), min(b, d)
  return (first, last) if first <= last else None


def strikes_on(smile, rays):
  """The strikes of a smile on the first and the last of the `rays`, or next to
  the end of its domain for one that is infinite."""
  ends, y = around(smile), np.array(rays)
  far, x = np.isinf(y), np.array(ends)
  k = np.clip(y[~far] * smile.atm, *ends)
  x[~far] = strike_at(smile, y[~far], k, ends=ends)
  return x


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
  k0 = root(fun, k * lo.atm / a, *around(lo))
  return black.otm(k, at(k0)[2] ** 2)


def strike(lo, hi, u, level, k):
  s = weight(lo.atm**2, hi.atm**2, level, u)
  v0, v1 = volatility(lo, k), volatility(hi, k)
  return black.otm(k, (1 - s) * v0**2 + s * v1**2)


def shape(lo, hi, u, level, k):
  a = np.sqrt(level)
  s = weight(np.log(lo.atm), np.log(hi.atm), np.log(a), u)
  f0, f1 = ((volatility(q, k * q.atm / a) / q.atm) ** 2 for q in (lo, hi))
  return black.otm(k, level * ((1 - s) * f0 + s * f1))


def white(lo, hi, u, level, k):
  """log V^2 averaged at equal k / sqrt(t) with a weight that is linear in
  log t, where t is the time on the clock between the times of lo and hi, with
  the weight u.

  White (2012), Local Volatility, Section 3.1, puts a natural cubic spline
  through four expiries; this is the straight line between two. At the money
  it is a power of time, `level_between` of rules_run.py. For another `level`
  the weight is the one that gives it, and the times stay those of the
  clock."""
  t = (1 - u) * lo.time + u * hi.time
  s = np.log(t / lo.time) / np.log(hi.time / lo.time)
  s = weight(np.log(lo.atm), np.log(hi.atm), np.log(level) / 2, s)
  with np.errstate(divide="ignore"):
    x, y = (np.log(volatility(q, k * np.sqrt(q.time / t))) for q in (lo, hi))
  return black.otm(k, np.exp(2 * ((1 - s) * x + s * y)))


def greater(lo, hi, u, level, k):
  """max(V0, c V1) at equal strike, with the c <= 1 that gives the level.

  If V1 is free of butterfly arbitrage, so is c V1, and the greater of two
  convex functions is convex. So this rule needs no condition on two ordered
  smiles, and flat ones stay flat. Where the two parts cross, the price has a
  kink. At the date of the first smile, the rule gives V0 only where it is
  the greater one."""
  c = np.sqrt(level) / hi.atm
  return black.otm(k, np.maximum(volatility(lo, k), c * volatility(hi, k)) ** 2)


def blend(lo, hi, u, level, k):
  c0, c1, c = (black.call(0.0, w) for w in (lo.atm**2, hi.atm**2, level))
  s = weight(c0, c1, c, u)
  o0, o1 = (black.otm(k, volatility(q, k) ** 2) for q in (lo, hi))
  return (1 - s) * o0 + s * o1


def digital(smile, k):
  """Risk-neutral probability of a price above the strike, -dC/dK. Towards an
  end of the domain V falls to zero, and no price is beyond it."""
  v, p = smile(k)
  d2 = -k / v - v / 2
  p = ndtr(d2) - np.exp(-d2 * d2 / 2) / black.SQRT2PI * p
  first, last = smile.domain
  return np.where(k >= last, 0.0, np.where(k <= first, 1.0, p))


def quantiles(lo, hi, u, level, k):
  """The call at K is the least (1 - s) C0(K0) + s C1(K1) over the strikes
  with (1 - s) K0 + s K1 = K, reached where the two digitals agree."""

  def total(q, k):
    """V^2, and zero beyond the domain as in `digital`."""
    first, last = q.domain
    return np.where((first < k) & (k < last), q(k)[0] ** 2, 0.0)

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
    c0, c1 = black.call(k0, total(lo, k0)), black.call(k1, total(hi, k1))
    slope = c1 - c0 + digital(hi, k1) * (np.exp(k1) - np.exp(k0))
    return (1 - s) * c0 + s * c1 - black.call(0.0, level), slope

  s = weight(lo.atm**2, hi.atm**2, level, u)
  if hi.atm**2 - lo.atm**2 > 1e-9 * hi.atm**2 and 0 < s < 1:
    s = float(root(atm, np.array([s]), 0.0, 1.0)[0])
  if not 0 < s < 1:
    return black.otm(k, total(lo if s <= 0 else hi, k))
  k0, k1 = split(s, np.exp(k))
  w0, w1 = total(lo, k0), total(hi, k1)
  call = (1 - s) * black.call(k0, w0) + s * black.call(k1, w1)
  put = (1 - s) * black.put(k0, w0) + s * black.put(k1, w1)
  return np.where(k < 0, put, call)


def _spline(x, y, **options):
  """A CubicSpline. An x that does not increase or a y that is not finite
  means that the rule fails here."""
  try:
    return CubicSpline(x, y, **options)
  except ValueError as error:
    raise ArithmeticError(f"No spline: {error}") from error


def normal(lo, hi, u, level, k):
  """|K - F| and the price averaged at equal |K - F| / price. There the
  normal volatilities of the two smiles are proportional to both."""
  c0, c1, c = (black.call(0.0, w) for w in (lo.atm**2, hi.atm**2, level))
  s = weight(c0, c1, c, u)
  if not 0 < s < 1:
    return black.otm(k, (lo if s <= 0 else hi)(k)[0] ** 2)

  def mean(a, b):
    """The log of the average, from the logs."""
    return np.logaddexp(np.log1p(-s) + a, np.log(s) + b)

  # On strikes out to e^14 F; nan beyond.
  out, x = np.full(k.shape, float(c)), np.geomspace(1e-12, 14, 2001)
  for side in (-1, 1):
    a, b = (black.log_otm(side * x, q(side * x)[0] ** 2) for q in (lo, hi))
    far = np.log(np.abs(np.expm1(side * x)))
    met = far - a <= (far - b)[-1]
    # The strike and the price of the second smile on the rays of the first.
    x1, b = _spline(far - b, np.c_[side * x, b])((far - a)[met]).T
    strikes, prices = mean(side * x[met], x1), mean(a[met], b)
    table = _spline(side * strikes, prices, extrapolate=False)
    here = side * k > 2e-12
    out[here] = np.exp(table(side * k[here]))
  return out


def _first(far):
  """The first place where `far` holds, or the last place."""
  return far.argmax() if far.any() else len(far) - 1


def _date(price, lo, hi, u, level):
  """The t in [0, 1] at which price(t), of the call at the money, has the
  total variance `level`, or u if the two smiles agree there."""
  if abs(hi.atm**2 - lo.atm**2) <= 1e-9 * hi.atm**2:
    return u
  want = black.call(0.0, level)
  try:
    return brentq(lambda t: price(t) - want, 0, 1, xtol=1e-15)
  except (ValueError, RuntimeError) as error:
    raise ArithmeticError("No date between has this level") from error


def _contour(n=20):
  """Points z and factors c with f(t) = Re sum c F(z / t) / t for a function
  f with the Laplace transform F (Trefethen, Weideman and Schmelzer 2006)."""
  x = (2 * np.arange(n // 2) + 1) * np.pi / n
  a = 0.6407 * x
  z = n * (0.5017 * x / np.tan(a) - 0.6122 + 0.2645j * x)
  dz = 0.5017 / np.tan(a) - 0.5017 * a / np.sin(a) ** 2 + 0.2645j
  return z, 2 * np.exp(z) * dz / 1j


POINTS, FACTORS = _contour()


class Diffusion:
  """Prices C(t, K) from one smile at t = 0 to the next at t = 1 that solve
  dC/dt = a(K) C'': the local volatility depends on the strike alone. With
  `step` they solve (C - C(0)) / t = a(K) C'', one implicit step in time.

  C is out of the money, on strikes out to where the second price is below
  1e-12, and is split into the line between the two smiles and a rest that
  is 0 at the last strikes. The equations are linear in the rest: for each t
  one tridiagonal system with `step`, else ten, which invert the Laplace
  transform in t. The unknown is b = 1 / a."""

  def __init__(self, lo, hi, step):
    def price(q):
      return black.otm(self.k, q(self.k)[0] ** 2)

    self.step, unit, sizes = step, 2.5 * lo.atm, []
    for side in (-1, 1):
      x = np.geomspace(4 * hi.atm, 25, 99)
      x = x[_first(black.otm(side * x, hi(side * x)[0] ** 2) < 1e-12)]
      sizes.append(int(100 * np.arcsinh(x / unit)) + 1)
    self.k = unit * np.sinh(0.01 * np.arange(-sizes[0], sizes[1] + 1))
    self.zero = sizes[0]  # where k = 0
    K = np.exp(self.k)
    h, wide = np.diff(K), K[2:] - K[:-2]
    self.down, self.up = 2 / (h[:-1] * wide), 2 / (h[1:] * wide)
    self.first, last = price(lo), price(hi)
    self.gain = np.maximum(last - self.first, 1e-200)
    # The kink of out-of-the-money prices at K = F is not part of C''.
    kink = np.zeros(len(wide))
    kink[self.zero - 1] = 2 / wide[self.zero - 1]
    self.bend0, self.bend1 = (
      np.maximum(self.bend(c) + kink, 1e-300) for c in (self.first, last)
    )
    gain = self.gain[1:-1]
    if step:
      self.b = self.bend1 / gain
      return
    # Change b until the rest is 0 at t = 1, up to 1e-7 of the volatility
    # where the price is above 1e-6.
    k, seen = self.k[1:-1], last[1:-1] > 1e-6
    v = hi(k)[0]
    vega = v * black.vega(k, v * v, 1.0)
    self.b = (self.bend0 + self.bend1) / 2 / gain
    for _ in range(60):
      rest = self.rest(1.0)
      if np.abs(rest[1:-1] / vega)[seen].max() < 1e-7:
        return
      bend = np.maximum(self.bend1 + self.bend(rest), 1e-300)
      self.b *= np.clip(1 + rest[1:-1] / gain, 0.2, 5)
      self.b *= np.sqrt(np.clip(self.bend1 / bend, 0.04, 25))
    raise ArithmeticError("The local volatility did not converge")

  def bend(self, y):
    """y'' in K, inside the grid."""
    return self.down * (y[:-2] - y[1:-1]) + self.up * (y[2:] - y[1:-1])

  def solve(self, b, y):
    """The x with b x - x'' = y inside and x = 0 at the last strikes."""
    main = b + self.down + self.up
    bands = np.ones((3, len(main)), main.dtype)
    bands[0, 1:] = -self.up[:-1] / main[:-1]
    bands[2, :-1] = -self.down[1:] / main[1:]
    y = y / main
    if not (np.isfinite(bands).all() and np.isfinite(y).all()):
      raise ArithmeticError("The local volatility did not converge")
    return np.pad(solve_banded((1, 1), bands, y), 1)

  def rest(self, t):
    change = self.bend1 - self.bend0
    if self.step:
      return self.solve(self.b / t, (t - 1) * change)
    line = self.b * self.gain[1:-1]
    return sum(
      (
        c / t * self.solve(z * self.b, (self.bend0 + change / z - line) / z)
      ).real
      for z, c in zip(POINTS / t, FACTORS)
    )

  def prices(self, t):
    return self.first + (t * self.gain + self.rest(t) if t > 0 else 0)


def diffusion(lo, hi, u, level, k, step=False):
  s = weight(lo.atm**2, hi.atm**2, level, u)
  if not 0 < s < 1:
    return black.otm(k, (lo if s <= 0 else hi)(k)[0] ** 2)
  m = _diffusion(lo, hi, step)
  o = m.prices(_date(lambda t: m.prices(t)[m.zero], lo, hi, u, level))

  def near(k):
    """The log of the rule `strike`, which has the same kink at K = F."""
    v0, v1 = volatility(lo, k), volatility(hi, k)
    return black.log_otm(k, (1 - s) * v0**2 + s * v1**2)

  seen = o > 1e-12
  x = m.k[seen]
  ratio = _spline(x, np.log(o[seen]) - near(x))
  return np.exp(near(k) + ratio(np.clip(k, x[0], x[-1])))


def _scores(smile, unit):
  """Log-strikes k out to ten standard deviations of the law of the price S,
  and N^-1(P(S <= e^k)) there, precise in both tails."""

  def score(k):
    v, p = smile(k)
    d = -k / v - v / 2
    # P(S <= e^k) = N(-d) + n(d) V'; here it or 1 - it, over n(d).
    mills = np.sqrt(np.pi / 2) * erfcx(np.abs(d) / np.sqrt(2))
    tail = np.maximum(mills + np.where(d > 0, p, -p), 1e-300)
    tail = np.log(tail / black.SQRT2PI) - d * d / 2
    x = ndtri_exp(np.minimum(tail, -1e-300))
    return np.where(d > 0, x, -x)

  x, ends = np.geomspace(4 * unit, 80, 99), []
  for side in (-1, 1):
    far = x[_first(side * score(side * x) > 10)]
    ends.append(side * np.arcsinh(far / (2 * unit)))
  k = 2 * unit * np.sinh(np.linspace(*ends, 6001))
  return k, np.maximum.accumulate(score(k))


class Bass:
  """The martingale M_t = E[F(X_1) | X_t] from the law of one smile at t = 0
  to that of the next at t = 1, where F increases and X is a Brownian motion
  that starts from a random X_0 (Bass 1983; Backhoff-Veraguas and others
  2020).

  The unknown is g(x) = N^-1(P(X_0 <= x)) on a uniform grid. As Conze and
  Henry-Labordere (2021), we find F from g and the second law, then a new g
  from E[F(x + Z)] and the first law, and so on, here with Anderson's method.

  Where the two smiles touch, the martingale falls apart and the parts of X_0
  drift away from each other. So the second smile is raised to 1.001 times
  the first where it is lower than that."""

  def __init__(self, lo, hi):
    def raised(k):
      (v, p), (w, q) = lo(k), hi(k)
      v, p = 1.001 * v, 1.001 * p
      return np.maximum(v, w), np.where(v > w, p, q)

    self.pair = lo, hi
    r = min(lo.atm / hi.atm, 1 / 1.001) ** 2
    sd = np.sqrt(r / (1 - r))  # of X_0 between lognormal laws
    self.h = min(0.1, sd / 6)
    n = int((8 * np.sqrt(1 + sd * sd) + 16) / self.h)
    self.x = self.h * np.arange(-n, n + 1)
    k0, z0 = _scores(lo, lo.atm)
    k1, z1 = _scores(raised, lo.atm)

    def F(g):
      """F on the grid, from the law of X_1."""
      p, q = self.blur(ndtr(g), 1), self.blur(ndtr(-g), 1)
      z = ndtri_exp(np.log(np.clip(np.minimum(p, q), 1e-300, 0.5)))
      return np.exp(np.interp(np.where(p < q, z, -z), z1, k1))

    self.g = g = self.x / sd
    rounds, best = [], np.inf
    for _ in range(200):  # which can hover, so that the best round counts
      m = self.blur(F(g), 1)
      # The grid moves the means a little apart, and then g drifts.
      mass = np.exp(-g * g / 2) * np.gradient(g)
      m *= np.interp(g, z0, np.exp(k0)) @ mass / (m @ mass)
      new = np.interp(np.log(m), k0, z0)
      seen = np.abs(g) < 5
      miss = np.abs(new - g)[seen].max(initial=0)
      if miss < best:
        best, self.g = miss, g
      if not miss > 3e-4:  # or it is nan
        break
      rounds = [*rounds[-5:], (new, new - g)]
      if len(rounds) > 1:
        w = np.exp(-np.minimum(g * g, 64) / 4)
        to, off = (np.diff(y, axis=0).T for y in zip(*rounds))
        c = np.linalg.lstsq(off * w[:, None], (new - g) * w, rcond=1e-10)[0]
        fast = np.maximum.accumulate(new - to @ c)
        if np.abs(fast - g)[seen].max() < 1:
          new = fast
      g = new
    self.F = F(self.g)
    # Only the right g gives both smiles back. Laws with a negative density
    # have none.
    k = lo.atm * np.linspace(-3, 3, 13)
    for t, smile in enumerate(self.pair):
      v = smile(k)[0]
      off = self.prices(t, k) - black.otm(k, v * v)
      if not (np.abs(off) < 5e-3 * v * black.vega(k, v * v, 1.0)).all():
        raise ArithmeticError("The martingale misses one of the two smiles")

  def blur(self, y, variance):
    """The mean of y(x + Z), Z normal, for y on the grid and flat beyond."""
    s = variance / self.h**2
    if s < 1:
      w = np.array([s / 2, 1 - s, s / 2])
    else:
      n = int(9 * np.sqrt(s)) + 1
      w = np.exp(-(np.arange(-n, n + 1) ** 2) / (2 * s))
      w /= w.sum()
    return np.convolve(np.pad(y, len(w) // 2, mode="edge"), w, mode="valid")

  def prices(self, t, k):
    """Out of the money: the integral of P(M_t > m) over m > K, or that of
    P(M_t < m) over m < K, up to the end of the grid. Beyond it, where the
    two smiles almost touch or have no price, a straight line in t."""
    x = self.x
    log_m = _spline(x, np.log(self.blur(self.F, 1 - t)))
    y = log_m(x)
    slope = log_m(x, 1) * np.exp(y)
    above, below = (self.blur(ndtr(side * self.g), t) for side in (-1, 1))
    call = _spline(-x[::-1], (above * slope)[::-1]).antiderivative()
    put = _spline(x, below * slope).antiderivative()
    at = np.interp(k, np.maximum.accumulate(y), x)
    for _ in range(3):
      step = (log_m(at) - k) / np.maximum(log_m(at, 1), 1e-12)
      at = np.clip(at - step, x[0], x[-1])
    far = np.where(k < 0, np.minimum(k, y[0]), np.maximum(k, y[-1]))
    a, b = (black.otm(far, q(far)[0] ** 2) for q in self.pair)
    return (1 - t) * a + t * b + np.where(k < 0, put(at), call(-at))


def bass(lo, hi, u, level, k):
  s = weight(lo.atm**2, hi.atm**2, level, u)
  if not 0 < s < 1:
    return black.otm(k, (lo if s <= 0 else hi)(k)[0] ** 2)
  m = _bass(lo, hi)
  zero = np.zeros(1)
  t = _date(lambda t: m.prices(t, zero)[0], lo, hi, u, level)
  return m.prices(t, k)


# A gap has several expiries and levels.
_diffusion, _bass = lru_cache(maxsize=4)(Diffusion), lru_cache(maxsize=4)(Bass)


RULES = {
  "rays": average,
  "rays-variance": partial(average, power=2),
  "rays-log": partial(average, power=0),
  "strike": strike,
  "shape": shape,
  "white": white,
  "d1": partial(average, lam=-0.5),
  "d2": partial(average, lam=0.5),
  "greater": greater,
  "quantiles": quantiles,
  "blend": blend,
  "normal": normal,
  "implicit": partial(diffusion, step=True),
  "diffusion": diffusion,
  "bass": bass,
}


def _largest(smile, k):
  """The largest V^2 - k V V' over the strikes k, or infinity if the smile has
  a negative variance, and so no volatility, at one of them."""
  v, p = smile(k)
  return float(np.nan_to_num(v * v - k * v * p, nan=np.inf).max())


def conditions(lo, hi):
  """What the theorem asks of two smiles, each free of butterfly arbitrage
  and ordered, for every average along rays to be so: on every ray both have
  V^2 - k V V' <= BOUND, or both are on straight wings w = al + be |k|.

  Returns the largest V^2 - k V V' of both: `near`, between the end knots;
  `reach`, up to the last ray on either side on which a smile is not straight
  yet; and `reach_quoted`, on the rays between the quotes of both, or nan
  without such a ray. `ok` says whether the condition holds on every ray, which
  is `reach` <= BOUND, and `ok_quoted` whether the bound does on the rays
  between the quotes of both."""

  def rays(ends):
    return np.array([k / q(k)[0] for q, k in zip((lo, hi), ends)]).T

  near = 0.0
  for q in (lo, hi):
    z = np.asarray(q.family.knots)
    k = q.a * np.union1d(np.linspace(z[0], z[-1], 801), z)
    near = max(near, _largest(q, k))
  # Beyond the end knots V^2 - k V V' only grows.
  first, last = rays(
    [q.a * np.asarray(q.family.knots)[[0, -1]] for q in (lo, hi)]
  )
  y = np.array([first.min(), last.max()])
  reach = max(
    near, *(_largest(q, strike_at(q, y, y * q.atm)) for q in (lo, hi))
  )
  out = dict(near=near, reach=reach, reach_quoted=np.nan)
  out |= dict(ok=reach <= BOUND, ok_quoted=True)
  both = shared_rays(lo, hi)
  if both is None:
    return out
  inside = []
  for q in (lo, hi):
    k, z = strikes_on(q, both), q.a * np.asarray(q.family.knots)
    k = np.r_[np.linspace(*k, 801), z[(z > k[0]) & (z < k[1])]]
    inside.append(_largest(q, k))
  most = max(inside)
  return out | dict(reach_quoted=most, ok_quoted=most <= BOUND)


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
  """The least g of the averages along rays, over WEIGHTS and those rays of a
  dense grid, on the knots and far into both wings, on which neither smile has
  a negative density; and `order`, the least V1 - V0 on any ray, which is
  negative if the two smiles cross."""
  rays = []
  for q in (lo, hi):
    z = np.asarray(q.family.knots)
    far = np.geomspace(1, 60, 160)
    z = np.r_[np.linspace(z[0], z[-1], 1601), z - 1e-9, z + 1e-9]
    z = np.r_[z, q.family.knots[0] * far, q.family.knots[-1] * far]
    rays.append(q.a * z / q(q.a * z)[0])
  y = np.unique(np.concatenate(rays))
  a, b = on_rays(lo, y), on_rays(hi, y)
  free = np.minimum(density(*a, y), density(*b, y)) >= 0
  g = min(
    float(
      density(*((1 - u) * s + u * t for s, t in zip(a, b)), y)[free].min(
        initial=np.inf
      )
    )
    for u in WEIGHTS
  )
  return dict(g=g, order=float(np.nanmin(b[0] - a[0])))


# The rules that average V^power (log V for power 0) at a common coordinate x:
# k / V + lam V, or the strike for lam None.
AVERAGES = {
  "rays": (0.0, 1),
  "rays-variance": (0.0, 2),
  "rays-log": (0.0, 0),
  "strike": (None, 2),
  "shape": (None, 2),
  "white": (None, 0),
  "d1": (-0.5, 1),
  "d2": (0.5, 1),
}
# The unit in which two of them take the strike and V.
UNITS = {"shape": lambda q: q.atm, "white": lambda q: np.sqrt(q.time)}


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


def _growth(s, a, b, power, units):
  """Strike and d log V / d log U of the average with the weight s, at a fixed
  strike, where U is its unit. For `white`, whose U^2 is the time t, this is
  d log V^2 / d log t. The total variance falls with time where it is
  negative."""
  h = _mean(s, a[1], b[1], power)
  ends = (np.log(x[1]) if power == 0 else x[1] ** power / power for x in (a, b))
  first, last = ends
  slope = sum(
    u * v ** (power - 1.0) * p for u, (_, v, p, _) in ((1 - s, a), (s, b))
  )
  rise = (last - first) / np.log(units[1] / units[0]) - a[0] * slope
  return _mean(s, *units, 0) * a[0], 1 + rise / h**power


def in_order(lo, hi, strikes):
  """Whether V of hi is not below that of lo at any of the `strikes`, a list of
  arrays of one shape."""
  return np.all([hi.jet(k)[0] >= lo.jet(k)[0] for k in strikes], axis=0)


def _least(lo, hi, lam, power, units):
  """For one rule of AVERAGES, over all weights and all places where neither
  smile has a negative density: `g`, the least g; `z`, its strike over V(0);
  `quoted`, whether the two strikes averaged there lie between the quotes of
  their smiles; and `inner`, the least g at such strikes. With units of its own,
  also `growth`, the least `_growth` over those of these places where hi is not
  below lo at either of the two strikes, and `growth_inner`, that between the
  quotes."""
  pair = (lo, units[0]), (hi, units[1])
  # Strikes on the knots, between them and far into both wings, and from the
  # first quote to the last, both just inside.
  grids, inside = [], np.linspace(-0.5 + 1e-9, 0.5 - 1e-9, 65)
  for q in (lo, hi):
    z = np.asarray(q.family.knots)
    cells = np.interp(np.arange(32 * len(z) - 31) / 32, np.arange(len(z)), z)
    far = np.geomspace(1, 60, 100)
    z = np.r_[cells, z - 1e-9, z + 1e-9, z[0] * far, z[-1] * far]
    k = np.unique(q.a * z)
    if np.isfinite(q.quoted).all():
      k = np.union1d(k, q.quoted.mean() + np.ptp(q.quoted) * inside)
    # A strike is a place on its own. A ray, d1 or d2 is one on the part of the
    # smile around the money.
    if lam is None:
      k = k[np.isfinite(q.jet(k)[0])]
    else:
      k = k[(k > around(q)[0]) & (k < around(q)[1])]
    grids.append(k)
  own = [_jets(q, k, lam, c)[0] for (q, c), k in zip(pair, grids)]

  def strikes(x):
    if lam is None:
      return [x * c for c in units]
    starts = [np.interp(x, *table) for table in zip(own, grids)]
    return [
      strike_at(q.jet, x, k, lam, around(q)) for q, k in zip((lo, hi), starts)
    ]

  def jets(x):
    """The jets of both smiles, whether both strikes are quoted, whether
    neither density is negative there, and whether hi is not below lo as
    well."""
    ks = strikes(x)
    ends = zip((lo, hi), ks)
    in_lo, in_hi = ((q.quoted[0] <= k) & (k <= q.quoted[1]) for q, k in ends)
    a, b = (_jets(q, k, lam, c) for (q, c), k in zip(pair, ks))
    free = [average(end, a, b)[2] >= 0 for end in (0.0, 1.0)]
    free = ordered = free[0] & free[1]
    if units != (1.0, 1.0):
      ordered = free & in_order(lo, hi, ks)
    return a, b, in_lo & in_hi, free, ordered

  def average(s, a, b):
    return _averaged(s, a, b, lam, power, units)

  # All x that both smiles reach: any, where V falls to zero in a wing.
  ends = [
    _jets(q, np.array([-WIDE, WIDE] if lam is None else around(q)), lam, c)[0]
    for q, c in pair
  ]
  (a0, b0), (a1, b1) = ends
  x = np.unique(np.concatenate(own))
  x = x[~((x < np.fmax(a0, a1)) | (x > np.fmin(b0, b1)) | np.isnan(x))]
  s, table = np.linspace(0, 1, 33)[:, None], jets(x)

  def lowest(value, inner=False):
    """The least value(s, a, b)[1], its strike, weight and x."""

    def at(s, a, b, quoted, free, ordered):
      k, g = value(s, a, b)
      use = ordered if value is growth else free
      return k, np.where(use & quoted if inner else use, g, np.inf)

    g = at(s, *table)[1]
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
      k, g = at(ws[:, :, None], *jets(ys[:, None]))
      m, n = np.unravel_index(g.reshape(len(i), -1).argmin(axis=1), (9, 9))
      w, y, k, g = ws[each, m], ys[each, n], k[each, m, n], g[each, m, n]
    j = g.argmin()
    return float(g[j]), k[j], w[j], y[j : j + 1]

  def dense(s, a, b):
    return average(s, a, b)[::2]

  def growth(s, a, b):
    return _growth(s, a, b, power, units)

  g, k, w, y = lowest(dense)
  at, v, _ = average(w, *table[:2])
  out = dict(
    g=g,
    z=float(k / v[np.abs(at).argmin()]),
    quoted=bool(jets(y)[2][0]),
    inner=lowest(dense, inner=True)[0],
  )
  if units != (1.0, 1.0):
    out |= dict(
      growth=lowest(growth)[0], growth_inner=lowest(growth, inner=True)[0]
    )
  return out


def densities(lo, hi, rules=AVERAGES):
  """For each of the `rules` in AVERAGES, over all its weights and strikes, far
  into both wings, but only where the two smiles have no arbitrage of their own
  at the strikes that are averaged (`_least`):

  - `g_`, the least g of its averages, -inf if one of them is no function of
    the strike;
  - `z_`, the place of this least g, as a strike over the V(0) of the average;
  - `quoted_`, whether the two strikes averaged there lie between the quotes of
    their smiles;
  - `inner_`, the least g where both of them do, inf if they never do;
  - for `shape` and `white`, `growth_` and `growth_inner_`: the same two values
    for d log V^2 / d log U^2 at a fixed strike, where U^2 is the variance at
    the money of `shape` and the time of `white`. Under the other rules no
    total variance falls between two ordered smiles, as long as the average is
    a function of the strike.

  The level of `white` is its own, a power of time. The search takes 33 weights
  and a grid of strikes, then zooms in on the lowest dips."""
  out = {}
  for rule, (lam, power) in AVERAGES.items():
    if rule in rules:
      unit = UNITS.get(rule, lambda _: 1.0)
      found = _least(lo, hi, lam, power, (unit(lo), unit(hi)))
      out |= {f"{part}_{rule}": x for part, x in found.items()}
  return out
