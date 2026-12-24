# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""24 is the best constant for averages of the volatility and the variance.

Run with `uv run docs/paper/checks/constant.py`. For averages of the
volatility the density factor at the money (y = 0) is
Psi = v - p^2 / R(v) + q with R(v) = 4 v / (v^2 + 8), and R has its
inflection point at v^2 = 24. For averages of the variance w = v^2, twice
v Psi is w'' + E(w, w'), and on the ray y = 1 with w' = -s the function E is
convex in w for s > 24. The script proves these identities and then builds,
for bounds ever closer to 24, two jets of zero density whose average has a
negative one. For the volatility it does the same on other rays, just outside
(near), in the direction given by the sum of squares. Last, it builds two
pairs of complete smiles as in the proof of the theorem, one with
V^2 - k V V' <= 25 and one with -k (V^2)' <= 25 at every strike, and prices a
butterfly of negative value on their averages. All of it is exact except the
last part, which has 60 digits.
"""

import random
from fractions import Fraction as Q

from algebra import prove, var
from mpmath import exp, mp, mpf, ncdf, npdf, nstr, sqrt

v, p, q, y = var("v p q y")


def psi(y, v, p, q):
  return (v + y * p) * (1 - p * p / 4) - 2 * p * p / v + q


def R(v):
  return 4 * v / (v * v + 8)


def E(w, s):
  """The function E of the proof on the ray y = 1, for the slope w' = -s."""
  return 2 * w - s - s * s / 8 + s * s * (s - 24) / (16 * w)


prove("at the money", psi(0, v, p, q), v - p**2 / R(v) + q)
prove(
  "inflection point at v^2 = 24",
  R(v).diff("v").diff("v"),
  8 * v * (v**2 - 24) / (v**2 + 8) ** 3,
)
s, t, d = var("s t d")
m = (s + t) / 2
r = (R(s) + R(t)) / 2
prove(
  "average of the jets (v, d R(v), d^2 R(v) - v)",
  psi(0, m, d * r, d**2 * r - m),
  d**2 * r * (1 - r / R(m)),
)
w2 = var("w2")[0]
prove(
  "variance on the ray y = 1",
  2 * v * psi(1, v, -s / (2 * v), w2 / (2 * v) - s**2 / (4 * v**3)),
  w2 + E(v**2, s),
)

print("two jets of zero density at the money, slopes R(v) / 10")
for low, high in ((490, 540), (490, 500), (4899, 4900), (489898, 489899)):
  n = 10 ** (len(str(low)) - 1)
  jets = [(Q(i, n), R(Q(i, n)) / 10) for i in (low, high)]
  jets = [(v, p, -psi(0, v, p, 0)) for v, p in jets]
  value = psi(0, *(sum(z) / 2 for z in zip(*jets)))
  if low * low < 24 * n * n or value >= 0:
    raise SystemExit("FAILED: no violation above 24")
  bounds = " and ".join(f"{float(v * v):.6f}" for v, _, _ in jets)
  print(f"  V^2 = {bounds}: density factor {float(value):.2e}")

print("two jets of zero density on the ray y = 1, same slope of the variance")
for n in (1, 10, 1000, 10**6):
  slope = 24 + Q(1, 2 * n)
  pair = [Q(2000 * n), Q(4000 * n)]
  largest = max(2 * w * slope / (2 * w - slope) for w in pair)
  value = E(sum(pair) / 2, slope) - sum(E(w, slope) for w in pair) / 2
  if largest > 24 + Q(1, n) or value >= 0:
    raise SystemExit("FAILED: no violation above 24")
  print(f"  -k (V^2)' <= {float(largest):.7f}: factor {float(value):.2e}")

# Other rays: a jet with v^3 = 24.5 (v + y p) and the direction in which the
# first square vanishes.
rng = random.Random(24)
done = 0
while done < 20_000:
  a, b = Q(rng.randint(50, 900), 100), Q(rng.randint(-190, 190), 100)
  if b == 0 or a * a == 8:
    continue
  ray = (2 * a**3 / 49 - a) / b
  if a + ray * b <= 0:
    continue
  step = Q(1, 10**4)
  move = (a - a**3 / 8) / b * step
  jets = [(a + i * move, b + i * step) for i in (-1, 1)]
  if min(z for z, _ in jets) <= 0:
    continue
  jets = [(v, p, -psi(ray, v, p, 0)) for v, p in jets]
  if psi(ray, *(sum(z) / 2 for z in zip(*jets))) >= 0:
    raise SystemExit(f"FAILED: no violation at y = {ray}, v = {a}, p = {b}")
  done += 1
print(f"other rays, v^3 = 24.5 (v + y p): {done} jets, all give a violation")

mp.dps = 60


def cover(k, V):
  """One minus the call price, which keeps its digits at any volatility."""
  return ncdf(k / V - V / 2) + exp(k) * ncdf(-k / V - V / 2)


def solve(f, low, high):
  """Root of an increasing function by bisection."""
  for _ in range(200):
    mid = (low + high) / 2
    low, high = (mid, high) if f(mid) < 0 else (low, mid)
  return (low + high) / 2


class Smile:
  """The larger of the call prices on a line and of those of a flat smile.

  The line passes through the price for the volatility v at the log strike k,
  with the slope of a smile that has the derivative V1 there.
  """

  def __init__(self, k, v, V1, drop):
    self.k, self.v, self.flat = k, v, sqrt(v * v - mpf(drop))
    d2 = -k / v - v / 2
    self.price, self.slope = cover(k, v), ncdf(d2) - npdf(d2) * V1

  def line(self, k):
    return self.price + self.slope * (exp(k) - exp(self.k))

  def end(self, side):
    """Where the line meets the prices of the flat smile, left or right."""

    def gap(t):
      k = self.k + side * t
      return self.line(k) / cover(k, self.flat) - 1

    return self.k + side * solve(gap, 0, 1)

  def at(self, k):
    """The total volatility and its slope at a strike on the line."""
    V = solve(lambda V: 1 - cover(k, V) / self.line(k), self.v / 2, 2 * self.v)
    d2 = -k / V - V / 2
    return V, (ncdf(d2) - self.slope) / npdf(d2)

  def inside(self, n):
    """Strikes, volatilities and slopes on the line, with both its ends."""
    left, right = self.end(-1), self.end(1)
    strikes = [left + (right - left) * i / n for i in range(n + 1)]
    return [(k, *self.at(k)) for k in strikes]

  def on(self, ray):
    """The total volatility on a ray that the line meets."""
    return solve(
      lambda V: 1 - cover(ray * V, V) / self.line(ray * V),
      self.flat,
      2 * self.v,
    )


def check(name, pair, bound, power, ray, step):
  """The bound at every strike, the order, and a butterfly of the average."""
  data = [z.inside(60) for z in pair]
  largest = max(bound(*z) for z in data[0] + data[1])
  if largest > 25:
    raise SystemExit("FAILED: the bound does not hold")
  if max(V for _, V, _ in data[0]) >= pair[1].flat:
    raise SystemExit("FAILED: the two smiles are not ordered")
  points = []
  for z in (ray - step, ray, ray + step):
    V = (sum(x.on(z) ** power for x in pair) / 2) ** (mpf(1) / power)
    points.append((exp(z * V), cover(z * V, V)))
  (K0, U0), (K1, U1), (K2, U2) = points
  weight = (K1 - K0) / (K2 - K0)
  value = (U1 - (1 - weight) * U0 - weight * U2) / U1
  if value >= 0:
    raise SystemExit("FAILED: no violation for the complete smiles")
  print(f"complete smiles: {name} is at most {nstr(largest, 6)}", end=", ")
  print(f"butterfly of the average {nstr(value, 3)} of the covered call")


levels = [mpf("4.9"), mpf("4.99")]
check(
  "V^2 - k V V'",
  [Smile(mpf(0), z, R(z) / z / 100, "1e-3") for z in levels],
  lambda k, V, V1: V * (V - k * V1),
  1,
  mpf(0),
  mpf("1e-4"),
)
slope = mpf("24.5")
levels = [mpf(30), mpf(60)]
check(
  "-k (V^2)'",
  [Smile(z, z, -slope / (2 * z * z - slope), "1e-3") for z in levels],
  lambda k, V, V1: -2 * k * V * V1,
  2,
  mpf(1),
  mpf("1e-6"),
)
