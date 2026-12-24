# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""24 is the best constant in condition (near).

Run with `uv run docs/paper/checks/constant.py`. At the money (y = 0) the
density factor is Psi = v - p^2 / R(v) + q with R(v) = 4 v / (v^2 + 8), and
R has its inflection point at v^2 = 24. The script proves the identities and
then builds, for bounds ever closer to 24, two jets of zero density whose
average has a negative one. It does the same on other rays, just outside
(near), in the direction given by the sum of squares. Last, it builds two
complete smiles as in the proof of the theorem, with V^2 - k V V' <= 25 at
every strike, and prices a butterfly of negative value on their average. All
of it is exact except the last part, which has 60 digits.
"""

import random
from fractions import Fraction as Q

from algebra import prove, var
from mpmath import e, mp, mpf, ncdf, npdf, nstr

v, p, q, y = var("v p q y")


def psi(y, v, p, q):
  return (v + y * p) * (1 - p * p / 4) - 2 * p * p / v + q


def R(v):
  return 4 * v / (v * v + 8)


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


def black(k, V):
  return ncdf(-k / V + V / 2) - e**k * ncdf(-k / V - V / 2)


def solve(f, low, high):
  """Root of an increasing function by bisection."""
  for _ in range(200):
    mid = (low + high) / 2
    low, high = (mid, high) if f(mid) < 0 else (low, mid)
  return (low + high) / 2


class Smile:
  """The larger of a line at the money and the prices of a flat smile."""

  def __init__(self, v, delta):
    self.v, self.flat = v, v * (1 - mpf("1e-4"))
    self.price = black(mpf(0), v)
    self.slope = -ncdf(-v / 2) + npdf(v / 2) * delta * R(v) / v

  def line(self, k):
    return self.price + self.slope * (e**k - 1)

  def at(self, k):
    """The total volatility and its slope at the log strike k."""
    if self.line(k) <= black(k, self.flat):
      return self.flat, mpf(0)
    V = solve(lambda V: black(k, V) - self.line(k), self.flat, 2 * self.v)
    d2 = -k / V - V / 2
    return V, (ncdf(d2) + self.slope) / npdf(d2)

  def on(self, ray):
    """The total volatility on a ray that the line meets."""
    return solve(
      lambda V: black(ray * V, V) - self.line(ray * V), self.flat, 2 * self.v
    )


pair = [Smile(mpf(z), mpf("0.01")) for z in ("4.9", "4.99")]
largest = mpf(0)
for i in range(-400, 401):
  k = mpf(i) / 2000 if abs(i) <= 300 else mpf(i) / 50
  (V0, P0), (V1, P1) = (z.at(k) for z in pair)
  largest = max(largest, V0 * (V0 - k * P0), V1 * (V1 - k * P1))
  if V0 > V1:
    raise SystemExit("FAILED: the two smiles are not ordered")
if largest > 25:
  raise SystemExit("FAILED: the bound does not hold")
points = []
for ray in (mpf("-1e-4"), mpf(0), mpf("1e-4")):
  V = sum(z.on(ray) for z in pair) / 2
  points.append((e ** (ray * V), black(ray * V, V)))
(K0, C0), (K1, C1), (K2, C2) = points
weight = (K1 - K0) / (K2 - K0)
value = (1 - weight) * C0 + weight * C2 - C1
if value >= 0:
  raise SystemExit("FAILED: no violation for the complete smiles")
print(f"complete smiles: V^2 - k V V' is at most {nstr(largest, 6)}", end=", ")
print(f"butterfly of the average {nstr(value, 3)}")
