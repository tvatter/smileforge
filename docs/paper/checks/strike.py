# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Averages at fixed strike: the exact criterion, one event, impossibility.

Run with `uv run docs/paper/checks/strike.py`. The first part proves the
identities by exact algebra. The second checks with 30 digits the two
monotone functions behind the proposition on one event, and its conclusion
on random events. The third builds two ordered smiles from three points, as
in the proof of the impossibility theorem, and finds butterflies of negative
value in the averages of V, V^2 and log V at fixed strike.
"""

import random
from fractions import Fraction as Q
from itertools import pairwise

from algebra import R, prove, var
from mpmath import e, exp, log, mp, mpf, ncdf, nstr, sqrt

k, w0, r, p0, p1, g0, g1, u = var("k w0 r p0 p1 g0 g1 u")

# Total variances w0 and w1 = r w0 at one strike, slopes p0 and p1. The
# density functions g0 and g1 fix the second derivatives.
w1 = r * w0


def shape(w, p):
  return 1 - k * p / (2 * w)


def rest(w, p):
  """The density function without the term w''/2."""
  return shape(w, p) ** 2 - p**2 / 4 * (1 / w + R.of(1) / 4)


w = (1 - u) * w0 + u * w1
p = (1 - u) * p0 + u * p1
g = rest(w, p) + (1 - u) * (g0 - rest(w0, p0)) + u * (g1 - rest(w1, p1))
h0, h1 = shape(w0, p0), shape(w1, p1)
y = w0 / w
la = u * w1 / w
beta = (
  (1 - 1 / r) * (h0**2 - h1**2)
  - w0 / 4 * (p0 / w0 - p1 / w1) ** 2
  + (h0 - h1) ** 2 * y
  - (p1 - p0) ** 2 / (16 * r * y)
)
prove("y = 1 - (1 - 1/r) la", y, 1 - (1 - 1 / r) * la)
prove(
  "criterion: g = la (1 - la) / y (g0 / la + (g1 / r) / (1 - la) - beta)",
  g * y,
  (1 - la) * g0 + la * g1 / r - la * (1 - la) * beta,
)

# One event after a flat smile: w0 is constant near the strike, u = s^2.
s, h = var("s h")
flat = (1 - s**2 + s**2 * r * h) / (1 - s**2 + s**2 * r)
prove(
  "one event: h - s h1 has the sign of 1 - s (h1 - 1) + s^2 h1 (r - 1)",
  flat - s * h,
  (1 - s) * (1 - s * (h - 1) + s**2 * h * (r - 1)) / (1 - s**2 + s**2 * r),
)
prove(
  "one event: the other terms are nonnegative",
  (g - u * g1).at(p0=0, g0=1)
  - (((1 - u) * w0 + u * w1 * shape(w1, p1)) / w) ** 2
  + u * shape(w1, p1) ** 2,
  u * (1 - u) * p1**2 / 4 * (w0 / (w1 * w) + R.of(1) / 4),
)


def compare(h0, h1, g0, g1, r, root, w0=Q(1, 100), k=1):
  """Le Floc'h's condition and ours, and the least g over the weights.

  The larger of h0 and h1 is h0, and root is the square root of g0 g1 / r.
  """
  if root**2 != g0 * g1 / r:
    raise ValueError("wrong root")
  w1 = r * w0
  p0, p1 = 2 * w0 * (1 - h0) / k, 2 * w1 * (1 - h1) / k
  left = (1 - 1 / r) * (h0**2 - h1**2) + (h0 - h1) ** 2
  right = g0 + g1 / r + 2 * root + w0 / 4 * (p0 / w0 - p1 / w1) ** 2
  right += (p1 - p0) ** 2 / (16 * r)
  at = dict(k=k, w0=w0, r=r, p0=p0, p1=p1, g0=g0, g1=g1)
  values = [g.at(u=Q(i, 100), **at) for i in range(1, 100)]
  values = [z.num.get((), Q(0)) / z.den[()] for z in values]
  return g0 >= h0**2 - h1**2, left <= right, min(values)


half = Q(1, 2)
for case, wanted in (
  ((Q(1), Q(1, 10), Q(99, 100), Q(0), Q(4), Q(0)), (True, False)),
  ((Q(1), half, Q(1, 5), Q(4), Q(5, 4), Q(4, 5)), (False, True)),
):
  first, second, least = compare(*case)
  if (first, second) != wanted or least < 0:
    raise SystemExit("FAILED: the two conditions do not compare as claimed")
print("criterion: neither Le Floc'h's Corollary 2 nor ours contains the other")

mp.dps = 30


def mills(x):
  return ncdf(-x) * sqrt(2 * mp.pi) * exp(x * x / 2)


def ratio(k, s):
  """Call price divided by vega, at total volatility s."""
  return mills(k / s - s / 2) - mills(k / s + s / 2)


ks = [mpf(i) / 20 for i in range(1, 121)]
for s2 in range(1, 13):
  s = sqrt(mpf(s2))
  f = [m * m * ratio(m, s) for m in ks]
  if any(b < a for a, b in pairwise(f)):
    raise SystemExit("FAILED: k^2 D is not monotone")
for m in ks[::4]:
  f = [(mpf(i) / 40) ** 3 / ratio(m, mpf(i) / 40) for i in range(4, 98)]
  if any(b < a for a, b in pairwise(f)):
    raise SystemExit("FAILED: s^3 / D is not monotone")
print("one event: k^2 D and s^3 / D increase, on a grid with s^2 <= 12 and 6")


def black(k, V):
  return ncdf(-k / V + V / 2) - e**k * ncdf(-k / V - V / 2)


def implied(k, price):
  low, high = mpf("1e-4"), mpf(12)
  for _ in range(105):
    mid = (low + high) / 2
    low, high = (mid, high) if black(k, mid) < price else (low, mid)
  return (low + high) / 2


rng = random.Random(9)
largest, count = mpf(0), 0
while count < 400:
  vol = mpf(rng.randint(2, 60)) / 100
  prob = mpf(rng.randint(2, 98)) / 100
  gap = vol * rng.randint(1, 80) / 10
  top = -log(prob + (1 - prob) * exp(-gap))
  law = [(prob, top), (1 - prob, top - gap)]
  m = rng.uniform(-3, 3) * vol + rng.choice([top, top - gap])
  price = sum(q * exp(j) * black(m - j, vol) for q, j in law)
  if min(price, price - 1 + e**m) < mpf("1e-18") or abs(m) < 1e-3:
    continue
  V = implied(m, price)
  tail = sum(q * ncdf(-(m - j) / vol - vol / 2) for q, j in law)
  d2 = -m / V - V / 2
  slope = (ncdf(d2) - tail) * sqrt(2 * mp.pi) * exp(d2 * d2 / 2)
  if V * V > 6:
    continue
  largest = max(largest, (1 - m * slope / V) / (V / vol) ** 2)
  count += 1
if largest > 1:
  raise SystemExit("FAILED: h1 > w1 / w0 after one event")
print(
  f"one event: h1 / (w1 / w0) is at most {nstr(largest, 4)} in {count} cases"
)

# Impossibility: the lines from the prices x < y at the strike 1.2 to the
# price z at the strike 3 are the calls of two ordered smiles in between.
K, far = mpf("1.2"), mpf(3)
x, z = black(log(K), mpf("0.1")), mpf("1e-4")
top = black(log(K), mpf("0.4"))
for a in (x, top):
  slope = (z - a) / (far - K)
  if not (-1 < slope < 0 < a - slope * K < 1):
    raise SystemExit("FAILED: a line is not admissible")
strikes = [K + (far - K) * i / 40 for i in range(41)]
vols = [
  [implied(log(q), a + (z - a) * (q - K) / (far - K)) for a in (x, top)]
  for q in strikes
]
for name, mean in (
  ("V", lambda a, b: (a + b) / 2),
  ("V^2", lambda a, b: sqrt((a * a + b * b) / 2)),
  ("log V", lambda a, b: sqrt(a * b)),
):
  C = [black(log(q), mean(*v)) for q, v in zip(strikes, vols)]
  worst = min((C[i - 1] + C[i + 1]) / 2 - C[i] for i in range(1, 40))
  if worst >= 0:
    raise SystemExit(f"FAILED: no violation for {name}")
  print(f"{name} at fixed strike: butterfly {nstr(worst, 3)}")
