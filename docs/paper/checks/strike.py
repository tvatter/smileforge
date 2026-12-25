# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Averages at fixed strike: the exact criterion, one event, impossibility.

Run with `uv run docs/paper/checks/strike.py`. The first part proves the
identities by exact algebra. The second checks with 60 digits, on random
events, the bounds behind the proposition on one event and its conclusion.
The third builds two ordered smiles from three points, as in the proof of the
impossibility theorem, and finds butterflies of negative value in the averages
of V, V^2 and log V at fixed strike.
"""

import random
from fractions import Fraction as Q

from algebra import R, prove, var
from mpmath import e, exp, log, mp, mpf, ncdf, npdf, nstr, sqrt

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

# One event after a flat smile v0. The smile V has the slope P at the strike
# and h1 = 1 - k P / V, and its density function is g1.
v0, V, P = var("v0 V P")
ratio, hV = V / v0, 1 - k * P / V


def durrleman(v, slope, curve):
  return (1 - k * slope / v) ** 2 - v**2 * slope**2 / 4 + v * curve


curve = (g1 - hV**2 + V**2 * P**2 / 4) / V  # the second derivative of V
v = (1 - u) * v0 + u * V
t = u * v / V
h = (1 - u + u * ratio * hV) / (1 - u + u * ratio)
prove("one event, averages of V: the value of h", h, 1 - k * u * P / v)
prove(
  "one event, averages of V: the value of g",
  durrleman(v, u * P, u * curve),
  t * g1 + h**2 - t * hV**2 + u * v * P**2 / 4 * (V - u * v),
)
mix = (1 - u) * v0**2 + u * V**2
wk, wkk = 2 * u * V * P, 2 * u * (P**2 + V * curve)
dens = (1 - k * wk / (2 * mix)) ** 2 + wkk / 2
dens -= wk**2 / 4 * (1 / mix + R.of(1) / 4)
h = (1 - u + u * ratio**2 * hV) / (1 - u + u * ratio**2)
prove("one event, averages of V^2: the value of h", h, 1 - k * wk / (2 * mix))
prove(
  "one event, averages of V^2: the value of g",
  dens,
  u * g1
  + h**2
  - u * hV**2
  + u * (1 - u) * V**2 * P**2 * (v0**2 / (V**2 * mix) + R.of(1) / 4),
)
# The same price at another volatility s: m = N(-x) / phi(x) at x = -d2, and
# the log strike moves at the rate 1 / m. In units of e^ka phi(x), A = e^ka
# N(-x) is m and moves at the rate 1 - x'.
ka, s, m = var("ka s m")
x = ka / s + s / 2
move = 1 / (m * s) - ka / s**2 + R.of(1) / 2
prove(
  "one event: s A moves at the rate (m^2 + x m - 1) / m",
  m + s * (1 - move),
  (m**2 + x * m - 1) / m,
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

# Both halves of the criterion, exactly, on random data next to its border:
# a and b are the roots of g0 and g1 / r, and share is s_*.
rng, done = random.Random(4), [0, 0]
while min(done) < 1000:
  at = dict(
    k=Q(rng.randint(-300, 300), 100),
    w0=Q(rng.randint(1, 400), 100),
    r=1 + Q(rng.randint(1, 300), 100),
  )
  tilt = [Q(rng.randint(1, 400), 100) for _ in range(2)]
  if not at["k"] or tilt[0] == tilt[1]:
    continue
  at["p0"] = 2 * at["w0"] * (1 - tilt[0]) / at["k"]
  at["p1"] = 2 * at["w0"] * at["r"] * (1 - tilt[1]) / at["k"]
  most = beta.at(u=0, **at)
  most = most.num.get((), Q(0)) / most.den[()]  # beta(1)
  if most <= 0:
    continue
  share = rng.choice([Q(0), Q(rng.randint(1, 99), 100)])
  root = Q(float(most) ** 0.5 * rng.uniform(0.8, 1.1)).limit_denominator(1000)
  a, b = share * root, (1 - share) * root
  slack = (1 - 1 / at["r"]) * (
    (tilt[0] - tilt[1]) ** 2 + (at["p1"] - at["p0"]) ** 2 / 16
  )
  over = most - root**2
  safe = over <= 0
  if not safe and over <= share * slack:
    continue  # between the two halves
  if safe:
    z = Q(rng.randint(1, 99), 100)
  else:  # where the proof finds a negative density
    z = share or min(Q(1, 2), over / (slack + 2 * root**2)) / 2
  weight = z / (at["r"] * (1 - (1 - 1 / at["r"]) * z))
  value = g.at(u=weight, g0=a**2, g1=at["r"] * b**2, **at)
  if (value.num.get((), Q(0)) / value.den[()] >= 0) != safe:
    raise SystemExit("FAILED: the criterion")
  done[safe] += 1
print(f"criterion: {done[1]} pairs inside are safe, {done[0]} outside fail")

mp.dps = 60


def black(k, V):
  return ncdf(-k / V + V / 2) - e**k * ncdf(-k / V - V / 2)


def implied(k, price):
  low, high = mpf("1e-4"), mpf(40)
  for _ in range(200):
    mid = (low + high) / 2
    low, high = (mid, high) if black(k, mid) < price else (low, mid)
  return (low + high) / 2


rng = random.Random(9)
exercise, slopes, density, wide, count = [mpf(0)] * 2 + [mpf(9), 0, 0]
while count < 400:
  vol = mpf(rng.randint(2, 300)) / 100
  prob = mpf(rng.randint(1, 99)) / 100
  gap = vol * rng.randint(1, 80) / 10
  top = -log(prob + (1 - prob) * exp(-gap))
  law = [(prob, top), (1 - prob, top - gap)]
  m = rng.uniform(-3, 3) * vol + rng.choice([top, top - gap])
  price = sum(q * exp(j) * black(m - j, vol) for q, j in law)
  if min(price, price - 1 + e**m, 1 - price) < mpf("1e-30") or abs(m) < 1e-3:
    continue
  size = implied(m, price)
  tail = sum(q * ncdf(-(m - j) / vol - vol / 2) for q, j in law)
  mass = sum(q * npdf((m - j) / vol + vol / 2) for q, j in law) / vol
  d2 = -m / size - size / 2
  P1 = (ncdf(d2) - tail) / npdf(d2)
  h1 = 1 - m * P1 / size
  dens = size * mass / npdf(d2)
  bend = (dens - h1**2 + (size * P1 / 2) ** 2) / size
  if m > 0:
    exercise = max(exercise, tail / ncdf(d2) * vol / size)
  slopes = max(slopes, h1 * vol / size)
  for i in range(1, 20):
    c = mpf(i) / 20
    # The average of V, then that of V^2, each with two derivatives.
    a = (1 - c) * vol + c * size
    b = sqrt((1 - c) * vol**2 + c * size**2)
    b1 = c * size * P1 / b
    b2 = (c * (P1**2 + size * bend) - b1**2) / b
    for z, z1, z2 in ((a, c * P1, c * bend), (b, b1, b2)):
      density = min(density, (1 - m * z1 / z) ** 2 - (z * z1 / 2) ** 2 + z * z2)
  wide += size > sqrt(mpf(6))
  count += 1
if max(exercise, slopes) > 1 or density < 0:
  raise SystemExit("FAILED: one event")
print(
  f"one event, {count} cases, {wide} with V^2 > 6: P(S > K) V0 / (V N(d2)) is"
  f" at most {nstr(exercise, 4)},\n  h1 V0 / V at most {nstr(slopes, 4)}, and"
  f" the least g of an average is {nstr(density, 3)}"
)

mp.dps = 30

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
