"""Averages of log V and of small powers along rays (prop:log, prop:money).

With X = log V on a ray, r = X' and j = 1 + y r, the density factor divided by
V is X'' + E(X, r). The script proves the determinant of the second derivatives
of E, and what the proof says on the bound V^2 <= 8 j / (3 j^2 - 2 j + 1): its
logarithm is concave up to j = 1, where its tangent is log 4 + 1 - j. Then it
averages random smiles on a ray, in floats: two with the first condition, which
is this bound and the tangent, or two with the second one, for the wings.

Two examples show what goes wrong without the conditions. At the money, averages
of V^c with c < 1 are safe up to V^2 = 4 (c + 1) (c + 2) / (2 - c), and never
if c <= -1 (prop:money). Just above this level two smiles next to a flat one
have an average with a negative density at the money, and just below they do
not. And straight wings do not suffice for log V: the smiles V1^2 = 0.9 k - 1.4
and V2^2 = 1.9 k + 1.8 for k >= 5.9 have V = 2 and V = 6 on the ray k = 3 V. In
exact arithmetic both have a positive density at all these strikes, the density
of the average of log V with equal weights is negative on the ray, and those of
V and V^2 are not. Both pairs are completed to whole smiles by tangents and flat
smiles, and a butterfly on the average is priced with 50 digits.
"""

from fractions import Fraction as Q

import numpy as np
import sympy as sp
from mpmath import mp, mpf, nstr
from tools import (
  butterfly,
  call,
  density,
  meet,
  polygon,
  prove,
  psi,
  slopes,
  sqrt,
  tangent,
  var,
)

# w = V^2 has the derivative 2 w in X, so that d/dX = 2 w d/dw.
y, r, w, v, q, j, h, X2 = var("y r w v q j h X2")
E = (1 + y * r) * (1 - w * r**2 / 4) - r**2
prove(
  "Psi / V = X'' + E",
  psi(y, v, r * v, (X2 + r**2) * v) / v,
  X2 + E.subs(w, v**2),
)


def dX(f):
  return 2 * w * sp.diff(f, w)


J = 1 + y * r
prove("E_XX = -j w r^2", dX(dX(E)), -J * w * r**2)
prove("E_rr = -2 - w (3 j - 2) / 2", E.diff(r, 2), -2 - w * (3 * J - 2) / 2)
prove(
  "determinant of the second derivatives of E",
  dX(dX(E)) * E.diff(r, 2) - dX(E).diff(r) ** 2,
  w * r**2 * (2 * J - w / 4 * (3 * J**2 - 2 * J + 1)),
)
# At the money, in the direction (-1 / r, 1).
prove(
  "at the money: the second derivative w / 2 - 2",
  (dX(dX(E)) / r**2 - 2 * dX(E).diff(r) / r + E.diff(r, 2)).subs(y, 0),
  w / 2 - 2,
)
D = 3 * j**2 - 2 * j + 1
slope = 1 / j - D.diff(j) / D  # of the log of R = 8 j / D
prove("R(1) = 4", (8 * j / D).subs(j, 1), 4)
prove("log R has the slope -1 at j = 1", slope.subs(j, 1), -1)
cubic = 9 * j**3 + 9 * j**2 - 3 * j + 1
prove("log R: second derivative", slope.diff(j), (j - 1) * cubic / (j * D) ** 2)
prove(
  "its cubic is positive", cubic, 9 * j**3 + (3 * j - Q(1, 2)) ** 2 + Q(3, 4)
)
R = 8 * h / (h**2 - 2 * h + 3)
prove("R in terms of h = 1 / j", R, (8 * j / D).subs(j, 1 / h))
prove("R h <= 12", 12 - R * h, 4 * (h - 3) ** 2 / (h**2 - 2 * h + 3))

# Random pairs on a ray, with density zero or on straight wings.
rng, size = np.random.default_rng(4), 200_000


def rest(y, X, r):
  return (1 + y * r) * (1 - np.exp(2 * X) * r**2 / 4) - r**2


def mix(u, pair):
  return (1 - u) * pair[0] + u * pair[1]


def log_bound(j):
  return np.where(
    j <= 1, np.log(8 * j / (3 * j * j - 2 * j + 1)), np.log(4) + 1 - j
  )


u = rng.uniform(0, 1, size)
ray = rng.uniform(-6, 6, size)
near = np.where(rng.random(size) < 0.5, 1, 0.05)
j0 = np.exp(rng.uniform(-4, 1.8, size))
js = np.array([j0, j0 * np.exp(near * rng.uniform(-1, 1, size))])
slack = rng.exponential(0.05, (2, size)) * (rng.random((2, size)) < 0.5)
X, t = (log_bound(js) - slack) / 2, (js - 1) / ray
gap = rest(ray, mix(u, X), mix(u, t)) - mix(u, rest(ray, X, t))
print(f"first condition: E gains at least {gap.min():.0e} in {size} averages")
if gap.min() < -1e-10:
  raise SystemExit("FAILED: the first condition")
X = (np.log(8 * js / (3 * js**2 - 2 * js + 1)) + 0.1 * rng.random(size)) / 2
gap = rest(ray, mix(u, X), mix(u, t)) - mix(u, rest(ray, X, t))
print(f"  above the bound it loses in {np.mean(gap < 0):.0%} of them")
if gap.min() > -1e-3:
  raise SystemExit("FAILED: no loss above the first bound")

# Both sides of the second condition grow with the square of the slopes. So the
# slopes are scaled to its edge, and then to that of the theorem on V, which
# asks for v^2 r^2 / 4 + r^2 <= 1 on each smile.
ray = np.exp(rng.uniform(-3, 4, size))
X = rng.uniform(-3, 3, (2, size))
t = np.exp(rng.uniform(-2, 0, (2, size)))
grid = np.linspace(0, 1, 101)
pair = np.zeros(size)
for z in grid:
  pair = np.maximum(pair, np.exp(2 * mix(z, X)) * mix(z, t) ** 2)
pair = pair / 4 + (t**2).max(0)
own = (np.exp(2 * X) * t**2 / 4 + t**2).max(0)
for name, edge in (("second condition", pair), ("wings of the theorem", own)):
  r = t / np.sqrt(edge)
  value = rest(ray, mix(u, X), mix(u, r)) - ray * mix(u, r**3)
  print(f"{name}: Psi / V >= {value.min():.1e},", end=" ")
  print(f"negative for {np.mean(value < 0):.1%} of {size} averages")
  if value.min() < -1e-12 if edge is pair else value.min() > -1e-3:
    raise SystemExit(f"FAILED: {name}")

# Straight wings: the first strike and the ray.
start, y = Q(59, 10), Q(3)
wings = ((Q(-7, 5), Q(9, 10)), (Q(9, 5), Q(19, 10)))

# With V^2 = w = a + b k the density is a quadratic function of 1 / w.
a, b, k, V = var("a b k V")
w = V**2
V1, V2 = b / (2 * V), -(b**2) / (4 * V**3)
g = density((w - a) / b, V, V1, V2)
prove(
  "g on a straight wing",
  g,
  Q(1, 4) - b**2 / 16 + (a / 2 - b**2 / 4) / w + a**2 / (4 * w**2),
)
for a, b in wings:
  c0, c1, c2 = Q(1, 4) - b**2 / 16, a / 2 - b**2 / 4, a * a / 4
  # The least value for x = 1 / w from 0 to its value at the first strike.
  x = min(1 / (a + b * start), -c1 / (2 * c2))
  least = c0 + c1 * x + c2 * x * x
  print(f"V^2 = {a} + {b} k: g >= {float(least):.4f} for k >= 5.9")
  if c1 >= 0 or least <= 0:
    raise SystemExit("FAILED: a wing has a negative density")
a, b = (p - q for p, q in zip(wings[1], wings[0], strict=True))
if a + b * start < 0 or b < 0:
  raise SystemExit("FAILED: the wings are not ordered")

# On the ray y: V = 2 and 6, with two derivatives, and then those of log V.
jets = []
for (a, b), v in zip(wings, (Q(2), Q(6)), strict=True):
  if v * v != a + b * y * v or y * v < start:
    raise SystemExit("FAILED: the ray does not meet the wing at V")
  J = 2 * v - b * y  # the derivative of v^2 - b y v = a in v
  p = b * v / J
  q = 2 * p * (b - p) / J
  if psi(y, v, p, q) <= 0:
    raise SystemExit("FAILED: the density on the ray")
  jets.append((v, p, q))


def mean(f):
  return sum(f(*jet) for jet in jets) / 2


t, s = mean(lambda v, p, q: p / v), mean(lambda v, p, q: q / v - (p / v) ** 2)
square = jets[0][0] * jets[1][0]  # V^2 of the average of log V
# Psi / V = (1 + y t) (1 - V^2 t^2 / 4) - 2 t^2 + V'' / V, V'' / V = s + t^2.
value = (1 + y * t) * (1 - square * t**2 / 4) - t**2 + s
print(
  f"average of log V on the ray 3: g = {float(value / (1 + y * t) ** 3):.4f}"
)
if value >= 0:
  raise SystemExit("FAILED: no violation for averages of log V")
v, p, q = (mean(lambda *jet, i=i: jet[i]) for i in range(3))
if psi(y, v, p, q) <= 0:
  raise SystemExit("FAILED: averages of V")
w, w1 = mean(lambda v, p, q: v * v), mean(lambda v, p, q: 2 * v * p)
w2 = mean(lambda v, p, q: 2 * (p * p + v * q))
# 2 V Psi for the average of V^2.
if (2 * w + y * w1) * (1 - w1**2 / (16 * w)) - 3 * w1**2 / (2 * w) + w2 <= 0:
  raise SystemExit("FAILED: averages of V^2")

mp.dps = 50


def real(x):
  return mpf(x.numerator) / x.denominator


# Whole smiles: left of k = 5.9 the greater of the tangent there and of the
# call prices at a small constant volatility. `tangent` stops if the line does
# not have a slope in (-1, 0) and a value in (0, 1) at strike zero.
for a, b in wings:
  V = mp.sqrt(real(a + b * start))
  tangent(real(start), V, real(b) / (2 * V))

# The volatilities on three rays, and a butterfly on the average.
ray = 3 + mpf("1e-12") * np.arange(-1, 2)
v = [
  (real(b) * ray + sqrt((real(b) * ray) ** 2 + 4 * real(a))) / 2
  for a, b in wings
]
for name, V in (("log V", sqrt(v[0] * v[1])), ("V", (v[0] + v[1]) / 2)):
  k = ray * V
  g = density(k[1], V[1], *(d[0] for d in slopes(k, V)))
  price = butterfly(k, V)[0] / call(k[1], V[1])
  print(f"average of {name}: g = {nstr(g, 4)},", end=" ")
  print(f"butterfly {nstr(price, 3)} of the call")
  if (price < 0) != (name == "log V") or (g < 0) != (name == "log V"):
    raise SystemExit(f"FAILED: averages of {name}")

# At the money, for averages of V^c, or of log V if c = 0: two points with
# density zero next to the value `flat` and the slope V' = X' / V^c = tilt. They
# differ in the direction with omega = 1 and zeta = z in eq:money-form.
tilt, size = mpf("0.01"), mpf("1e-7")


def money(c, z, w):
  """The quadratic form at (zeta, omega) = (z, 1)."""
  return (c + 2) / 2 * w * z**2 + 2 * w * z + 2 * (c + 1) + w / 2


def shift(c, flat, z, step):
  """The value and the slope of the point at this step in the direction."""
  grow = z * step / tilt
  if c == 0:
    return flat * mp.exp(grow), tilt + step
  return (
    flat * (1 + c * grow) ** (1 / c),
    (tilt + step * (1 + c * z)) / (1 + c * grow),
  )


cases = [
  (c, share * mp.sqrt(4 * (c + 1) * (c + 2) / (2 - c)), -2 / (c + 2))
  for c in map(mpf, ("0.5", "0", "-0.5"))
  for share in (mpf("1.05"), mpf("0.95"))
]
# From -1 down no volatility is safe.
cases += [(mpf(c), mpf("0.2"), mpf(-2)) for c in (-1, -2)]
for c, flat, z in cases:
  jets = sorted(shift(c, flat, z, side * size) for side in (1, -1))
  lines = [tangent(mpf(0), *jet) for jet in jets]
  low = jets[0][0] * (1 - mpf("1e-6"))
  both = polygon(low, lines[0]), polygon(low, *lines)
  ray = mpf("1e-13") * np.arange(-1, 2)
  v = [meet(f, lambda V, y=ray: y * V, flat / 2, 2 * flat) for f in both]
  most, least = -mp.inf, mp.inf
  for u in map(mpf, ("0.02", "0.5", "0.98")):
    if c == 0:
      V = v[0] ** (1 - u) * v[1] ** u
    else:
      V = ((1 - u) * v[0] ** c + u * v[1] ** c) ** (1 / c)
    k = ray * V
    g = density(k[1], V[1], *(d[0] for d in slopes(k, V))) / (u * (1 - u))
    if (butterfly(k, V)[0] < 0) != (g < 0):
      raise SystemExit("FAILED: a butterfly at the money")
    most, least = max(most, g), min(least, g)
  # Two smiles next to the flat one, in order.
  k = np.linspace(-1, 1, 4001)
  floats = [tuple(map(float, line)) for line in lines]
  both = polygon(float(low), floats[0]), polygon(float(low), *floats)
  level = float(flat)
  V = [meet(f, lambda V, k=k: k, level / 2, 2 * level) for f in both]
  far = max(abs(x / level - 1).max() for x in V)
  steep = max(abs(slopes(k, x)[0]).max() for x in V)
  print(f"power {nstr(c, 2)} at the money, next to V = {nstr(flat, 4)}:")
  print(
    f"  g / (u (1 - u)) is {nstr(least, 4)} to {nstr(most, 4)},",
    f"|V / flat - 1| <= {far:.1g}, |V'| <= {steep:.2g}",
  )
  want = 2 * size**2 * money(c, z, flat**2)
  if max(abs(most / want - 1), abs(least / want - 1)) > mpf("0.01"):
    raise SystemExit("FAILED: the density at the money")
  safe = c > -1 and flat**2 < 4 * (c + 1) * (c + 2) / (2 - c)
  if (most < 0) == safe or min(V[1] - V[0]) < -1e-12:
    raise SystemExit("FAILED: averages of small powers at the money")
  if far > 1e-3 or steep > 0.02:
    raise SystemExit("FAILED: the smiles are not close to a flat one")
