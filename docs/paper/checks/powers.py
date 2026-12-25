"""Averages of V^2, of log V and of other powers of V along rays.

For the total variance w = V^2 (thm:variance) the script proves the sum of
squares that makes the density factor concave where -k (V^2)' <= 24. For
X = v^rho (prop:powers) the factor is, up to dv/dX, equal to X'' + E(X, X').
The script proves the determinant of the second derivatives of E for every
rho: X, v = X^(1/rho) and t = v'/v = X' / (rho X) are variables with the right
partial derivatives, so every function stays rational, and rho is a variable
too. The logarithm (rho = 0) is done on its own, with the condition that makes
its averages safe (cor:log). Last, it averages random rational smiles on a ray,
V^2 in the largest set where E is concave and log V under this condition.
"""

import random
from fractions import Fraction as Q

import sympy as sp
from tools import along, draw, points, prove, psi, var

y, v, p, q = var("y v p q")

# Total variance: w = v^2 with derivatives w1, w2 on the ray, s = -y w1.
w, w1, w2, a, b = var("w w1 w2 a b")


def variance(y, w, w1, w2):
  """2 v Psi as a function of the total variance and its derivatives."""
  return (2 * w + y * w1) * (1 - w1**2 / (16 * w)) - 3 * w1**2 / (2 * w) + w2


E = variance(y, w, w1, 0)
prove(
  "w: 2 v Psi = w'' + E(w, w')",
  2 * v * psi(y, v, p, q),
  variance(y, v**2, 2 * v * p, 2 * p**2 + 2 * v * q),
)
s = -y * w1
J = (2 * w - s) / 2  # v dk/dy
prove(
  "w: 24 + k (V^2)' has the sign of w (24 - s) - 12 s",
  24 - w * s / J,
  (w * (24 - s) - 12 * s) / J,
)


def last(w, s):
  """The factor of the last square, positive where -k (V^2)' <= 24."""
  return 2 * (w * (24 - s) - 12 * s) + 3 * s**2 / 4


prove(
  "w: sum of squares",
  E.diff(w, 2) * a**2 + 2 * E.diff(w, w1) * a * b + E.diff(w1, 2) * b**2,
  -(24 - s) / (8 * w) * (w1 / w * a - (48 - 3 * s) / (48 - 2 * s) * b) ** 2
  - last(w, s) / (8 * w * (24 - s)) * b**2,
)

# Any power c: v' = v t and v'' = v (X'' / (c X) + (1 - c) t^2).
t, X, c = var("t X c")
E = c * X * ((1 + y * t) * (1 - v**2 * t**2 / 4) - (1 + c) * t**2)


def dX(f):
  """Partial derivative in X at fixed X'."""
  return along(f, X=1, v=v / (c * X), t=-t / X)


def dXp(f):
  """Partial derivative in X' at fixed X."""
  return f.diff(t) / (c * X)


prove(
  "power: E is the density factor without X''",
  c * X * (psi(y, v, v * t, 0) / v + (1 - c) * t**2),
  E,
)
j = 1 + y * t  # 1 / h, with h = 1 - k V'/V
bound = 4 * (1 + c) * (2 + c) * j - v**2 * (
  1 + 2 * (c - 1) * j - 3 * (c - 1) * j**2
)
det = dX(dX(E)) * dXp(dXp(E)) - dX(dXp(E)) ** 2
prove("power: determinant", det, t**2 * v**2 * bound / (4 * c**2 * X**2))
curvature = 4 * (1 + c) + v**2 * (3 * j - 2)
prove("power: second derivative in X'", dXp(dXp(E)), -curvature / (2 * c * X))
h = 1 / j
prove(
  "power: the bound in strikes",
  h**2 * bound,
  4 * (1 + c) * (2 + c) * h - v**2 * (h**2 + 2 * (c - 1) * h - 3 * (c - 1)),
)
prove(
  "power 1: the bound is V^2 h <= 24",
  (h**2 * bound).subs(c, 1),
  h * (24 - v**2 * h),
)
prove(
  "power 2: the bound is the factor of the last square",
  v**2 * bound.subs(c, 2),
  last(v**2, -2 * y * v**2 * t),
)

# In strikes, with D = -k (V^2)' = 2 w (h - 1). The larger root of the bound in
# D is 48 - 4 w + 4 r with r^2 = w^2 - 12 w + 144.
D, r = var("D r")
hD = 1 + D / (2 * w)
prove(
  "power 2: the part without the volatility",
  (h**2 * bound).subs({c: 2, v: 0}),
  48 * h,
)
prove(
  "power 2: the bound for -k (V^2)' at the total variance w",
  48 * hD - w * (hD - 1) * (hD + 3),
  (192 * w - 8 * (w - 12) * D - D**2) / (4 * w),
)
root = 48 - 4 * w + 4 * r
square = w**2 - 12 * w + 144
prove(
  "power 2: its root A(w)",
  192 * w - 8 * (w - 12) * root - root**2,
  16 * (square - r**2),
)
prove("power 2: r > w - 6, so A decreases", square - (w - 6) ** 2, 108)
prove(
  "power 2: 4 r > 2 w, so A(w) > 48 - 2 w",
  16 * square - 4 * w**2,
  12 * ((w - 8) ** 2 + 128),
)
prove(
  "power 2: on a ray, w >= 3 s / 8 - 3 + 72 / (24 - s)",
  last(w, s) / (2 * (24 - s)),
  w - (3 * s / 8 - 3 + 72 / (24 - s)),
)


# The logarithm: X = log v, X' = t, and dv/dX = v.
def logarithm(y, v, t, x2):
  """Psi / v as a function of v and of the derivatives t and x2 of log v."""
  return (1 + y * t) * (1 - v**2 * t**2 / 4) - t**2 + x2


E = logarithm(y, v, t, 0)
prove(
  "logarithm: E is the density factor without X''",
  psi(y, v, v * t, 0) / v + t**2,
  E,
)
Ex, Et = along(E, v=v), E.diff(t)
prove(
  "logarithm: second derivative in X'",
  Et.diff(t),
  -(4 + v**2 * (3 * j - 2)) / 2,
)


def room(v, j):
  """The factor of the determinant, not negative under eq:log."""
  return 8 * j - v**2 * (1 - 2 * j + 3 * j**2)


prove(
  "logarithm: determinant",
  along(Ex, v=v) * Et.diff(t) - Ex.diff(t) ** 2,
  t**2 * v**2 * room(v, j) / 4,
)
# The bound is a condition on V and h, which is easier to meet at a lower V. On
# a ray, V <= c and an interval of h are a convex set of pairs (X, X').
strikes = h**2 * room(v, j)
prove(
  "logarithm: the bound in strikes",
  strikes,
  8 * h - v**2 * (h**2 - 2 * h + 3),
)
prove(
  "logarithm: it decreases in V",
  strikes.diff(v),
  -2 * v * ((h - 1) ** 2 + 2),
)
prove(
  "logarithm: at V = 4/3 it is positive for h between 1/2 and 6",
  strikes.subs(v, Q(4, 3)),
  Q(8, 9) * (2 * h - 1) * (6 - h),
)
# The whole set is not convex: its edge, as log v^2, is convex in j for j >= 1.
i = sp.Symbol("i")
edge = sp.log(8 * i / (3 * i**2 - 2 * i + 1))
prove(
  "logarithm: the second derivative of the edge",
  sp.cancel(edge.diff(i, 2)),
  (i - 1)
  * (9 * i**3 + 9 * i**2 - 3 * i + 1)
  / (i * (3 * i**2 - 2 * i + 1)) ** 2,
)

rng = random.Random(2)
done = large = 0
while done < 10_000:
  ray, u = draw(rng, -5, 5), Q(rng.randint(1, 99), 100)
  jets = points(rng, 2, (0, 60), (-60, 60))
  if any(w <= 0 or 2 * w + ray * w1 <= 0 for w, w1 in jets):
    continue
  if any(last(w, -ray * w1) < 0 for w, w1 in jets):
    continue
  jets = [(w, w1, -variance(ray, w, w1, 0)) for w, w1 in jets]
  if variance(ray, *((1 - u) * m + u * n for m, n in zip(*jets))) < 0:
    raise SystemExit(f"FAILED: total variance at y = {ray}, {jets}")
  done += 1
  large += max(m[0] for m in jets) > 24
print(f"w: {done} averages, {large} with w > 24, no negative density")

# With v = a^4, here between 0.3 and 2.4, the averages of log v with the weights
# 1/4, 1/2 and 3/4 stay rational. Both smiles meet the bound at the greater
# volatility c.
done = large = 0
while done < 10_000:
  ray, n = draw(rng, -5, 5), rng.randint(1, 3)
  (a, j0), (b, j1) = points(rng, 2, (3, 5), (0, 4))
  a, b = a / 4, b / 4
  c = max(a, b) ** 4
  if not ray * j0 * j1 or min(room(c, j0), room(c, j1)) < 0:
    continue
  slopes = [(j - 1) / ray for j in (j0, j1)]
  curves = [-logarithm(ray, m**4, t, 0) for m, t in zip((a, b), slopes)]
  t, x2 = (((4 - n) * m[0] + n * m[1]) / 4 for m in (slopes, curves))
  if logarithm(ray, a ** (4 - n) * b**n, t, x2) < 0:
    raise SystemExit(f"FAILED: log V at y = {ray}")
  done += 1
  large += c > Q(4, 3)
print(f"log V: {done} averages, {large} with V > 4/3, no negative density")
