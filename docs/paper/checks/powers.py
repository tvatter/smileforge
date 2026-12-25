"""Averages of powers of the volatility along rays, total variance included.

Run with `uv run docs/paper/checks/powers.py`. For total variance w = V^2
the script proves the sum of squares that makes the density factor concave
where -k (V^2)' <= 24. For X = v^rho the factor is, up to dv/dX, equal to
X'' + E(X, X'). The script proves the determinant of the second derivatives
of E for every rho: X, v = X^(1/rho) and t = v'/v = X' / (rho X) are variables
with the right partial derivatives, so every function stays rational, and rho
is a variable too. The logarithm (rho = 0) is done on its own. Last, it tests
total variance on random rational jets in the largest set where E is concave.
"""

import random
from fractions import Fraction as Q

from algebra import R, prove, var

y, v, p, q = var("y v p q")
psi = (v + y * p) * (1 - p**2 / 4) - 2 * p**2 / v + q

# Total variance: w = v^2 with derivatives w1, w2 on the ray, s = -y w1.
w, w1, a, b = var("w w1 a b")
E = (2 * w + y * w1) * (1 - w1**2 / (16 * w)) - 3 * w1**2 / (2 * w)
u, u1, u2 = v**2, 2 * v * p, 2 * p**2 + 2 * v * q
prove(
  "w: 2 v Psi = w'' + E(w, w')",
  2 * v * psi,
  u2 + (2 * u + y * u1) * (1 - u1**2 / (16 * u)) - 3 * u1**2 / (2 * u),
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


Ew, Ep = E.diff("w"), E.diff("w1")
prove(
  "w: sum of squares",
  Ew.diff("w") * a**2 + 2 * Ew.diff("w1") * a * b + Ep.diff("w1") * b**2,
  -(24 - s) / (8 * w) * (w1 / w * a - (48 - 3 * s) / (48 - 2 * s) * b) ** 2
  - last(w, s) / (8 * w * (24 - s)) * b**2,
)

# Any power c: v' = v t and v'' = v (X'' / (c X) + (1 - c) t^2).
t, X, c = var("t X c")
E = c * X * ((1 + y * t) * (1 - v**2 * t**2 / 4) - (1 + c) * t**2)


def dX(f: R) -> R:
  """Partial derivative in X at fixed X'."""
  return f.along(X=1, v=v / (c * X), t=-t / X)


def dXp(f: R) -> R:
  """Partial derivative in X' at fixed X."""
  return f.diff("t") / (c * X)


prove(
  "power: E is the density factor without X''",
  c * X * ((v + y * v * t) * (1 - (v * t) ** 2 / 4) / v - 2 * t**2)
  + c * X * (1 - c) * t**2,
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
  "power 1: the bound is (near)", (h**2 * bound).at(c=1), h * (24 - v**2 * h)
)
prove(
  "power 2: the bound is the factor of the last square",
  v**2 * bound.at(c=2),
  last(v**2, -2 * y * v**2 * t),
)

# In strikes, with D = -k (V^2)' = 2 w (h - 1). The larger root of the bound in
# D is 48 - 4 w + 4 r with r^2 = w^2 - 12 w + 144.
D, r = var("D r")
level = (h**2 * bound).at(c=2, v=0)  # the part without the volatility
hD = 1 + D / (2 * w)
prove("power 2: the part without the volatility", level, 48 * h)
prove(
  "power 2: the bound for -k (V^2)' at the total variance w",
  48 * hD - w * (hD - 1) * (hD + 3),
  (192 * w - 8 * (w - 12) * D - D**2) / (4 * w),
)
root = 48 - 4 * w + 4 * r
prove(
  "power 2: its root",
  192 * w - 8 * (w - 12) * root - root**2,
  16 * (w**2 - 12 * w + 144 - r**2),
)

# The logarithm: X = log v, X' = t, and dv/dX = v.
E = (1 + y * t) * (1 - v**2 * t**2 / 4) - t**2
prove(
  "logarithm: E is the density factor without X''",
  (v + y * v * t) * (1 - (v * t) ** 2 / 4) / v - 2 * t**2 + t**2,
  E,
)
Ex, Et = E.along(v=v), E.diff("t")
prove(
  "logarithm: second derivative in X'",
  Et.diff("t"),
  -(4 + v**2 * (3 * j - 2)) / 2,
)
prove(
  "logarithm: determinant",
  Ex.along(v=v) * Et.diff("t") - Ex.diff("t") ** 2,
  t**2 * v**2 * (8 * j - v**2 * (1 - 2 * j + 3 * j**2)) / 4,
)

rng = random.Random(2)


def jet(ray: Q) -> tuple | None:
  """Total variance on the ray with zero density, inside the bound."""
  w, w1 = Q(rng.randint(1, 60000), 1000), Q(rng.randint(-60000, 60000), 1000)
  z = ray * w1
  if w + z / 2 <= 0 or 48 * w + 24 * z + 2 * w * z + 3 * z * z / 4 < 0:
    return None
  return w, w1, -density(ray, w, w1, Q(0))


def density(ray: Q, w: Q, w1: Q, w2: Q) -> Q:
  """2 v Psi, a rational function of the total variance and its jet."""
  return (
    (2 * w + ray * w1) * (1 - w1 * w1 / (16 * w)) - 3 * w1 * w1 / (2 * w) + w2
  )


done = large = 0
while done < 60_000:
  ray, share = Q(rng.randint(-5000, 5000), 1000), Q(rng.randint(1, 99), 100)
  jets = jet(ray), jet(ray)
  if None in jets:
    continue
  mean = [(1 - share) * m + share * n for m, n in zip(*jets)]
  if density(ray, *mean) < 0:
    raise SystemExit(f"FAILED: total variance at y = {ray}, {jets}")
  done += 1
  large += max(m[0] for m in jets) > 24
print(f"w: {done} averages, {large} with w > 24, no negative density")
