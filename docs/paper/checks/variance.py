"""Averages of the total variance along rays (thm:variance).

For w = V^2 the script proves the sum of squares that makes the density factor
concave, first where -k w' <= 24, and then in the largest such set, which is
-k w' <= A(w) = 48 - 4 w + 4 (w^2 - 12 w + 144)^(1/2). It proves what the text
says on A, and that the condition of averages of V, V^2 - k V V' <= 24, implies
this one. Last, it averages random rational smiles on a ray in this set.
"""

import random
from fractions import Fraction as Q

from tools import draw, points, prove, psi, var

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

# In strikes, with D = -k (V^2)' = 2 w s / (2 w - s). The larger root of the
# bound in D is A(w) = 48 - 4 w + 4 r with r^2 = w^2 - 12 w + 144.
r = var("r")[0]


def bound(D):
  """Positive for D between 0 and A(w)."""
  return 192 * w - 8 * (w - 12) * D - D**2


prove("w: -k (V^2)' = 2 w s / (2 w - s)", w * s / J, 2 * w * s / (2 * w - s))
prove(
  "w: the bound in strikes has the sign of the last factor",
  bound(w * s / J),
  16 * w**2 * last(w, s) / (2 * w - s) ** 2,
)
square = w**2 - 12 * w + 144
prove("w: its root A(w)", bound(48 - 4 * w + 4 * r), 16 * (square - r**2))
prove("w: r > w - 6, so A decreases", square - (w - 6) ** 2, 108)
prove(
  "w: A(w) - 24 = 432 / (r + w - 6), which tends to 0",
  (24 - 4 * w + 4 * r) * (r + w - 6),
  432 + 4 * (r**2 - square),
)
prove(
  "w: 4 r > 2 w, so A(w) > 48 - 2 w",
  16 * square - 4 * w**2,
  12 * (w - 8) ** 2 + 1536,
)
prove(
  "w: on a ray, w >= 3 s / 8 - 3 + 72 / (24 - s)",
  last(w, s) / (2 * (24 - s)),
  w - (3 * s / 8 - 3 + 72 / (24 - s)),
)
for name, end, value in (("2 w", 2 * w, -(w**2)), ("24", Q(24), -144)):
  prove(f"w: the last factor at s = {name}", last(w, end), value)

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
