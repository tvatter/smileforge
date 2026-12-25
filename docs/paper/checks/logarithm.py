"""Averages of log V along rays can fail on straight wings (sec:strike).

The smiles are V0^2 = 0.9 k - 1.4 and V1^2 = 1.9 k + 1.8 for k >= 5.9. On the
ray k = 3 V they have V = 2 and V = 6. In exact arithmetic the script checks
that both have a positive density at all these strikes, that the density of
the average of log V with equal weights is negative on the ray, and that those
of V and V^2 are not. It completes the wings to whole smiles by the tangent at
k = 5.9 and a flat smile. With 50 digits it prices a butterfly on the average.
"""

from fractions import Fraction as Q

import numpy as np
from mpmath import mp, mpf, nstr
from tools import (
  butterfly,
  call,
  density,
  prove,
  psi,
  slopes,
  sqrt,
  tangent,
  var,
)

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
