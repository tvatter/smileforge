"""Averages at equal k/V + la V, and at equal probability of exercise.

Run with `uv run docs/paper/checks/coordinates.py`. The coordinate is
-d1, k/V and -d2 for la = -1/2, 0 and 1/2. The script proves the density in
this coordinate and the second derivatives that make the averages of every
power of V unsafe for la != 0: on flat smiles the curvature in the level is
zero and the mixed derivative is not, so the density factor is not concave.
It does the same for the shift between normal quantiles at a fixed
probability of exercise. At random values of the coordinate it finds two jets
of zero density whose average has a negative one. Last, it checks the pair of
smiles whose average at equal d1 is not a function of the strike. All
arithmetic is exact.
"""

import random
from fractions import Fraction as Q
from math import factorial

from algebra import R, prove, var

x, v, p, q, la = var("x v p q la")
half = Q(1, 2)


def psi(x, v, p, q, la):
  J = v + p * (x - 2 * la * v)
  return J * ((1 - la * p) ** 2 - p * p / 4) - 2 * p * p / v * (1 - la * p) + q


def d(f: R) -> R:
  """Derivative along the smile in the coordinate x."""
  return f.along(x=1, v=p, p=q)


k = x * v - la * v**2
J = d(k)
V1 = p / J
V2 = d(V1) / J
prove("J = dk/dx", J, v + p * (x - 2 * la * v))
g = (1 - k * V1 / v) ** 2 - v**2 * V1**2 / 4 + v * V2
prove("g = v^2 Psi / J^3", g, v**2 * psi(x, v, p, q, la) / J**3)
d1, d2 = -k / v + v / 2, -k / v - v / 2
prove(
  "1 - V' dk/dV is an average of 1 + d1 V' and 1 + d2 V'",
  1 - V1 * (x - 2 * la * v),
  (half + la) * (1 + d1 * V1) + (half - la) * (1 + d2 * V1),
)
F = psi(x, v, p, 0, la)
prove(
  "V: curvature in the slope on a flat smile",
  F.diff("p").diff("p").at(p=0) / 2,
  v * (5 * la**2 - half / 2) - 2 * la * x - 2 / v,
)

# Averages of X = v^c. With p = v t and v'' = v (X'' / (c X) + (1 - c) t^2),
# Psi / (dv/dX) is X'' + E, and dv/dX = v / (c X).
X, t, c = var("X t c")
E = c * X * (psi(x, v, v * t, 0, la) / v + (1 - c) * t**2)
E_slope = E.diff("t") / (c * X)
move = dict(X=1, v=v / (c * X), t=-t / X)
prove(
  "V^c: no curvature in the level", E.along(**move).along(**move).at(t=0), 0
)
prove(
  "V^c: mixed derivative -4 la dv/dX",
  E_slope.along(**move).at(t=0),
  -4 * la * v / (c * X),
)

# At the probability of exercise N(z), the shift D(z) is the normal quantile
# of the asset-or-nothing price minus z, and the strike is
# exp(-z D - D^2 / 2)(1 + D'). It must not increase with z: D'' <= bound.
z, D, D1, D2 = var("z D D1 D2")


def bound(D, D1):
  return (1 + D1) * (D + (z + D) * D1)


prove(
  "probability: slope of the log strike",
  (-z * D - D**2 / 2).along(z=1, D=D1) + D2 / (1 + D1),
  (D2 - bound(D, D1)) / (1 + D1),
)
E = c * X * (bound(D, D * t) / D - (1 - c) * t**2)
E_slope = E.diff("t") / (c * X)
move = dict(X=1, D=D / (c * X), t=-t / X)
prove(
  "D^c: no curvature in the level", E.along(**move).along(**move).at(t=0), 0
)
prove(
  "D^c: mixed derivative 2 dD/dX",
  E_slope.along(**move).at(t=0),
  2 * D / (c * X),
)


def violation(at: Q, low: Q, lam: Q) -> bool:
  """Two jets with levels 5% apart and small slopes of opposite sign."""
  for n in range(4, 40):
    s = Q(1 if lam > 0 else -1, 2**n)
    jets = [(low, s), (low * Q(21, 20), -s)]
    jets = [(a, b, -psi(at, a, b, 0, lam)) for a, b in jets]
    if psi(at, *(sum(m) / 2 for m in zip(*jets)), lam) < 0:
      return True
  return False


rng = random.Random(5)
for name, lam in (("d1", -half), ("d2", half), ("k/V + V/10", Q(1, 10))):
  points = [
    (Q(rng.randint(-4000, 4000), 1000), Q(rng.randint(50, 1500), 1000))
    for _ in range(3000)
  ]
  found = sum(violation(at, low, lam) for at, low in points)
  print(f"V at fixed {name}: a violation at {found} of {len(points)} points")
  if found < len(points):
    raise SystemExit("FAILED: no violation at some point")

# The average of V at d1 = 3 that turns back. Since N(d) > 1/2 for d > 0 and
# sqrt(2 pi) > 5/2, the numbers N(d) - phi(d) V' are between 0 and 1 if
# 2/5 V' < exp(d^2 / 2) / 2, and a partial sum bounds the exponential.
at = Q(3)
jets = []
for level, slope in ((Q(1, 10), 80), (Q(3, 10), 45)):
  for e in (at, at - level):
    low = sum((e * e / 2) ** n / factorial(n) for n in range(30))
    if Q(2, 5) * slope >= low / 2:
      raise SystemExit("FAILED: a smile is not admissible")
  jets.append((level, level * slope / (1 + (at - level) * slope)))
a, b = (sum(m) / 2 for m in zip(*jets))
turn = a + b * (-at + a)
if turn >= 0:
  raise SystemExit("FAILED: the average at equal d1 does not turn back")
print(f"V at fixed d1 = 3: dk/dx of the average is {float(turn):.5f}")
