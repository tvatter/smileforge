"""Averages at equal strike and at equal delta next to flat smiles (thm:deltas).

The coordinate y = k/V + theta V is -d1, the ray and -d2 for theta = -1/2, 0
and 1/2. The script proves the density in this coordinate. For a smooth
function f with f' > 0 it then takes X = f(V), and writes the condition on the
density as X'' + E(X, X') >= 0, at equal strike and at equal y. The second
derivatives of E at X' = 0 decide what averages of f(V) do next to flat smiles.

Two effects follow, opposite slopes and a small difference in level together
with a smaller one in slope. They break averages at equal strike and at equal
delta, but not along rays. The script finds violations at random points, in
exact arithmetic. At four levels it builds two whole smiles next to a flat one,
and finds the negative density of their averages from option prices with 60
digits. Last, it does so for two smiles with different volatilities at the money
and the weight that depends on them (eq:weight), at equal strike and at equal
k/V(0), where it averages V^2 and also the shape V^2/V(0)^2.
"""

import random
from fractions import Fraction as Q
from functools import partial

import numpy as np
import sympy as sp
from mpmath import mp, mpf, nstr
from tools import (
  along,
  butterfly,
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

y, k, v, p, q, theta, s, e, c = var("y k v p q theta s e c")
half = Q(1, 2)


def d(f):
  """Derivative along the smile in the coordinate y."""
  return along(f, y=1, v=p, p=q)


strike = y * v - theta * v**2
J = d(strike)
V1 = p / J
V2 = d(V1) / J
prove("J = dk/dy", J, v + p * (y - 2 * theta * v))
g = density(strike, v, V1, V2)
prove("g = v^2 Psi / J^3", g, v**2 * psi(y, v, p, q, theta) / J**3)
d1, d2 = -strike / v + v / 2, -strike / v - v / 2
prove(
  "1 - V' dk/dV is an average of 1 + d1 V' and 1 + d2 V'",
  1 - V1 * (y - 2 * theta * v),
  (half + theta) * (1 + d1 * V1) + (half - theta) * (1 + d2 * V1),
)

# Any f. Up to a positive factor g is q + Phi(v, p) in each coordinate, so
# that E = f' Phi - f'' p^2 with p = X' / f'.
f, X1 = sp.Function("f")(v), sp.Symbol("X1")
f1, f2 = f.diff(v), f.diff(v, 2)
for name, Phi, mixed, curve, cases in (
  (
    "equal strike",
    density(k, v, p, 0) / v,
    4 * k / v**3,
    (k**2 / v**2 - v**2 / 4) / v,
    {v**2: 2},
  ),
  (
    "equal y",
    psi(y, v, p, 0, theta),
    -4 * theta,
    (5 * theta**2 - Q(1, 4)) * v - 2 * theta * y - 2 / v,
    {v**c: c * v**c, sp.log(v): 1},
  ),
):
  E = f1 * Phi.subs(p, X1 / f1) - f2 * (X1 / f1) ** 2
  prove(
    f"f(V) at {name}: mixed derivative of E, times f'",
    E.diff(X1, v).subs(X1, 0),
    mixed,
  )
  prove(
    f"f(V) at {name}: half the curvature of E in the slope, times f'",
    E.diff(X1, 2).subs(X1, 0) * f1 / 2,
    curve - f2 / f1,
  )
  # Two smiles with density zero, the same level and the slopes s and -s: their
  # average has the slope zero and the second derivative below.
  second = f2 / f1 * s**2 - (Phi.subs(p, s) + Phi.subs(p, -s)) / 2
  prove(
    f"f(V) at {name}: the density that opposite slopes leave",
    Phi.subs(p, 0) + second,
    -(s**2) * (curve - f2 / f1),
  )
  # On a flat smile E is affine in f(V) in these cases, so that it has no
  # curvature in the level.
  for F, affine in cases.items():
    value = E.subs(X1, 0).subs(f, F).doit()
    prove(f"{F} at {name}: E on a flat smile is {affine}", value, affine)


# The second effect. Two smiles have the levels x - e and x + e and the slopes
# -s and s of what is averaged, V^2 at equal strike and V at equal y.
def at_strike(w, w1, k=k):
  """The function g without (V^2)''/2."""
  return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / (4 * w) - w1**2 / 16


def at_y(v, p, y=y, theta=theta):
  return psi(y, v, p, 0, theta)


def change(rest, x, e, s, *at):
  """The density of the average minus the average of the two densities."""
  mean = (rest(x - e, -s, *at) + rest(x + e, s, *at)) / 2
  return rest(x, 0 * s, *at) - mean


prove(
  "V^2 at equal strike: g without (V^2)''/2",
  at_strike(v**2, 2 * v * p),
  density(k, v, p, -(p**2) / v),
)
prove(
  "V at equal y: Psi to the first order in the slope",
  at_y(v, 0 * p) + p * at_y(v, p).diff(p).subs(p, 0),
  v + (y - 4 * theta * v) * p,
)
for name, rest, x, rate in (
  ("V^2 at equal strike", at_strike, v**2, -k * e / (v**4 - e**2)),
  ("V at equal y", at_y, v, 4 * theta * e),
):
  both = change(rest, x, e, s)
  prove(f"{name}: a difference in level changes nothing", both.subs(s, 0))
  prove(f"{name}: with one in slope it does", both.diff(s).subs(s, 0), rate)

# Random points in exact arithmetic, with levels 5% apart and slopes that are
# much smaller.
rng = random.Random(5)
for name, rest, power, at, wanted in (
  ("V^2 at equal strike", at_strike, 2, (), 3000),
  ("V at equal d1", at_y, 1, (-half,), 3000),
  ("V at equal d2", at_y, 1, (half,), 3000),
  ("V at equal k/V + V/10", at_y, 1, (Q(1, 10),), 3000),
  ("V along rays", at_y, 1, (Q(0),), 0),
):
  found = 0
  for _ in range(3000):
    place = Q(rng.choice((-1, 1)) * rng.randint(1, 4000), 1000)
    x = Q(rng.randint(50, 1500), 1000) ** power
    found += any(
      change(rest, x, x / 40, slope, place, *at) < 0
      for slope in (Q(1, 2**30), -Q(1, 2**30))
    )
  print(f"{name}: a violation at {found} of 3000 points")
  if found != wanted:
    raise SystemExit("FAILED: random points")


def smiles(jets, low, real):
  """Two smiles with the constant volatility `low`, but where the line of
  prices through a jet is higher: that of the first jet for the first smile,
  both lines for the second one."""
  lines = [[real(x) for x in tangent(*jet)] for jet in jets]
  return polygon(real(low), lines[0]), polygon(real(low), *lines)


# Two whole smiles next to a flat one. At one point, y = 1 for equal strike and
# y = 0 for equal delta, they have the levels (1 -+ e) flat and slopes of the
# size of e, with the signs of the second effect.
mp.dps, e = 60, mpf("1e-6")
size, far = np.array([-e, e]), np.zeros(4)
for name, power, y, strike in (
  ("V^2 at equal strike", 2, 1, lambda flat, y, V: y * flat),
  ("V at equal d1", 1, 0, lambda flat, y, V: y * V + V * V / 2),
  ("V at equal d2", 1, 0, lambda flat, y, V: y * V - V * V / 2),
):
  most = -mp.inf
  for flat in map(mpf, ("0.02", "0.2", "2", "4.8")):
    V = flat * (1 + size)
    k = strike(flat, y, V) * np.ones(2)
    jets, low = [*zip(k, V, size * k / flat / 2)], flat * (1 - 2 * e)
    # The density of the average, from the volatilities at three strikes.
    x = y + mpf("1e-12") * np.arange(-1, 2)
    v0, v1 = (
      meet(smile, partial(strike, flat, x), 0.9 * flat, 1.1 * flat)
      for smile in smiles(jets, low, mpf)
    )
    for u in map(mpf, ("0.02", "0.5", "0.98")):
      v = ((1 - u) * v0**power + u * v1**power) ** (1 / mpf(power))
      k = strike(flat, x, v)
      most = max(most, density(k[1], v[1], *(d[0] for d in slopes(k, v))))
    # How far the two smiles are from the flat one, and from the bound of 24.
    # At both ends of the grid they are equal to `low` again. So they are at
    # the money, and equal k/V(0) is equal strike for the first pair.
    flat, x = float(flat), y + 0.01 * np.linspace(-1, 1, 4001)
    for smile in smiles(jets, low, float):
      V = meet(smile, partial(strike, flat, x), 0.9 * flat, 1.1 * flat)
      k = strike(flat, x, V)
      V1, _ = slopes(k, V)
      ends = abs(V[[0, -1]] / float(low) - 1).max()
      k, V = k[1:-1], V[1:-1]
      new = abs(V / flat - 1), (1 + abs(k)) * abs(V1), V * V - k * V * V1
      far = np.maximum(far, [*np.max(new, axis=1), ends])
  print(f"{name}, 12 averages of two smiles: g <= {nstr(most, 3)}")
  if most >= 0:
    raise SystemExit(f"FAILED: {name} next to flat smiles")
print("  |V/flat - 1| <= {:.1g}, (1 + |k|) |V'| <= {:.2g},".format(*far))
print(f"  V^2 - k V V' <= {far[2]:.3g}, and {far[3]:.0e} at the ends")
if far[0] > 3e-6 or far[1] > 0.04 or far[2] > 24 or far[3] > 1e-10:
  raise SystemExit("FAILED: the smiles are not close to flat ones")

# A weight that depends on the volatilities at the money needs two different
# ones. So the second smile also follows a flat smile `high`, between that of
# the first one and the levels of the two jets, at the strike K = exp(0.3).
mp.dps = 50
k, level, eta = mpf("0.3"), mpf("0.2"), mpf("0.05")
jets = []
for change_w in (-mpf("2e-5"), mpf("2e-5")):
  V = mp.sqrt(level**2 + change_w)
  jets.append((k, V, change_w * eta / (2 * V)))
low, high = jets[0][1] - mpf("1e-4"), jets[0][1] - mpf("5e-5")
lines = [tangent(*jet) for jet in jets]
first = polygon(low, lines[0])


def second(k, side):
  """The greatest of the first smile, the second line and the flat smile."""
  return np.maximum(first(k, side), polygon(high, lines[1])(k, side))


def volatilities(k):
  return [meet(f, lambda V: k, level / 2, 2 * level) for f in (first, second)]


v0, v1 = volatilities(mpf(0) * np.ones(1))
grid = volatilities(np.array([mpf(i) / 100 for i in range(-60, 61)]))
print(f"at the money {nstr(v0[0], 7)} and {nstr(v1[0], 7)}:", end=" ")
if not v0[0] < v1[0] or min(grid[1] - grid[0]) < 0:
  raise SystemExit("FAILED: two smiles that differ at the money")
x = k + mpf("1e-12") * np.arange(-1, 2)
for u in map(mpf, ("0.1", "0.5", "0.9")):
  a, b = volatilities(x)
  v = sqrt((1 - u) * a**2 + u * b**2)
  g = density(k, v[1], *(d[0] for d in slopes(x, v)))
  print(f"g = {nstr(g, 2)} for the weight {nstr(u, 1)}", end="; ")
  if g >= 0 or butterfly(x, v)[0] >= 0:
    raise SystemExit("FAILED: the weight that depends on the money")
print()

# At equal k/V(0) each smile is read at its own strike. The averages still fail
# if the two volatilities at the money are close enough.
high = low + mpf("1e-10")
v0, v1 = volatilities(mpf(0) * np.ones(1))
if not v0[0] < v1[0]:
  raise SystemExit("FAILED: two smiles that differ at the money")
for name in ("V^2", "V^2/V(0)^2"):
  print(f"{name} at equal k/V(0):", end=" ")
  for u in map(mpf, ("0.02", "0.5", "0.98")):
    money = sqrt((1 - u) * v0[0] ** 2 + u * v1[0] ** 2)
    a, _ = volatilities(x * v0[0] / money)
    _, b = volatilities(x * v1[0] / money)
    if name != "V^2":
      a, b = a * money / v0[0], b * money / v1[0]
    v = sqrt((1 - u) * a**2 + u * b**2)
    g = density(k, v[1], *(d[0] for d in slopes(x, v)))
    print(f"g = {nstr(g, 2)} for the weight {nstr(u, 1)}", end="; ")
    if g >= 0 or butterfly(x, v)[0] >= 0:
      raise SystemExit(f"FAILED: {name} at equal k/V(0)")
  print()
