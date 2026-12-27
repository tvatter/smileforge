"""Smooth rules at equal strike that keep flat smiles flat (thm:strike).

Such a rule is V = m(V0, V1) with one function m for all strikes. The proof
takes a flat smile v0 and a second smile whose call prices are a line between
the strikes K and r K, with the volatilities vb and va there, and compares the
price of the rule at r K with the chord from K to the strike L where the two
smiles meet. The proof has r = 2, and any fixed r > 1 will do. With r = 1.1 the
violations start at lower strikes. For large K, convexity needs that
m^-2 - v^-2 does not increase from va to vb once m > v0. The script checks the
smiles and the price of the chord with 80 digits, and takes four smooth rules:
the averages of V, V^2 and log V, and one that leaves v0 with the slope zero.
All of them violate the inequality, and the rule has a price above the chord, a
negative butterfly.

The rule max(V0, lam V1) needs no condition, but it has a kink. The script
proves the formula for the density of lam V1, and prices butterflies of the
rule on random pairs of smiles.
"""

import random

import numpy as np
from mpmath import diff, mp, mpf, nstr
from tools import (
  butterfly,
  call,
  density,
  exp,
  log,
  meet,
  polygon,
  prove,
  solve,
  sqrt,
  tangent,
  var,
)

k, V, V1, V2, lam = var("k V V1 V2 lam")
g = density(k, V, V1, V2)
prove(
  "density of lam V",
  density(k, lam * V, lam * V1, lam * V2),
  lam**2 * g
  + (1 - lam**2) * ((1 - k * V1 / V) ** 2 + lam**2 * V**2 * V1**2 / 4),
)

mp.dps = 80
for s in map(mpf, ("0.2", "1", "3")):
  rate = [mp.log(call(x * s, s)) * -2 / x**2 for x in map(mpf, (100, 10000))]
  if not (abs(rate[1] - 1) < 1e-3 and abs(rate[1] - 1) < abs(rate[0] - 1)):
    raise SystemExit("FAILED: the price of a call far from the money")

# The kink of the third case: slope of the lower bound of m at v = vs.
v0, vs = mpf("0.2"), mpf("0.3")
bound = diff(lambda v: (v0**-2 - vs**-2 + v**-2) ** mpf(-0.5), vs)
if abs(bound - (v0 / vs) ** 3) > mpf("1e-20"):
  raise SystemExit("FAILED: the slope of the bound")

rules = {
  "V": lambda a, b: (a + b) / 2,
  "V^2": lambda a, b: sqrt((a * a + b * b) / 2),
  "log V": lambda a, b: sqrt(a * b),
  "V0 + (V1-V0)^2/(1+V1-V0)": lambda a, b: a + (b - a) ** 2 / (1 + b - a),
  "max(V0, 0.9 V1)": lambda a, b: np.maximum(a, mpf("0.9") * b),
}


r = mpf("1.1")


def three(rule, v0, va, vb, k):
  """Price of the rule at r K over the price of the chord from K to L."""
  K = exp(k)
  high, low = call(k, vb), call(log(r * K), va)
  b = (high - low) / (r * K - K)
  a = high + b * K
  if not (b > 0 and a < 1):
    raise SystemExit("FAILED: the line is not admissible")
  end = a / b
  L = solve(lambda x: a - b * x - call(log(x), v0), r * K, end)
  # The volatilities of the second smile at the three strikes, from its prices.
  x = np.array([K, r * K, L])
  second = polygon(v0, (a, b))
  V = meet(second, lambda V: log(x), v0 / 2, 2 * vb)
  if max(abs(V - np.array([vb, va, v0]))) > mpf("1e-20"):
    raise SystemExit("FAILED: the volatilities at the three strikes")
  F = call(log(x), rule(v0 + 0 * V, V))
  part = (L - r * K) / (L - K)
  if part > low / high or F[2] > call(log(r * K), v0) * (1 + mpf("1e-30")):
    raise SystemExit("FAILED: the bound for the chord")
  return F[1] / (part * F[0] + (1 - part) * F[2])


v0, va, vb = map(mpf, ("0.2", "0.25", "0.4"))
for name, rule in rules.items():
  e = [rule(v0, v) ** -2 - v**-2 for v in (va, vb)]
  ratio = [three(rule, v0, va, vb, mpf(x)) for x in (1, 2, 3)]
  print(
    f"{name}: m^-2 - v^-2 from {nstr(e[0], 4)} to {nstr(e[1], 4)},", end=" "
  )
  print("price at r K over the chord", *(nstr(x, 3) for x in ratio))
  kink = name.startswith("max")
  if kink and max(ratio) > 1:
    raise SystemExit("FAILED: the rule with a kink")
  if not kink and (e[1] <= e[0] or ratio[2] <= 1):
    raise SystemExit(f"FAILED: no violation for {name}")

# The rule with a kink on random pairs: flat smiles with up to two lines.
rng, least, crossings = random.Random(3), mpf(1), 0
for _ in range(30):
  low = mpf(rng.uniform(0.05, 0.5))
  lines = []
  for _ in range(2):
    V = low * mpf(rng.uniform(1.05, 2))
    d1 = mpf(rng.uniform(-2, 2))
    lines.append(tangent(V * V / 2 - d1 * V, V, mpf(0)))
  k = low * np.array([mpf(i) / 6 for i in range(-24, 25)])
  first, second = polygon(low, lines[0]), polygon(low, *lines)
  a, b = (meet(s, lambda V, k=k: k, low / 2, 4 * low) for s in (first, second))
  scale = mpf(rng.uniform(0.6, 1))
  top = np.maximum(a, scale * b)
  crossings += 0 < sum(scale * b > a) < len(k)
  least = min(least, min(butterfly(k, top) / call(k, top)[1:-1]))
print(f"max(V0, lam V1): 30 pairs, {crossings} with a crossing,", end=" ")
print(f"least butterfly {nstr(least, 3)} of the call")
if least < -mpf("1e-30") or crossings < 10:
  raise SystemExit("FAILED: the rule with a kink on random pairs")
