"""Rules at equal strike that keep flat smiles flat (thm:strike).

Such a rule is V = m(V0, V1) with one function m for all strikes, and the
theorem says that m = max(V0, H(V1)). Each step of the proof takes two smiles
whose call prices are partly lines, and compares prices of the rule on them. The
script builds these smiles with 80 digits, checks their volatilities at the
strikes that matter, and shows that rules of another form have a negative
butterfly there:

1. if H(v) / v increases, the rule costs more at K^r than at K;
2. for the averages of V, V^2 and log V, and for a smooth rule that leaves V0
   with the slope zero, the price at r K is above the chord from K to the strike
   L where the line meets the flat smile below it. The proof has r = 2, and any
   fixed r > 1 will do. With r = 1.1 the violations start at lower strikes;
3. if H(v) = v only up to some v, the price at K is below a line that the rule
   follows near 2 K.

The rule max(V0, lam V1) passes all three. The script proves the formula for the
density of lam V1, and prices butterflies of this rule on random pairs of
smiles.
"""

import random

import numpy as np
from mpmath import mp, mpf, nstr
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

rules = {
  "V": lambda a, b: (a + b) / 2,
  "V^2": lambda a, b: sqrt((a * a + b * b) / 2),
  "log V": lambda a, b: sqrt(a * b),
  "V0 + (V1-V0)^2/(1+V1-V0)": lambda a, b: a + (b - a) ** 2 / (1 + b - a),
  "max(V0, 0.9 V1)": lambda a, b: np.maximum(a, mpf("0.9") * b),
}


def line(K, V, K1, V1):
  """The line a - b x through the prices of V at K and of V1 at K1 > K."""
  high, low = call(log(K), V), call(log(K1), V1)
  b = (high - low) / (K1 - K)
  a = high + b * K
  if not (b > 0 and a < 1):
    raise SystemExit("FAILED: the line is not admissible")
  return a, b


def price(rule, x, first, second, want):
  """The prices of the rule on two smiles at the strikes x, where they have the
  volatilities want."""
  V = [
    meet(s, lambda V: log(x), want.min() / 2, 2 * want.max())
    for s in (first, second)
  ]
  if abs(np.array(V) - want).max() > mpf("1e-20"):
    raise SystemExit("FAILED: the volatilities at the strikes")
  return call(log(x), rule(*V))


def step1(rule, v, w, r, k):
  """Price of the rule at K^r, where the smiles have the volatilities w, over
  the one at K, where they have v."""
  x = np.array([exp(k), exp(r * k)])
  low = min(*v, *w) * mpf("0.9")
  lines = [line(x[0], a, x[1], b) for a, b in zip(v, w, strict=True)]
  smiles = polygon(low, lines[0]), polygon(low, *lines)
  F = price(rule, x, *smiles, np.array([v, w]).T)
  return F[1] / F[0]


def step2(rule, low, va, vb, k):
  """Price of the rule at r K over the price of the chord from K to L."""
  K, r = exp(k), mpf("1.1")
  a, b = line(K, vb, r * K, va)
  L = solve(lambda x: a - b * x - call(log(x), low), r * K, a / b)
  x = np.array([K, r * K, L])
  smiles = polygon(low, (a, b)), polygon(vb, (a, b))
  F = price(rule, x, *smiles, np.array([[vb, va, low], [vb, vb, vb]]))
  part = (L - r * K) / (L - K)
  if part > call(log(r * K), va) / call(k, vb):
    raise SystemExit("FAILED: the bound for the weight of the chord")
  return F[1] / (part * F[0] + (1 - part) * F[2])


def step3(rule, low, v1, v, k):
  """Price of the rule at K over that of the line which it follows near 2 K."""
  K = exp(k)
  a, b = line(K, v, 2 * K, v1)
  x = np.array([K, 2 * K])
  smiles = polygon(low), polygon(low, (a, b))
  F = price(rule, x, *smiles, np.array([[low, low], [v, v1]]))
  if abs(F[1] / (a - b * 2 * K) - 1) > mpf("1e-20"):
    raise SystemExit("FAILED: the rule does not follow the line")
  return F[0] / (a - b * K)


def report(name, values, broken):
  """Values above 1 are negative butterflies."""
  print(f"{name}:", *(nstr(x, 3) for x in values))
  if (values[-1] > 1) != broken or (not broken and max(values) > 1):
    raise SystemExit(f"FAILED: {name}")


low, va, vb = map(mpf, ("0.2", "0.25", "0.4"))
strikes = [mpf(x) for x in (1, 2, 3)]
kink = rules.pop("max(V0, 0.9 V1)")


def square(a, b):
  return np.maximum(a, 2 * b * b)


for name, rule in (("max(V0, 2 V1^2)", square), ("max(V0, 0.9 V1)", kink)):
  pairs = (low / 2, low), (low, 2 * low)
  ratio = [step1(rule, *pairs, mpf("2.2"), k) for k in strikes]
  report(f"{name}, price at K^r over K", ratio, rule is square)
for name, rule in {**rules, "max(V0, 0.9 V1)": kink}.items():
  ratio = [step2(rule, low, va, vb, k) for k in strikes]
  report(f"{name}, price at r K over the chord", ratio, rule is not kink)


def part(a, b):
  """H(v) = v up to 0.3, and constant from there."""
  return np.maximum(a, np.minimum(b, mpf("0.3")))


ratio = [1 / step3(part, low, va, vb, k) for k in strikes]
report("max(V0, min(V1, 0.3)), line over the price at K", ratio, True)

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
