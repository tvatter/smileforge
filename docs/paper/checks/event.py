"""Independent events before the expiry (lem:events, prop:event, tab:event).

A price is lognormal with total volatility V0, times an independent factor of
mean one. Its smile V1 has 1 - k V1'/V1 <= V1/V0, and averages of V or V^2 with
the flat smile V0 at equal strike are safe. The script proves the identities
behind this, and tests both statements on random factors with four outcomes.
For a rise or a fall by one factor m it finds the largest V1^2 - k V1 V1'.

Then it computes the table: two pairs of smiles, averaged with equal weights in
five coordinates, and the least density function g of each average. It searches
in double precision. At the minimum it repeats the result with 30 digits, and
compares its sign with that of a butterfly, which needs option prices only.
"""

from fractions import Fraction as Q
from functools import cached_property, partial

import numpy as np
from mpmath import mp, mpf
from tools import (
  N,
  along,
  butterfly,
  density,
  exp,
  log,
  log_N,
  log_price,
  meet,
  phi,
  prove,
  slopes,
  sqrt,
  var,
)

# The flat smile v0 and the smile V, with the slope P at the log strike k and
# the density function g1. Their averages with the weight u.
k, u, v0, V, P, g1 = var("k u v0 V P g1")
R, h1 = V / v0, 1 - k * P / V
curve = (g1 - density(k, V, P, 0)) / V  # the second derivative of V
v = (1 - u) * v0 + u * V
t = u * v / V
h = (1 - u + u * R * h1) / (1 - u + u * R)
prove("averages of V: the value of h", h, 1 - k * u * P / v)
prove(
  "averages of V: the value of g",
  density(k, v, u * P, u * curve),
  t * g1 + h**2 - t * h1**2 + u * v * P**2 / 4 * (V - u * v),
)
w = (1 - u) * v0**2 + u * V**2
w1, w2 = 2 * u * V * P, 2 * u * (P**2 + V * curve)
h = (1 - u + u * R**2 * h1) / (1 - u + u * R**2)
prove("averages of V^2: the value of h", h, 1 - k * w1 / (2 * w))
prove(
  "averages of V^2: the value of g",
  (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + Q(1, 4)) + w2 / 2,
  u * g1
  + h**2
  - u * h1**2
  + u * (1 - u) * V**2 * P**2 * (v0**2 / (V**2 * w) + Q(1, 4)),
)
# The log strike c(s) at which the volatility s gives one fixed price moves at
# the rate f/n, with x = c/s + s/2, f = phi(x) and n = N(-x). Then e^c n is the
# strike times the probability of exercise, and f - x n is the normal price.
s, c, f, n = var("s c f n")
x = c / s + s / 2
prove(
  "s e^c N(-x) moves at the rate e^c (n^2 - f (f - x n)) / n",
  s * n * f / n + along(s * n, s=1, n=-f * along(x, s=1, c=f / n)),
  (n**2 - f * (f - x * n)) / n,
)


class Law:
  """A lognormal price of total volatility sd, times an independent factor
  with the values e^m and the probabilities p on the last axis."""

  def __init__(self, sd, p, m):
    self.sd, self.p, self.m = np.asarray(sd), np.asarray(p), np.asarray(m)

  def __call__(self, k, side):
    """The log price of the call or the put."""
    k, sd, side = (np.asarray(x)[..., None] for x in (k, self.sd, side))
    terms = log(self.p) + self.m + log_price(k - self.m, sd, side)
    top = terms.max(-1, keepdims=True)
    return (top + log(exp(terms - top).sum(-1, keepdims=True)))[..., 0]

  @cached_property
  def level(self):
    """The total volatility at the money."""
    return meet(self, lambda V: 0 * V, self.sd / 2, 3)

  def jet(self, k):
    """The smile, its slope and its density function g, from the probability of
    exercise and from the density. Both are divided by phi(d2)."""
    side = np.where(k < 0, -1, 1)
    V = meet(self, lambda V: k, self.sd / 2, 40)
    d2 = -k / V - V / 2
    k, sd, sides = (np.asarray(x)[..., None] for x in (k, self.sd, side))
    z, top = -(k - self.m) / sd - sd / 2, d2[..., None] ** 2 / 2
    beyond = (self.p * exp(log_N(sides * z) + top)).sum(-1)
    V1 = side * (exp(log_N(side * d2) + d2**2 / 2) - beyond) / phi(0)
    return V, V1, V / self.sd * (self.p * exp(top - z**2 / 2)).sum(-1)


# Random factors with four outcomes, and one strike next to an outcome for each.
rng, size = np.random.default_rng(9), 20_000
sd = np.exp(rng.uniform(np.log(0.01), np.log(3), size))
p = rng.dirichlet(np.full(4, 0.5), size)
m = sd * rng.uniform(0.1, 8, size) * rng.uniform(-1, 1, (4, size))
m = m.T - np.log((p * np.exp(m.T)).sum(1, keepdims=True))
k = m[:, 0] + sd * rng.uniform(-3, 3, size)
V, V1, g1 = Law(sd, p, m).jet(k)
V2 = (g1 - density(k, V, V1, 0)) / V
d2 = -k / V - V / 2
# The probability of exercise divided by N(d2), and 1 - k V'/V.
exercise = (1 - V1 * phi(0) * exp(-(d2**2) / 2 - log_N(d2)))[k > 0]
h1, tau = 1 - k * V1 / V, V * V - k * V * V1
most = max(exercise * (sd / V)[k > 0]), max(h1 * sd / V)
least = np.inf
for u in np.arange(1, 20) / 20:
  v = (1 - u) * sd + u * V
  least = min(least, density(k, v, u * V1, u * V2).min())
  v = np.sqrt((1 - u) * sd**2 + u * V**2)
  v1 = u * V * V1 / v
  v2 = (u * (V1**2 + V * V2) - v1**2) / v
  least = min(least, density(k, v, v1, v2).min())
print(f"{size} random factors: V1 >= {min(V / sd):.6f} V0, and in units of")
print(
  "  V1/V0, P(S > K) / N(d2) <= {:.6f}, 1 - k V1'/V1 <= {:.6f};".format(*most)
)
print(f"  averages with the flat smile have g >= {least:.4f}")
if min(V / sd) < 1 or max(most) > 1 or least < 0:
  raise SystemExit("FAILED: random factors")
bound = max(tau[24 * sd >= V**3])
levels = ", ".join(f"{(24 * v) ** (1 / 3):.2f}" for v in (0.01, 0.02, 0.04))
print(f"  V1^2 - k V1 V1' <= {bound:.1f} up to V1 = (24 V0)^(1/3), which is")
print(f"  {levels} for V0 = 1%, 2%, 4%")
if bound > 24:
  raise SystemExit("FAILED: the level after events")

# A factor m or 1/m of mean one, after a flat smile of 2%.
for m, wanted in ((2, 1.1), (5, 7.4), (15, 23.7), (16, 24.9)):
  law = Law(0.02, [1 / (m + 1), m / (m + 1)], [np.log(m), -np.log(m)])
  k = np.linspace(-1.5, 1.5, 8001) * np.log(m)
  V, V1, _ = law.jet(k)
  most = max(V * V - k * V * V1)
  print(f"V0 = 2%, a factor {m} or 1/{m}: V^2 - k V V' <= {most:.3f}")
  if abs(most - wanted) > 0.05:
    raise SystemExit(f"FAILED: the largest value is not {wanted}")

# The log strike at the value x of each coordinate, for a smile with the
# volatility V there and the level a at the money, and the range of x.
CURVES = {
  "k": (lambda x, a, V: x, 2.5),
  "k/V(0)": (lambda x, a, V: x * a, 15),
  "d1": (lambda x, a, V: x * V + V * V / 2, 9),
  "d2": (lambda x, a, V: x * V - V * V / 2, 9),
  "k/V": (lambda x, a, V: x * V, 9),
}
# The least g in the paper, for averages of V and of V^2.
TABLE = {
  "one event": {
    "k": (0.551, 0.367),
    "k/V(0)": (0.093, 0.009),
    "d1": (-0.162, -0.382),
    "d2": (-0.088, -0.115),
    "k/V": (0.053, 0.004),
  },
  "two events": {
    "k": (-1.462, -0.404),
    "k/V(0)": (-1.271, -0.294),
    "d1": (-0.155, -0.310),
    "d2": (-0.052, -0.159),
    "k/V": (0.021, 0.012),
  },
}


def pairs(real):
  """The two pairs of smiles, in the numbers `real`."""

  def event(p, up):
    """A rise to `up` with probability p, or a fall that keeps the mean."""
    return np.array([p, 1 - p]), log(np.array([up, (1 - p * up) / (1 - p)]))

  p, m = event(real("0.7"), 1 / (real("0.7") + real("0.3") * exp(-real(1))))
  q, n = event(real("0.85"), real("1.04"))
  one, two = real("0.04"), real("0.02")
  both = np.outer(p, q).ravel(), np.add.outer(m, n).ravel()
  flat = np.array([real(1)]), np.array([real(0)])
  return (Law(one, *flat), Law(one, p, m)), (Law(two, q, n), Law(two, *both))


def mean(v, power):
  return sum(v) / 2 if power == 1 else sqrt(sum(x * x for x in v) / 2)


def smiles(laws, curve, x, near=None):
  """The volatilities of the two smiles at the values x of a coordinate."""
  ends = [(law.sd / 2, 3) for law in laws]
  if near is not None:
    ends = [v * (1 + mpf("1e-6") * np.array([-1, 1])) for v in near]
  return [
    meet(law, partial(curve, x, law.level), *end)
    for law, end in zip(laws, ends)
  ]


def average(laws, curve, power, x, V):
  """Log strikes, volatilities and, at the inner points, g of the average."""
  v = mean(V, power)
  k = curve(x, mean([law.level for law in laws], power), v)
  return k, v, density(k[1:-1], v[1:-1], *slopes(k, v))


mp.dps = 30
for (name, rows), laws, exact in zip(TABLE.items(), pairs(float), pairs(mpf)):
  for coordinate, row in rows.items():
    curve, width = CURVES[coordinate]
    wide = np.linspace(-width, width, 4001)
    start = smiles(laws, curve, wide)
    print(f"{name}, equal {coordinate}: least g", end="")
    for power, wanted in zip((1, 2), row):
      x, V = wide, start
      for _ in range(3):  # each time between the neighbors of the minimum
        i = np.argmin(average(laws, curve, power, x, V)[2]) + 1
        middle, near = x[i], [v[i] for v in V]
        x = np.linspace(x[i - 1], x[i + 1], 41)
        V = smiles(laws, curve, x)
      x = mpf(middle) + mpf("1e-9") * np.arange(-1, 2)
      V = smiles(exact, curve, x, near)
      k, v, (g,) = average(exact, curve, power, x, V)
      print(f" {float(g):.4f} at K = {float(exp(k[1])):.3f},", end="")
      if abs(g - wanted) > 0.0006 or g * butterfly(k, v)[0] <= 0:
        raise SystemExit(f"FAILED: the table has {wanted}")
    print()

# The second pair: the order, the distance from the bound of 24, and the
# negative probabilities that averages of V^2 at equal strike imply.
k = np.linspace(-1.5, 1, 10_001)
(V0, P0, _), (V1, P1, _) = (law.jet(k) for law in pairs(float)[1])
most = max((V * V - k * V * P).max() for V, P in ((V0, P0), (V1, P1)))
v = np.sqrt((V0**2 + V1**2) / 2)
d2 = -k / v - v / 2
exceed = N(d2) - phi(d2) * (V0 * P0 + V1 * P1) / (2 * v)
negative = np.diff(exceed).clip(min=0).sum()
print(f"two events: V1 - V0 >= {min(V1 - V0):.3f}, V^2 - k V V' <= {most:.3f}")
print(f"  averages of V^2 at equal strike: probability -{negative:.2%}")
if min(V1 - V0) < 0 or abs(most - 0.83) > 0.005 or abs(negative - 0.018) > 5e-4:
  raise SystemExit("FAILED: the second pair")
