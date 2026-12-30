"""Independent events before the expiry (lem:events), and the pair of events
in the example of sec:deltas.

A price is lognormal with total volatility s (nu in the article), times an
independent factor of mean one. Its smile V has V >= s and 1 - k V'/V <= V/s.
The script proves the identity behind this, and tests the statement on random
factors with four outcomes, also when one of them is zero, a default. So
V^2 - k V V' <= 24 holds up to V = (24 s)^(1/3). Factors that tend to a default
have smiles that do so.

In the example a stock rises by 5% or falls by 25% before the first expiry, and
rises by 24% or falls by 12% between the two. The script checks that the two
smiles are ordered and satisfy the bound of 24, and computes the probability
that averages of V^2 at equal strike, the usual rule halfway between the two,
give to prices between 77.5% and 84% of the forward. There it prices a butterfly
on the average with 30 digits.
"""

import numpy as np
from mpmath import mp, mpf
from tools import (
  N,
  along,
  butterfly,
  exp,
  log,
  log_N,
  log_price,
  meet,
  phi,
  prove,
  var,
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
m = f / n
prove(
  "which is e^c n (1 + x m - m^2) with m = f / n",
  (n**2 - f * (f - x * n)) / n,
  n * (1 + x * m - m**2),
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
# A default is the factor e^m with m = -200, far below all strikes.
rng, size = np.random.default_rng(9), 20_000
sd = np.exp(rng.uniform(np.log(0.01), np.log(3), size))
p = rng.dirichlet(np.full(4, 0.5), size)
m = sd * rng.uniform(0.1, 8, size) * rng.uniform(-1, 1, (4, size))
near = sd * rng.uniform(-3, 3, size)
for name, zero in (("random factors", None), ("with a default", -200.0)):
  if zero is not None:
    m[3] = zero
  x = m.T - np.log((p * np.exp(m.T)).sum(1, keepdims=True))
  k = x[:, 0] + near
  V, V1, g1 = Law(sd, p, x).jet(k)
  d2 = -k / V - V / 2
  # The probability of exercise divided by N(d2), and 1 - k V'/V.
  exercise = (1 - V1 * phi(0) * exp(-(d2**2) / 2 - log_N(d2)))[k > 0]
  h, tau = 1 - k * V1 / V, V * V - k * V * V1
  most = max(exercise * (sd / V)[k > 0]), max(h * sd / V)
  print(f"{size} {name}: V >= {min(V / sd):.6f} s, and in units of V/s")
  print("  P(S > K) / N(d2) <= {:.6f}, 1 - k V'/V <= {:.6f}".format(*most))
  if min(V / sd) < 1 or max(most) > 1 or min(g1) < 0:
    raise SystemExit(f"FAILED: {name}")
  bound = max(tau[24 * sd >= V**3])
  print(f"  V^2 - k V V' <= {bound:.1f} up to V = (24 s)^(1/3)")
  if bound > 24:
    raise SystemExit("FAILED: the bound of 24 after events")
levels = [round((24 * v) ** (1 / 3), 2) for v in (0.01, 0.02, 0.04)]
print(f"  (24 s)^(1/3) is {levels} for s = 1%, 2%, 4%")
if levels != [0.62, 0.78, 0.99]:
  raise SystemExit("FAILED: the level after events")
# The step from positive factors to a default: (Z + e) / (1 + e) for small e.
law = [np.array([0.7, 0.2, 0.1]), log(np.array([1.1, 1.15, 1e-87]))]
law[1] = log(exp(law[1]) / (law[0] * exp(law[1])).sum())
k, last = np.linspace(-2, 0.5, 26), None
default = Law(0.1, *law).jet(k)
for e in (1e-3, 1e-4, 1e-5, 1e-6):
  jet = Law(0.1, law[0], log((exp(law[1]) + e) / (1 + e))).jet(k)
  gap = [abs(a - b).max() for a, b in zip(jet[:2], default[:2], strict=True)]
  if last is not None and max(a / b for a, b in zip(gap, last)) > 0.2:
    raise SystemExit("FAILED: the limit of a default")
  last = gap
print("  to a default: V and V' within {:.0e} and {:.0e}".format(*last))
# Two weeks at a volatility of 20% without the events.
years = 14 / 365
top = (24 * 0.2 * years**0.5) ** (1 / 3) / years**0.5
print(f"  two weeks, 20% without events: an implied volatility up to {top:.2f}")
if abs(top - 5) > 0.05:
  raise SystemExit("FAILED: the example of two weeks")


def pair(real):
  """The two smiles of the introduction, in the numbers `real`."""

  def event(up, down):
    p = real(down) / (real(up) + real(down))
    return np.array([p, 1 - p]), log(np.array([1 + real(up), 1 - real(down)]))

  (p, m), (q, n) = event("0.05", "0.25"), event("0.24", "0.12")
  both = np.outer(p, q).ravel(), np.add.outer(m, n).ravel()
  return Law(real("0.02"), p, m), Law(real("0.03"), *both)


def usual(laws, k):
  """The average of V^2 at equal strike and its slope."""
  (V0, P0, _), (V1, P1, _) = (law.jet(k) for law in laws)
  v = np.sqrt((V0**2 + V1**2) / 2)
  return v, (V0 * P0 + V1 * P1) / (2 * v)


laws = pair(float)
k = np.linspace(-1, 1, 4001)
jets = [law.jet(k) for law in laws]
most = max((V * V - k * V * P).max() for V, P, _ in jets)
apart = (jets[1][0] - jets[0][0]).min()
print(f"the pair of events: V1 - V0 >= {apart:.4f}, V^2 - k V V' <= {most:.2f}")
if apart < 0 or most > 24:
  raise SystemExit("FAILED: the two smiles of the introduction")
edges = np.log([0.775, 0.84])
v, v1 = usual(laws, edges)
d2 = -edges / v - v / 2
beyond = N(d2) - phi(d2) * v1  # the probability of a price above the strike
inside = beyond[0] - beyond[1]
print(f"  usual rule: probability {inside:.2%} between 77.5% and 84%")
if round(100 * inside, 1) != -0.7:
  raise SystemExit("FAILED: the probability in the introduction")

mp.dps = 30
k = log(np.array([mpf("0.775"), mpf("0.8075"), mpf("0.84")]))
v = [meet(law, lambda V: k, law.sd / 2, mpf(3)) for law in pair(mpf)]
value = butterfly(k, ((v[0] ** 2 + v[1] ** 2) / 2) ** mpf(0.5))[0]
print(f"  a butterfly there costs {float(value):.2e} of the forward")
if value >= 0:
  raise SystemExit("FAILED: the butterfly in the introduction")
