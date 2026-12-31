"""Normal volatility on random laws, in exact arithmetic (thm:normal).

On the ray d a normal smile b has the strike x = d b (from the forward) and
the call price C = b c(d). So the ray is fixed by W = x / C, and a power mean
of b at equal d is the same power mean of C at equal W. For laws with finitely
many rational atoms, C is piecewise linear and the point on each ray is found
exactly. The averages of order -1, 1 and infinity (the maximum) must be convex,
with slopes in [-1, 0]. The minimum, of order minus infinity, is not covered by
the theorem and serves as a control: the test must catch it.

No order below -1 works. For S - F on {-1, 1} and on {-1, 2} the script proves
that the pairs (W, Z) with Z = 1 / C lie on two lines, and that their mean of
the order p has a second derivative with the sign of p - 1. The order is p = -r
for averages of the power r.
"""

import random
from fractions import Fraction as Q
from itertools import pairwise

import sympy as sp
from tools import prove, var

rng = random.Random(3)


def law() -> tuple[list[Q], list[Q]]:
  """Atoms, centered at their mean, and their weights."""
  n = rng.randint(2, 6)
  x = [Q(rng.randint(-400, 400), 100) for _ in range(n)]
  p = [Q(rng.randint(1, 50)) for _ in range(n)]
  p = [a / sum(p) for a in p]
  mean = sum(a * b for a, b in zip(x, p))
  return [a - mean for a in x], p


def on_ray(x: list[Q], p: list[Q], W: Q) -> Q:
  """The call price at the strike t with t = W C(t)."""

  def call(t: Q) -> Q:
    return sum((b * max(a - t, 0) for a, b in zip(x, p)), Q(0))

  atoms = sorted(set(x))
  for s, t in pairwise(atoms):
    f, g = s - W * call(s), t - W * call(t)
    if f <= 0 <= g:
      return call(s - (t - s) * f / (g - f))
  raise ValueError("no strike on this ray")


MEANS = {
  "order -1": lambda a, b, u: 1 / ((1 - u) / a + u / b),
  "order 1": lambda a, b, u: (1 - u) * a + u * b,
  "maximum": lambda a, b, u: max(a, b),
  "minimum": lambda a, b, u: min(a, b),
}
failures = dict.fromkeys(MEANS, 0)
pairs = 0
while pairs < 1500:
  first, second = law(), law()
  if len(set(first[0])) < 2 or len(set(second[0])) < 2:
    continue
  pairs += 1
  u = Q(rng.randint(1, 99), 100)
  rays = sorted({Q(rng.randint(-990, 6000), 1000) for _ in range(25)})
  prices = [(W, on_ray(*first, W), on_ray(*second, W)) for W in rays]
  for name, mean in MEANS.items():
    C = [mean(a, b, u) for _, a, b in prices]
    points = [(W * z, z) for (W, _, _), z in zip(prices, C)]
    steps = [(t - s, w - z) for (s, z), (t, w) in pairwise(points)]
    rise = all(dx > 0 for dx, _ in steps)
    slope = [dz / dx for dx, dz in steps] if rise else []
    convex = all(s <= t for s, t in pairwise(slope))
    if not (rise and convex and slope[0] >= -1 and slope[-1] <= 0):
      failures[name] += 1

x, W, p, u = var("x W p u")
for C, line in (((1 - x) / 2, 2 + W), ((2 - x) / 3, (3 + W) / 2)):
  prove("the prices 1 / Z on a line in W = x / C", 1 / C, line.subs(W, x / C))
prove("they are ordered where x > -1", (2 - x) / 3 - (1 - x) / 2, (1 + x) / 6)
# With f = (1 - u) A^p + u B^p the mean is M = f^(1/p), and M'' / M is
# (1 - p) (f'/f)^2 / p^2 + f'' / (p f). A' / A and B' / B are ra and rb.
A, B, ra, rb = var("A B ra rb")  # A and B are the terms of f here
f, f1 = A + B, p * (A * ra + B * rb)
f2 = p * (p - 1) * (A * ra**2 + B * rb**2)
prove(
  "the mean of the order p of two lines bends like p - 1",
  (1 - p) * (f1 / f) ** 2 / p**2 + f2 / (p * f),
  (p - 1) * A * B * (ra - rb) ** 2 / f**2,
)
prove(
  "and A' / A differs from B' / B",
  1 / (2 + W) - 1 / (3 + W),
  1 / sp.expand((2 + W) * (3 + W)),
)

for name, n in failures.items():
  print(f"{name}: {n} of {pairs} pairs of laws give arbitrage")
if any(failures[name] for name in ("order -1", "order 1", "maximum")):
  raise SystemExit("FAILED: a covered average is not free of arbitrage")
if not failures["minimum"]:
  raise SystemExit("FAILED: the control found nothing")
