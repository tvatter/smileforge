"""The theorem for normal volatility on random laws, in exact arithmetic.

Run with `uv run docs/paper/checks/normal.py`. On the ray d a normal smile b
has the strike x = d b (from the forward) and the call price C = b c(d). So
the ray is fixed by X = x / C, and a power mean of b at equal d is the same
power mean of C at equal X. For laws with finitely many rational atoms, C is
piecewise linear and the point on each ray is found exactly. The averages of
order -1, 1 and infinity (the maximum) must be convex, with slopes in
[-1, 0]. The minimum, of order minus infinity, is not covered by the theorem
and serves as a control: the test must catch it.
"""

import random
from fractions import Fraction as Q
from itertools import pairwise

rng = random.Random(3)


def law() -> tuple[list[Q], list[Q]]:
  """Atoms, centered at their mean, and their weights."""
  n = rng.randint(2, 6)
  x = [Q(rng.randint(-400, 400), 100) for _ in range(n)]
  p = [Q(rng.randint(1, 50)) for _ in range(n)]
  p = [a / sum(p) for a in p]
  mean = sum(a * b for a, b in zip(x, p))
  return [a - mean for a in x], p


def on_ray(x: list[Q], p: list[Q], X: Q) -> Q:
  """The call price at the strike t with t = X C(t)."""

  def call(t: Q) -> Q:
    return sum((b * max(a - t, 0) for a, b in zip(x, p)), Q(0))

  atoms = sorted(set(x))
  for s, t in pairwise(atoms):
    f, g = s - X * call(s), t - X * call(t)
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
  prices = [(X, on_ray(*first, X), on_ray(*second, X)) for X in rays]
  for name, mean in MEANS.items():
    C = [mean(a, b, u) for _, a, b in prices]
    points = [(X * z, z) for (X, _, _), z in zip(prices, C)]
    steps = [(t - s, w - z) for (s, z), (t, w) in pairwise(points)]
    rise = all(dx > 0 for dx, _ in steps)
    slope = [dz / dx for dx, dz in steps] if rise else []
    convex = all(s <= t for s, t in pairwise(slope))
    if not (rise and convex and slope[0] >= -1 and slope[-1] <= 0):
      failures[name] += 1

for name, n in failures.items():
  print(f"{name}: {n} of {pairs} pairs of laws give arbitrage")
if any(failures[name] for name in ("order -1", "order 1", "maximum")):
  raise SystemExit("FAILED: a covered average is not free of arbitrage")
if not failures["minimum"]:
  raise SystemExit("FAILED: the control found nothing")
