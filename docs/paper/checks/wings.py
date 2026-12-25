"""Averages of log V along rays on straight wings (after cor:log).

A search, not a proof. Two ordered smiles V^2 = alpha + beta |k| without
butterfly arbitrage are straight at every strike but the money, with total
volatilities at the money from 1% to 3. The script averages log V along rays
with a random weight, and looks for a negative density on rays up to 60
standard deviations from the money, at volatilities up to 6. It finds none.
"""

import numpy as np

PAIRS, BATCH = 2_000_000, 10_000
rng = np.random.default_rng(1)
strikes = np.r_[0, np.geomspace(1e-4, 1e4, 60)]


def convex(alpha, beta):
  """Whether the smile has no butterfly arbitrage, that is, g >= 0."""
  w = alpha + beta * strikes[:, None]
  h = 1 - beta * strikes[:, None] / (2 * w)
  return (h**2 >= beta**2 / 4 * (1 / 4 + 1 / w)).all(axis=0)


def on_ray(alpha, beta, y):
  """V on the ray y > 0, and two derivatives of log V in y."""
  v = (beta * y + np.sqrt((beta * y) ** 2 + 4 * alpha)) / 2
  J = 2 * v - beta * y  # v^2 - beta y v = alpha
  p = beta * v / J
  q = 2 * p * (beta - p) / J
  return v, p / v, q / v - (p / v) ** 2


tried, least, highest = 0, np.inf, 0
while tried < PAIRS:
  # alpha from 1e-4 to 9, beta from 0 to 2, the greater ones in the second.
  alpha = np.exp(np.sort(rng.uniform(np.log(1e-4), np.log(9), (2, BATCH)), 0))
  beta = np.sort(rng.uniform(0, 2, (2, BATCH)), axis=0)
  first, second = zip(alpha, beta, strict=True)
  ok = convex(*first) & convex(*second)
  first, second = ([x[ok] for x in smile] for smile in (first, second))
  u = rng.uniform(0, 1, ok.sum())
  tried += ok.sum()
  for y in np.geomspace(1e-3, 60, 25) * rng.uniform(0.8, 1.2):
    (v0, *a), (v1, *b) = on_ray(*first, y), on_ray(*second, y)
    v = v0 ** (1 - u) * v1**u
    t, s = ((1 - u) * x0 + u * x1 for x0, x1 in zip(a, b, strict=True))
    # Psi / v, with v'/v = t and v''/v = s + t^2.
    density = (1 + y * t) * (1 - (v * t) ** 2 / 4) - t**2 + s
    seen = v1 <= 6
    least = min(least, density[seen].min())
    highest = max(highest, v1[seen].max())
print(f"{tried:,} pairs, volatilities up to {highest:.1f}:", end=" ")
print(f"least density of the average, over V: {least:.2g}")
if least < 0:
  raise SystemExit("FAILED: averages of log V have a negative density")
