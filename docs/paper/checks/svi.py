"""Raw SVI smiles and the wing condition of the main theorem (thm:black).

A raw SVI smile is V^2 = w(k) = a + b (rho x + (x^2 + c^2)^(1/2)), where x is
k - m. The script proves that g - w''/2 depends only on k w'/w, w' and 1/w, and
that it is 1/4 - be^2/16 in the limit of a wing with the slope be. Then it draws
pairs of raw SVI smiles that are ordered and free of butterfly arbitrage, and
looks at the points where they meet the rays k = y V, out to y = 10^4. On each
ray both satisfy V^2 - k V V' <= 24, or both satisfy k w' >= 0 and 2 g >= w''
>= 0. The first condition alone fails on every pair, since the wings rise. The
averages of V along the rays have no negative density.
"""

from fractions import Fraction as Q

import numpy as np
from tools import density, prove, psi, solve, var

w, k, w1, w2, u, be = var("w k w1 w2 u be")


def wing(share, w1, inverse):
  """The function g - w''/2 of share = k w'/w, w' and inverse = 1/w."""
  return (1 - share / 2) ** 2 - w1**2 / 4 * (inverse + Q(1, 4))


V = var("V")[0]
V1 = w1 / (2 * V)
prove(
  "g - w''/2 on any smile",
  density(k, V, V1, (w2 / 2 - V1**2) / V) - w2 / 2,
  wing(k * w1 / V**2, w1, 1 / V**2),
)
prove("its limit on a wing", wing(1, be, 0), (4 - be**2) / 16)


def smile(shape, k):
  """The volatility of a raw SVI smile and its first two derivatives."""
  a, b, rho, m, c = shape
  root = np.hypot(k - m, c)
  V = np.sqrt(a + b * (rho * (k - m) + root))
  w1, w2 = b * (rho + (k - m) / root), b * c * c / root**3
  return V, w1 / (2 * V), (w2 / 2 - (w1 / (2 * V)) ** 2) / V, w1, w2


def draw(rng):
  """Two shapes. The later one is wider and higher."""
  level, skew = np.exp(rng.uniform(-6, 0)), rng.uniform(-0.9, 0.3)
  size = np.sqrt(level)
  b = size * np.exp(rng.uniform(-2, 0.5))
  c, m = size * np.exp(rng.uniform(-2, 1)), size * rng.uniform(-0.3, 0.3)
  first = level, b, skew, m, c
  grow = 1 + rng.uniform(0, 1, 3)
  change = skew + rng.uniform(-0.1, 0.1), m * grow[1]
  return first, (level * grow[0], b * grow[1], *change, c * grow[2])


rng = np.random.default_rng(12)
y = np.sinh(np.linspace(-10, 10, 2001))
pairs, tried, last, least = 0, 0, 0.0, np.inf
beyond = np.zeros(2)
while pairs < 300:
  tried += 1
  shapes = draw(rng)
  if max(b * (1 + abs(rho)) for _, b, rho, _, _ in shapes) >= 1.95:
    continue
  strikes = np.sinh(np.linspace(-14, 14, 4001))
  V = [smile(s, strikes) for s in shapes]
  if min(V[1][0] - V[0][0]) < 0:
    continue
  if min(density(strikes, *v[:3]).min() for v in V) < 0:
    continue
  jets, near, far = [], True, True
  for shape in shapes:
    top = 4 + 4 * abs(y)
    v = solve(lambda v, s=shape: smile(s, y * v)[0] - v, 1e-6, 100 * top)
    k = y * v
    _, V1, V2, w1, w2 = smile(shape, k)
    g = density(k, v, V1, V2)
    J = v / (1 - k * V1 / v)
    p = J * V1
    jets.append((v, p, g * J**3 / v**2 - psi(y, v, p, 0)))
    tau = v * v - k * v * V1
    near, far = near & (tau <= 24), far & (k * w1 >= 0) & (2 * g >= w2)
  if not np.all(near | far):
    raise SystemExit(f"FAILED: neither condition for {shapes}")
  if np.all(near):
    raise SystemExit("FAILED: the first condition should fail on the wings")
  # The rays from which the second condition holds, and to which the first does.
  last = max(last, abs(y[~far]).max(initial=0))
  beyond += np.mean(near & far), np.mean(~near)
  for u in (0.1, 0.5, 0.9):
    v, p, q = ((1 - u) * m + u * n for m, n in zip(*jets, strict=True))
    least = min(least, (psi(y, v, p, q) / v).min())
  pairs += 1
print(f"{pairs} pairs of raw SVI smiles, of {tried} drawn: one condition on")
print(f"  each ray, the second one from |k/V| = {last:.3g} on at the latest,")
print("  on {:.0%} of the rays both, on {:.0%} only it".format(*beyond / pairs))
print(f"  averages of V along rays: Psi / V >= {least:.2g}")
if least < 0:
  raise SystemExit("FAILED: averages of raw SVI smiles")
