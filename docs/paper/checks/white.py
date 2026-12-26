"""Averages of log V at equal x = k / sqrt(T), White's rule (prop:white).

In terms of the implied volatility sigma(x) = V / sqrt(T) and of L = log sigma
the script proves what g is, and that a smile with g = 0 and slope zero has
L'' = -1 / sigma^2, whatever T. The average of two such smiles with different
volatilities has g < 0. For comparison it proves g for two smiles with the same
volatility and opposite slopes, where the sign depends on the time to expiry.

Then it builds the smiles of the proposition from option prices, with 50 digits:
flat ones and the tangents of flat ones slightly above. At three places x, the
money included, and at four levels it checks that they are ordered and next to
flat, and finds g < 0 and a butterfly with a negative price on their averages.
"""

import numpy as np
from mpmath import mp, mpf, nstr
from tools import (
  along,
  butterfly,
  density,
  meet,
  polygon,
  prove,
  slopes,
  tangent,
  var,
)

# With r = sqrt(T) and k = r x: V = r S, V' = dS/dx and V'' = d2S/dx2 / r. The
# derivatives of S = e^L in x are S L1 and S (L2 + L1^2).
x, r, S, L1, L2, s, d, r0, r1 = var("x r S L1 L2 s d r0 r1")


def g_of(S, L1, L2, r):
  return (1 - x * L1) ** 2 + S**2 * (L2 + L1**2) - r**2 * S**4 * L1**2 / 4


S1 = S * L1
S2 = along(S1, S=S * L1, L1=L2)
prove(
  "g in terms of L = log sigma",
  density(r * x, r * S, S1, S2 / r),
  g_of(S, L1, L2, r),
)
prove("slope zero: g = 1 + sigma^2 L''", g_of(S, 0, L2, r), 1 + S**2 * L2)


def bend(S, L1, r):
  """The second derivative of L where g = 0."""
  return -g_of(S, L1, 0, r) / S**2


# The same volatility and the slopes s d and -(1 - s) d, with mean zero.
mean = (1 - s) * bend(S, s * d, r0) + s * bend(S, -(1 - s) * d, r1)
prove(
  "one volatility, opposite slopes",
  g_of(S, 0, mean, r),
  -s
  * (1 - s)
  * d**2
  * (x**2 + S**2 - S**4 / 4 * (s * r0**2 + (1 - s) * r1**2)),
)

mp.dps = 50
T0, T1, e = mpf(1) / 12, mpf(1) / 4, mpf("1e-6")
weights = [mpf(w) for w in ("0.02", "0.5", "0.98")]
far, most, cheapest = np.zeros(3), -mp.inf, -mp.inf
for c in map(mpf, ("0.05", "0.2", "1", "5")):
  for place in map(mpf, ("-1.5", "0", "0.7")):
    x0, roots, smiles = place * c, [mp.sqrt(T) for T in (T0, T1)], []
    # The volatilities c (1 -+ e) at x0. The later one is the lower one.
    for root, level in zip(roots, (c * (1 + e), c * (1 - e)), strict=True):
      line = tangent(x0 * root, level * root, 0)
      smiles.append(polygon(level * (1 - e / 100) * root, line))

    def implied(i, x, root=roots, smile=smiles, c=c):
      """The implied volatility of the smile i at equal x."""
      k = x * root[i]
      V = meet(smile[i], lambda V: k, c * root[i] / 2, 2 * c * root[i])
      return V / root[i]

    # Next to flat, and flat again at both ends, at strikes around x0.
    grid = x0 + c * mpf("0.02") * np.linspace(-1, 1, 81)
    sig = [implied(i, grid) for i in (0, 1)]
    for i in (0, 1):
      ends = abs(sig[i][-1] / sig[i][0] - 1)
      new = max(abs(sig[i] / c - 1)), max(abs(slopes(grid, sig[i])[0])), ends
      far = np.maximum(far, [float(z) for z in new])
    if max(sig[0]) * roots[0] >= min(sig[1]) * roots[1]:
      raise SystemExit("FAILED: the two smiles are not ordered")
    x = x0 + c * mpf("1e-12") * np.arange(-1, 2)
    near = [implied(i, x) for i in (0, 1)]
    for w in weights:
      root = roots[0] ** (1 - w) * roots[1] ** w
      V = root * near[0] ** (1 - w) * near[1] ** w
      value = density(x0 * root, V[1], *(z[0] for z in slopes(x * root, V)))
      most = max(most, value / (w * (1 - w)))
      cheapest = max(cheapest, butterfly(x * root, V)[0])
print(f"36 averages of two smiles: g <= {nstr(most, 3)} s (1 - s),", end=" ")
print(f"butterflies cost at most {nstr(cheapest, 3)}")
print("  |sigma/c - 1| <= {:.1g}, |sigma'| <= {:.1g},".format(*far), end=" ")
print(f"{far[2]:.0e} at the ends")
if most >= 0 or cheapest >= 0:
  raise SystemExit("FAILED: no arbitrage next to flat smiles")
if far[0] > 2e-6 or far[1] > 0.01 or far[2] > 1e-12:
  raise SystemExit("FAILED: the smiles are not close to flat ones")
# The two values of L differ by 2 e, so g is close to -8 s (1 - s) e^2.
if abs(most / (8 * e**2) + 1) > mpf("1e-3"):
  raise SystemExit("FAILED: the size of g")
