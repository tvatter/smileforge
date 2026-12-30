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

Last, the same smiles with other volatilities at the money (the remark after the
proof). With that of the usual rule the script proves what g is, and finds this
value on whole smiles. With a given one it finds g < 0 if the implied volatility
of the average is at least the geometric mean of the two, and g > 0 far below.
"""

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

# The remark. At x0 the slopes are zero and L'' = -1 / a^2 and -1 / b^2, with
# the volatilities a and b. The variance at the money is linear in time, so V^2
# is m a^2 T0 at x0, with m = 1 + tau (R - 1). Here T is in units of T0.
a, b, tau, late = var("a b tau late")
R, T = late * b**2 / a**2, 1 + tau * (late - 1)
m = 1 + tau * (R - 1)


def usual(s, m, R, T, a, b):
  """The function g at x0 with the volatility at the money of the usual rule."""
  return -m / T * (1 - a**2 / b**2) * ((1 - 1 / m) / (1 - 1 / R) - s)


prove(
  "the volatility at the money of the usual rule",
  g_of(a * sp.sqrt(m / T), 0, -(1 - s) / a**2 - s / b**2, r),
  usual(s, m, R, T, a, b),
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

# The remark on the same smiles, now with the later volatility above the
# earlier one, at three dates for each pair.
off, given, free = 0, -mp.inf, mp.inf
roots = [mp.sqrt(T) for T in (T0, T1)]
for c in map(mpf, ("0.05", "0.2", "1", "5")):
  for place in map(mpf, ("-1.5", "0", "0.7")):
    x0, pair = place * c, (c * (1 - e), c * (1 + e))
    money, near = [], []
    x = x0 + c * mpf("1e-12") * np.arange(-1, 2)
    for root, level in zip(roots, pair, strict=True):
      line = tangent(x0 * root, level * root, 0)
      smile = polygon(level * (1 - e / 100) * root, line)
      for at, found in ((x, near), (0 * x[:1], money)):
        k = at * root
        ends = c * root / 2, 2 * c * root
        found.append(meet(smile, lambda V, k=k: k, *ends))

    def value(w, date, x0=x0, x=x, near=near):
      """The function g at x0 of the average with the weight w at a date."""
      k, V = x * mp.sqrt(date), near[0] ** (1 - w) * near[1] ** w
      return density(k[1], V[1], *(z[0] for z in slopes(k, V)))

    v0, v1 = (z[0] ** 2 for z in money)
    for share in map(mpf, ("0.05", "0.5", "0.95")):
      date = T0 + share * (T1 - T0)
      big = (T1 / T0) * (pair[1] / pair[0]) ** 2
      grown = 1 + share * (big - 1)
      w = mp.log(((1 - share) * v0 + share * v1) / v0) / mp.log(v1 / v0)
      formula = usual(w, grown, big, date / T0, *pair)
      if formula >= 0:
        raise SystemExit("FAILED: the sign with the usual volatility")
      off = max(off, abs(value(w, date) / formula - 1))
      # The implied volatility of the average is the geometric mean at the
      # date of the rule itself. It is higher before it and lower after it.
      own = T0 ** (1 - share) * T1**share
      given = max(given, value(share, own), value(share, own * mpf("0.9")))
      free = min(free, value(share, own * mpf("1.1")))
print("36 averages with the volatility at the money of the usual rule: g < 0,")
print(f"  as in the formula up to {nstr(off, 1)}. With a given one:", end=" ")
print(f"g <= {nstr(given, 2)} from the geometric mean on,")
print(f"  and g >= {nstr(free, 2)} where the volatility is 5% lower")
if off > mpf("1e-6") or given >= 0 or free <= 0:
  raise SystemExit("FAILED: the remark on the volatility at the money")
