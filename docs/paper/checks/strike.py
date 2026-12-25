"""Smooth rules at equal strike that are safe for all smiles (thm:strike).

Take two smiles whose call prices are lines between the strikes K and L, with
the same price at L. Next to L a smooth rule averages the two lines with a
weight omega. If the result is convex, it stays above this blend up to K. The
average of f(V) with the weight u has omega = u. The script takes V, V^2 and
log V with equal weights: the averages start along the blend at L, but fall
below it, and a butterfly has a negative value. The average of two flat smiles
also falls below the blend. All numbers have 30 digits.

For omega = 0 the theorem says nothing, and there are such rules: the price
C0 + G(C1 - C0) with a convex G, G(0) = G'(0) = 0 and G' <= 1. Its second
derivative is a sum of three terms that are not negative.
"""

import numpy as np
import sympy as sp
from mpmath import mp, mpf, nstr
from tools import along, butterfly, call, log, meet, polygon, prove, sqrt, var

# The two call prices with two derivatives in K, and G as a function of D.
C0, C1, S0, S1, B0, B1 = var("C0 C1 S0 S1 B0 B1")
G = sp.Function("G")


def d(f):
  return along(f, C0=S0, C1=S1, S0=B0, S1=B1)


D = C1 - C0
G1, G2 = (sp.diff(G(D), C1, n) for n in (1, 2))
prove(
  "second derivative of C0 + G(C1 - C0)",
  d(d(C0 + G(D))).doit(),
  (1 - G1) * B0 + G1 * B1 + G2 * (S1 - S0) ** 2,
)

mp.dps = 30
K, L, end, low = mpf("1.2"), mpf(3), mpf("1e-4"), mpf("0.05")
lines = []
for V in map(mpf, ("0.1", "0.4")):
  b = (call(log(K), V) - end) / (L - K)
  a = end + b * L
  if not (0 < b < 1 and 0 < a < 1):
    raise SystemExit("FAILED: a line is not admissible")
  lines.append((a, b))


def between(strikes):
  """The volatilities of the two smiles, and the blend of their prices."""
  k = log(strikes)
  V = [meet(polygon(low, line), lambda V: k, low, mpf(2)) for line in lines]
  return k, V, sum(a - b * strikes for a, b in lines) / 2


grid = between(K + (L - K) * np.arange(41) / 40)
last = between(L - np.array([mpf("1e-9"), 0]))
for name, mean in (
  ("V", lambda x, y: (x + y) / 2),
  ("V^2", lambda x, y: sqrt((x * x + y * y) / 2)),
  ("log V", lambda x, y: sqrt(x * y)),
):
  k, V, blend = last
  slope = np.diff(call(k, mean(*V)))[0] / np.diff(blend)[0]
  k, V, blend = grid
  least = min(call(k, mean(*V)) / blend)
  worst = min(butterfly(k, mean(*V)))
  a, b = mpf("0.1"), mpf("0.2")
  flat = 2 * call(1, mean(a, b)) / (call(1, a) + call(1, b))
  print(f"{name}: at L {nstr(slope, 7)} of the slope of the blend,", end=" ")
  print(f"then down to {nstr(least, 3)} of its price,", end=" ")
  print(f"butterfly {nstr(worst, 3)}")
  print(f"  flat smiles {a} and {b}, k = 1: {nstr(flat, 2)} of the blend")
  if abs(slope - 1) > 1e-6 or least >= 1 or worst >= 0 or flat >= 1:
    raise SystemExit(f"FAILED: averages of {name} at equal strike")
