"""Averages at equal probability of exercise (rem:probability).

At the probability N(z) let N(z + D) be the mean of S where S exceeds the
strike K. Then K = exp(-z D - D^2/2) (1 + D') with D' = dD/dz, and it must not
rise with z. The script turns this into a bound on D'', and shows how averages
of f(D) at equal z exceed it next to flat smiles, where D is constant. For the
first pair of smiles of tab:event it finds how much the strike of the average
would have to rise.
"""

import numpy as np
import sympy as sp
from scipy.special import ndtri
from tools import N, along, exp, log, prove, var

z, D, D1, D2, X1, a, b, u, c = var("z D D1 D2 X1 a b u c")


def bound(D1):
  """The greatest D'' for which the strike does not rise with z."""
  return (1 + D1) * (D + (z + D) * D1)


prove(
  "slope of the log strike",
  along(-z * D - D**2 / 2, z=1, D=D1) + D2 / (1 + D1),
  (D2 - bound(D1)) / (1 + D1),
)

# The bound in terms of X = f(D), as in coordinates.py.
f = sp.Function("f")(D)
f1, f2 = f.diff(D), f.diff(D, 2)
E = f1 * bound(X1 / f1) + f2 * (X1 / f1) ** 2
for F, affine in ((D**c, c * D**c), (sp.log(D), 1)):
  value = E.subs(X1, 0).subs(f, F).doit()
  prove(f"{F}: the bound on a flat smile is {affine}", value, affine)
prove(
  "f(D): mixed derivative of the bound, times f'",
  E.diff(X1, D).subs(X1, 0),
  2,
)
# Two lines cross: the same shift D, the slopes a and b, equality in the bound.
mean = (1 - u) * a + u * b
spread = u * (1 - u) * (b - a) ** 2
prove(
  "f(D): excess of the average over the bound where two lines cross",
  (1 - u) * bound(a) + u * bound(b) + f2 / f1 * spread - bound(mean),
  spread * (z + D + f2 / f1),
)

# A flat smile, and one event after it: a rise with probability 70%, or a fall
# to 1/e of the risen price.
flat, p = 0.04, np.array([0.7, 0.3])
m = -log(p[0] + p[1] * exp(-1)) - np.array([0, 1])
k = np.linspace(-0.95, 0.45, 14001)
x = -(k[:, None] - m) / flat
z = ndtri(N(x - flat / 2) @ p)
D = ndtri(N(x + flat / 2) @ (p * exp(m))) - z
D1 = exp(k + z * D + D**2 / 2) - 1
for power, wanted in ((1, (0.011, 0.55, 0.68)), (2, (0.003, 0.57, 0.67))):
  v = ((flat**power + D**power) / 2) ** (1 / power)
  v1 = D ** (power - 1) * D1 / (2 * v ** (power - 1))
  K = exp(-z * v - v**2 / 2) * (1 + v1)
  # z falls along the grid of strikes.
  low = np.minimum.accumulate(K[::-1])[::-1]
  i = np.argmax(K / low)
  j = i + np.argmin(K[i:])
  rise, start, end = K[i] / K[j] - 1, N(z[j]), N(z[i])
  print(f"D^{power}: the strike rises by {100 * rise:.4g}%", end=" ")
  print(f"from the probability {start:.4f} to {end:.4f}")
  if (round(rise, 3), round(start, 2), round(end, 2)) != wanted:
    raise SystemExit(f"FAILED: these numbers are not {wanted}")
