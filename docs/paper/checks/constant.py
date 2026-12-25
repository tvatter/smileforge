"""The bounds for averages of V and V^2 along rays are the best (thm:constant).

Averages of V along rays are safe where tau = V^2 - k V V' <= 24, and those of
w = V^2 where -k w' <= A(w) = 48 - 4 w + 4 (w^2 - 12 w + 144)^(1/2). The script
proves how tau changes along a line of call prices. Then it builds the smiles of
the theorem at several levels of the volatility: on a ray far from the money
it takes the point where the bound is exceeded by eps / 2, and next to it two
points of zero density whose average has a negative one; each smile follows
the tangents of its call prices at these points and is flat elsewhere. It
checks the level and the bound along both lines, and prices a butterfly of
negative value on the average. The last part has 90 digits.
"""

from functools import partial

import numpy as np
from mpmath import diff, mp, mpf, nstr
from tools import (
  N,
  along,
  butterfly,
  call,
  exp,
  meet,
  phi,
  polygon,
  prove,
  solve,
  tangent,
  var,
)

v, p, z = var("v p z")
J = v + z * p  # dk/dz on the ray k = z V, where v' = p
bend = 2 * p**2 / v - J * (1 - p**2 / 4)  # v'' if the density vanishes
prove("V^2 - k V V' is v^3 / J", v**2 - z * v * v * (p / J), v**3 / J)
prove(
  "its rate along a line of prices",
  along(v**3 / J, z=1, v=p, p=bend),
  v**2 / J * (p + z * v * (1 - p**2 / 4)),
)

mp.dps, size = 90, mpf("1e-9")


def above(line, flat, k):
  """How much the line a - b K exceeds the call price at the volatility flat,
  relative to this price."""
  a, b = line
  return (a - b * exp(k)) / call(k, flat) - 1


def check(rho, level, eps, y):
  """The theorem for averages of V^rho at the total volatility `level`."""
  w = level**2
  best = 24 if rho == 1 else 48 - 4 * w + 4 * mp.sqrt(w**2 - 12 * w + 144)

  def E(X, X1):
    V = X ** (mpf(1) / rho)
    t = X1 / (rho * X)
    return rho * X * ((1 + y * t) * (1 - (V * t) ** 2 / 4) - (1 + rho) * t**2)

  tau = best + eps / 2 if rho == 1 else w + (best + eps / 2) / 2
  # The point, then the direction in which E bends most.
  X, X1 = level**rho, rho * level**rho * (w / tau - 1) / y
  mixed, down = (diff(E, (X, X1), n) for n in ((1, 1), (0, 2)))
  lines, start = [], []
  for i in (-1, 1):
    x, x1 = X * (1 + i * size), X1 - i * size * X * mixed / down
    V = x ** (mpf(1) / rho)
    p = x1 * V / (rho * x)
    start.append(V)
    lines.append(tangent(y * V, V, p / (V + y * p)))
  flat = start[0] * (1 - size)
  far = largest = 0
  for line, V in zip(lines, start):
    excess = partial(above, line, flat)
    k = left = y * V
    while excess(left) > 0:
      left /= 2
    left, right = solve(excess, left, k), solve(excess, k, 2 * k)
    k = left + (right - left) * np.arange(12) / 11
    V = meet(polygon(flat, line), lambda V, k=k: k, level / 2, 2 * level)
    d2 = -k / V - V / 2
    V1 = (N(d2) - line[1]) / phi(d2)
    tau = V * (V - k * V1)
    if np.any(np.diff(tau) < 0):
      raise SystemExit("FAILED: V^2 - k V V' decreases along a line")
    far = max(far, *abs(V - level))
    largest = max(largest, *(tau if rho == 1 else 2 * (tau - V**2)))
  if far > eps or largest > best + eps:
    raise SystemExit("FAILED: the smiles leave the bounds")
  ray = y + size**2 / 100 * np.arange(-1, 2)
  X = 0
  for line, V in zip(lines, start):
    near = V * (1 - mpf("1e-3")), V * (1 + mpf("1e-3"))
    X += meet(polygon(flat, line), lambda V: ray * V, *near) ** rho / 2
  V = X ** (mpf(1) / rho)
  value = butterfly(ray * V, V)[0] / call(y * V[1], V[1])
  if value >= 0:
    raise SystemExit("FAILED: no violation for the average")
  print(
    f"V^{rho} at V = {nstr(level, 4)}: bound {nstr(best, 6)}, the smiles have",
    f"{nstr(largest, 6)} and stay within {nstr(far, 2)} of the level;",
    f"butterfly {nstr(value, 2)} of the call",
  )


for rho, level, eps, y in (
  (1, mpf("0.2"), mpf("0.1"), 12),
  (1, mpf(2), mpf("0.1"), 12),
  (1, mp.sqrt(24), mpf("0.2"), 24),
  (2, mpf("0.2"), mpf("0.1"), 12),
  (2, mpf(2), mpf("0.1"), 12),
  (2, mpf(15), mpf("0.5"), 50),
):
  check(rho, level, eps, y)
