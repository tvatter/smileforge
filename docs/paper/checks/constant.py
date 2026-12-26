"""No constant above 24 will do for averages of V along rays (thm:constant).

Averages of V along rays are safe where tau = V^2 - k V V' <= 24. The script
proves how tau changes along a line of call prices (eq:line). Then it builds the
smiles of the theorem at several levels of the volatility: on a ray far from the
money it takes the point where the bound is exceeded by eps / 2, and next to it
two points of zero density whose average has a negative one; each smile follows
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


def check(level, eps, y):
  """The theorem at the total volatility `level`."""

  def Phi(V, p):
    return (V + y * p) * (1 - p**2 / 4) - 2 * p**2 / V

  tau = 24 + eps / 2
  # The point, then the direction in which Phi bends most.
  slope = level * (level**2 / tau - 1) / y
  mixed, down = (diff(Phi, (level, slope), n) for n in ((1, 1), (0, 2)))
  lines, start = [], []
  for i in (-1, 1):
    V, p = level * (1 + i * size), slope - i * size * level * mixed / down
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
    largest = max(largest, *tau)
  if far > eps or largest > 24 + eps:
    raise SystemExit("FAILED: the smiles leave the bounds")
  ray = y + size**2 / 100 * np.arange(-1, 2)
  V = 0
  for line, at in zip(lines, start):
    near = at * (1 - mpf("1e-3")), at * (1 + mpf("1e-3"))
    V += meet(polygon(flat, line), lambda V: ray * V, *near) / 2
  value = butterfly(ray * V, V)[0] / call(y * V[1], V[1])
  if value >= 0:
    raise SystemExit("FAILED: no violation for the average")
  print(
    f"V = {nstr(level, 4)}: the smiles have V^2 - k V V' up to",
    f"{nstr(largest, 6)} and stay within {nstr(far, 2)} of the level;",
    f"butterfly {nstr(value, 2)} of the call",
  )


for level, eps, y in (
  (mpf("0.2"), mpf("0.1"), 12),
  (mpf(2), mpf("0.1"), 12),
  (mp.sqrt(24), mpf("0.2"), 24),
):
  check(level, eps, y)
