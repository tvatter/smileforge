"""The bound for averages of powers of V along rays is sharp (thm:constant).

Averages of V^r along rays are safe where V^2 h with h = 1 - k V' / V is at
most 12 (r + 1). For r >= 2 it is enough that V^2 (h + (r - 1) (2 - 3 / h)) is
at most 4 (r + 1) (r + 2). At h = 3 both say the same. The script proves this,
and how tau = V^2 h changes along a line of call prices.
Then it builds the smiles of prop:beyond for several powers and levels of the
volatility: on a ray far from the money it takes the point where the second
bound is exceeded by 0.1, and next to it two points of zero density whose
averages have a negative one; each smile follows the tangents of its call prices
at these points and is flat elsewhere. It checks the level and tau along both
lines, and prices butterflies of negative value on three averages. At a point
0.1 below the bound, the same smiles give butterflies of positive value. At the
level V^2 = 4 (r + 1), where h = 3, these are the smiles of the theorem: tau
exceeds 12 (r + 1) by less than 0.2. For r = 2 the last level is V = 35, where
-k (V^2)' is close to 24 at the bound (eq:variance): it is sharp in the limit of
high volatilities. The last part has 90 digits, and more at this level.
"""

from functools import partial

import numpy as np
from mpmath import mp, mpf, nstr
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

r, w = var("r w")
prove(
  "at h = 3 the two bounds are the same",
  4 * (r + 1) * (r + 2) - w * (3 + (r - 1) * (2 - 1)),
  (r + 2) / 3 * (12 * (r + 1) - 3 * w),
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

mp.dps = 90


def above(line, flat, k):
  """How much the line a - b K exceeds the call price at the volatility flat,
  relative to this price."""
  a, b = line
  return (a - b * exp(k)) / call(k, flat) - 1


def point(r, level, y, h, size):
  """The value and the slope in k of a point next to the one with V = level and
  h, in the direction (zeta, omega) = (z, 1) that eq:squares singles out."""
  z = -(3 - h) / (r + 2)
  if abs(z) < mpf("0.01"):
    z = mpf("0.01")
  tilt = (1 / h - 1) / y  # v' / v
  grow = 1 + r * z * size
  V, p = level * grow ** (1 / r), tilt * (1 + size * (1 + r * z)) / grow
  return V, p / (1 + y * p)


def steepest(r, level, shift):
  """The h at which the left side of the condition is the right plus shift."""
  w = level**2
  b = 2 * (r - 1) * w - 4 * (r + 1) * (r + 2) - shift
  return (-b + mp.sqrt(b * b + 12 * (r - 1) * w * w)) / (2 * w)


def check(r, level, shift, eps, y, size):
  """The theorem at the total volatility `level`, with two points about `size`
  apart. It returns the greatest V^2 - k V V' on the two lines."""
  h = steepest(r, level, shift)
  start, lines = [], []
  for V, V1 in sorted(point(r, level, y, h, s * size) for s in (-1, 1)):
    start.append(V)
    lines.append(tangent(y * V, V, V1))
  flat = start[0] * (1 - size)
  far = largest = 0
  for line, V in zip(lines, start, strict=True):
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
  if far > eps or largest > level**2 * h + eps:
    raise SystemExit("FAILED: the smiles leave the bounds")
  ray = y + size**2 / 100 * np.arange(-1, 2)
  v = []
  for line, at in zip(lines, start, strict=True):
    near = at * (1 - mpf("1e-3")), at * (1 + mpf("1e-3"))
    v.append(meet(polygon(flat, line), lambda V: ray * V, *near))
  values = []
  for u in map(mpf, ("0.01", "0.5", "0.99")):
    V = ((1 - u) * v[0] ** r + u * v[1] ** r) ** (1 / r)
    values.append(butterfly(ray * V, V)[0] / call(y * V[1], V[1]))
  if any((value < 0) != (shift > 0) for value in values):
    raise SystemExit("FAILED: the sign of a butterfly on an average")
  if abs(level**2 - 4 * (r + 1)) < mpf("1e-60") and abs(
    largest - 12 * (r + 1)
  ) > mpf("0.2"):
    raise SystemExit("FAILED: V^2 - k V V' is not close to 12 (r + 1)")
  print(
    f"V^{nstr(r, 2)} at V = {nstr(level, 4)}, the bound",
    f"{'+' if shift > 0 else '-'} 0.1: V^2 - k V V' is up to",
    f"{nstr(largest, 6)};",
    f"V within {nstr(far, 2)};",
    f"butterflies {nstr(min(values), 2)} to {nstr(max(values), 2)}",
  )
  return largest


for r, level, y in (
  (1, "0.2", 12),
  (1, "2", 12),
  (1, "4.85", 24),
  (2, "0.2", 12),
  (2, "2", 12),
  (2, "7", 40),
  (1.5, "2", 12),
  (1, mp.sqrt(8), 24),
  (1.5, mp.sqrt(10), 24),
  (2, mp.sqrt(12), 24),
  (3, "4", 24),
  (4, mp.sqrt(20), 24),
):
  for shift in ("0.1", "-0.1"):
    check(mpf(r), mpf(level), mpf(shift), mpf("0.2"), y, mpf("1e-9"))

# At high volatilities V^2 - k V V' grows fast along a line, so the two points
# have to be closer.
mp.dps, level = 160, mpf(35)
for shift in ("0.1", "-0.1"):
  most = check(mpf(2), level, mpf(shift), mpf("0.2"), 60, mpf("1e-15"))
  fall = 2 * (most - level**2)  # -k (V^2)'
  print(f"  -k (V^2)' is up to {nstr(fall, 4)}")
  if not 24 < fall < 24.5:
    raise SystemExit("FAILED: -k (V^2)' is not close to 24")
