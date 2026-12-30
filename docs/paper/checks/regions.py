"""Random averages of powers of V along a ray (thm:rays).

At one ray y, the average of V^r for two or three smiles without negative
density has no negative density if all satisfy V^2 - k V V' <= 12 (r + 1), or if
all satisfy k (V^2)' >= 0 and 2 g >= (V^2)'' >= 0, the condition for the wings.
For r >= 2 the first condition is replaced by the weaker one (eq:weaker), which
follows from it. Here the values and derivatives (v, v', v'') on the ray
are random numbers at the edge of what each condition allows. For averages of V
and of V^2 they are rational and every sign is decided exactly. Other powers
are irrational, and floats have to do. The proof does not rest on this script:
it is a check against slips.
"""

import random
from fractions import Fraction as Q

import numpy as np
from tools import draw, points, psi

rng = random.Random(24)


def allowed(r, w, h):
  """eq:condition, or eq:weaker for r >= 2, with h = 1 - k V' / V, w = V^2."""
  if r < 2:
    return w * h <= 12 * (r + 1)
  return w * (h + (r - 1) * (2 - 3 / h)) <= 4 * (r + 1) * (r + 2)


def rest(r, y, n, X1, v2):
  """E(X, X') for X = V^r / r, from n = V^r, X' and V^2."""
  ratio = X1**2 / n
  return (n + y * X1) * (1 - ratio * v2 / n / 4) - (r + 1) * ratio


def power(r, v, p, q):
  """The values n = V^r, X' and X'' from v, v' and v''."""
  n = v**r
  return n, n * p / v, n * q / v + (r - 1) * n * p * p / v**2


def near(r, y, v, p):
  """The point of density zero, or None if the condition fails."""
  J = v + y * p
  if v * J <= 0 or not allowed(r, v * v, v / J):
    return None
  return v, p, -psi(y, v, p, 0)


def wing(r, y, v, p):
  """The point with (V^2)'' = 0 and k (V^2)' >= 0, or None if g < 0."""
  p = abs(p) if y > 0 else -abs(p)
  if v**2 * (1 - p**2 / 4) < p**2 or not v:
    return None
  return v, p, p * p / v - y * p**3 / v**2


for condition, box in ((near, (-3, 3)), (wing, (-2, 2))):
  for r, size in ((1, 2), (1, 3), (2, 2), (2, 3)):
    done = beyond = 0
    while done < 8_000:
      y = draw(rng, -9, 9)
      jets = [condition(r, y, *x) for x in points(rng, size, (0, 9), box)]
      if None in jets:
        continue
      weights = [Q(rng.randint(1, 99)) for _ in jets]
      n, X1, X2 = (
        sum(a * x for a, x in zip(weights, m, strict=True)) / sum(weights)
        for m in zip(*(power(r, *jet) for jet in jets), strict=True)
      )
      v2 = n if r == 2 else n * n
      if n + y * X1 <= 0 or X2 + rest(r, y, n, X1, v2) < 0:
        raise SystemExit(f"FAILED: V^{r} at y = {y}, {jets}")
      beyond += any(v**3 > 12 * (r + 1) * (v + y * p) for v, p, _ in jets)
      done += 1
    print(
      f"V^{r}, {condition.__name__}: {done} averages of {size} smiles, none",
      f"negative, {beyond} beyond {12 * (r + 1)}",
    )

# The other powers, in floats. Both smiles have density zero or a straight wing.
floats, size = np.random.default_rng(24), 400_000
for r in (1.25, 1.5, 1.9, 2.5, 3, 5):
  y = floats.uniform(-9, 9, size)
  close = np.where(floats.random(size) < 0.5, 1, 0.1)
  v = floats.uniform(0.01, 9, (2, size))
  v[1] = v[0] + close * (v[1] - v[0])
  u = floats.uniform(0, 1, size)
  for name in ("near", "wing"):
    p = floats.uniform(-3, 3, (2, size))
    p[1] = p[0] + close * (p[1] - p[0])
    if name == "wing":
      p = np.sign(y) * abs(p)
    J = v + y * p
    with np.errstate(all="ignore"):
      if name == "near":
        good = (J > 0) & allowed(r, v * v, v / J)
        q = -psi(y, v, p, 0)
      else:
        good = v**2 * (1 - p**2 / 4) >= p**2
        q = p * p / v - y * p**3 / v**2
    good = good.all(0)
    n, X1, X2 = ((1 - u) * m[0] + u * m[1] for m in power(r, v, p, q))
    value = X2 + rest(r, y, n, X1, n ** (2 / r))
    least = (value / (1 + abs(X2) + n))[good].min()
    print(f"V^{r}, {name}: {good.sum()} averages, density >= {least:.0e}")
    if least < -1e-12 or (n + y * X1)[good].min() <= 0:
      raise SystemExit(f"FAILED: V^{r}")
