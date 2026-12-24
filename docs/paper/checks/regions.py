"""Random averages of smiles along a ray, in exact arithmetic.

Run with `uv run docs/paper/checks/regions.py`. The theorem for Black
volatility says that, at one ray y, the average of two jets (v, p, q) with
nonnegative density has nonnegative density when both satisfy (near), or
both satisfy (far). Here the jets are random rational numbers, taken at the
edge of what each condition allows, and every sign is decided exactly. The
proof does not rest on this script: it is a check against slips.
"""

import random
from fractions import Fraction as Q

rng = random.Random(24)


def rational(lo: float, hi: float) -> Q:
  return Q(round(rng.uniform(lo, hi) * 1000), 1000)


def psi(y: Q, v: Q, p: Q, q: Q) -> Q:
  return (v + y * p) * (1 - p * p / 4) - 2 * p * p / v + q


def average(u: Q, a: tuple, b: tuple) -> tuple:
  return tuple((1 - u) * s + u * t for s, t in zip(a, b))


def near(y: Q) -> tuple | None:
  """A jet of zero density with v^3 <= 24 (v + y p)."""
  v, p = rational(0.01, 9), rational(-1.99, 1.99)
  J = v + y * p
  if J <= 0 or v**3 > 24 * J:
    return None
  return v, p, -psi(y, v, p, Q(0))


def far(y: Q, ka: Q, m: Q) -> tuple | None:
  """A jet at the edge of (far): y^2 (2 p^2 / v - q) = ka (v + y p)."""
  v, p = rational(0.01, 9), rational(-1, 1) * m
  J = v + y * p
  if J <= 0:
    return None
  return v, p, 2 * p * p / v - ka * J / y**2


def wing(y: Q, r: Q, be: Q) -> tuple[tuple, Q]:
  """The jet of w = al + be |k| on the ray y > 0, and 4 al / be^2."""
  v = be * y * (1 + r) / 2
  p = be * (1 + r) / (2 * r)
  q = be * (r * r - 1) / (2 * y * r**3)
  assert v * v == be**2 * y**2 * (r * r - 1) / 4 + be * y * v
  return (v, p, q), y * y * (r * r - 1)


def run(name: str, n: int, draw) -> None:
  done = 0
  while done < n:
    case = draw()
    if case is None:
      continue
    y, a, b = case
    z = average(rational(0.01, 0.99), a, b)
    if z[0] + y * z[1] <= 0 or psi(y, *z) < 0:
      raise SystemExit(f"FAILED: {name} at y = {y}, {a}, {b}")
    done += 1
  print(f"{name}: {n} averages, none with a negative density")


def near_pair():
  y = rational(-6, 6)
  a, b = near(y), near(y)
  return None if a is None or b is None else (y, a, b)


def far_pair():
  y, m = rational(-9, 9), rational(0, 1.99)
  if y == 0:
    return None
  ka = y * y * (1 - m * m / 4)
  a, b = far(y, ka, m), far(y, ka, m)
  return None if a is None or b is None else (y, a, b)


def wing_pair():
  y = rational(0.5, 15)
  (a, s), (b, t) = (
    wing(y, rational(0.05, 4), rational(0.01, 1.99)) for _ in range(2)
  )
  m = max(a[1], b[1])
  if m >= 2 or (y * y + min(s, t)) * (1 - m * m / 4) < 1:
    return None
  return y, a, b


run("(near)", 60_000, near_pair)
run("(far)", 60_000, far_pair)
run("straight wings", 60_000, wing_pair)
