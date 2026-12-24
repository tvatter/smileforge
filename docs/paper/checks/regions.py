"""Random averages of smiles along a ray, in exact arithmetic.

Run with `uv run docs/paper/checks/regions.py`. The theorem for Black
volatility says that, at one ray y, the average of jets (v, p, q) with
nonnegative density has nonnegative density when all satisfy (near), or all
satisfy (far). Here the jets are random rational numbers, taken at the edge of
what each condition allows, and every sign is decided exactly. A jet at the
edge of (far) is one of a straight wing. The proof does not rest on this
script: it is a check against slips.
"""

import random
from fractions import Fraction as Q

rng = random.Random(24)


def rational(lo: float, hi: float) -> Q:
  return Q(round(rng.uniform(lo, hi) * 1000), 1000)


def psi(y: Q, v: Q, p: Q, q: Q) -> Q:
  return (v + y * p) * (1 - p * p / 4) - 2 * p * p / v + q


def average(weights: list, jets: list) -> tuple:
  total = sum(weights)
  return tuple(
    sum(w * x for w, x in zip(weights, part)) / total for part in zip(*jets)
  )


def near(y: Q) -> tuple | None:
  """A jet of zero density with v^3 <= 24 (v + y p)."""
  v, p = rational(0.01, 9), rational(-1.99, 1.99)
  J = v + y * p
  if J <= 0 or v**3 > 24 * J:
    return None
  return v, p, -psi(y, v, p, Q(0))


def far(y: Q) -> tuple | None:
  """A jet of w = al + be |k|, that is with (V^2)'' = 0, and g >= 0."""
  v, p = rational(0.01, 9), rational(0, 2)
  p = p if y > 0 else -p
  if p * p * (1 / v**2 + Q(1, 4)) > 1:
    return None
  jet = v, p, p * p / v - y * p**3 / v**2
  assert psi(y, *jet) >= 0
  return jet


def run(name: str, n: int, draw, size: int) -> None:
  done = beyond = 0
  while done < n:
    y = rational(-9, 9)
    jets = [draw(y) for _ in range(size)]
    if None in jets:
      continue
    z = average([rational(0.01, 1) for _ in jets], jets)
    if z[0] + y * z[1] <= 0 or psi(y, *z) < 0:
      raise SystemExit(f"FAILED: {name} at y = {y}, {jets}")
    beyond += any(v**3 > 24 * (v + y * p) for v, p, _ in jets)
    done += 1
  text = f"{name}, {size} smiles: {n} averages, none with a negative density"
  print(text + (f" ({beyond} beyond (near))" if beyond else ""))


for size in (2, 3):
  run("(near)", 40_000, near, size)
  run("(far)", 40_000, far, size)
