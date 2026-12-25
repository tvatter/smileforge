"""Random averages of V along a ray, in exact arithmetic (thm:black).

At one ray y, the average of jets (v, v', v'') without negative density has no
negative density if all satisfy V^2 - k V V' <= 24, or if all lie on straight
wings. Here the jets are random rational numbers at the edge of what each
condition allows, and every sign is decided exactly. The proof does not rest
on this script: it is a check against slips.
"""

import random
from fractions import Fraction as Q

from tools import psi

rng = random.Random(24)


def rational(low, high):
  return Q(round(rng.uniform(low, high) * 1000), 1000)


def average(weights, jets):
  total = sum(weights)
  return [sum(w * x for w, x in zip(weights, m)) / total for m in zip(*jets)]


def bounded(y):
  """A jet of density zero with v^3 <= 24 (v + y p), or None."""
  v, p = rational(0.01, 9), rational(-1.99, 1.99)
  J = v + y * p
  if J <= 0 or v**3 > 24 * J:
    return None
  return v, p, -psi(y, v, p, 0)


def wing(y):
  """A jet of V^2 = al + be |k| with be >= 0 and g >= 0, or None."""
  v, p = rational(0.01, 9), rational(0, 2)
  p = p if y > 0 else -p
  if p * p * (1 / v**2 + Q(1, 4)) > 1:
    return None
  jet = v, p, p * p / v - y * p**3 / v**2
  if psi(y, *jet) < 0:
    raise SystemExit(f"FAILED: a wing with a negative density at y = {y}")
  return jet


for draw, name in (
  (bounded, "V^2 - k V V' <= 24"),
  (wing, "straight wings"),
):
  for size in (2, 3):
    done = beyond = 0
    while done < 20_000:
      y = rational(-9, 9)
      jets = [draw(y) for _ in range(size)]
      if None in jets:
        continue
      v, p, q = average([rational(0.01, 1) for _ in jets], jets)
      if v + y * p <= 0 or psi(y, v, p, q) < 0:
        raise SystemExit(f"FAILED: {name} at y = {y}, {jets}")
      beyond += any(v**3 > 24 * (v + y * p) for v, p, _ in jets)
      done += 1
    note = f" ({beyond} beyond 24)" if beyond else ""
    print(f"{name}: {done} averages of {size} smiles, none negative{note}")
