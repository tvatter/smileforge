"""Random averages of V along a ray, in exact arithmetic (thm:black).

At one ray y, the average of jets (v, v', v'') without negative density has no
negative density if all satisfy V^2 - k V V' <= 24, or if all satisfy k (V^2)'
>= 0 and 2 g >= (V^2)'' >= 0, the condition for the wings. Here the jets are
random rational numbers at the edge of what each condition allows, and every
sign is decided exactly. The proof does not rest on this script: it is a check
against slips.
"""

import random
from fractions import Fraction as Q

from tools import draw, points, psi

rng = random.Random(24)


def average(weights, jets):
  total = sum(weights)
  return [sum(w * x for w, x in zip(weights, m)) / total for m in zip(*jets)]


def bounded(y, v, p):
  """The jet of density zero, or None if not v^3 <= 24 (v + y p)."""
  J = v + y * p
  if v * J <= 0 or v**3 > 24 * J:
    return None
  return v, p, -psi(y, v, p, 0)


def wing(y, v, p):
  """The jet with (V^2)'' = 0 and k (V^2)' >= 0, or None if g < 0."""
  p = abs(p) if y > 0 else -abs(p)
  if v**2 * (1 - p**2 / 4) < p**2 or not v:
    return None
  jet = v, p, p * p / v - y * p**3 / v**2
  if psi(y, *jet) < 0:
    raise SystemExit(f"FAILED: a wing with a negative density at y = {y}")
  return jet


for condition, name in (
  (bounded, "V^2 - k V V' <= 24"),
  (wing, "k (V^2)' >= 0, 2 g >= (V^2)'' >= 0"),
):
  for size in (2, 3):
    done = beyond = 0
    while done < 20_000:
      y = draw(rng, -9, 9)
      jets = [condition(y, *x) for x in points(rng, size, (0, 9), (-2, 2))]
      if None in jets:
        continue
      v, p, q = average([Q(rng.randint(1, 99)) for _ in jets], jets)
      if v + y * p <= 0 or psi(y, v, p, q) < 0:
        raise SystemExit(f"FAILED: {name} at y = {y}, {jets}")
      beyond += any(v**3 > 24 * (v + y * p) for v, p, _ in jets)
      done += 1
    note = f" ({beyond} beyond 24)" if beyond else ""
    print(f"{name}: {done} averages of {size} smiles, none negative{note}")
