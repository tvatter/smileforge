"""Averages of V^r along rays with 0 < r < 1 can have arbitrage (prop:below).

The first smile is flat up to the money, with V^2 = al + be k beyond it, and the
second one is the maximum of the first and a constant volatility m. The script
proves that the function g of the first one is not negative on its wing if
be^2 (1/al + 1/4) <= 1. On one ray it then looks for the smallest m, in steps,
at which the average has a negative density, and confirms it by a butterfly of
negative value on the average, with prices of many digits. With r = 1 the same
smiles give a positive density, as the theorem says.
"""

from fractions import Fraction as Q

from mpmath import mp, mpf, nstr
from tools import N, density, exp, prove, psi, sqrt, var

al, be, k = var("al be k")
w = al + be * k
V, y, r = var("V y r")
V1 = be / (2 * V)
share = k * be / (2 * V**2)
prove(
  "g on a wing with (V^2)'' = 0",
  density(k, V, V1, -(V1**2) / V),
  (1 - share) ** 2 - be**2 / 4 * (1 / V**2 + Q(1, 4)),
)
prove(
  "1/2 - k V'/V is not negative there", Q(1, 2) - k * be / (2 * w), al / w / 2
)

mp.dps = 1500
AL, BE, RAY = mpf("0.04"), mpf("0.19"), mpf(3)
if BE**2 * (1 / AL + mpf(1) / 4) > 1:
  raise SystemExit("FAILED: the first smile can have arbitrage")


def first(ray):
  """The first smile on a ray y > 0, with two derivatives: the positive root of
  v^2 = al + be y v."""
  root = sqrt((BE * ray) ** 2 / 4 + AL)
  v = BE * ray / 2 + root
  p = BE * v / (2 * v - BE * ray)
  q = 2 * p * (BE - p) / (2 * v - BE * ray)
  return v, p, q


def average(r, u, m, ray):
  """The average of the powers r of the first smile and of m, on a ray."""
  v, p, q = first(ray)
  if m <= v:
    raise SystemExit("FAILED: the second smile is not flat on this ray")
  n = (1 - u) * v**r + u * m**r
  a = (1 - u) * v ** (r - 1) * p
  b = (1 - u) * (v ** (r - 1) * q + (r - 1) * v ** (r - 2) * p * p)
  V = n ** (1 / r)
  P = a * V ** (1 - r)
  return V, P, (b - (r - 1) * V ** (r - 2) * P * P) * V ** (1 - r)


def strike_and_put(r, u, m, ray):
  """The strike and the price of the put on the average, which keeps its digits
  where the call is close to one."""
  V = average(r, u, m, ray)[0]
  k = ray * V
  return exp(k), exp(k) * N(k / V + V / 2) - N(k / V - V / 2)


def butterfly(r, u, m):
  """The second difference of the prices in the strike, at the ray."""
  (K0, P0), (K1, P1), (K2, P2) = (
    strike_and_put(r, u, m, RAY + i * mpf("1e-30")) for i in (-1, 0, 1)
  )
  return (P2 - P1) / (K2 - K1) - (P1 - P0) / (K1 - K0)


v, p, _ = first(RAY)
step = mpf("1e-20")
left, right = (first(RAY + i * step) for i in (-1, 1))
for i, name in ((0, "v'"), (1, "v''")):
  slope = (right[i] - left[i]) / (2 * step)
  if abs(slope - first(RAY)[i + 1]) > mpf("1e-30"):
    raise SystemExit(f"FAILED: {name} of the first smile")
for power, u in (
  ("0.2", "0.1"),
  ("0.2", "0.5"),
  ("0.5", "0.1"),
  ("0.35", "0.5"),
):
  r, u, m = mpf(power), mpf(u), mpf(1)
  while psi(RAY, *average(r, u, m, RAY)) >= 0:
    m *= mpf("1.25")
    if m > 10**9:
      raise SystemExit("FAILED: no arbitrage")
  V, P, _ = average(r, u, m, RAY)
  below, value = butterfly(r, u, m / mpf("1.25")), butterfly(r, u, m)
  if not value < 0 < below:
    raise SystemExit("FAILED: the sign of the butterfly")
  safe = min(
    psi(RAY, *average(mpf(1), u, x * m, RAY)) for x in map(mpf, ("0.8", 1, 99))
  )
  if safe < 0:
    raise SystemExit("FAILED: averages of V have a negative density")
  print(
    f"V^{power}, u = {nstr(u, 2)}: a butterfly has a negative price at",
    f"m = {nstr(m, 4)}, where the average has V = {nstr(V, 4)} and",
    f"v' = {nstr(P, 4)}; not at {nstr(m / mpf('1.25'), 4)}",
  )
