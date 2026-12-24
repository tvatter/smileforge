# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""One event after a flat smile: which averages of the two smiles are safe?

Run with `uv run docs/paper/checks/event.py`. The first law is lognormal with
total volatility 4%. The second is the first times an independent factor of
mean one, +23.4% with probability 70% or -54.6% with probability 30%. All
numbers have 40 digits. For each rule the script averages the two smiles with
equal weights and prints the least value of the density function g, which is
1 on a flat smile. Where g < 0 it confirms the violation from three option
prices, without any derivative. At a fixed probability of exercise the rule
averages the shift between normal quantiles, and the strike must fall as the
probability rises.
"""

from mpmath import e, erfinv, exp, log, mp, mpf, ncdf, npdf, nstr, sqrt

mp.dps = 40
FLAT, UP, GAP = mpf("0.04"), mpf("0.7"), mpf(1)
top = -log(UP + (1 - UP) * exp(-GAP))
FACTOR = [(UP, top), (1 - UP, top - GAP)]


def black(k, V):
  return ncdf(-k / V + V / 2) - e**k * ncdf(-k / V - V / 2)


def digital(k):
  """Probability that the second law exceeds the strike."""
  return sum(p * ncdf(-(k - m) / FLAT - FLAT / 2) for p, m in FACTOR)


def asset(k):
  """Mean of the second law above the strike."""
  return sum(p * e**m * ncdf(-(k - m) / FLAT + FLAT / 2) for p, m in FACTOR)


def smile(k):
  """Total volatility of the second law, by bisection."""
  price, low, high = asset(k) - e**k * digital(k), mpf("0.01"), mpf(4)
  for _ in range(135):
    mid = (low + high) / 2
    low, high = (mid, high) if black(k, mid) < price else (low, mid)
  return (low + high) / 2


def jet(k):
  """The second smile with two derivatives, from its digital and density."""
  V = smile(k)
  d2 = -k / V - V / 2
  density = sum(p * npdf((k - m) / FLAT + FLAT / 2) for p, m in FACTOR) / FLAT
  V1 = (ncdf(d2) - digital(k)) / npdf(d2)
  g = V * density / npdf(d2)
  return V, V1, (g - (1 - k * V1 / V) ** 2 + (V * V1 / 2) ** 2) / V


def mean(a, b, power):
  """Average with equal weights of the powers of two functions, as a jet."""
  n = mpf(power)
  X = [
    (v**n, n * v ** (n - 1) * p, n * v ** (n - 2) * (v * q + (n - 1) * p * p))
    for v, p, q in (a, b)
  ]
  x, x1, x2 = (sum(z) / 2 for z in zip(*X))
  v = x ** (1 / n)
  p = x1 / (n * v ** (n - 1))
  return v, p, x2 / (n * v ** (n - 1)) - (n - 1) * p * p / v


def rest(x, v, p, la):
  """The density factor at k/V + la V = x, without the second derivative."""
  J = v + p * (x - 2 * la * v)
  return J * ((1 - la * p) ** 2 - p * p / 4) - 2 * p * p / v * (1 - la * p), J


def on_coordinate(k, la, power):
  """Log strike, volatility and g of the average at equal k/V + la V."""
  V, V1, V2 = jet(k)
  g = (1 - k * V1 / V) ** 2 - (V * V1 / 2) ** 2 + V * V2
  x = k / V + la * V
  J = V / (1 - V1 * (x - 2 * la * V))
  q = g * J**3 / V**2 - rest(x, V, V1 * J, la)[0]
  v, p, q = mean((FLAT, mpf(0), mpf(0)), (V, V1 * J, q), power)
  psi, J = rest(x, v, p, la)
  return x * v - la * v * v, v, v * v * (psi + q) / J**3


def at_strike(k, _, power):
  v, p, q = mean((FLAT, mpf(0), mpf(0)), jet(k), power)
  return k, v, (1 - k * p / v) ** 2 - (v * p / 2) ** 2 + v * q


def butterfly(rule, k, la, power):
  """Chord minus price at the middle of three nearby strikes."""
  points = [rule(k + i * mpf("0.004"), la, power)[:2] for i in (-1, 0, 1)]
  (K0, C0), (K1, C1), (K2, C2) = ((e**m, black(m, v)) for m, v in points)
  weight = (K1 - K0) / (K2 - K0)
  return (1 - weight) * C0 + weight * C2 - C1


def strike(k, power):
  """Strike of the average at the probability that the second law has at k."""
  z = sqrt(2) * erfinv(2 * digital(k) - 1)
  b = sqrt(2) * erfinv(2 * asset(k) - 1) - z
  slope = e ** (k + z * b + b * b / 2) - 1
  D, D1, _ = mean((FLAT, mpf(0), mpf(0)), (b, slope, mpf(0)), power)
  return ncdf(z), e ** (-z * D - D * D / 2) * (1 + D1)


print("factor", ", ".join(f"{nstr(e**m, 6)} ({nstr(p, 3)})" for p, m in FACTOR))
largest = max(jet(mpf(i) / 50)[0] for i in range(-60, 31))
print(f"largest total volatility after the event: {nstr(largest, 3)}")
half = mpf(1) / 2
for name, rule, la in (
  ("fixed strike", at_strike, 0),
  ("fixed d1", on_coordinate, -half),
  ("rays", on_coordinate, 0),
  ("fixed d2", on_coordinate, half),
):
  for power in (1, 2):
    grid = [mpf(i) / 100 for i in range(-120, 61)]
    for step in ("1e-3", "1e-4", "0"):  # each time around the last minimum
      g, k = min((rule(m, la, power)[2], m) for m in grid)
      grid = [k + i * mpf(step) for i in range(-10, 11)]
    value = butterfly(rule, k, la, power)
    if (g < 0) != (rule is on_coordinate and la != 0) or (g < 0) != (value < 0):
      raise SystemExit(f"FAILED: V^{power}, {name}")
    K = e ** rule(k, la, power)[0]
    print(f"V^{power}, {name}: least g {nstr(g, 5)} at strike {nstr(K, 3)},")
    print(f"  butterfly {nstr(value, 3)}")
for power in (1, 2):
  rows = sorted(strike(mpf(i) / 1000, power) for i in range(-950, 450))
  rise, p, q, low = mpf(0), None, None, rows[0]
  for z, K in rows:
    low = min(low, (z, K), key=lambda m: m[1])
    if K / low[1] - 1 > rise:
      rise, p, q = K / low[1] - 1, low[0], z
  if rise <= 0:
    raise SystemExit("FAILED: fixed probability")
  print(f"D^{power} at fixed probability: the strike rises by", end=" ")
  print(f"{nstr(100 * rise, 3)}% from {nstr(p, 3)} to {nstr(q, 3)}")
