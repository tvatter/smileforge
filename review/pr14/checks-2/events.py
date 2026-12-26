# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath"]
# ///
"""Lemma A.2 again, from its definition, and with a default.

A lognormal price with total volatility s times an independent factor with up to
four values, which may be zero: then the company defaults. 1 - k V'/V <= V/s at
every strike tried. The slope is a difference of volatilities read from prices.
"""

import random

from mpmath import exp, findroot, log, mp, mpf, ncdf, nstr

mp.dps = 40
rng = random.Random(11)


def put_call(k, V, call):
  a, b = ncdf((-k / V + V / 2) * call), ncdf((-k / V - V / 2) * call)
  return call * (a - exp(k) * b)


def volatility(p, x, s, k):
  """V(k) from the price out of the money of the mixture."""
  c = 1 if k >= 0 else -1
  price = mpf(0)
  for w, m in zip(p, x):
    if m == 0:
      price += w * (0 if c > 0 else exp(k))
    else:
      price += w * m * put_call(k - log(m), s, c)
  low, high = s / 2, mpf(60)
  for _ in range(20):
    mid = (low + high) / 2
    low, high = (mid, high) if put_call(k, mid, c) < price else (low, mid)
  return findroot(
    lambda v: log(put_call(k, v, c) / price),
    (low, high),
    solver="illinois",
    tol=mpf(10) ** -60,
    verify=False,
  )


most = {False: mpf(0), True: mpf(0)}
for i in range(400):
  default = i % 2 == 1
  s = exp(mpf(rng.uniform(-4.5, 0)))
  n = rng.randint(2, 4)
  p = [mpf(rng.random()) for _ in range(n)]
  p = [a / sum(p) for a in p]
  x = [exp(mpf(rng.gauss(0, 1)) * s * rng.uniform(1, 8)) for _ in range(n)]
  if default:
    x[0], p[0] = mpf(0), mpf(rng.uniform(0.001, 0.3))
    rest = sum(p[1:])
    p[1:] = [a * (1 - p[0]) / rest for a in p[1:]]
  mean = sum(a * b for a, b in zip(p, x))
  x = [b / mean for b in x]
  for _ in range(5):
    k = mpf(rng.uniform(-5, 5)) * s * rng.uniform(1, 4)
    h = mpf("1e-10")
    a, V, b = (volatility(p, x, s, k + j * h) for j in (-1, 0, 1))
    left = (1 - k * (b - a) / (2 * h) / V) * s / V
    most[default] = max(most[default], left)
for default, value in most.items():
  name = "with a default" if default else "without default"
  print(f"{name}: (1 - k V'/V) s / V is at most {nstr(value, 6)}")
  assert value <= 1 + mpf("1e-8")
