# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Averages of genuine smiles, from the definitions and prices only.

A law is a mixture of lognormals with mean one, and the second law of a pair is
the first times an independent mixture with mean one. So both smiles are free
of arbitrage and ordered. An average is built point by point: solve
k = y V_i(k) for both smiles, average, and place the point on the ray. Arbitrage
is then read from the slopes of the call price between neighboring strikes. No
formula of the paper is used.

uv run laws.py SEED PAIRS     random pairs, for averages of V and of V^2
uv run laws.py bound          how extreme a law with one event has to be
"""

import sys

import numpy as np
from scipy.special import ndtr


def otm(k, V):
  """The Black price of the option out of the money."""
  s = np.where(k >= 0, 1.0, -1.0)
  d = -k / V + V / 2
  return s * (ndtr(s * d) - np.exp(k) * ndtr(s * (d - V)))


class Law:
  """Weights p, log means m and volatilities s of lognormal factors."""

  def __init__(self, p, m, s):
    self.p, self.m, self.s = (np.asarray(x, float) for x in (p, m, s))

  def otm(self, k):
    k = np.asarray(k, float)[..., None]
    side = np.where(k >= 0, 1.0, -1.0)
    d = -(k - self.m) / self.s + self.s / 2
    calls = np.exp(self.m) * ndtr(side * d)
    calls -= np.exp(k) * ndtr(side * (d - self.s))
    return (self.p * side * calls).sum(-1)

  def smile(self, k):
    """Total volatility and the price it was read from."""
    price = self.otm(k)
    low, high = np.full(np.shape(k), 1e-4), np.full(np.shape(k), 12.0)
    for _ in range(60):
      mid = (low + high) / 2
      up = otm(k, mid) < price
      low, high = np.where(up, mid, low), np.where(up, high, mid)
    return (low + high) / 2, price

  def on(self, y):
    """The smile on the rays y, by bisection on the log strike."""
    low, high = np.where(y < 0, -30.0, 0.0), np.where(y < 0, 0.0, 30.0)
    for _ in range(60):
      mid = (low + high) / 2
      up = mid / self.smile(mid)[0] < y
      low, high = np.where(up, mid, low), np.where(up, high, mid)
    return self.smile((low + high) / 2)

  def times(self, other):
    return Law(
      np.outer(self.p, other.p).ravel(),
      np.add.outer(self.m, other.m).ravel(),
      np.sqrt(np.add.outer(self.s**2, other.s**2)).ravel(),
    )


def factor(rng, n, spread, vol):
  p, m = rng.dirichlet(np.ones(n)), rng.normal(0, spread, n)
  return Law(p, m - np.log(p @ np.exp(m)), rng.uniform(0.2, 1, n) * vol)


def check(first, second, power, rays=241, reach=5.0):
  """Whether some average has arbitrage, and the largest left side of the
  condition of the theorem for averages of V (power 1) or V^2 (power 2)."""
  y = np.linspace(-reach, reach, rays)
  (v0, t0), (v1, t1) = first.on(y), second.on(y)
  # Prices too small for double precision say nothing.
  ok = (t0 > 1e-11) & (t1 > 1e-11)
  i = rays // 2
  left = i - int(np.argmin(np.r_[ok[:i][::-1], False]))
  right = i + int(np.argmin(np.r_[ok[i:], False]))
  y, v0, v1 = y[left:right], v0[left:right], v1[left:right]
  largest = 0.0
  for v in (v0, v1):
    a = v**3 / np.gradient(y * v, y)
    largest = max(largest, (a if power == 1 else 2 * (a - v**2)).max())
  bad = False
  for u in (0.1, 0.3, 0.5, 0.7, 0.9):
    v = ((1 - u) * v0**power + u * v1**power) ** (1 / power)
    k = y * v
    K = np.exp(k)
    C = otm(k, v) + np.where(k < 0, 1 - K, 0)
    step = np.diff(K)
    rounding = 4e-15 / np.minimum(step[1:], step[:-1])
    bad |= (step <= 0).any()
    bad |= (np.diff(np.diff(C) / step) + rounding < 0).any()
  return bool(bad), largest


def random_pairs(seed, pairs):
  for power in (1, 2):
    rng = np.random.default_rng(seed)
    beyond, failed, most = 0, 0, 0.0
    for _ in range(pairs):
      vol = np.exp(rng.uniform(np.log(0.01), np.log(2)))
      spread = np.exp(rng.uniform(np.log(0.02), np.log(1.5)))
      a = factor(rng, rng.integers(1, 4), spread, vol)
      size, more = rng.uniform(0.2, 2, 2)
      b = a.times(factor(rng, rng.integers(1, 4), spread * size, vol * more))
      bad, largest = check(a, b, power)
      failed += bad
      beyond += largest > 24
      most = max(most, largest)
    print(
      f"V^{power} along rays: arbitrage in {failed} of {pairs} pairs;"
      f" {beyond} pairs are beyond the bound of 24, the largest at {most:.1f}"
    )


def event(p, fall, vol):
  """A fall with probability 1 - p, a rise that keeps the mean otherwise."""
  up = (1 - (1 - p) * (1 - fall)) / p
  return Law([p, 1 - p], np.log([up, 1 - fall]), [vol, vol])


def bound():
  """The largest V^2 - k V V' and -k (V^2)' of a smile with one event, over
  the odds of the event."""
  falls = (0.1, 0.3, 0.5, 0.8, 0.95)
  tables = [], []
  for vol in (0.01, 0.02, 0.05, 0.1, 0.2):
    rows = [], []
    for fall in falls:
      most = [0.0, 0.0]
      for p in (0.3, 0.5, 0.7, 0.9, 0.97):
        law = event(p, fall, vol)
        size = np.sqrt(vol**2 + law.p @ law.m**2)
        k = np.linspace(-6 * size, 6 * size, 6001)
        V, price = law.smile(k)
        V = np.where(price > 1e-12, V, np.nan)
        slope = k * V * np.gradient(V, k)
        for i, x in enumerate((V**2 - slope, -2 * slope)):
          most[i] = max(most[i], np.nanmax(x))
      for row, x in zip(rows, most):
        row.append(f"{x:.2f}".rjust(10))
    for table, row in zip(tables, rows):
      table.append(f"{vol:10.0%}  " + "".join(row))
  head = "volatility  " + "".join(f"fall {x:.0%}".rjust(10) for x in falls)
  for name, table in zip(("V^2 - k V V'", "-k (V^2)'"), tables):
    print(f"largest {name}", head, *table, sep="\n")


if __name__ == "__main__":
  if sys.argv[1] == "bound":
    bound()
  else:
    random_pairs(int(sys.argv[1]), int(sys.argv[2]))
