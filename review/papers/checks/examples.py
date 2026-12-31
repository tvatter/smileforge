"""The worked examples of both papers, computed again from their descriptions.

Usage: python examples.py (needs NumPy and SciPy)
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm


def out_of_the_money(k, vol, forward=1.0):
  """Black's price of the put for k < 0 and of the call for k >= 0."""
  strike = np.exp(k)
  d1 = (np.log(forward) - k) / vol + vol / 2
  d2 = d1 - vol
  if k >= 0:
    return forward * norm.cdf(d1) - strike * norm.cdf(d2)
  return strike * norm.cdf(-d2) - forward * norm.cdf(-d1)


def move(up, down):
  """A jump with mean zero, as pairs (factor, probability)."""
  return [(1 + up, down / (up + down)), (1 - down, up / (up + down))]


def smile(events, vol):
  """The smile of independent events on top of lognormal returns."""
  outcomes = [(1.0, 1.0)]
  for event in events:
    outcomes = [(f * a, p * b) for f, p in outcomes for a, b in event]

  def total_volatility(k):
    price = sum(p * out_of_the_money(k, vol, f) for f, p in outcomes)
    f = lambda s: out_of_the_money(k, s) - price  # noqa: E731
    return brentq(f, 1e-4, 5, xtol=1e-15, rtol=1e-14)

  return total_volatility


def usual_rule(early, late, low, high):
  """The most negative probability halfway in total variance."""
  strikes = np.linspace(low, high, 1801)
  k = np.log(strikes)
  a, b = (np.array([f(x) for x in k]) for f in (early, late))
  vol = np.sqrt((a**2 + b**2) / 2)
  d1 = -k / vol + vol / 2
  call = norm.cdf(d1) - strikes * norm.cdf(d1 - vol)
  slope = np.diff(call) / np.diff(strikes)
  middle = (strikes[1:] + strikes[:-1]) / 2
  best = (0.0, 0.0, 0.0)
  top, at = -np.inf, 0.0
  for m, s in zip(middle, slope):
    if s > top:
      top, at = s, m
    elif s - top < best[0]:
      best = (s - top, at, m)
  return best


def negative_densities():
  report = [move(0.05, 0.25)]
  ruling = move(0.24, 0.12)
  p, a, b = usual_rule(
    smile(report, 0.02), smile([*report, ruling], 0.03), 0.72, 1.0
  )
  print(f"averaging paper: {100 * p:.2f}% between {a:.3f} and {b:.3f}")
  report = [move(0.2 / 3, 0.2)]
  ruling = move(0.18, 0.12)
  p, a, b = usual_rule(
    smile(report, 0.02), smile([*report, ruling], 0.03), 0.77, 1.0
  )
  print(f"certified surfaces: {100 * p:.2f}% between {a:.3f} and {b:.3f}")


def tilted_flat_smile(sigma=0.2, early=1 / 12, late=1.0, date=4 / 12):
  """Averages of strikes at equal probability tilt two flat smiles."""

  def strike(z, weight):
    ends = [
      np.exp(-(sigma**2) * t / 2 - sigma * np.sqrt(t) * z)
      for t in (early, late)
    ]
    return (1 - weight) * ends[0] + weight * ends[1]

  def volatility(K, weight):
    z = brentq(lambda z: strike(z, weight) - K, -12, 12)
    price = quad(
      lambda x: (strike(x, weight) - K) * norm.pdf(x), -12, z, epsabs=1e-13
    )[0]
    k = np.log(K)
    parity = 0.0 if k >= 0 else 1.0 - K
    f = lambda s: out_of_the_money(k, s) + parity - price  # noqa: E731
    return brentq(f, 1e-4, 3) / np.sqrt(date)

  weight = brentq(lambda w: volatility(1.0, w) - sigma, 0.01, 0.99)
  vols = [100 * volatility(K, weight) for K in (0.8, 1.0, 1.2)]
  print("flat at 20%, four months:", " ".join(f"{x:.1f}%" for x in vols))


if __name__ == "__main__":
  negative_densities()
  tilted_flat_smile()
