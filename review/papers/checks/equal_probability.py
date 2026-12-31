"""Averages of strikes at equal probability are Lucic's rule of 2022.

A put is the maximum over u of K u - F(u), where F(u) is the part of the mean of
the price S that comes from prices below its u-quantile. F' is the quantile, so
an average of F at equal u is an average of the strikes at equal probability.

Usage: python equal_probability.py (needs NumPy and SciPy)
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm


class Mixture:
  """A mixture of lognormal laws with mean one."""

  def __init__(self, weights, means, vols):
    self.weights, self.vols = np.array(weights), np.array(vols)
    self.means = np.array(means) / np.sum(self.weights * np.array(means))

  def probability(self, strike):
    d = np.log(strike / self.means) / self.vols
    return float(np.sum(self.weights * norm.cdf(d + self.vols / 2)))

  def share(self, strike):
    d = np.log(strike / self.means) / self.vols
    parts = self.weights * self.means * norm.cdf(d - self.vols / 2)
    return float(np.sum(parts))

  def quantile(self, u):
    f = lambda k: self.probability(np.exp(k)) - u  # noqa: E731
    return np.exp(brentq(f, -6, 6, xtol=1e-14))


def main():
  early = Mixture([0.8, 0.2], [1.03, 0.9], [0.05, 0.12])
  late = Mixture([0.7, 0.3], [1.08, 0.85], [0.12, 0.25])
  weight = 0.4

  def strike(u):
    return (1 - weight) * early.quantile(u) + weight * late.quantile(u)

  def share(u):
    a, b = early.share(early.quantile(u)), late.share(late.quantile(u))
    return (1 - weight) * a + weight * b

  for K in (0.8, 0.9, 1.0, 1.1, 1.25):
    u = brentq(lambda u, K=K: strike(u) - K, 1e-9, 1 - 1e-9)
    by_strikes = quad(
      lambda z, K=K: K - strike(z), 0, u, limit=300, epsabs=1e-12
    )[0]
    near = np.linspace(max(1e-6, u - 0.02), min(1 - 1e-6, u + 0.02), 4001)
    by_lucic = max(K * z - share(z) for z in near)
    print(f"put at {K:.2f}: {by_strikes:.9f} and {by_lucic:.9f}")


if __name__ == "__main__":
  main()
