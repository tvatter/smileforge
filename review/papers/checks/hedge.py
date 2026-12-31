"""The remark on hedging: the formula against finite differences.

Usage: python hedge.py (needs NumPy and SciPy)
"""

import numpy as np
from scipy.optimize import brentq


def early(k):
  x = k - 0.01
  return np.sqrt(0.004 + 0.03 * (-0.5 * x + np.sqrt(x**2 + 0.004)))


def late(k):
  x = k - 0.02
  return np.sqrt(0.02 + 0.06 * (-0.4 * x + np.sqrt(x**2 + 0.02)))


def on_ray(smile, y):
  return brentq(lambda s: smile(y * s) - s, 1e-4, 3, xtol=1e-15, rtol=1e-14)


def average(k, u, a, b):
  """The ray through k on the average of V, and the volatility there."""

  def level(y):
    return (1 - u) * on_ray(a, y) + u * on_ray(b, y)

  y = brentq(lambda y: y * level(y) - k, -12, 12, xtol=1e-14)
  return y, level(y)


def h(smile, k, step=1e-6):
  slope = (smile(k + step) - smile(k - step)) / (2 * step)
  return 1 - k * slope / smile(k)


def main(u=0.35, bump=1e-6):
  for k in (-0.25, -0.1, 0.08):
    y, _ = average(k, u, early, late)
    k_early = y * on_ray(early, y)
    up = average(k, u, lambda x: early(x) + bump, late)[1]
    down = average(k, u, lambda x: early(x) - bump, late)[1]
    between = lambda x: average(x, u, early, late)[1]  # noqa: E731
    formula = (1 - u) * h(between, k, 1e-5) / h(early, k_early)
    print(
      f"k = {k:+.2f}: difference {(up - down) / (2 * bump):.6f},"
      f" formula {formula:.6f}, listed strike at k = {k_early:+.3f}"
    )


if __name__ == "__main__":
  main()
