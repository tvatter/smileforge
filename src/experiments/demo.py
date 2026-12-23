"""Small synthetic market. Run python -m experiments.demo."""

import numpy as np

from smileforge import Surface, fit, parameter_names

# The knots of the synthetic truth.
TRUTH_GRID = (-3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25)


def synthetic(kind="smooth", n=12, seed=17):
  """For testing only. Truth has strictly ordered tails. Noise in IV units."""
  rnd = np.random.default_rng(seed)
  times = np.geomspace(7 / 365, 1.0, n)
  atf = 0.47 - 0.04 * np.sqrt(times)
  beta = np.tile([-0.16, 0.28, 0.29, 0.052, 0.38, 0.18, 0.46], (n, 1))
  if kind == "event":
    # Common scale everywhere, a genuinely nonconvex variance smile.
    beta[:] = [-0.055, -0.65, -0.115, -0.145, 0.13, 0.12, 0.35]
  truth = Surface(times, np.c_[atf * np.sqrt(times), beta], TRUTH_GRID)
  train, test = [], []
  for j, t in enumerate(times):
    a = truth.parameters[j][0]
    z = np.linspace(-4.0, 3.0, 61)
    keep = np.ones(len(z), bool)
    if kind == "sparse":
      keep = ((z >= -1.6) & (z <= 1.5)) if j % 3 else keep
    k = a * z[keep]
    error = 0.0012 * (1 + 0.40 * z[keep] ** 2)
    iv = truth.iv(t, k) + error * rnd.normal(size=len(k))
    if kind == "outliers":
      ids = rnd.choice(len(k), 3, replace=False)
      iv[ids] += error[ids] * rnd.choice([12.0, -12.0], 3)
    train.extend((t, kk, v, e) for kk, v, e in zip(k, iv, error))
    test.append((t, a * (z[1:] + z[:-1]) / 2))
  return truth, np.asarray(train), test


if __name__ == "__main__":
  _, quotes, _ = synthetic()
  result = fit(quotes)
  s = result.surface
  print("Per-expiry parameters", parameter_names(s.grid))
  print("Input IV RMSE in basis points", round(10000 * result.iv_rmse, 2))
  print("One-month IV at k = -0.10, 0 and 0.10", s.iv(1 / 12, [-0.1, 0.0, 0.1]))
  print("One-month normalized ATM call", s.call(1 / 12, 0.0))
