"""Random test of the claim in logrule.py: two jets on a ray that satisfy (C),
or two that satisfy (W) with (V^2)'' >= 0, average in log V to Psi >= 0."""

import numpy as np

rng = np.random.default_rng(4)
N = 2_000_000


def E(y, X, t):
  return (1 + y * t) * (1 - np.exp(2 * X) * t**2 / 4) - t**2


def mix(a, u):
  return (1 - u) * a[0] + u * a[1]


def phi(j):
  D = 3 * j * j - 2 * j + 1
  return np.where(j <= 1, np.log(8 * j / D), np.log(4) + 1 - j)


y = rng.uniform(-6, 6, N)
j = np.exp(rng.uniform(-4, 1.8, (2, N)))
t = (j - 1) / y
for name, slack in (("inside (C)", rng.exponential(0.05, (2, N))),):
  X = (phi(j) - slack) / 2
  worst = np.inf
  for u in (0.1, 0.5, 0.9):
    gap = E(y, mix(X, u), mix(t, u)) - mix(E(y, X, t), u)
    worst = min(worst, gap.min())
  print(f"{name}: E(average) - average of E >= {worst:.2e}")
X = (np.log(8 * j / (3 * j * j - 2 * j + 1)) + rng.uniform(0, 0.4, (2, N))) / 2
gap = E(y, X.mean(0), t.mean(0)) - E(y, X, t).mean(0)
print(
  f"just outside: least {gap.min():.2e}, negative for {np.mean(gap < 0):.1%}"
)
# (W): y > 0, t >= 0, X'' = -y t^3, that is (V^2)'' = 0.
y = np.exp(rng.uniform(-3, 4, N))
t = np.exp(rng.uniform(-6, 0, (2, N)))
X = rng.uniform(-3, 3, (2, N))
ok = (1 - np.exp(2 * X) * t**2 / 4 - t**2 >= 0).all(0)
least, bad = np.inf, 0
for u in (0.1, 0.3, 0.5, 0.7, 0.9):
  A = np.exp(2 * mix(X, u)) * mix(t, u) ** 2 / 4
  P = (1 + y * mix(t, u)) * (1 - A) - mix(t, u) ** 2 - y * mix(t**3, u)
  inside = ok & (A + (t**2).max(0) <= 1)
  least = min(least, P[inside].min())
  bad += (P[ok & ~inside] < 0).sum()
print(f"(W): least Psi/v {least:.2e} inside; {bad} negative outside")
