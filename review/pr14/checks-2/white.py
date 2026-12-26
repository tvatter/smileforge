# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy", "mpmath"]
# ///
"""White's rule belongs in Theorem 3.2, and it fails at the money as well.

White's rule averages log V at equal x = k / sqrt(T). Let two smiles have the
same implied volatility c and the slopes d and -d in x at one x, and density
zero there. With equal weights their average has

  g = -d^2 (x^2 / c^2 + 1 - (T0 + T1) c^2 / 8),

which is negative at every strike, the money included, unless c^2 T is very
large. The script proves this, and then builds the two smiles: flat ones and
lines of call prices. They are ordered and next to flat, and g < 0 for their
average.
"""

import sympy as sp
from mpmath import findroot, mp, mpf, ncdf, npdf, nstr, sqrt

x, c, d, T, T0, T1 = sp.symbols("x c d T T0 T1", positive=True)


def g(x, s, s1, s2, T):
  """Durrleman's function from the implied volatility s(x), x = k / sqrt(T)."""
  return (1 - x * s1 / s) ** 2 - T * s**2 * s1**2 / 4 + s * s2


def flat(sign, T):
  """The second derivative that gives density zero."""
  q = sp.Symbol("q")
  return sp.solve(g(x, c, sign * d, q, T), q)[0]


# (log s)'' = s''/s - (s'/s)^2, and the slopes cancel in the average.
mean = (flat(1, T0) + flat(-1, T1)) / 2 / c - d**2 / c**2
value = g(x, c, 0, c * mean, (T0 + T1) / 2)
claim = -(d**2) * (x**2 / c**2 + 1 - (T0 + T1) * c**2 / 8)
assert sp.simplify(value - claim) == 0
print("proved: g =", claim)

mp.dps = 60


def call(k, V):
  return ncdf(-k / V + V / 2) - mp.exp(k) * ncdf(-k / V - V / 2)


def line(k, V, V1):
  d1, d2 = -k / V + V / 2, -k / V - V / 2
  return ncdf(d1) - npdf(d1) * V1, ncdf(d2) - npdf(d2) * V1


def smile(T, low, x0, s, s1):
  """The greater of the prices at the implied volatility `low` and of the line
  through the volatility s with the slope s1 at x0."""
  k0, r = x0 * sqrt(T), sqrt(T)
  a, b = line(k0, s * r, s1)
  assert a < 1
  assert b > 0

  def implied(x):
    k = x * r
    C = max(a - b * mp.exp(k), call(k, low * r))
    return findroot(lambda v: call(k, v * r) - C, (low, s * (1 + mpf("1e-6"))))

  return implied


c, d, low = mpf("0.2"), mpf("1e-4"), mpf("0.2") - mpf("1e-7")
T = mpf(1), mpf(2)
for x0 in map(mpf, ("0", "-0.1", "0.3")):
  s = [smile(t, low, x0, c, sign * d) for t, sign in zip(T, (1, -1))]
  h = mpf("1e-9")
  y = [sqrt(s[0](x0 + i * h) * s[1](x0 + i * h)) for i in (-1, 0, 1)]
  s1, s2 = (y[2] - y[0]) / (2 * h), (y[2] - 2 * y[1] + y[0]) / h**2
  t = sqrt(T[0] * T[1])  # White's date for equal weights
  got = g(x0, y[1], s1, s2, t)
  want = -(d**2) * (x0**2 / c**2 + 1 - sum(T) * c**2 / 8)
  print(f"x = {nstr(x0, 3)}: g = {nstr(got, 6)}, first term {nstr(want, 6)}")
  assert got < 0
