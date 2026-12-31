"""The slope at the money of an average of two smiles (prop:chord, app:skews).

With a = V(0) and b = V(0) V'(0), the script proves that the average of V^r
along rays averages (a^r, a^(r - 1) b) and that of V^2 at equal strike (a^2, b),
always with the weight of the average. It then proves the
factors of the error when b is a function b(a) (eq:skew), for all rules of
tab:factors, and compares them with the numbers in this table. The factor of
averages at equal delta is proved for smiles that are linear in k. Those of the
other rules that are exact for small a only rest on expansions of smiles that
are linear on the scale of a, where a is small and b of the order of a^2: of
their price at the money, their normal volatility, their strikes at a given
probability, and their moments. Then the script solves the forward equation for
a local variance that does not change in time, and finds a^2 b on its chord in
a^4, with an error of the order of a^2. Last, it averages the strikes of two
flat smiles at equal probability, for the example in the text (sec:guarantee).
"""

import numpy as np
import sympy as sp
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply
from scipy.special import ndtr, ndtri
from tools import along, call, prove, solve, var

# A smile near the money is V = a + m k with b = a m. On the ray y it is the
# solution of v = a + m y v, so v(0) = a and v'(0) = a m.
a, m, y, v = var("a m y v")
p = (m * v) / (1 - m * y)  # v' from v' = m (v + y v')
prove("v'(0) = V(0) V'(0)", p.subs(y, 0).diff(v) * a, a * m)

# The averages, with weights 1 - u and u: value and slope at the money.
a0, a1, b0, b1, u = var("a0 a1 b0 b1 u")
mean = (1 - u) * a0 + u * a1
slope = (1 - u) * b0 + u * b1  # dv/dy of the average of V along rays
prove(
  "V along rays: b is linear in a",
  slope * (a1 - a0),
  b0 * (a1 - mean) + b1 * (mean - a0),
)
# On the ray 0, n = v^r has the derivative r n v'/v, so n b/a = a^(r-1) b.
r, n0, n1 = var("r n0 n1")
c0, c1 = n0 * b0 / a0, n1 * b1 / a1
prove("(v^r)' = r v^r v'/v", (v**r).diff(v) * p, r * v**r * p / v)
mean = (1 - u) * n0 + u * n1
prove(
  "V^r along rays: a^(r-1) b is linear in a^r",
  ((1 - u) * c0 + u * c1) * (n1 - n0),
  c0 * (n1 - mean) + c1 * (mean - n0),
)
square = (1 - u) * a0**2 + u * a1**2
half = (1 - u) * b0 + u * b1  # half the slope of V^2 at equal strike
prove(
  "V^2 at equal strike: b is linear in a^2",
  half * (a1**2 - a0**2),
  b0 * (a1**2 - square) + b1 * (square - a0**2),
)

# The error of a rule with f linear in s, along a chord in s: divided by f it is
# (1/2) (s - s0) (s1 - s) f''/f, and s - s0 is close to l x s' when a moves by
# the share l of the step x of log a, with s' = ds / d log a. The curve is
# b = B(a), with g = a B'/B and g1 = a g'.
g, g1, B, p, q = var("g g1 B p q")


def rate(f):
  """a times the derivative of f(a, g, B) along the curve b = B(a)."""
  return along(f, a=a, g=g1, B=g * B)


def constant(s, f):
  """The error of b on a chord in s, divided by b and by l (1 - l) x^2 / 2."""
  ds = rate(s)
  return ds**2 * rate(rate(f) / ds) / ds / (B * f.diff(B))


for name, s, f, factor in (
  ("V along rays", a, B, g * (g - 1)),
  ("V^2 at equal strike", a**2, B, g * (g - 2)),
  ("V^2 along rays", a**2, a * B, g**2 - 1),
  ("a^p b linear in a^q", a**q, a**p * B, (g + p) * (g + p - q)),
  ("White's rule", sp.log(a), B / a, (g - 1) ** 2),
  ("normal volatility", a, B + a**2 / 2, g * (g - 1) + a**2 / B),
  ("call prices", a, B / a + a / 2, (g - 1) * (g - 2)),
  ("local volatility", a**4, a**2 * B, g**2 - 4),
):
  prove(f"error, {name}", constant(s, f), factor + g1)
prove(
  "V^r along rays: the factor for p = r - 1 and q = r",
  ((g + p) * (g + p - q)).subs({p: r - 1, q: r}),
  (g - 1) * (g + r - 1),
)

# V at equal y = k/V + th V, for smiles V = a + (B/a) k. To the order x^2 the
# average is v + (1/2) l (1 - l) x^2 (v_ss + c v_s) at a fixed y, with s = log a
# and the c that keeps the volatility at the money. At a fixed k the change of v
# counts v/J times, with J = dk/dy.
th, c = var("th c")
smile = v - a - B / a * (y * v - th * v**2)
v1 = -smile.diff(y) / smile.diff(v)
vs = -rate(smile) / smile.diff(v)
change = (rate(vs) + vs.diff(v) * vs + c * vs) * v
change /= v + (y - 2 * th * v) * v1


def at_money(f):
  """The value at k = 0, where y = th a."""
  return sp.cancel(f.subs(v, a).subs(y, th * a))


level = sp.solve(at_money(change), c)[0]
size = along(change, y=1, v=v1) / (v + (y - 2 * th * v) * v1) * a / B
size = at_money(size.subs(c, level))
prove("error, V at equal y, th = 0 (rays)", size.subs(th, 0), g * (g - 1) + g1)
prove(
  "error, V at equal y, up to terms of order b^2",
  sp.series(size, B, 0, 2).removeO(),
  g * (g - 1) + g1 - 4 * th * (2 * g - 1) * B,
)

# The numbers of tab:factors.
at = sp.Rational(6, 5)
# Averages along rays and equal strike (sec:skew), by the squares of their
# factors: for g > 0, except at g = 1, the error of averages of V^r along rays
# grows with r, and for r = 2 it is smaller than at equal strike for g between
# 1/2 and (1 + 3^(1/2)) / 2 = 1.37.
volatility, variance, strike = g * (g - 1), g**2 - 1, g * (g - 2)
power = (g - 1) * (g + r - 1)
prove("V^r along rays, r = 1", power.subs(r, 1), volatility)
prove("V^r along rays, r = 2", power.subs(r, 2), variance)
prove(
  "V^r along rays: the square grows with r",
  (power**2).diff(r),
  2 * (g - 1) ** 2 * (g + r - 1),
)
root = (1 + sp.sqrt(3)) / 2
prove(
  "V^2 along rays and at equal strike",
  strike**2 - variance**2,
  4 * (g - sp.Rational(1, 2)) * (root - g) * (g - 1 + root),
)
prices, white, local = (g - 1) * (g - 2), (g - 1) ** 2, g**2 - 4
rules = (volatility, variance, local, prices, strike, white)
for value, typed in (
  (at, ["0.24", "0.44", "-2.56", "-0.16", "-0.96", "0.04"]),
  (1, ["0.00", "0.00", "-3.00", "0.00", "-1.00", "0.00"]),
):
  if [f"{float(f.subs(g, value)):.2f}" for f in rules] != typed:
    raise SystemExit(f"FAILED: the factors at gamma = {value}")
if f"{float(root):.2f}" != "1.37":
  raise SystemExit("FAILED: the bound for averages of V^2 along rays")
prove(
  "White's rule and V along rays: closer for g > 1/2",
  volatility**2 - white**2,
  (g - 1) ** 2 * (2 * g - 1),
)

# With b = a^g the errors halfway are equal at g = 3/2 only to leading order.


def halfway(ratio, g, q):
  """The relative error of a^g halfway on a chord in a^q."""
  a = np.array([ratio**-0.5, ratio**0.5])
  u = (1 - a[0] ** q) / (a[1] ** q - a[0] ** q)
  return (1 - u) * a[0] ** g + u * a[1] ** g - 1


equal = [
  float(
    solve(
      lambda g, c=c: abs(halfway(c, g, 1)) - abs(halfway(c, g, 2)), 1.2, 1.7
    )
  )
  for c in (4, 5**0.5, 1.1)
]
print("equal errors at gamma =", *(f"{g:.3f}" for g in equal))
if f"{equal[0]:.2f}" != "1.46" or not equal[0] < equal[1] < equal[2] < 1.5:
  raise SystemExit("FAILED: the exact bound for gamma")

# Smiles that are linear on the scale of a: V = a + r a k, so that b = r a^2.
r, z = var("r z")
half = sp.Rational(1, 2)


def N(x):
  return (1 + sp.erf(x / sp.sqrt(2))) / 2


def phi(x):
  return sp.exp(-(x**2) / 2) / sp.sqrt(2 * sp.pi)


def start(f, n=2):
  """The Taylor polynomial of f in a, below the order n."""
  return sp.series(f, a, 0, n).removeO()


def mean(f):
  """The mean of a polynomial in a standard normal variable z."""
  terms = sp.Poly(f, z).terms()
  return sum(c * sp.factorial2(n - 1) for (n,), c in terms if n % 2 == 0)


# The price at the money and its slope in the strike, times sqrt(2 pi).
price = sp.sqrt(2 * sp.pi) * (2 * N(a / 2) - 1)
slope = sp.sqrt(2 * sp.pi) * (half - N(-a / 2) + phi(a / 2) * r * a)
prove("the price at the money is a (1 + O(a^2))", start(price / a), 1)
prove(
  "1/2 plus its slope is (b/a + a/2) (1 + O(a^2))",
  start(slope / a),
  r + half,
)
# The normal volatility n gives the price n / sqrt(2 pi) at the money, and its
# slope n1 the slope -1/2 + n1 / sqrt(2 pi) of the price in the strike.
n = sp.sqrt(2 * sp.pi) * (2 * N(a / 2) - 1)
n1 = sp.sqrt(2 * sp.pi) * (half - N(-a / 2) + phi(a / 2) * r * a)
prove(
  "n1 is n / 2 + exp(-a^2/8) V'(0)", n1, n / 2 + sp.exp(-(a**2) / 8) * r * a
)
# The strike 1 + x, and the variable d2 of the smile there.
x = a * z + (r + half) * a**2 * (z**2 - 1)
k = start(sp.log(1 + x), 3)
d2 = -sp.cancel(k / a) / (1 + r * k) - a * (1 + r * k) / 2
for name, f, value in (
  ("n is a", n / a, 1),
  ("n n1 is b + a^2/2", n * n1 / a**2, r + half),
  ("P(S > 1 + x) is N(-z)", N(d2) - phi(d2) * r * a, N(-z)),
  ("the mean of x^2 is a^2", mean(x**2) / a**2, 1),
  ("the mean of x^3 is 6 a^2 b + 3 a^4", mean(x**3) / a**4, 6 * r + 3),
):
  prove(
    f"on the scale of a: {name}, up to a factor 1 + O(a^2)", start(f), value
  )
# The same if b is of a greater order than a^2: b = a^(6/5) with a = e^5.
e = var("e")[0]
steep = {a: e**5, r: e**-4}
third = 6 * a**2 * (r * a**2) + 3 * a**4
for name, f, value in (
  ("P(S > 1 + x) is N(-z)", (N(d2) - phi(d2) * r * a).subs(steep), N(-z)),
  ("the mean of x^2", sp.cancel((mean(x**2) / a**2).subs(steep)), 1),
  ("the mean of x^3", sp.cancel((mean(x**3) / third).subs(steep)), 1),
):
  f = sp.series(f, e, 0, 2).removeO()
  prove(f"b = a^1.2: {name}, up to smaller terms", f, value)


def dates(a, c, n=200):
  """a and b at seven dates after a flat smile, up to four times its variance.

  The forward equation is C_t = (1 + c x) C''/2 with x = K - 1."""
  h = 8 * a / n
  x = h * np.arange(-n, n + 1)
  half = np.maximum(1 + c * x, 0) / (2 * h * h)
  half[[0, -1]] = 0
  A = diags([half[1:], -2 * half, half[:-1]], [-1, 0, 1])
  C = expm_multiply(A, call(np.log(1 + x), a), 0, 3 * a * a, 7).T
  first, second = (C[n + i] - C[n - i] for i in (1, 2))
  slope = (8 * first - second) / (12 * h)
  # At the money C = 2 N(a/2) - 1, with the slope phi(a/2) V'(0) - N(-a/2).
  a = 2 * ndtri((1 + C[n]) / 2)
  V1 = (slope + ndtr(-a / 2)) * np.sqrt(2 * np.pi) * np.exp(a * a / 8)
  return a, a * V1


def error(a, b, p, q):
  """The largest relative error of b from the chord of (a^q, a^p b)."""
  s, f = a**q, a**p * b
  chord = f[0] + (s - s[0]) / (s[-1] - s[0]) * (f[-1] - f[0])
  return max(abs(chord / f - 1)[1:-1])


wide, close = dates(0.05, -4), dates(0.025, -4)
large, small = error(*wide, 2, 4), error(*close, 2, 4)
usual, rays = error(*close, 0, 2), error(*close, 0, 1)
print(f"local volatility constant in time, V(0) from 5% to {wide[0][-1]:.1%}:")
print(f"  a^2 b is within {large:.2%} of its chord in a^4,", end=" ")
print(f"and within {small:.2%} if V(0) is halved,")
print(
  f"  where the usual rule is off by {usual:.0%}, V along rays by {rays:.1%}"
)
if large > 0.01 or not 3.5 < large / small < 4.5 or min(usual, rays) < 0.03:
  raise SystemExit("FAILED: local volatility constant in time")


def tilt(sigma, start, end, date, strikes):
  """The implied volatilities at a date between two smiles that are flat at
  sigma, if strikes are averaged at equal probability. The weight s keeps the
  volatility at the money. With a normal Z, the strikes exp(a Z - a^2/2) are
  exceeded with equal probability at both expiries."""
  first, last, total = (sigma * np.sqrt(t) for t in (start, end, date))

  def strike(s, z):
    low, high = (np.exp(a * z - a * a / 2) for a in (first, last))
    return (1 - s) * low + s * high

  def price(s, K):
    z = solve(lambda z: strike(s, z) - K, -9.0, 9.0)
    return (1 - s) * ndtr(first - z) + s * ndtr(last - z) - K * ndtr(-z)

  s = solve(lambda s: price(s, 1.0) - call(0.0, total), 0.0, 1.0)
  C = price(s, strikes)
  return solve(lambda V: call(np.log(strikes), V) - C, 0.01, 1.0) / np.sqrt(
    date
  )


flat = tilt(0.2, 1 / 12, 1, 1 / 3, np.array([0.8, 1.0, 1.2]))
example = " ".join(f"{v:.1%}" for v in flat)
print(f"equal probability, 20% flat at 1 and 12 months: {example} at 4 months")
if example != "19.2% 20.0% 20.7%":
  raise SystemExit("FAILED: the example for equal probability")
