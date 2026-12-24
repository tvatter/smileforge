"""The slope at the money of an average of two smiles, and its error.

Run with `uv run docs/paper/checks/skew.py`. With a = V(0) and b = V(0) V'(0),
the script proves that the average of V along rays averages (a, b), that of
V^2 at equal strike (a^2, b) and that of V^2 along rays (a^2, a b), always
with the weight of the average. It then proves the constants of the error
when b is a function B(a): along a chord in a variable s, the error divided by
B is (1/2) (s - s0) (s1 - s) B''/B, and s - s0 is close to l x s' when a moves
by the share l of the step x of log a, with s' = ds / d log a.
"""

from algebra import prove, var

# A smile near the money is V = a + m k with b = a m. On the ray y it is the
# solution of v = a + m y v, so v(0) = a and v'(0) = a m.
a, m, y, v = var("a m y v")
p = (m * v) / (1 - m * y)  # v' from v' = m (v + y v')
prove("v'(0) = V(0) V'(0)", p.at(y=0).diff("v") * a, a * m)

# The averages, with weights 1 - u and u: value and slope at the money.
a0, a1, b0, b1, u = var("a0 a1 b0 b1 u")
mean = (1 - u) * a0 + u * a1
slope = (1 - u) * b0 + u * b1  # dv/dy of the average of V along rays
prove(
  "V along rays: b is linear in a",
  slope * (a1 - a0),
  b0 * (a1 - mean) + b1 * (mean - a0),
)
square = (1 - u) * a0**2 + u * a1**2
half = (1 - u) * b0 + u * b1  # half the slope of V^2 at equal strike
prove(
  "V^2 at equal strike: b is linear in a^2",
  half * (a1**2 - a0**2),
  b0 * (a1**2 - square) + b1 * (square - a0**2),
)
along = (1 - u) * a0 * b0 + u * a1 * b1  # half of d(v^2)/dy
prove(
  "V^2 along rays: a b is linear in a^2",
  along * (a1**2 - a0**2),
  a0 * b0 * (a1**2 - square) + a1 * b1 * (square - a0**2),
)

# The error. B1 = a B'/B = g and g1 = a g', so that a^2 B''/B follows.
g, g1, B = var("g g1 B")


def rate(f):
  """a times the derivative of f(a, g, B) along the curve b = B(a)."""
  return f.along(a=a, g=g1, B=g * B)


def constant(s, f):
  """The error of f on a chord in s, divided by f and by l (1 - l) x^2 / 2."""
  ds = rate(s)
  first = rate(f) / ds
  return ds**2 * (rate(first) / ds) / f


prove("V along rays", constant(a, B), g * (g - 1) + g1)
prove("V^2 at equal strike", constant(a**2, B), g * (g - 2) + g1)
prove("V^2 along rays", constant(a**2, a * B), (g + 1) * (g - 1) + g1)
