# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy"]
# ///
"""The identities of the paper again, in sympy and from the definitions.

It covers the ground of identity.py, powers.py and the density part of
coordinates.py, and needs no algebra of its own. Run with
`uv run identities.py`.
"""

import sympy as sp

y, v, p, q, u, xi, eta, theta = sp.symbols("y v p q u xi eta theta")


def zero(name, expression):
  if sp.cancel(sp.together(expression)) != 0:
    raise SystemExit(f"FAILED: {name}")
  print("proved:", name)


def hessian(f, a, b):
  """The second derivative of f in the direction (xi, eta)."""
  return (
    sp.diff(f, a, 2) * xi**2
    + 2 * sp.diff(f, a, b) * xi * eta
    + sp.diff(f, b, 2) * eta**2
  )


def durrleman(k, V, V1, V2):
  return (1 - k * V1 / V) ** 2 - V**2 * V1**2 / 4 + V * V2


# The density in the coordinate k/V + theta V, rays being theta = 0.
k = y * v - theta * v**2
J = v + (y - 2 * theta * v) * p
rate = 2 * p - 2 * theta * p**2 + (y - 2 * theta * v) * q  # dJ/dy
Psi = J * ((1 - theta * p) ** 2 - p**2 / 4) - 2 * p**2 / v * (1 - theta * p) + q
g = durrleman(k, v, p / J, (q * J - p * rate) / J**3)
zero("g = v^2 Psi / J^3 in every coordinate", g - v**2 * Psi / J**3)

# Theorem 3.2, condition (near).
J0 = v + y * p
Phi = J0 * (1 - p**2 / 4) - 2 * p**2 / v
zero(
  "V: D^2 Phi is minus two squares",
  hessian(Phi, v, p)
  + 4 / v**3 * (p * xi - (v - v**3 / 8) * eta) ** 2
  + (24 * J0 - v**3) / 16 * eta**2,
)

# Condition (far): 2 g >= (V^2)'' >= 0 in terms of the ray.
g0 = g.subs(theta, 0)
V1, V2 = p / J0, (q * J0 - p * (2 * p + y * q)) / J0**3
half = V1**2 + v * V2  # (V^2)'' / 2
zero(
  "far: g - (V^2)'' / 2",
  g0 - half - (v**2 * (1 - p**2 / 4) - p**2) / J0**2,
)
zero(
  "far: (V^2)'' / 2",
  half - v**2 / J0**3 * (q - p**2 / v + y * p**3 / v**2),
)

# Theorem 3.3.
w, w1 = sp.symbols("w w1")
s = -y * w1
E = (2 * w + y * w1) * (1 - w1**2 / (16 * w)) - 3 * w1**2 / (2 * w)
last = 2 * w * (24 - s) - 24 * s + sp.Rational(3, 4) * s**2
zero(
  "V^2: D^2 E is minus two squares",
  hessian(E, w, w1)
  + (24 - s) / (8 * w) * (w1 / w * xi - (48 - 3 * s) / (48 - 2 * s) * eta) ** 2
  + last / (8 * w * (24 - s)) * eta**2,
)

# The identity for a pair of smiles.
jets = sp.symbols("v0 p0 q0"), sp.symbols("v1 p1 q1")
mean = [(1 - u) * a + u * b for a, b in zip(*jets)]


def psi(V, P, Q):
  return (V + y * P) * (1 - P**2 / 4) - 2 * P**2 / V + Q


(v0, p0, _), (v1, p1, _) = jets
jump = (v1 + y * p1) - (v0 + y * p0)
zero(
  "the identity for a pair",
  psi(*mean)
  - (1 - u) * psi(*jets[0])
  - u * psi(*jets[1])
  - u * (1 - u) * 2 * v0 * v1 / mean[0] * (p1 / v1 - p0 / v0) ** 2
  - u
  * (1 - u)
  / 4
  * ((mean[0] + y * mean[1]) * (p1 - p0) ** 2 + jump * (p1**2 - p0**2)),
)

# Proposition 5.1: the determinant, with v and t = v'/v as the variables.
# X = v^rho moves v at the rate v / (rho X) and t at -t / X; X' moves t at
# 1 / (rho X).
rho, X, t = sp.symbols("rho X t")
F = rho * X * ((1 + y * t) * (1 - v**2 * t**2 / 4) - (1 + rho) * t**2)


def by_value(f):
  return sp.diff(f, X) + sp.diff(f, v) * v / (rho * X) - sp.diff(f, t) * t / X


def by_slope(f):
  return sp.diff(f, t) / (rho * X)


a, b, c = by_value(by_value(F)), by_value(by_slope(F)), by_slope(by_slope(F))
j = 1 + y * t
Lam = 4 * (rho + 1) * (rho + 2) * j
Lam -= v**2 * (1 + 2 * (rho - 1) * j - 3 * (rho - 1) * j**2)
zero(
  "powers: the determinant",
  a * c - b**2 - t**2 * v**2 / (4 * rho**2 * X**2) * Lam,
)
zero(
  "powers: the second derivative in the slope",
  c + (4 * (rho + 1) + v**2 * (3 * j - 2)) / (2 * rho * X),
)
