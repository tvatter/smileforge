"""Averages of V and V^2 at equal k/V^a next to flat smiles (prop:between).

The script proves the density in the coordinate x = k/V^a, and writes its sign
as that of X'' + E(X, X') for X = V and X = V^2. Averages are safe to second
order next to flat smiles if the second derivative of E is negative
semidefinite at X' = 0. The script finds all a between 0 and 1 for which this
holds at every level of the volatility and at every strike.
"""

import sympy as sp
from tools import along, density, prove, var

a, x, v, z, p, q, y, X1 = var("a x v z p q y X1")
rate = a * z / v  # dz/dv for z = v^a


def d(f):
  """Derivative along the smile in the coordinate x."""
  return along(f, x=1, v=p, z=rate * p, p=q)


k = x * z
J, D = d(k), v + a * x * p
prove("dk/dx = v^(a - 1) D", J, z / v * D)
V1 = p / J
V2 = d(V1) / J
Phi = D * ((v - (1 - a) * x * p) ** 2 * z**2 / v**4 - p**2 / 4)
Phi += -2 * a * p**2 / v + a * (1 - a) * x * p**3 / v**2
g = density(k, v, V1, V2)
prove("g = v^(4 - 2 a) (Phi + v'') / D^3", g, v**4 / z**2 * (Phi + q) / D**3)

for name, f1, f2, E11, E12, scale, det, least in (
  (
    "V",
    1,
    0,
    -2 * (1 - a) * (2 * a - 1) * z**2 / v**3,
    2 * (1 - a) * (2 - 3 * a) * y * z / v**2,
    v**4 / z**2,
    4 * (1 - a) ** 2 * (7 * a - 3 - 3 * a**2) * y**2
    + (1 - a) * (2 * a - 1) * (8 * a + v**2),
    (7 - sp.sqrt(13)) / 6,
  ),
  (
    "V^2",
    2 * v,
    2,
    -2 * a * (1 - a) * z**2 / v**4,
    (1 - a) * (2 - 3 * a) * y * z / v**3,
    4 * v**6 / z**2,
    4 * (1 - a) ** 2 * (10 * a - 4 - 3 * a**2) * y**2
    + 2 * a * (1 - a) * (8 * a + 4 + v**2),
    (5 - sp.sqrt(13)) / 3,
  ),
):

  def dX(f, f1=f1):
    """Partial derivative in X at fixed X'."""
    return along(f, v=1, z=rate) / f1

  E = f1 * Phi.subs(p, X1 / f1) - f2 * (X1 / f1) ** 2
  # At X' = 0, on the ray y = k/V.
  second = [
    sp.cancel(f.subs(X1, 0).subs(x, y * v / z))
    for f in (dX(dX(E)), dX(E.diff(X1)), E.diff(X1, 2))
  ]
  prove(f"{name}: second derivative of E in the level", second[0], E11)
  prove(f"{name}: mixed derivative of E", second[1], E12)
  found = sp.cancel(scale * (second[0] * second[2] - second[1] ** 2))
  prove(f"{name}: determinant", found, det)
  # The first has to be negative and the determinant positive for all y and v,
  # that is, every coefficient of the powers of y and v.
  signs = [-second[0].subs({v: 1, z: 1}), *sp.Poly(found, y, v).coeffs()]
  safe = sp.Interval(0, 1)
  for sign in signs:
    safe &= sp.solveset(sp.factor(sign) >= 0, a, sp.S.Reals)
  if safe != sp.Interval(least, 1):
    raise SystemExit(f"FAILED: averages of {name} are safe for a in {safe}")
  print(f"{name}: safe to second order exactly for a from {least} to 1", end="")
  print(f" ({float(least):.4f})")
