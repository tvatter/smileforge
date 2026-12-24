"""Identities behind the density along rays and the two averaging theorems.

Run with `uv run docs/paper/checks/identity.py`. Each line printed is an
identity between rational functions, proved in exact arithmetic. Derivatives
are taken by the program, so no derivative is typed by hand. Notation: y is
the ray, (v, p, q) are the smile along the rays and its first two
derivatives, J = v + y p, and the strike is k = y v.
"""

from algebra import R, prove, var

y, v, p, q = var("y v p q")
J = v + y * p
F = J * (1 - p**2 / 4) - 2 * p**2 / v
Psi = F + q


def d(f: R) -> R:
  """Derivative along the smile, from one ray to the next."""
  return f.along(y=1, v=p, p=q)


# The smile in strikes: V(k) = v and d/dk = (1/J) d/dy.
k = y * v
V1 = d(v) / J
V2 = d(V1) / J
prove("J is dk/dy", d(k), J)

# Durrleman's function, from V and from the total variance w = V^2.
g = (1 - k * V1 / v) ** 2 - v**2 * V1**2 / 4 + v * V2
prove("g = v^2 Psi / J^3, from V", g, v**2 * Psi / J**3)
w, w1 = v**2, d(v**2) / J
w2 = d(w1) / J
g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + R.of(1) / 4) + w2 / 2
prove("g = v^2 Psi / J^3, from w", g, v**2 * Psi / J**3)

# Lemma on the density: the slope of the call price is
# -N(-D) + phi(D) V1 with D = y + v/2, and phi' = -D phi. Its derivative
# along the smile, divided by phi(D):
D = y + v / 2
slope = d(D) - D * d(D) * V1 + d(V1)
prove("the slope moves at the rate phi(D) v Psi / J^2", slope, v * Psi / J**2)
prove("and increases with p at the rate phi(D) v / J^2", V1.diff("p"), v / J**2)

# Theorem for Black volatility, (near): minus the second derivative of F in
# the direction (a, b) is a sum of two squares when v^3 <= 24 J.
a, b = var("a b")
Fv, Fp = F.diff("v"), F.diff("p")
second = Fv.diff("v") * a**2 + 2 * Fv.diff("p") * a * b + Fp.diff("p") * b**2
det = Fv.diff("v") * Fp.diff("p") - Fv.diff("p") ** 2
prove(
  "determinant of the second derivatives", det, p**2 / 4 * (24 * J / v**3 - 1)
)
first = 4 / v**3 * (p * a - (v - v**3 / 8) * b) ** 2
prove("(near) sum of squares", -second, first + (24 * J - v**3) / 16 * b**2)

# The two conditions in strikes.
h = 1 - k * V1 / v
prove("1 - k V'/V = v / J", h, v / J)
prove("(near) v^3 / J = V^2 - k V V'", v**3 / J, v**2 - k * v * V1)
prove("(far) slope: v' = V V' / (1 - k V'/V)", p, v * V1 / h)
prove(
  "(far) y^2 (2 v'^2 / v - v'') / J = -k^2 V'' / (V (1 - k V'/V)^2)",
  y**2 * (2 * p**2 / v - q) / J,
  -(k**2) * V2 / (v * h**2),
)

# Straight wings, w = al + be k for k > 0, on the ray y. Put
# r^2 = 1 + 4 al / (be y)^2; then al is constant along the wing when r moves
# at the rate -(r^2 - 1) / (r y).
be, r = var("be r")
al = (be * y) ** 2 * (r**2 - 1) / 4


def wing(f: R) -> R:
  return f.along(y=1, r=-(r**2 - 1) / (r * y))


x = be * y * (1 + r) / 2
x1 = wing(x)
x2 = wing(x1)
prove("straight wing: al is constant", wing(al), 0)
prove("straight wing: w = al + be k", x**2, al + be * y * x)
prove("straight wing: v' = be (1 + r) / (2 r)", x1, be * (1 + r) / (2 * r))
prove(
  "straight wing: y^2 (2 v'^2 / v - v'') = J / r^2",
  y**2 * (2 * x1**2 / x - x2),
  (x + y * x1) / r**2,
)

# From the forward to the first expiry: the smile scaled by la.
la = var("la")[0]
Ps = (la * J) * (1 - (la * p) ** 2 / 4) - 2 * (la * p) ** 2 / (la * v) + la * q
prove("scaling", Ps / la, Psi + (1 - la**2) * J * p**2 / 4)

# Normal volatility on the ray x = t: Y = 1/b, c(t) = f - t n with f the
# normal density at t and n = N(-t). In the projective coordinates
# X = t / c, Z = Y / c, the curvature of Z is the linear criterion.
t, Y, Y1, Y2, f, n = var("t Y Y1 Y2 f n")
c = f - t * n


def ray(z: R) -> R:
  return z.along(t=1, Y=Y1, Y1=Y2, f=-t * f, n=-f)


X1 = ray(t / c)
prove("normal: dX/dt = f / c^2", X1, f / c**2)
curvature = ray(ray(Y / c) / X1) / X1
prove(
  "normal: d^2 Z / dX^2 = (c^3 / f^2)(Y'' + t Y' - Y)",
  curvature,
  c**3 / f**2 * (Y2 + t * Y1 - Y),
)
prove("normal: c(t) + t = f + t (1 - n)", c + t, f + t * (1 - n))
