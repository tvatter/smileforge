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
prove("(far) k (V^2)' = 2 y v^2 v' / J", k * w1, 2 * y * v**2 * p / J)
line = p**2 / v - y * p**3 / v**2
bend = 2 * v**2 * (q - line) / J**3
prove("(far) (V^2)'' = 2 v^2 (v'' - line) / J^3", w2, bend)
prove(
  "(far) g - (V^2)''/2 = (v^2 (1 - v'^2/4) - v'^2) / J^2",
  v**2 * Psi / J**3 - w2 / 2,
  (v**2 * (1 - p**2 / 4) - p**2) / J**2,
)
# The function X(p) = p (1 - p^2/4)^(-1/2) has X' = (1 - p^2/4)^(-3/2), which
# increases on [0, 2).
square = p**2 / (1 - p**2 / 4)
prove(
  "(far) X'^2 = (1 - p^2/4)^(-3)",
  square.diff("p") ** 2 / (4 * square),
  1 / (1 - p**2 / 4) ** 3,
)

# Two given smiles: the density of their average on a ray.
u, v0, p0, q0, v1, p1, q1 = var("u v0 p0 q0 v1 p1 q1")


def psi(v: R, p: R, q: R) -> R:
  return (v + y * p) * (1 - p**2 / 4) - 2 * p**2 / v + q


vu, pu, qu = (
  (1 - u) * a0 + u * a1 for a0, a1 in ((v0, v1), (p0, p1), (q0, q1))
)
J0, J1 = v0 + y * p0, v1 + y * p1
prove(
  "average of two smiles: only the last term can be negative",
  psi(vu, pu, qu),
  (1 - u) * psi(v0, p0, q0)
  + u * psi(v1, p1, q1)
  + u * (1 - u) * 2 * v0 * v1 / vu * (p1 / v1 - p0 / v0) ** 2
  + u
  * (1 - u)
  / 4
  * ((vu + y * pu) * (p1 - p0) ** 2 + (J1 - J0) * (p1**2 - p0**2)),
)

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
