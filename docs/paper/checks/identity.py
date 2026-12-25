"""Identities behind the density along rays and the averages of V along rays.

Each line printed is an identity between rational functions, proved in exact
arithmetic. Derivatives are taken by the program, so no derivative is typed by
hand. Notation: y is the ray, (v, p, q) are the smile along the rays and its
first two derivatives, J = v + y p, and the strike is k = y v.
"""

import sympy as sp
from tools import along, density, prove, psi, var

y, v, p, q = var("y v p q")
J = v + y * p
F = psi(y, v, p, 0)
Psi = F + q


def d(f):
  """Derivative along the smile, from one ray to the next."""
  return along(f, y=1, v=p, p=q)


# The smile in strikes: V(k) = v and d/dk = (1/J) d/dy.
k = y * v
V1 = d(v) / J
V2 = d(V1) / J
prove("J is dk/dy", d(k), J)

# Durrleman's function, from V and from the total variance w = V^2.
g = density(k, v, V1, V2)
prove("g = v^2 Psi / J^3, from V", g, v**2 * Psi / J**3)
w, w1 = v**2, d(v**2) / J
w2 = d(w1) / J
g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / (4 * w) - w1**2 / 16 + w2 / 2
prove("g = v^2 Psi / J^3, from w", g, v**2 * Psi / J**3)

# Lemma on the density (lem:density): the slope of the call price is
# -N(-D) + phi(D) V1 with D = y + v/2, and phi' = -D phi. Its derivative
# along the smile, divided by phi(D):
D = y + v / 2
slope = d(D) - D * d(D) * V1 + d(V1)
prove("the slope moves at the rate phi(D) v Psi / J^2", slope, v * Psi / J**2)
prove("and increases with p at the rate phi(D) v / J^2", V1.diff(p), v / J**2)

# Averages of the total volatility (thm:black): minus the second derivative of
# F in the direction (a, b) is a sum of two squares when v^3 <= 24 J (eq:near).
a, b = var("a b")
Fvv, Fvp, Fpp = F.diff(v, 2), F.diff(v, p), F.diff(p, 2)
second = Fvv * a**2 + 2 * Fvp * a * b + Fpp * b**2
prove(
  "determinant of the second derivatives",
  Fvv * Fpp - Fvp**2,
  p**2 / 4 * (24 * J / v**3 - 1),
)
first = 4 / v**3 * (p * a - (v - v**3 / 8) * b) ** 2
prove("sum of squares", -second, first + (24 * J - v**3) / 16 * b**2)

# The condition in strikes, and the wings (eq:wing) on a ray (eq:far).
prove("1 - k V'/V = v / J", 1 - k * V1 / v, v / J)
prove("V^2 - k V V' = v^3 / J", v**2 - k * v * V1, v**3 / J)
prove("wings: k (V^2)' = 2 y v^2 v' / J", k * w1, 2 * y * v**2 * p / J)
line = p**2 / v - y * p**3 / v**2
bend = 2 * v**2 * (q - line) / J**3
prove("wings: (V^2)'' = 2 v^2 (v'' - line) / J^3", w2, bend)
prove(
  "wings: g - (V^2)''/2 = (v^2 (1 - v'^2/4) - v'^2) / J^2",
  v**2 * Psi / J**3 - w2 / 2,
  (v**2 * (1 - p**2 / 4) - p**2) / J**2,
)
# The function chi(p) = p (1 - p^2/4)^(-1/2) has chi' = (1 - p^2/4)^(-3/2),
# which increases on [0, 2).
square = p**2 / (1 - p**2 / 4)
prove(
  "wings: chi'^2 = (1 - p^2/4)^(-3)",
  square.diff(p) ** 2 / (4 * square),
  1 / (1 - p**2 / 4) ** 3,
)

# Why 24: at the money the density factor is v - v'^2 / R(v) + v'', and the
# second derivatives of p^2 / R show that it is concave where R'' <= 0.
R = sp.Function("R")(v)
E = p**2 / R
prove(
  "at the money: p^2 / R is convex where R is concave",
  E.diff(v, 2) * E.diff(p, 2) - E.diff(v, p) ** 2,
  -2 * p**2 * R.diff(v, 2) / R**3,
)
R = 4 * v / (v**2 + 8)
prove("at the money, V: R = 4v / (v^2 + 8)", Psi.subs(y, 0), v - p**2 / R + q)
bend = 8 * v * (v**2 - 24) / (v**2 + 8) ** 3
prove("at the money, V: R'' has the sign of v^2 - 24", R.diff(v, 2), bend)
x = sp.Symbol("x")
R = 8 * x / (x + 12)
prove(
  "at the money, V^2: 2 v Psi = 2 w - w'^2 / R + w'' with R = 8w / (w + 12)",
  2 * v * Psi.subs(y, 0),
  2 * w - d(w) ** 2 / R.subs(x, w) + d(d(w)),
)
prove("at the money, V^2: R'' < 0", R.diff(x, 2), -192 / (x + 12) ** 3)

# Normal volatility (thm:normal) on the ray x = t: Y = 1/b, c(t) = f - t n
# with f the normal density at t and n = N(-t). In the projective coordinates
# X = t / c, Z = Y / c, the curvature of Z is the linear criterion.
t, Y, Y1, Y2, f, n = var("t Y Y1 Y2 f n")
c = f - t * n


def ray(z):
  return along(z, t=1, Y=Y1, Y1=Y2, f=-t * f, n=-f)


X1 = ray(t / c)
prove("normal: dX/dt = f / c^2", X1, f / c**2)
curvature = ray(ray(Y / c) / X1) / X1
prove(
  "normal: d^2 Z / dX^2 = (c^3 / f^2)(Y'' + t Y' - Y)",
  curvature,
  c**3 / f**2 * (Y2 + t * Y1 - Y),
)
prove("normal: c(t) + t = f + t (1 - n)", c + t, f + t * (1 - n))
