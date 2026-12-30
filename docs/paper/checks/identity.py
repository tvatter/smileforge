"""Identities behind the density along rays and the averages of powers of V.

Each line printed is an identity between rational functions, proved in exact
arithmetic. Derivatives are taken by the program, so no derivative is typed by
hand. Notation: y is the ray, (v, p, q) are the smile along the rays and its
first two derivatives, J = v + y p, and the strike is k = y v.
"""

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

# Averages of V^r (thm:rays). On a ray n = V^r and X = n / r, or X = log V if
# r = 0, so X' = n v' / v. The derivative of f(v, n) in X is
# (v f_v + r n f_n) / n.
n, r, X1, xi, eta, h, w = var("n r X1 xi eta h w")
X2 = n * q / v + (r - 1) * n * p**2 / v**2
E = n / v * (J * (1 - p**2 / 4) - (r + 1) * p**2 / v)
prove("V^r: v^(r-1) Psi = X'' + E(X, X')", n / v * Psi, X2 + E)
L = n * J / v
prove("V^r: v^(r-1) J = r X + y X'", L, n + y * n * p / v)


def room(h, w):
  """The factor of omega^2 / 6: the right side of eq:power minus the left."""
  return 12 * (r + 1) + (r - 1) / (r + 2) * w * (3 - h) ** 2 / h - w * h


def dX(f):
  return (v * f.diff(v) + r * n * f.diff(n)) / n


E = E.subs(p, X1 * v / n)
H = (v / J).subs(p, X1 * v / n)
zeta = X1 * xi / n
omega = eta - r * zeta
first = (r + 2) * v**2 / (2 * H) * (zeta + (3 - H) / (r + 2) * omega) ** 2
prove(
  "V^r: the second derivative of E is a sum of two squares",
  dX(dX(E)) * xi**2 + 2 * dX(E.diff(X1)) * xi * eta + E.diff(X1, 2) * eta**2,
  -(first + omega**2 / 6 * room(H, v**2)) / n,
)
prove(
  "V^r: the condition in another form",
  room(h, w) * (r + 2) / 3,
  4 * (r + 1) * (r + 2) - w * (h + (r - 1) * (2 - 3 / h)),
)
prove(
  "V^r: it bounds a convex function on the ray (eq:convex-set)",
  n * (h + (r - 1) * (2 - 3 / h)).subs(h, v / J),
  n**2 / L + (r - 1) * (2 * n - 3 * L),
)
prove("V^r: V^2 h = V^r V^2 / L", v**2 * v / J, n * v**2 / L)
prove(
  "V^r at the money: 4 (r + 1) (r + 2) / (2 - r)",
  room(1, w) * (r + 2) / 3,
  4 * (r + 1) * (r + 2) - (2 - r) * w,
)
a, b = var("a b")
form = -n * (
  dX(dX(E)) * xi**2 + 2 * dX(E.diff(X1)) * xi * eta + E.diff(X1, 2) * eta**2
).subs(y, 0).subs({xi: a * n / X1, eta: b + r * a})
prove(
  "V^r at the money: the quadratic form (eq:money-form)",
  form,
  (r + 2) / 2 * v**2 * a**2 + 2 * v**2 * a * b + (2 * r + 2 + v**2 / 2) * b**2,
)
prove(
  "V^r at the money: its determinant",
  form.diff(a, 2) * form.diff(b, 2) - form.diff(a, b) ** 2,
  4 * v**2 * ((r + 1) * (r + 2) - (2 - r) * v**2 / 4),
)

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
# The lower bound of X'' in eq:wing-ray, where v'^3 / v^2 <= v' (1 - v'^2 / 4).
X1 = n * p / v
low = r * X1**2 / n - y * X1 + y / 4 * X1**3 * v**2 / n**2
prove(
  "V^r, wings: X'' >= low",
  n * (line - p**2 / v) / v + r * n * p**2 / v**2 - low,
  y * n * p / v * (1 - p**2 / 4 - p**2 / v**2),
)
prove(
  "V^r, wings: it gives the density v (1 - v'^2 / 4) - v'^2 / v",
  low + n / v * (J * (1 - p**2 / 4) - (r + 1) * p**2 / v),
  n / v * (v * (1 - p**2 / 4) - p**2 / v),
)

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
