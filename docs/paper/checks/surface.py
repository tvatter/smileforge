"""The whole surface: its two ends, local volatility and the spline test.

The first part proves the identities by exact algebra: scaling before the
first expiry and adding a constant on every ray after the last one
(prop:ends), the local variance (sec:surface), and the rational numbers that
decide the condition for a smile whose total variance is a spline with
straight wings. The second part checks the formula for the local variance
against Dupire's equation, with option prices of 40 digits at nearby times and
strikes of a surface between two smiles.
"""

from mpmath import mp, mpf, nstr
from tools import call, density, prove, psi, solve, sqrt, var

y, v, p, q = var("y v p q")
J, Psi = v + y * p, psi(y, v, p, q)
g, h, V1 = v**2 * Psi / J**3, v / J, p / J

# The two ends of the surface.
la = var("la")[0]
prove(
  "scaling by la",
  psi(y, la * v, la * p, la * q) / la,
  Psi + (1 - la**2) * J * p**2 / 4,
)
prove("the limit of la in strikes", 4 * Psi / (J * p**2), 4 * g / (v * V1) ** 2)
prove("a constant added to v", Psi.diff(v), 1 - p**2 / 4 + 2 * p**2 / v**2)
w, w1 = var("w w1")
E = (2 * w + y * w1) * (1 - w1**2 / (16 * w)) - 3 * w1**2 / (2 * w)
prove(
  "a constant added to v^2",
  E.diff(w),
  2 * (1 - w1**2 / (16 * w))
  + (2 * w + y * w1) * w1**2 / (16 * w**2)
  + 3 * w1**2 / (2 * w**2),
)

# Local variance: at a fixed strike V moves at the rate Vt with y V = k.
dv = var("dv")[0]
Vt = dv * v / J
prove("V_t = v_t + v' y_t with y_t = -y V_t / V", Vt, dv - p * y * Vt / v)
prove("local variance", 2 * v * Vt / g, 2 * J**2 * dv / Psi)

# Splines, V^2 = a^2 f(k / a), with fz the derivative of f at z = k / a.
a, z, f, fz = var("a z f fz")
slope = a * fz  # of V^2 in k
prove("spline: k (V^2)'", a * z * slope, a**2 * z * fz)
prove(
  "spline: V^2 - k V V'", a**2 * f - a * z * slope / 2, a**2 * (f - z * fz / 2)
)

# Wings, V^2 = al + be k, at the point where V^2 - k V V' reaches the bound c.
al, be, c = var("al be c")
k = 2 * (c - al) / be
prove("wing: V^2 - k V V' is c", al + be * k - k * be / 2, c)
prove(
  "wing: its ray",
  k**2 / (al + be * k),
  4 * (c - al) ** 2 / (be**2 * (2 * c - al)),
)

mp.dps = 40


class Smile:
  """V^2 = c + b (rho (k - m) + sqrt((k - m)^2 + s^2)), with derivatives."""

  def __init__(self, *numbers):
    self.numbers = [mpf(x) for x in numbers]

  def jet(self, k):
    c, b, rho, m, s = self.numbers
    root = sqrt((k - m) ** 2 + s * s)
    w = c + b * (rho * (k - m) + root)
    w1, w2 = b * (rho + (k - m) / root), b * s * s / root**3
    V = sqrt(w)
    P = w1 / (2 * V)
    return V, P, (w2 / 2 - P * P) / V

  def on(self, ray):
    """The smile and two derivatives in the ray, at the ray."""
    k = solve(lambda k: k - ray * self.jet(k)[0], mpf(-20), mpf(20))
    V, P, Q = self.jet(k)
    J = V / (1 - k * P / V)
    p = P * J
    return V, p, density(k, V, P, Q) * J**3 / V**2 - psi(ray, V, p, 0)


def average(jets, u, power):
  """The average of v^power with weight u, as a jet, and its derivative in u."""
  r = power
  (n0, a0, b0), (n1, a1, b1) = (
    (v**r, v ** (r - 1) * p, v ** (r - 1) * q + (r - 1) * v ** (r - 2) * p * p)
    for v, p, q in jets
  )
  n, a, b = ((1 - u) * f0 + u * f1 for f0, f1 in ((n0, n1), (a0, a1), (b0, b1)))
  v = n ** (1 / mpf(r))
  p = a / v ** (r - 1)
  q = (b - (r - 1) * v ** (r - 2) * p * p) / v ** (r - 1)
  return [v, p, q], (n1 - n0) / (r * v ** (r - 1))


def on(ray, u, power):
  """The average on a ray, as a jet, and its derivative in the weight."""
  return average([x.on(ray) for x in pair], u, power)


def ray_of(k, u, power):
  """The ray on which the average meets the strike k."""
  return solve(lambda ray: ray * on(ray, u, power)[0][0] - k, mpf(-9), mpf(9))


def price(k, u, power):
  return call(k, on(ray_of(k, u, power), u, power)[0][0])


pair = [
  Smile("0.004", "0.05", "-0.6", "0.02", "0.08"),
  Smile("0.012", "0.09", "-0.5", "0.03", "0.15"),
]
u, step = mpf("0.4"), mpf("1e-9")
for power in (1, mpf("1.5"), 2):
  for k in (mpf("-0.2"), mpf("0.05")):
    ray = ray_of(k, u, power)
    (v, p, q), rate = on(ray, u, power)
    formula = 2 * (v + ray * p) ** 2 * rate / psi(ray, v, p, q)
    here = price(k, u, power)
    in_time = (price(k, u + step, power) - price(k, u - step, power)) / 2 / step
    up, down = (price(k + i * step, u, power) for i in (1, -1))
    # K^2 C'' with K = e^k is the second minus the first derivative in k.
    curve = (up - 2 * here + down) / step**2 - (up - down) / 2 / step
    dupire = 2 * in_time / curve
    if abs(dupire / formula - 1) > mpf("1e-12"):
      raise SystemExit("FAILED: local variance")
    print(
      f"V^{nstr(mpf(power), 2)}, k = {nstr(k, 3)}: local variance per unit",
      end=" ",
    )
    print(f"of the weight {nstr(formula, 6)}, from prices {nstr(dupire, 6)}")
