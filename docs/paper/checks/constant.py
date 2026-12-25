# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""The bounds for averages of the volatility and the variance are the best ones.

Run with `uv run docs/paper/checks/constant.py`. Averages of V along rays are
safe where a = V^2 - k V V' <= 24, and those of w = V^2 where
-k w' <= A(w) = 48 - 4 w + 4 (w^2 - 12 w + 144)^(1/2). The script proves how a
changes along a line of call prices. Then it builds the smiles of the theorem
at several levels of the volatility: on a ray far from the money it takes the
point where the bound is exceeded by eps / 2, and next to it two points of
zero density whose average has a negative one; each smile follows the tangents
of its call prices at these points and is flat elsewhere. It checks the level
and the bound along both lines, and prices a butterfly of negative value on
the average. The last part has 90 digits.
"""

from algebra import prove, var
from mpmath import diff, exp, linspace, mp, mpf, ncdf, npdf, nstr, sqrt

v, p, z = var("v p z")
J = v + z * p  # dk/dz on the ray k = z V, where v' = p
bend = 2 * p**2 / v - J * (1 - p**2 / 4)  # v'' if the density vanishes
prove("V^2 - k V V' is v^3 / J", v**2 - z * v * v * (p / J), v**3 / J)
prove(
  "its rate along a line of prices",
  (v**3 / J).along(z=1, v=p, p=bend),
  v**2 / J * (p + z * v * (1 - p**2 / 4)),
)

mp.dps = 90


def price(k, V):
  """The call price, out of the money, at the total volatility V."""
  return ncdf(-k / V + V / 2) - exp(k) * ncdf(-k / V - V / 2)


def solve(f, low, high):
  """Root by bisection of a function that is negative at low."""
  for _ in range(300):
    mid = (low + high) / 2
    low, high = (mid, high) if f(mid) < 0 else (low, mid)
  return (low + high) / 2


class Line:
  """The tangent of the call prices at the log strike k of a smile that has
  the total volatility V and the slope V1 there, above those of a flat one."""

  def __init__(self, k, V, V1, flat):
    d1, d2 = -k / V + V / 2, -k / V - V / 2
    self.top = ncdf(d1) - npdf(d1) * V1
    self.slope = ncdf(d2) - npdf(d2) * V1
    assert 0 < self.slope < self.top < 1

    def gap(k):
      return self.at(k) / price(k, flat) - 1

    left = k / 2
    while gap(left) > 0:
      left /= 2
    self.ends = solve(gap, left, k), solve(lambda t: -gap(t), k, 2 * k)

  def at(self, k):
    return self.top - self.slope * exp(k)

  def smile(self, k, V):
    """Total volatility and slope at the log strike k, near the value V."""
    U = solve(lambda U: price(k, U) - self.at(k), V / 2, 2 * V)
    d2 = -k / U - U / 2
    return U, (ncdf(d2) - self.slope) / npdf(d2)

  def on(self, ray, V):
    """The total volatility on a ray, near the value V."""

    def f(U):
      return price(ray * U, U) - self.at(ray * U)

    return solve(f, V * (1 - mpf(10) ** -3), V * (1 + mpf(10) ** -3))


def check(rho, level, eps, y, size):
  """The theorem for averages of V^rho at the total volatility `level`."""
  level, eps, y, size = mpf(level), mpf(eps), mpf(y), mpf(size)
  w = level**2
  best = 24 if rho == 1 else 48 - 4 * w + 4 * sqrt(w**2 - 12 * w + 144)

  def bound(k, V, V1):
    return V * (V - k * V1) if rho == 1 else -2 * k * V * V1

  def E(X, X1):
    V = X ** (mpf(1) / rho)
    t = X1 / (rho * X)
    return rho * X * ((1 + y * t) * (1 - (V * t) ** 2 / 4) - (1 + rho) * t**2)

  a = best + eps / 2 if rho == 1 else w + (best + eps / 2) / 2
  # The point, then the direction in which E bends most.
  X, X1 = level**rho, rho * level**rho * (w / a - 1) / y
  mixed, down = (diff(E, (X, X1), n) for n in ((1, 1), (0, 2)))
  jets = []
  for i in (-1, 1):
    x, x1 = X * (1 + i * size), X1 - i * size * X * mixed / down
    V = x ** (mpf(1) / rho)
    jets.append((V, x1 * V / (rho * x)))
  flat = jets[0][0] * (1 - size)
  lines = [Line(y * V, V, V1 / (V + y * V1), flat) for V, V1 in jets]
  data = []
  for line in lines:
    points = [(k, *line.smile(k, level)) for k in linspace(*line.ends, 12)]
    rates = [V * (V - k * V1) for k, V, V1 in points]
    assert rates == sorted(rates), "V^2 - k V V' decreases along a line"
    data += points
  far = max(abs(V - level) for _, V, _ in data)
  largest = max(bound(*x) for x in data)
  if far > eps or largest > best + eps:
    raise SystemExit("FAILED: the smiles leave the bounds")
  points = []
  step = size**2 / 100
  for ray in (y - step, y, y + step):
    X = sum(x.on(ray, V) ** rho for x, (V, _) in zip(lines, jets)) / 2
    U = X ** (mpf(1) / rho)
    points.append((exp(ray * U), price(ray * U, U)))
  (K0, C0), (K1, C1), (K2, C2) = points
  share = (K1 - K0) / (K2 - K0)
  value = (1 - share) * C0 + share * C2 - C1
  if value >= 0:
    raise SystemExit("FAILED: no violation for the average")
  print(
    f"V^{rho} at V = {nstr(level, 4)}: bound {nstr(best, 6)}, the smiles have",
    f"{nstr(largest, 6)} and stay within {nstr(far, 2)} of the level;",
    f"butterfly {nstr(value / C1, 2)} of the call",
  )


for rho, level, eps, y in (
  (1, "0.2", "0.1", 12),
  (1, "2", "0.1", 12),
  (1, sqrt(24), "0.2", 24),
  (2, "0.2", "0.1", 12),
  (2, "2", "0.1", 12),
  (2, "15", "0.5", 50),
):
  check(rho, level, eps, y, "1e-9")
