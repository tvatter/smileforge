"""Derives the formulas of both papers again, without their scripts.

Usage: python algebra.py (needs sympy and mpmath)
"""

import random

import mpmath as mp
import sympy as sp

y, v, p, q, k, rho, theta = sp.symbols("y v p q k rho theta", real=True)
v_pos = sp.symbols("v", positive=True)
X, P, Q = sp.symbols("X P Q", real=True)


def report(name, ok):
  print(f"{'ok  ' if ok else 'FAIL'} {name}")


def along(coordinate):
  """Durrleman's g for a smile v(y) read along k = coordinate(y, v)."""
  smile = sp.Function("w")(y)
  strike = coordinate(y, smile)
  jacobian = sp.diff(strike, y)
  first = sp.diff(smile, y) / jacobian
  second = sp.diff(first, y) / jacobian
  g = (1 - strike * first / smile) ** 2 - smile**2 * first**2 / 4
  g += smile * second
  g = g.subs(sp.diff(smile, y, 2), q).subs(sp.diff(smile, y), p)
  return g.subs(smile, v_pos)


def density_along_rays():
  """Lemma 2.2: g = v^2 Psi / J^3 with J = v + y p."""
  jacobian = v_pos + y * p
  psi = jacobian * (1 - p**2 / 4) - 2 * p**2 / v_pos + q
  g = along(lambda y, v: y * v)
  report(
    "g = v^2 Psi / J^3",
    sp.simplify(g - v_pos**2 * psi / jacobian**3) == 0,
  )


def hessian_of_energy():
  """Theorem 2.3: E is concave exactly where the condition holds (rho >= 1)."""
  x, s = sp.symbols("x s", positive=True)
  power = sp.symbols("rho", positive=True)
  level = (power * x) ** (1 / power)
  slope = s * level ** (1 - power)
  energy = (level + y * slope) * (1 - slope**2 / 4)
  energy -= (power + 1) * slope**2 / level
  energy *= level ** (power - 1)
  a, b = sp.symbols("a b")
  form = sp.diff(energy, x, 2) * a**2 + 2 * sp.diff(energy, x, s) * a * b
  form += sp.diff(energy, s, 2) * b**2
  h = level / (level + y * slope)
  zeta = s * a / level**power
  omega = b - power * zeta
  tau = level**2 * (h + (power - 1) * (2 - 3 / h))
  square = (zeta + (3 - h) / (power + 2) * omega) ** 2
  claim = (power + 2) * level**2 / (2 * h) * square
  claim += (4 * (power + 1) * (power + 2) - tau) * omega**2 / (2 * (power + 2))
  claim *= -1 / level**power
  for r in (1, 2, 3):
    gap = sp.simplify(sp.together((form - claim).subs(power, r)))
    report(f"Hessian of E as a sum of squares, rho = {r}", gap == 0)
  random.seed(1)
  worst = 0
  for _ in range(6):
    number = lambda low, high: sp.Rational(  # noqa: E731
      random.randint(100 * low, 100 * high), 100
    )
    at = {x: number(1, 3), s: number(0, 1) + sp.Rational(1, 20)}
    at |= {y: number(1, 3), power: number(1, 4) + sp.Rational(1, 7)}
    at |= {a: number(-1, 1), b: number(-1, 1)}
    worst = max(worst, abs((form - claim).subs(at).evalf(40)))
  report("the same for six random powers", worst < 1e-25)


def one_function():
  """E and its Hessian at slope zero, for each coordinate and average."""

  def energy(coordinate, inverse, point, name):
    average = sp.Function("Z")(y)
    smile = inverse(average)
    strike = coordinate(y, smile)
    jacobian = sp.diff(strike, y)
    first = sp.diff(smile, y) / jacobian
    second = sp.diff(first, y) / jacobian
    g = (1 - strike * first / smile) ** 2 - smile**2 * first**2 / 4
    g += smile * second
    g = g.subs(sp.diff(average, y, 2), Q).subs(sp.diff(average, y), P)
    g = sp.together(g.subs(average, X))
    factor = sp.simplify(sp.diff(g, Q))
    e = sp.simplify(sp.simplify(g - factor * Q) / factor)
    pairs = ((X, X), (X, P), (P, P))
    hessian = [
      sp.simplify(sp.diff(e, a, b).subs(P, 0).subs(X, point)) for a, b in pairs
    ]
    value = sp.simplify(e.subs(P, 0).subs(X, point))
    print(f"     {name}: E = {value}, second derivatives {hessian}")

  t = sp.symbols("T", positive=True)
  w = v_pos
  energy(lambda y, v: y * v, lambda x: x, w, "V along rays")
  energy(
    lambda y, v: y * v - theta * v**2,
    lambda x: x,
    w,
    "V at equal k/V + theta V",
  )
  energy(lambda y, v: y, sp.sqrt, w**2, "V^2 at equal strike")
  energy(lambda y, v: y, lambda x: x, w, "V at equal strike")
  energy(
    lambda y, v: y * sp.sqrt(t),
    lambda x: sp.sqrt(t) * sp.exp(x),
    sp.log(w / sp.sqrt(t)),
    "log sigma at equal k / sqrt(T)",
  )


def equal_delta_skew():
  """Table 2: the factor of d1 and d2 is gamma (gamma - 1) for small a."""
  mp.mp.dps = 50

  width = mp.mpf("0.002")

  def factor(shift, gamma, level, slope):
    ends = [level * mp.e ** (-width / 2), level * mp.e ** (width / 2)]
    smiles = [(a, slope * (a / level) ** gamma) for a in ends]

    def read(z, a, b):
      f = lambda s: s - a - b / a * (z * s - shift * s * s)  # noqa: E731
      return mp.findroot(f, a)

    def average(z, weight):
      return (1 - weight) * read(z, *smiles[0]) + weight * read(z, *smiles[1])

    at = shift * level
    weight = mp.findroot(lambda u: average(at, u) - level, 0.5)
    s = average(at, weight)
    ds = mp.diff(lambda z: average(z, weight), at)
    found = s * ds / (s + (at - 2 * shift * s) * ds)
    return (found / slope - 1) / (width**2 / 8)

  worst = 0
  for gamma in (mp.mpf("1.3"), mp.mpf("0.8")):
    for shift in (mp.mpf("-0.5"), mp.mpf("0.5")):
      gap = factor(shift, gamma, mp.mpf("0.01"), mp.mpf("-0.0005"))
      worst = max(worst, abs(gap - gamma * (gamma - 1)))
  report("factor of equal delta, up to order a", worst < 0.01)


if __name__ == "__main__":
  density_along_rays()
  hessian_of_energy()
  equal_delta_skew()
  one_function()
