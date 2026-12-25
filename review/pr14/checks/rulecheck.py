"""The rules of paper/evidence against code of my own, on one gap.

The rules along k/V + lam V are solved with nested Brent searches from their
definition, and the averages of normal volatility from normal volatilities
instead of the ratio of strike and price used in normal_rule.py. Run in the
environment of paper/evidence.
"""

import numpy as np
from normal_rule import normal
from scipy.optimize import brentq
from scipy.stats import norm

from experiments.benchmark import black
from experiments.benchmark import rules as repo
from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_lscw

RULES = {
  "rays": (1, 0.0),
  "rays-variance": (2, 0.0),
  "rays-log": (0, 0.0),
  "d1": (1, -0.5),
  "d2": (1, 0.5),
}


def value(smile, k):
  return float(smile(np.array([k]))[0][0])


def price(k, w):
  return float(black.otm(np.array([k]), np.array([w]))[0])


def average(lo, hi, level, k, power, lam):
  """Total volatility at k of the average with the given level."""
  f = (lambda v: v**power) if power else np.log
  g = (lambda x: x ** (1 / power)) if power else np.exp

  def at(smile, y):
    def gap(x):
      v = value(smile, x)
      return x / v + lam * v - y

    return value(smile, brentq(gap, -60, 60, xtol=1e-14))

  y0 = lam * np.sqrt(level)
  a, b = f(at(lo, y0)), f(at(hi, y0))
  s = (f(np.sqrt(level)) - a) / (b - a)

  def v(y):
    return g((1 - s) * f(at(lo, y)) + s * f(at(hi, y)))

  y = brentq(lambda y: y * v(y) - lam * v(y) ** 2 - k, -8, 8, xtol=1e-14)
  return v(y)


def bachelier(smile, x):
  """Normal volatility at the distance x to the forward."""
  k = np.log1p(x)
  o = price(k, value(smile, k) ** 2)

  def gap(b):
    d = abs(x) / b
    return b * (norm.pdf(d) - d * norm.cdf(-d)) - o

  return brentq(gap, 1e-6, 20, xtol=1e-15)


def average_normal(lo, hi, level, k):
  """The price at k of the average of normal volatilities along rays."""
  c = [price(0.0, w) for w in (lo.atm**2, level, hi.atm**2)]
  s = (c[1] - c[0]) / (c[2] - c[0])
  x = np.expm1(k)

  def b(d):
    ends = (-0.97, -1e-7) if d < 0 else (1e-7, 8)
    v = [
      bachelier(q, brentq(lambda z, q=q: z / bachelier(q, z) - d, *ends))
      for q in (lo, hi)
    ]
    return (1 - s) * v[0] + s * v[1]

  ends = x / (1.6 * bachelier(hi, x)), x / (0.9 * bachelier(lo, x))
  d = brentq(lambda d: d * b(d) - x, *sorted(ends))
  return b(d) * (norm.pdf(d) - abs(d) * norm.cdf(-abs(d)))


if __name__ == "__main__":
  market = load(keys("btc-test")[40])
  t = _train(prepare(market, np.ones(len(market.groups), bool)))
  r = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err])
  smiles = [repo.Smile(r.fitted.family, p) for p in r.fitted.parameters]
  lo, hi = smiles[3], smiles[4]
  k = np.array([-0.6, -0.2, -0.05, 0.01, 0.1, 0.3])
  level = (0.6 * lo.atm + 0.4 * hi.atm) ** 2
  for name, (power, lam) in RULES.items():
    a = repo.RULES[name](lo, hi, 0.3, level, k)
    b = [price(x, average(lo, hi, level, x, power, lam) ** 2) for x in k]
    print(f"{name}: largest relative difference {np.abs(a / b - 1).max():.0e}")
  a = normal(lo, hi, 0.3, level, k)
  b = [average_normal(lo, hi, level, x) for x in k]
  print(f"normal: largest relative difference {np.abs(a / b - 1).max():.0e}")
