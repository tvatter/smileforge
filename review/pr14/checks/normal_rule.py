"""The rule of Theorem 3.1, which the paper's evidence does not score:
averages of the normal volatility along rays, with no condition at all.

With x = K - F in units of the forward and O the price out of the money, the
normal volatility b satisfies O = b c(|x| / b) for one decreasing function c.
A ray is therefore a value of |x| / O, and to average b with the weight s is
to average x and O with it. The weight gives the common level at the money.
"""

import numpy as np

from experiments.benchmark import black

GRID = np.geomspace(1e-7, 12.0, 24_001)


def _side(smile, sign):
  """log(|x| / O) and the logarithms of |x| and O, on a grid of strikes."""
  k = sign * GRID
  o = black.otm(k, smile(k)[0] ** 2)
  keep = o > 1e-200
  a, b = np.log(np.abs(np.expm1(k[keep]))), np.log(o[keep])
  return a - b, a, b


def normal(lo, hi, u, level, k):
  """The price out of the money at the log strikes k, like rules.RULES."""

  def money(w):
    return float(black.otm(np.zeros(1), np.array([w]))[0])

  c0, c1, c = money(lo.atm**2), money(hi.atm**2), money(level)
  s = (c - c0) / (c1 - c0) if c1 - c0 > 1e-12 * c1 else u
  out = np.full(k.shape, c)
  for sign in (-1, 1):
    here = sign * k > 1e-6
    if not here.any():
      continue
    (r0, x0, o0), (r1, x1, o1) = _side(lo, sign), _side(hi, sign)
    ray = r0[r0 <= r1[-1]]
    x = (1 - s) * np.exp(x0[: len(ray)]) + s * np.exp(np.interp(ray, r1, x1))
    o = (1 - s) * np.exp(o0[: len(ray)]) + s * np.exp(np.interp(ray, r1, o1))
    want = np.log(np.abs(np.expm1(k[here])))
    out[here] = np.exp(np.interp(want, np.log(x), np.log(o)))
  return out
