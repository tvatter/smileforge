"""Shared by the checks of the paper: identities, random points, option prices.

`prove` compares rational functions in exact arithmetic, so an identity that
passes holds for all values of its variables. `psi` and `density` are the two
forms of the condition on a smile; they take symbols, fractions and numbers.
`draw` and `points` give random fractions. The functions after them take floats
or numbers of mpmath, one by one or in numpy arrays: a script searches with
floats, and confirms what it finds with as many digits as it sets. A smile is a
function price(k, side) there, the log price of its call (side 1) or put
(side -1) at the log strike k.
"""

from fractions import Fraction as Q

import numpy as np
import sympy as sp
from mpmath import mp
from scipy import special


def var(names):
  """One symbol for each word."""
  return sp.symbols(names, seq=True)


def along(e, /, **rates):
  """Total derivative of e when each named variable moves at its rate."""
  return sum(sp.diff(e, sp.Symbol(s)) * rate for s, rate in rates.items())


def prove(name, left, right=0):
  """Stop unless the two rational functions are identical."""
  difference = sp.sympify(left) - right
  if difference.has(sp.Float) or sp.cancel(difference) != 0:
    raise SystemExit(f"FAILED: {name}")
  print(f"proved: {name}")


def psi(y, v, p, q, theta=0):
  """The density factor of a smile with the value v and the derivatives p and
  q in the coordinate k/V + theta V, at the value y of this coordinate."""
  J = v + p * (y - 2 * theta * v)
  h = 1 - theta * p
  return J * (h**2 - p**2 / 4) - 2 * p**2 / v * h + q


def density(k, V, V1, V2):
  """The function g of a smile with two derivatives at the log strike k."""
  return (1 - k * V1 / V) ** 2 - V**2 * V1**2 / 4 + V * V2


def draw(rng, low, high):
  """A random rational number."""
  return Q(rng.randint(1000 * low, 1000 * high), 1000)


def points(rng, size, *box):
  """Random points in a box, half of the time close to each other."""
  drawn = [[draw(rng, *side) for side in box] for _ in range(size)]
  near = rng.choice((1, 10))
  return [[m + (n - m) / near for m, n in zip(drawn[0], x)] for x in drawn]


def either(fast, exact):
  """One function of floats and of the numbers of mpmath, also in arrays."""
  slow = np.frompyfunc(exact, 1, 1)
  return lambda x: (slow if np.asarray(x).dtype == object else fast)(x)


exp = either(np.exp, mp.exp)
log = either(np.log, mp.log)
sqrt = either(np.sqrt, mp.sqrt)
N = either(special.ndtr, mp.ncdf)
log_N = either(special.log_ndtr, lambda x: mp.log(mp.ncdf(x)))
phi = either(lambda x: np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi), mp.npdf)


def solve(f, low, high):
  """The roots of f between low and high, one or many at once (Ridders)."""
  low, high, a, b = np.broadcast_arrays(low, high, f(low), f(high))
  if np.any(a * b > 0):
    raise SystemExit("FAILED: no root in the bracket")
  eps, x = 64 * (mp.eps if a.dtype == object else np.finfo(float).eps), None
  for _ in range(200):
    mid, last = (low + high) / 2, x
    c = f(mid)
    size = sqrt(c * c - a * b)
    step = np.where(a > b, c, -c) / np.where(size == 0, 1, size)
    x = mid + (mid - low) * step
    if last is not None and np.all(abs(x - last) <= eps * abs(x)):
      return x
    d = f(x)
    # Of the three parts of the bracket, the one where the sign changes.
    p, q = np.where(x < mid, [x, mid], [mid, x])
    fp, fq = np.where(x < mid, [d, c], [c, d])
    left, right = a * fp <= 0, a * fq > 0
    low, a = np.where(left, [low, a], np.where(right, [q, fq], [p, fp]))
    high, b = np.where(left, [p, fp], np.where(right, [high, b], [q, fq]))
  raise SystemExit("FAILED: no convergence")


def log_price(k, V, side):
  """The log price of the call or the put at the total volatility V."""
  a = log_N(side * (-k / V + V / 2))
  b = log_N(side * (-k / V - V / 2)) + k
  return np.maximum(a, b) + log(1 - exp(-abs(a - b)))


def call(k, V):
  """The price of the call at the total volatility V, per unit of forward."""
  return exp(log_price(k, V, 1))


def meet(smile, strike, low, high):
  """The volatility V, from low to high, at which a smile meets the curve
  k = strike(V). Options out of the money keep all digits."""

  def gap(V):
    k = strike(V)
    side = np.where(k < 0, -1, 1)
    return smile(k, side) - log_price(k, V, side)

  return solve(gap, low, high)


def slopes(x, f):
  """Two derivatives of f at the inner points of x, from three neighbors."""
  a, b = np.diff(x), np.diff(f) / np.diff(x)
  size = a[1:] + a[:-1]
  return (a[1:] * b[:-1] + a[:-1] * b[1:]) / size, 2 * np.diff(b) / size


def butterfly(k, V):
  """Chord minus call price at the inner strikes of a smile."""
  K, C = exp(k), call(k, V)
  a = np.diff(K)
  return a[1:] * a[:-1] / (a[1:] + a[:-1]) * np.diff(np.diff(C) / a)


def tangent(k, V, V1):
  """The line a - b K that touches the call prices of a smile at K = exp(k),
  where it has the value V and the slope V1."""
  a, b = (N(d) - phi(d) * V1 for d in (-k / V + V / 2, -k / V - V / 2))
  if min(a, b) <= 0 or max(a, b) >= 1:
    raise SystemExit("FAILED: the tangent is not admissible")
  return a, b


def polygon(flat, *lines):
  """The smile whose call prices are the greatest of those at the constant
  volatility `flat` and of the lines a - b K."""

  def smile(k, side):
    K, C = exp(k), call(k, flat)
    for a, b in lines:
      C = np.maximum(C, a - b * K)
    return log(np.where(side < 0, C - 1 + K, C))

  return smile
