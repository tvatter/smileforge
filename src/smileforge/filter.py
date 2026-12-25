"""A floating-point filter in front of the exact density test of exact.py.

The degree-10 polynomial Q takes most of the time of the certificate, and on
nearly every cell it is far from zero. Its Bernstein coefficients are computed
here in binary64, with a bound on their rounding errors that is proven in
docs/certificate.md. Where all of them exceed it, the exact test would accept
the cell at once, and exact.py skips it. The filter never rejects: every other
cell gets the exact test.

The proof counts the roundings of _cells and _coefficients operation by
operation: a change there needs a new count.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import pairwise
from math import comb

import numpy as np

# The nodes t of a cell, in 32nds, close to the Chebyshev-Lobatto points.
NODES = 0, 1, 3, 7, 11, 16, 21, 25, 29, 31, 32
# At most 40 roundings enter a term of a coefficient; this allows 256.
BOUND = 2.0**-45


def _bernstein():
  """Exact matrix from the values at the nodes of a polynomial of degree 10
  to its Bernstein coefficients on [0, 1]: one row per node."""
  rows = []
  for n in NODES:
    # The Lagrange polynomial of the node, in powers of t and 1 - t: a
    # product of factors 32 t - m = (32 - m) t - m (1 - t).
    p = [F(1)]
    for m in NODES:
      if m != n:
        p = [((32 - m) * x - m * y) / (n - m) for x, y in zip([0, *p], [*p, 0])]
    rows.append([x / comb(10, i) for i, x in enumerate(p)])
  return rows


T = np.array(NODES) / 32
# The powers 1, t, t^2, t^3 at the nodes and their first two derivatives:
# exact in binary64.
POWERS = np.array(
  [
    [T**0, T, T * T, T * T * T],
    [0 * T, T**0, 2 * T, 3 * T * T],
    [0 * T, 0 * T, 2 * T**0, 6 * T],
  ]
)
# Everything is computed twice, for the value and for its magnitude: the same
# sums of products with every term taken positive.
M = np.array(_bernstein(), dtype=float)
MATRIX = np.array([M, abs(M)])
SIGN = np.array([-1, 1])[:, None, None]


def _float(x, den):
  """The rational x/den, rounded once. The bound needs numbers that are zero
  or in the range below: then nothing overflows or underflows."""
  y = x / den
  if x and not 2.0**-80 <= abs(y) <= 2.0**80:
    raise OverflowError
  return y


@lru_cache(maxsize=32)
def _cells(spline):
  """The width h of every cell, and z at its nodes with its magnitude."""
  g, ticks = spline.g, spline.ticks
  left = np.array([[_float(l, g)] for l in ticks[:-1]])
  h = np.array([[_float(r - l, g)] for l, r in pairwise(ticks)])
  return h, np.array([left, abs(left)]) + h * T


def _coefficients(spline, a, ad, den, pieces):
  """Bernstein coefficients of h^2 Q on every cell, and their magnitudes.
  The arguments are those of proven."""
  h, z = _cells(spline)
  p = np.array([[_float(x, den) for x in piece] for piece in pieces])
  a = _float(a, ad)
  # einsum adds in NumPy's own loops: the proof depends on no BLAS library.
  f, d, dd = np.einsum("sjp,npt->nsjt", np.array([p, abs(p)]), POWERS)
  u = 2 * h * f + SIGN * z * d
  q = 4 * u * u + SIGN * (4 + a * a * f) * f * d * d + 8 * f * f * dd
  return np.einsum("sjt,sti->sji", q, MATRIX)


def proven(spline, a, ad, den, pieces):
  """For every cell of a slice, whether binary64 proves that Q > 0 on it.
  The arguments after spline are the slice's exact form, exact._form."""
  try:
    b, size = _coefficients(spline, a, ad, den, pieces)
  except OverflowError:
    return [False] * len(pieces)
  return (b > BOUND * size).all(axis=1).tolist()
