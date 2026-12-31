"""A floating-point filter in front of the exact density test of exact.py.

The degree-10 polynomial Q takes most of the time of the certificate, and on
nearly every cell it is far from zero. Its Bernstein coefficients are computed
here in binary64, with a bound on their rounding errors. Where all of them
exceed it, Q > 0 on the cell: the exact test would accept it at once, and
exact.py skips it. The filter never rejects: every other cell gets the exact
test. It changes the time of a certificate, not its outcome.

What is computed. On a cell with left knot l and width h, let z = l + h t and
f = p0 + p1 t + p2 t^2 + p3 t^3 for 0 <= t <= 1, and let D and S be the first
two derivatives of f in t. Then

  h^2 Q = 4 U^2 - (4 + a^2 f) f D^2 + 8 f^2 S,  U = 2 h f - z D.

The exact numbers p0 to p3, l, h and a, all quotients of integers, are rounded
to binary64 once each. h^2 Q is evaluated at eleven nodes t, multiples of
1/32, where the powers of t and their derivatives are exact in binary64. A
matrix, computed over the rationals and rounded once, turns these values into
the Bernstein coefficients b_0, ..., b_10 of h^2 Q. Beside each number x, the
program computes its magnitude X: the same expression with the absolute values
of the p's, of l and of the matrix, and with a plus for every minus. B_i is
the magnitude of b_i, and x~ is what is computed for x.

Theorem. Let each of the numbers p0 to p3, l, h and a be zero or, once
rounded, between 2^-80 and 2^80 in absolute value. If b_i~ > 2^-45 B_i~ for
all i, then b_i > 0 for all i, and Q > 0 on the cell.

Proof. Three things are assumed. An operation on binary64 numbers returns the
exact result rounded to nearest (IEEE 754), so with a relative error of at
most e = 2^-53, unless it overflows or underflows. Python rounds the quotient
of two integers in the same way, once. NumPy's einsum adds up products in some
order, in its own loops: no BLAS library is involved.

Say that x~ has order n if |x| <= X, |x~ - x| <= ((1 + e)^n - 1) X and
X~ >= (1 - e)^n X: order 0 if it is exact, 1 if it is rounded once.

- If x~ and y~ have orders m and n, their computed product has order
  m + n + 1, since |x~ y~ - x y| <= |x~ - x| |y~| + |x| |y~ - y|
  <= ((1 + e)^(m + n) - 1) X Y and one rounding follows. Their computed sum or
  difference has order max(m, n) + 1, likewise. Zeros and factors 2^j or -2^j
  cost nothing.
- So a sum of N products of order n has order n + N - 1, whatever the order of
  summation, and no more if additions are fused with multiplications.

This gives the orders:

- f, D and S, four, three and two products of some p with an exact number:
  (1 + 0 + 1) + 3 = 5, then 4 and 3;
- z = l + h t: 3; U = 2 h f - z D: (3 + 4 + 1) + 1 = 9;
- 4 U U: 19; 8 f f S: 15;
- 4 + a a f: 10; its product with f, D and D: 10 + 5 + 4 + 4 + 3 = 26;
- h^2 Q at a node: 28; b_i, eleven products with rounded entries:
  (28 + 1 + 1) + 10 = 40.

Nothing underflows or overflows. The rounded numbers are multiples of 2^-132,
the exact ones of 2^-15 and the matrix of 2^-56. The exponents add up in
products, a sum keeps the larger, and rounding a multiple of 2^-s, s <= 1022,
gives a multiple of 2^-s. So every computed number, 2^-45 B_i~ included, is a
multiple of 2^-953, hence never subnormal, and none exceeds 2^600.

Hence |b_i~ - b_i| <= ((1 + e)^40 - 1) (1 - e)^-40 B_i~ < 41 e B_i~, while
b_i~ > 2^-45 B_i~ = 256 e B_i~. QED

In the other rounding modes of IEEE 754, e is 2^-52 and the margin still
suffices. A slice with a number out of range gets the exact test on all its
cells. The count does not depend on the family or its number of knots, as the
filter starts from the exact p's, which the calendar test needs anyway.
tests/test_filter.py counts the roundings again on the code itself and compares
its results with rational arithmetic. The largest error that a search found is
about 19 e B_i~.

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
