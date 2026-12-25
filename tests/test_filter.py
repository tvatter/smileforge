"""The floating-point filter of the density test (filter.py), against exact
rational arithmetic."""

from fractions import Fraction as F
from itertools import pairwise
from operator import mul

import numpy as np
import pytest

from experiments.replay import DATA, FIXTURE_GRID
from smileforge import Clamped, Natural, Rejected, certify, filter
from smileforge.exact import _density, _exact, _form, _weights, clear_cache

FAMILIES = [
  Natural(FIXTURE_GRID),
  Natural(0.5 * np.arange(-10, 10)),
  Clamped(np.arange(-64, 65, 7) / 64),
  # Two cells whose width is not a binary64 number.
  Clamped((-1.5, -0.7, -0.1, 0.4, 1.3)),
]
families = pytest.mark.parametrize("family", FAMILIES)


def line(family, rng, spread):
  """A random line of slices: a flat smile at 0, a wiggly one away from it."""
  level = float(np.exp(rng.uniform(-4, 2)))
  move = spread * rng.normal(size=family.size)
  return lambda x: (level, *map(float, 1 - family.constant + x * move))


def form(family, row):
  """The arguments of the filter for one slice."""
  spline = _exact(family)
  return spline, *_form(spline, row)


def exact(family, row):
  """The exact Bernstein coefficients of h^2 Q on every cell of a slice."""
  spline, a, ad, den, pieces = form(family, row)
  g, weights = spline.g, _weights(10)
  scale = g**2 * den**4 * ad**2 * weights[0][0]
  for p, (l, r) in zip(pieces, pairwise(spline.ticks)):
    q = _density(p, l, r - l, g, den, a, ad)
    yield [F(sum(map(mul, q, w)), scale) for w in weights]


def checked(family, row):
  """What the filter says of every cell of a slice, once its coefficients
  are compared with the exact ones."""
  answers = filter.proven(*form(family, row))
  computed, size = filter._coefficients(*form(family, row))
  for ok, want, b, m in zip(answers, exact(family, row), computed, size):
    assert min(want) > 0 or not ok
    for x, y, z in zip(want, b, m):
      assert abs(F(y) - x) <= F(41, 2**53) * F(z)
  return answers


def outcome(family, rows):
  """What the certificate says of the rows, with and without the filter."""

  def run():
    clear_cache()
    try:
      return certify(family, rows)
    except Rejected as e:
      return type(e), e.check, e.slice, e.k, str(e)

  got = run()
  with pytest.MonkeyPatch.context() as m:
    m.setattr("smileforge.exact.proven", lambda *x: [False] * len(x[-1]))
    assert run() == got
  return got


def fixture(panel):
  return np.loadtxt(DATA / f"replay_parameters_{panel}.csv", delimiter=",")


class Traced:
  """What the proof knows of a computed number: its exact value x, its
  magnitude and its order n, the most roundings on a path to it."""

  def __init__(self, x, size, n):
    self.x, self.size, self.n = x, size, n

  def __mul__(self, y):
    if isinstance(y, np.ndarray):
      return NotImplemented
    if isinstance(y, Traced):
      return Traced(self.x * y.x, self.size * y.size, self.n + y.n + 1)
    # Zero and the powers of two, of either sign, cost nothing.
    cost = abs(np.frexp(y)[0]) not in (0, 0.5)
    return Traced(self.x * F(y), self.size * abs(F(y)), self.n + cost)

  def __add__(self, y):
    if not isinstance(y, Traced):
      if y == 0:  # where a sum starts
        return self
      y = Traced(F(y), abs(F(y)), 0)
    return Traced(self.x + y.x, self.size + y.size, max(self.n, y.n) + 1)

  def __abs__(self):
    return Traced(abs(self.x), self.size, self.n)

  __rmul__, __radd__ = __mul__, __add__


@families
def test_the_code_does_what_the_proof_says(family, monkeypatch):
  def once(x, den=1):
    """A number that enters rounded once."""
    return Traced(F(x, den), abs(F(x, den)), 1)

  matrix = np.array(filter._bernstein())
  matrix = np.vectorize(once, otypes=[object])([matrix, abs(matrix)])
  monkeypatch.setattr(filter, "MATRIX", matrix)
  monkeypatch.setattr(filter, "_float", once)
  monkeypatch.setattr(filter, "_cells", filter._cells.__wrapped__)  # no cache
  row = line(family, np.random.default_rng(0), 1.0)(1)
  computed = filter._coefficients(*form(family, row))
  for want, b, size in zip(exact(family, row), *computed):
    assert [y.x for y in b] == want
    assert [y.size for y in b] == [y.x for y in size]
    assert max(y.n for y in (*b, *size)) <= 40
  assert filter.BOUND > 41 * 2.0**-53


@families
def test_errors_are_within_the_proven_bound(family):
  rng = np.random.default_rng(1)
  for spread in (1e-6, 1e-2, 0.1, 1.0, 1e3):
    for _ in range(4):
      checked(family, line(family, rng, spread)(1))


@families
def test_slices_at_the_edge_of_a_violation(family):
  # Two slices one unit in the last place apart: the exact coefficients are
  # nonnegative on every cell of the first, and not of the second.
  rng = np.random.default_rng(2)

  def valid(row):
    return all(min(b) >= 0 for b in exact(family, row))

  refused = 0
  for _ in range(4):
    row, low, high = line(family, rng, 1.0), 0.0, 64.0
    assert valid(row(low))
    assert not valid(row(high))
    while low < (x := (low + high) / 2) < high:
      low, high = (x, high) if valid(row(x)) else (low, x)
    outcome(family, [row(high)])
    outcome(family, [row(low)])
    checked(family, row(high))
    refused += not all(checked(family, row(low)))
  # So close to a violation, the filter leaves valid slices open too.
  assert refused


def test_numbers_out_of_range_get_the_exact_test():
  assert filter._float(0, 3) == 0
  for x, den in ((1, 2**81), (1, 10**400), (2**81, 1), (10**400, 1)):
    # 10^-400 rounds to zero without being zero.
    with pytest.raises(OverflowError):
      filter._float(x, den)
  family, flat = FAMILIES[0], [0.0] * 6
  for row in (
    (1e25, 0.0, *flat),
    (1e-25, 0.0, *flat),
    (0.2, 1e-40, *flat),
    (0.2, 1.7e308, *flat),
  ):
    assert not any(filter.proven(*form(family, row)))
    outcome(family, [row])
  for knots in ((-1e30, -1, 1, 1e30), (-1, 0, 1e-30, 1)):
    row = (0.2, *[1.0] * 6)
    assert not any(filter.proven(*form(Clamped(knots), row)))
    assert outcome(Clamped(knots), [row]) is True


def test_outcomes_are_those_of_the_exact_test():
  rng = np.random.default_rng(3)
  got = [outcome(FIXTURE_GRID, fixture(panel)) for panel in "abcd"]
  for family in FAMILIES:
    for spread in (1e-3, 1e-2, 0.1, 1.0):
      got.append(outcome(family, [line(family, rng, spread)(1)]))
  assert True in got
  assert any(x is not True and x[1] == "butterfly" for x in got)


def test_a_settled_cell_still_needs_a_positive_variance():
  # Q = 16 f^2 where f is constant, even at -1.
  family = FAMILIES[3]
  row = (0.2, *[-1.0] * family.size)
  assert all(filter.proven(*form(family, row)))
  assert outcome(family, [row])[1] == "positivity"


def test_the_filter_settles_a_fitted_surface(monkeypatch):
  monkeypatch.delattr("smileforge.exact._density")
  clear_cache()
  assert certify(FIXTURE_GRID, fixture("b"))
