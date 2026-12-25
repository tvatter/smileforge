"""Exact algebra with rational functions, shared by the checks of the paper.

A polynomial is a dict from monomials to rational coefficients, and a
rational function is a quotient of two polynomials. `prove` multiplies out
the denominators and compares coefficients, so an identity that passes is
proved for all values of its variables, not tested at some of them.
"""

from __future__ import annotations

from fractions import Fraction


def _add(a: dict, b: dict) -> dict:
  c = dict(a)
  for m, x in b.items():
    c[m] = c.get(m, 0) + x
  return {m: x for m, x in c.items() if x}


def _mul(a: dict, b: dict) -> dict:
  c: dict = {}
  for m, x in a.items():
    for n, y in b.items():
      e = dict(m)
      for s, j in n:
        e[s] = e.get(s, 0) + j
      t = tuple(sorted(e.items()))
      c[t] = c.get(t, 0) + x * y
  return {m: x for m, x in c.items() if x}


def _diff(a: dict, s: str) -> dict:
  c = {}
  for m, x in a.items():
    e = dict(m)
    j = e.pop(s, 0)
    if j > 1:
      e[s] = j - 1
    if j:
      c[tuple(sorted(e.items()))] = x * j
  return c


class R:
  """A rational function of named variables with rational coefficients."""

  def __init__(self, num: dict, den: dict | None = None):
    self.num = num
    self.den = {(): Fraction(1)} if den is None else den

  @staticmethod
  def of(x: R | int | Fraction) -> R:
    return x if isinstance(x, R) else R({(): Fraction(x)} if x else {})

  def __add__(self, other):
    o = R.of(other)
    if self.den == o.den:
      return R(_add(self.num, o.num), self.den)
    num = _add(_mul(self.num, o.den), _mul(o.num, self.den))
    return R(num, _mul(self.den, o.den))

  def __mul__(self, other):
    o = R.of(other)
    return R(_mul(self.num, o.num), _mul(self.den, o.den))

  def __truediv__(self, other):
    o = R.of(other)
    if not o.num:
      raise ZeroDivisionError("division by the zero function")
    return R(_mul(self.num, o.den), _mul(self.den, o.num))

  def __pow__(self, n: int):
    out = R.of(1)
    for _ in range(n):
      out = out * self
    return out

  def __neg__(self):
    return self * -1

  def __sub__(self, other):
    return self + R.of(other) * -1

  def __rsub__(self, other):
    return R.of(other) - self

  def __rtruediv__(self, other):
    return R.of(other) / self

  __radd__ = __add__
  __rmul__ = __mul__

  def diff(self, s: str) -> R:
    """Partial derivative in the variable s."""
    a = _mul(_diff(self.num, s), self.den)
    b = _mul(self.num, _diff(self.den, s))
    return R(_add(a, {m: -x for m, x in b.items()}), _mul(self.den, self.den))

  def along(self, **rates: R | int) -> R:
    """Total derivative when each named variable moves at the given rate."""
    out = R.of(0)
    for s, rate in rates.items():
      out = out + self.diff(s) * rate
    return out

  def at(self, **values: int | Fraction) -> R:
    """The function with rational numbers in place of some variables."""

    def put(a: dict) -> dict:
      c: dict = {}
      for m, x in a.items():
        e = dict(m)
        for s, z in values.items():
          x = x * Fraction(z) ** e.pop(s, 0)
        t = tuple(sorted(e.items()))
        c[t] = c.get(t, 0) + x
      return {m: x for m, x in c.items() if x}

    return R(put(self.num), put(self.den))


def var(names: str) -> list[R]:
  """One variable for each word of `names`."""
  return [R({((s, 1),): Fraction(1)}) for s in names.split()]


def prove(name: str, left: R, right: R | int) -> None:
  """Stop unless the two rational functions are identical."""
  difference = left - right
  if difference.num or not difference.den:
    raise SystemExit(f"FAILED: {name}")
  print(f"proved: {name}")
