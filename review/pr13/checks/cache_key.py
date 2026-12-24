"""A family whose equality looks at the knots only gets a false certificate."""

from smileforge import Natural, Rejected, certify
from smileforge.exact import _exact, clear_cache


class Scaled:
  """The natural spline basis times an integer."""

  constant = 1

  def __init__(self, natural, scale):
    self.natural, self.scale = natural, scale
    self.knots, self.size = natural.knots, natural.size

  def names(self):
    return self.natural.names()

  def at(self, z, second=False):
    return tuple(self.scale * x for x in self.natural.at(z, second))

  def exact(self):
    breaks, denominators, d, rows = self.natural.exact()
    rows = tuple(tuple(self.scale * x for x in row) for row in rows)
    return breaks, denominators, d, rows

  def __hash__(self):
    return hash(self.knots)

  def __eq__(self, other):
    return isinstance(other, Scaled) and self.knots == other.knots


row = [(0.3, -0.05, 0.2, 0.1, 0.1)]
one, forty = (Scaled(Natural((-2, -1, 0, 1, 2)), s) for s in (1, 40))
certify(one, row)
print("after another family on the same knots:", certify(forty, row))
clear_cache()
_exact.cache_clear()  # clear_cache() leaves the coefficient tables in place
try:
  print("alone:", certify(forty, row))
except Rejected as error:
  print("alone:", error)
