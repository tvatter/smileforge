"""uv run pytest review/pr13/prototypes"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from float_filter import slices_ok
from linear_certificate import linear_gap
from two_slice import gap_safe

from experiments.demo import synthetic
from smileforge import Natural, Rejected, certify, fit

GRID = Natural((-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4))
# Both slices certify and are in calendar order, yet their average is not free
# of butterfly arbitrage: the density factor is -0.035 near k = -0.25.
PAIR = (
  (0.1255, -0.6891, -0.6447, 1.1494, -0.6156, 1.2127, -0.1188, 0.4229, 0.1353),
  (0.1704, -1.0726, 2.2589, 2.3213, 0.4899, 2.677, 0.4878, 2.9865, 0.3362),
)

# This one fails between 0.11 and 0.53 standard deviations of the money: total
# variance linear in time is not safe there, whatever the rule of thumb says.
NEAR = (
  (0.1545, 0.4036, 0.1702, -0.9673, 0.0365, -0.235, 0.2347, 0.1171, 0.2545),
  (0.6181, -0.631, -0.8532, -0.2001, 0.0354, 0.3164, 0.2256, 0.2416, 0.1529),
)


def density_factor(family, pair, k, u):
  w = d = c = 0.0
  for weight, (a, *b) in zip((1 - u, u), pair):
    f, p, q = family.at(k / a, second=True)
    w = w + weight * a * a * (family.constant + f @ b)
    d, c = d + weight * a * (p @ b), c + weight * (q @ b)
  return (1 - k * d / (2 * w)) ** 2 - d * d / 4 * (1 / w + 0.25) + c / 2


def test_linear_total_variance_is_not_free_of_arbitrage_in_general():
  assert certify(GRID, PAIR)
  k = np.linspace(-0.6, 0.6, 4001)
  assert min(density_factor(GRID, PAIR, k, u).min() for u in (0, 1)) > 0
  assert density_factor(GRID, PAIR, k, 0.35).min() < -0.03
  assert linear_gap(GRID, *PAIR)[0] is False


@pytest.mark.parametrize("kind", ["event", "smooth"])
def test_every_gap_of_a_fit_is_proven(kind):
  _, quotes, _ = synthetic(kind)
  s = fit(quotes, slices=0).surface
  for before, after in zip(s.parameters, s.parameters[1:]):
    assert linear_gap(s.family, before, after) == (True, None)
    assert gap_safe(s.family, before, after) is True


@pytest.mark.parametrize("pair", [PAIR, NEAR])
def test_no_proof_for_a_gap_that_fails(pair):
  assert certify(GRID, pair)
  assert gap_safe(GRID, *pair) is None


def test_failure_near_the_money():
  k = np.linspace(-0.6, 0.6, 24001)
  for u in (0, 1):
    assert density_factor(GRID, NEAR, k, u).min() > 0.003
  g = density_factor(GRID, NEAR, k, 0.16)
  assert g.min() < -0.2
  f = GRID.at(k / NEAR[0][0])[0] @ NEAR[0][1:]
  w0 = NEAR[0][0] ** 2 * (1 + f)
  assert (k[g < -0.1] ** 2 < w0[g < -0.1]).all()


def test_filter_never_accepts_what_the_certificate_refuses():
  rng = np.random.default_rng(0)
  refused = 0
  for _ in range(300):
    row = np.r_[rng.uniform(0.05, 1), rng.normal(0, 0.4, GRID.size)]
    try:
      certify(GRID, [row])
    except Rejected as e:
      if e.check in ("positivity", "butterfly"):
        refused += 1
        assert not slices_ok(GRID, row[None]).all()
  assert refused > 100
