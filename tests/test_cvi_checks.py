"""The knots and the extra quotes of experiments.benchmark.cvi_checks."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import black, splits  # noqa: E402
from experiments.benchmark.cvi_checks import (  # noqa: E402
  Asks,
  asks,
  normalized,
  quantile_knots,
)
from experiments.benchmark.models import CVI  # noqa: E402
from experiments.benchmark.prep import build_market, prepare  # noqa: E402
from experiments.benchmark.synthetic import market  # noqa: E402


def test_quantile_knots():
  z = np.r_[np.random.default_rng(0).normal(-1, 2, 5000), 9.99, -20.01]
  knots = quantile_knots(z)
  assert len(knots) == 20
  assert 0 in knots
  assert (64 * knots == np.round(64 * knots)).all()
  assert knots[0] <= z.min() < z.max() <= knots[-1]
  # Each side of 0 has the same number of quotes in each of its intervals.
  count = np.histogram(z, knots)[0]
  for side in (count[knots[:-1] < 0], count[knots[:-1] >= 0]):
    assert np.ptp(side) < 0.15 * side.mean()


def test_ask_only_quotes_are_held_out_between_held_out_quotes():
  mk = build_market(market("smooth", "base", seed=0)[0])
  g = mk.groups
  # An ask-only quote between any two targets and one beyond each end.
  rows = []
  for e, x in g.groupby("e"):
    s = np.sort(x.strike)
    s = np.r_[0.9 * s[0], np.sqrt(s[1:] * s[:-1]), 1.1 * s[-1]]
    side = np.where(s < x.spot.iloc[0], "P", "C")
    rows.append(pd.DataFrame(dict(e=e, strike=s, side=side, ask=0.05)))
  mk.asks = pd.concat(rows, ignore_index=True)
  for _, _, test in splits.all_splits(g, mk.expiries):
    prep = prepare(mk, ~test)
    want, fitted = [], CVI().quotes(prep)
    for e, x in g.groupby("e"):
      if prep.T[e] in fitted[:, 0]:
        known = prep.train[x.sort_values("strike").index]
        n = np.r_[True, known[1:] | known[:-1], True].sum()
        want += [prep.T[e]] * n
    got = asks(prep)
    np.testing.assert_array_equal(got[:, 0], want)
    e = np.searchsorted(prep.T, got[:, 0])
    price = black.otm(got[:, 1], got[:, 0] * got[:, 4] ** 2)
    otm = (got[:, 1] < 0) == (np.exp(got[:, 1]) * prep.F[e] < g.spot.iloc[0])
    np.testing.assert_allclose((price * prep.scale[e])[otm], 0.05, rtol=1e-9)
    assert np.isnan(got[:, 2:4]).all()
  # The knots are those without them.
  knots = [
    m.fit(prep).status["trace"]["family"].knots
    for m in (CVI(), Asks("CVI+asks"))
  ]
  assert knots[0] == knots[1]
  z = normalized(prep)
  assert knots[0][0] <= z.min() < z.max() <= knots[0][-1]
