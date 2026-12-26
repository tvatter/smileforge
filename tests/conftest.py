"""Fixtures of several test files."""

from itertools import pairwise

import numpy as np
import pytest

from smileforge import fit_lscw


@pytest.fixture(scope="module")
def gaps():
  """Neighboring smiles of a certified fit, with the fitted surface."""
  from experiments.benchmark.prep import build_market, prepare
  from experiments.benchmark.rules import Smile
  from experiments.benchmark.synthetic import market

  mk = build_market(market("skew", "outliers", seed=0)[0])
  t = prepare(mk, np.ones(len(mk.groups), bool)).t.dropna()
  s = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err]).surface
  q = [Smile(s.family, row, time=t) for row, t in zip(s.parameters, s.times)]
  return s, list(pairwise(q))
