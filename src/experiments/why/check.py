"""Checks of the engine against smileforge: python -m experiments.why.check"""

import sys

import numpy as np

from smileforge import fit_lscw

from ..benchmark.__main__ import load
from ..benchmark.prep import prepare
from .engine import Spec, _lscw_map, _values_map, fit, mend, release


def train(prep, least=1):
  from ..benchmark.models import _train

  t = _train(prep, least)
  return np.c_[t["T"], t.k, t.mid_iv, t.err]


def main(keys):
  for key in keys:
    mk = load(key)
    prep = prepare(mk, np.ones(len(mk.groups), bool))
    rows = train(prep)
    tr = {}
    fit_lscw(rows, trace=tr)
    f = fit(Spec(steps=6, min_quotes=1), rows)
    y = mend(f)[1]
    y[:, 0] = np.exp(y[:, 0])
    print(key[-24:], "fit", np.abs(f.rows - tr["fitted"]).max(), end=" ")
    print("repair", np.abs(y - tr["repaired"]).max(), tr["repairs"])
    # The same penalties in another basis: LSCW's quadratic forms carried
    # to B = G b with a random G give the same fit, by construction of the
    # normal equations; here the fit solves them from the transformed rows.
    g = fit(Spec(steps=200, min_quotes=1), rows)
    h = fit(Spec(steps=200, min_quotes=1, damp_shape=1e9), rows)
    print("  converged", g.info["steps"], g.info["converged"], end=" ")
    print("to six steps", np.abs(g.x - f.x).max(), end=" ")
    print("undamped", h.info["steps"], np.abs(g.x - h.x).max())
    s = release(g, rows)
    z = np.linspace(-40, 10, 201)
    v0 = 1 + g.x[:, 1:] @ g.family.at(z)[0].T
    v1 = s.x[:, 1:] @ s.family.at(z)[0].T
    print("  released", np.abs(v0 - v1).max(), end=" ")
    print("maps", np.abs(_lscw_map(g.family) - np.eye(g.family.size)).max())
    print("  values", _values_map(g.family).shape)


if __name__ == "__main__":
  main(
    sys.argv[1:]
    or [
      "syn/event/outliers/0",
      "snapshots/btc/BTC_ome-cache_20250212T120000Z.parquet",
      "snapshots/spx/SPX_thetadata_20250218T210000Z.parquet",
    ]
  )
