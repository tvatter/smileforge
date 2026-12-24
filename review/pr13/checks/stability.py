"""Refit after moving every mid at random inside its spread: how much do marks move?"""

import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
  os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import numpy as np
from cvicoupled import fit_cvi_coupled

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_cvi, fit_lscw

rng = np.random.default_rng(0)
for ds, ks in (
  ("btc", keys("btc-test")[10::60]),
  ("spx", keys("spx-test")[20::50]),
):
  A = {}
  for key in ks:
    mk = load(key)
    prep = prepare(mk, np.ones(len(mk.groups), bool))
    t = _train(prep)
    R = np.c_[t["T"], t.k, t.mid_iv, t.err]
    ok = t.iv_bid.notna() & t.iv_ask.notna()
    base = fit_lscw(R, slices=0).surface
    T = np.array(base.times)
    atm = np.array([base.atm(i) for i in range(len(T))])
    E = [rng.uniform(-0.5, 0.5, len(t)) for _ in range(12)]
    for lab in ("LSCW", "CVI", "CVI + coupling"):
      V = []
      for e in E:
        m = t.mid_iv.to_numpy() + e * t.err.to_numpy()
        if lab == "LSCW":
          s = fit_lscw(np.c_[t["T"], t.k, m, t.err], slices=0).surface
        else:
          x = np.c_[t["T"], t.k, m, m - t.err, m + t.err]
          x[x[:, 3] <= 0, 3] = np.nan
          s = (fit_cvi if lab == "CVI" else fit_cvi_coupled)(
            x, slices=0
          ).surface
        V.append(
          [
            [
              float(s.iv(T[i], [z * np.sqrt(atm[i])])[0])
              for z in (-3, -2, -1, 0, 1, 2)
            ]
            for i in range(len(T))
          ]
        )
      A.setdefault(lab, []).append(1e4 * np.array(V).std(0))
  print(
    ds,
    len(ks),
    "days; sd of the refitted IV in bp, median over expiries, at z = -3 -2 -1 0 1 2",
  )
  for lab, x in A.items():
    print(
      "  %-15s" % lab,
      np.round(np.median(np.concatenate(x), 0), 1),
      "  90th pct",
      np.round(np.quantile(np.concatenate(x), 0.9, 0), 1),
    )
