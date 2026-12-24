"""Where does the lead on strikes and wings come from: knots, coupling, or loss?"""

import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(v, "1")
import numpy as np
import pandas as pd

from experiments.benchmark import splits
from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare, price_of
from smileforge import Rejected, coverage_grid, fit_cvi, fit_lscw
from smileforge.build import _central
from smileforge.cvi import _knots

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
from cvicoupled import fit_cvi_coupled

ds, step, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]


def lscw(**o):
  return lambda R, C: fit_lscw(R, slices=0, **o)


def cvi_grid(R, C):
  return fit_cvi(C, knots=np.array(coverage_grid(R)), slices=0)


def lscw_cviknots(R, C):
  r = R[np.lexsort((R[:, 1], R[:, 0]))]
  _, i = np.unique(r[:, 0], return_inverse=True)
  z = r[:, 1] / np.sqrt(_central(r[:, 0], r[:, 1], r[:, 0] * r[:, 2] ** 2))[i]
  g = _knots(z, 15)
  j = int(np.flatnonzero(g == 0)[0])
  h = min(-g[j - 1], g[j + 1])
  g[j - 1], g[j + 1] = -h, h
  return fit_lscw(R, grid=g, slices=0)


arms = {
  "LSCW": lscw(),
  "LSCW no coupling": lscw(term_sd=np.inf),
  "LSCW no roughness": lscw(roughness_sd=np.inf),
  "LSCW L2 loss": lscw(huber=1e6),
  "LSCW on CVI knots": lscw_cviknots,
  "CVI": lambda R, C: fit_cvi(C, slices=0),
  "CVI on LSCW grid": cvi_grid,
  "CVI + coupling": lambda R, C: fit_cvi_coupled(C, slices=0),
  "CVI + coupling, LSCW grid": lambda R, C: fit_cvi_coupled(
    C, knots=np.array(coverage_grid(R)), slices=0
  ),
}
rows = []
for key in keys(ds)[::step]:
  mk = load(key)
  g = mk.groups
  for name, fold, test in splits.strike_blocks(g) + splits.wings(g):
    prep = prepare(mk, ~test)
    t = _train(prep)
    R = np.c_[t["T"], t.k, t.mid_iv, t.err]
    C = t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]]
    idx = np.flatnonzero(test)
    q = prep.t.iloc[idx]
    B, A = q.bid.to_numpy(), q.ask.to_numpy()
    half = np.maximum((A - B) / 2, q.tick.to_numpy() / 2)
    k = q.k.to_numpy()
    e = q.e.to_numpy()
    for lab, f in arms.items():
      try:
        s = f(R, C).surface
      except (Rejected, ValueError, FloatingPointError):
        rows.append(
          dict(key=key, split=name, fold=fold, lab=lab, n=0, sum=0.0, fail=1)
        )
        continue
      iv = np.full(len(idx), np.nan)
      for j in np.unique(e):
        m = e == j
        if prep.T[j] in s.times:
          iv[m] = s.iv(prep.T[j], k[m])
      with np.errstate(all="ignore"):
        P = price_of(prep, idx, np.where(np.isfinite(iv), iv, 0.0))
      P = np.where(np.isfinite(iv), P, np.nan)
      d = np.maximum.reduce([B - P, np.zeros_like(P), P - A]) / half
      ok = np.isfinite(d)
      rows.append(
        dict(
          key=key,
          split=name,
          fold=fold,
          lab=lab,
          n=int(ok.sum()),
          sum=float(d[ok].sum()),
          fail=0,
        )
      )
d = pd.DataFrame(rows)
d.to_csv(out, index=False)
x = d.groupby(["split", "lab", "key"])[["n", "sum"]].sum()
x["dist"] = x["sum"] / x.n
y = x.groupby(["split", "lab"]).dist.mean().unstack(0).round(4)
y["fails"] = d.groupby("lab").fail.sum()
print(ds, d.key.nunique(), "snapshots")
print(y)
