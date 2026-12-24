import os
import sys

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(v, "1")
import numpy as np
import pandas as pd

from experiments.benchmark import splits
from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare, price_of
from smileforge import fit_lscw, insert

ds, step = sys.argv[1], int(sys.argv[2])
rows = []


def lin(s, T, k):
  p = s.times
  i = int(np.searchsorted(p, T))
  u = (T - p[i - 1]) / (p[i] - p[i - 1])
  return np.sqrt(((1 - u) * s._at(i - 1, k) + u * s._at(i, k)) / T)


for key in keys(ds)[::step]:
  mk = load(key)
  g = mk.groups
  for _name, _fold, test in splits.interior_expiries(g, mk.expiries):
    prep = prepare(mk, ~test)
    t = _train(prep)
    s = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], slices=0).surface
    S = {0: s, **{n: insert(s, n).surface for n in (1, 2, 4)}}
    idx = np.flatnonzero(test)
    q = prep.t.iloc[idx]
    B, A = q.bid.to_numpy(), q.ask.to_numpy()
    half = np.maximum((A - B) / 2, q.tick.to_numpy() / 2)
    k = q.k.to_numpy()
    e = q.e.to_numpy()
    for n, su in S.items():
      for lab, f in (
        ("call blend", lambda su, T, x: su.iv(T, x)),
        ("linear w", lin),
      ):
        iv = np.full(len(idx), np.nan)
        for j in np.unique(e):
          m = e == j
          if s.times[0] < prep.T[j] < s.times[-1]:
            iv[m] = f(su, prep.T[j], k[m])
        with np.errstate(all="ignore"):
          P = price_of(prep, idx, np.where(np.isfinite(iv), iv, 0.0))
        P = np.where(np.isfinite(iv), P, np.nan)
        d = np.maximum.reduce([B - P, np.zeros_like(P), P - A]) / half
        ok = np.isfinite(d)
        rows.append(dict(key=key, S=n, lab=lab, n=ok.sum(), sum=d[ok].sum()))
d = pd.DataFrame(rows).groupby(["lab", "S", "key"])[["n", "sum"]].sum()
d["d"] = d["sum"] / d.n
print(ds, d.index.get_level_values("key").nunique(), "snapshots")
print(d.groupby(["lab", "S"]).d.mean().unstack().round(4))
