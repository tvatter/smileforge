"""Held-out expiries: what does the insertion add to the interpolations a desk already uses?
Same fits (repaired slices at the training expiries), same quotes, same score as the note."""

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
from smileforge import Rejected, fit_cvi, fit_lscw, insert
from smileforge.exact import clear_cache

ds, step, model, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
rows = []
for key in keys(ds)[::step]:
  mk = load(key)
  g = mk.groups
  for _name, fold, test in splits.interior_expiries(g, mk.expiries):
    prep = prepare(mk, ~test)
    t = _train(prep)
    try:
      if model == "lscw":
        r = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], slices=0)
      else:
        r = fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], slices=0)
    except Rejected as e:
      print("rejected", key, fold, e.check)
      continue
    s = r.surface
    fam = s.family
    P = np.array(s.parameters)
    p = np.array(s.times)
    surf = {0: s}
    for S in (1, 2, 4, 8):
      clear_cache()
      surf[S] = insert(s, S, fixed_level=(model != "lscw")).surface
    idx = np.flatnonzero(test)
    q = prep.t.iloc[idx]
    B, A = q.bid.to_numpy(), q.ask.to_numpy()
    half = np.maximum((A - B) / 2, q.tick.to_numpy() / 2)
    k = q.k.to_numpy()
    e = q.e.to_numpy()
    pred = {}
    for lab in [
      "S0",
      "S1",
      "S2",
      "S4",
      "S8",
      "lin_w_k",
      "lin_w_z",
      "lin_shape",
    ]:
      pred[lab] = np.full(len(idx), np.nan)
    for j in np.unique(e):
      m = e == j
      T = prep.T[j]
      if not p[0] < T < p[-1]:
        continue
      i = int(np.searchsorted(p, T))
      u = (T - p[i - 1]) / (p[i] - p[i - 1])
      kk = k[m]
      for S, su in surf.items():
        pred[f"S{S}"][m] = su.iv(T, kk)
      w0, w1 = s._at(i - 1, kk), s._at(i, kk)
      pred["lin_w_k"][m] = np.sqrt(
        ((1 - u) * w0 + u * w1) / T
      )  # total variance linear in T at fixed k
      th0, th1 = s.atm(i - 1), s.atm(i)
      th = (1 - u) * th0 + u * th1
      z = kk / np.sqrt(th)  # normalized moneyness k/sqrt(ATM w)
      v0 = s._at(i - 1, z * np.sqrt(th0)) / th0
      v1 = s._at(i, z * np.sqrt(th1)) / th1
      pred["lin_shape"][m] = np.sqrt(
        th * ((1 - u) * v0 + u * v1) / T
      )  # ATM w linear, smile shape linear in T at fixed z
      pred["lin_w_z"][m] = np.sqrt(
        ((1 - u) * v0 * th0 + u * v1 * th1) / T
      )  # total variance linear at fixed z
    for lab, iv in pred.items():
      with np.errstate(all="ignore"):
        Pp = price_of(prep, idx, np.where(np.isfinite(iv), iv, 0.0))
      Pp = np.where(np.isfinite(iv), Pp, np.nan)
      d = np.maximum.reduce([B - Pp, np.zeros_like(Pp), Pp - A]) / half
      ok = np.isfinite(d)
      if ok.any():
        rows.append(
          dict(
            key=key,
            fold=fold,
            lab=lab,
            n=int(ok.sum()),
            sum=float(d[ok].sum()),
            inside=int(((Pp >= B) & (Pp <= A))[ok].sum()),
          )
        )
d = pd.DataFrame(rows)
d.to_csv(out, index=False)
x = d.groupby(["lab", "key"])[["n", "sum", "inside"]].sum()
x["dist"] = x["sum"] / x.n
x["in"] = x.inside / x.n
print(ds, model, "snapshots", d.key.nunique())
print(x.groupby("lab")[["dist", "in"]].mean().round(4))
