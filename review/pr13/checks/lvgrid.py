"""What the violations break: Dupire local variance dw/dT / g on an ordinary grid, surfaces as fitted against repaired."""

import os

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
  os.environ.setdefault(v, "1")
import collections

import numpy as np

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_cvi, fit_lscw


def ev(fam, r, k):
  f, d, dd = fam.at(k / r[0], second=True)
  b = r[1:]
  return r[0] ** 2 * (fam.constant + f @ b), r[0] * (d @ b), dd @ b


for ds, step in (("spx-test", 9), ("btc-test", 8)):
  for model in ("cvi", "lscw"):
    res = collections.defaultdict(list)
    for key in keys(ds)[::step]:
      mk = load(key)
      prep = prepare(mk, np.ones(len(mk.groups), bool))
      t = _train(prep)
      tr = {}
      (
        fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], slices=0, trace=tr)
        if model == "lscw"
        else fit_cvi(
          t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], slices=0, trace=tr
        )
      )
      q = t.groupby("T").k.agg(["min", "max"]).to_numpy()
      fam = tr["family"]
      for lab, R in (("as fitted", tr["fitted"]), ("repaired", tr["repaired"])):
        bad = tot = 0
        lv = []
        for i in range(len(R) - 1):
          k = np.linspace(
            max(q[i, 0], q[i + 1, 0]), min(q[i, 1], q[i + 1, 1]), 101
          )
          a, b = ev(fam, R[i], k), ev(fam, R[i + 1], k)
          W, P, C = [(x + y) / 2 for x, y in zip(a, b)]
          g = (1 - k * P / (2 * W)) ** 2 - P * P / 4 * (1 / W + 0.25) + C / 2
          dw = (b[0] - a[0]) / (tr["times"][i + 1] - tr["times"][i])
          ok = (W > 0) & (g > 0) & (dw > 0)
          bad += (~ok).sum()
          tot += len(k)
          lv.append(np.sqrt(np.where(ok, dw / np.maximum(g, 1e-300), np.nan)))
        res[lab].append((bad, tot, np.nanmax(np.concatenate(lv))))
    for lab, x in res.items():
      x = np.array(x)
      print(
        f"{ds} {model:5s}{lab:10s}: surfaces with an undefined local vol at a node {int((x[:, 0] > 0).sum())}/{len(x)}; nodes {int(x[:, 0].sum())}/{int(x[:, 1].sum())} ({100 * x[:, 0].sum() / x[:, 1].sum():.2f}%)"
      )
