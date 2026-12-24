"""prototypes/two_slice.py on every gap between fitted slices: 46 BTC days, 14 SPX days, 60 synthetic markets."""

import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import numpy as np
from two_slice import gap_safe

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_cvi, fit_lscw

for ds, step in (("btc-test", 4), ("spx-test", 9), ("synthetic", 1)):
  for model in ("lscw", "cvi"):
    proven = total = 0
    for key in keys(ds)[::step]:
      mk = load(key)
      t = _train(prepare(mk, np.ones(len(mk.groups), bool)))
      s = (
        fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], slices=0)
        if model == "lscw"
        else fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], slices=0)
      ).surface
      out = [
        gap_safe(s.family, a, b) for a, b in zip(s.parameters, s.parameters[1:])
      ]
      proven += sum(x is True for x in out)
      total += len(out)
    print(ds, model, f"{proven} of {total} gaps proven", flush=True)
