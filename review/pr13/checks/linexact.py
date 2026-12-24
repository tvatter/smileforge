import os
import sys
import time
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import collections

import numpy as np
from linear_certificate import linear_gap

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_cvi, fit_lscw

ds, step, model = sys.argv[1], int(sys.argv[2]), sys.argv[3]
c = collections.Counter()
ms = []
bad = []
for key in keys(ds)[::step]:
  mk = load(key)
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  t = _train(prep)
  r = (
    fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], slices=0)
    if model == "lscw"
    else fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], slices=0)
  )
  s = r.surface
  t0 = time.perf_counter()
  for i, (a, b) in enumerate(zip(s.parameters, s.parameters[1:])):
    v, w = linear_gap(s.family, a, b)
    c[(v, w if v is not True else "")] += 1
    if v is not True:
      bad.append((key[-24:-8], i, v, w))
  ms.append(1e3 * (time.perf_counter() - t0))
n = sum(c.values())
ok = c[(True, "")]
print(
  f"{ds} {model}: {len(ms)} surfaces, {n} gaps, proven {ok} ({100 * ok / n:.2f}%), median {np.median(ms):.0f} ms per surface; not proven: {bad[:6]}"
)
