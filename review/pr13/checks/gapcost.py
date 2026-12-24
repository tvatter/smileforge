"""What each way to fill the gaps costs after the same fit, repair and certificate of the fitted slices, on one
core: the note's inserted slices, and total variance linear in time with S inserted slices, proven by
certify_gaps of pull request 12 or by the filter of prototypes/gap_filter.py. LSCW only: certify_gaps knows no
other family. Usage: gapcost.py CHECKOUT_OF_PR_12."""

import importlib.util
import os
import sys
import time
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import numpy as np
from gap_filter import cells_ok

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_lscw, insert
from smileforge.exact import clear_cache

spec = importlib.util.spec_from_file_location(
  "exact12", Path(sys.argv[1]) / "src/smileforge/exact.py"
)
exact12 = importlib.util.module_from_spec(spec)
sys.modules["exact12"] = exact12
spec.loader.exec_module(exact12)


def ms(f, before=lambda: None, repeat=3):
  out = []
  for _ in range(repeat):
    before()
    t0 = time.perf_counter()
    r = f()
    out.append(1e3 * (time.perf_counter() - t0))
  return r, min(out)


for ds, step in (("btc-test", 23), ("spx-test", 25)):
  rows = {}
  cells = {}
  for key in keys(ds)[::step]:
    mk = load(key)
    t = _train(prepare(mk, np.ones(len(mk.groups), bool)))
    q = np.c_[t["T"], t.k, t.mid_iv, t.err]
    s, base = ms(lambda: fit_lscw(q, slices=0).surface, clear_cache)
    rows.setdefault("fit, repair, certify the fitted slices", []).append(base)
    for S in (0, 1, 4):
      # The proofs of the fitted slices stay cached, as inside a fit.
      def fresh():
        clear_cache()
        type(s)(s.times, s.parameters, s.family)

      su, t_insert = (
        (s, 0.0) if not S else ms(lambda: insert(s, S).surface, fresh)
      )
      if S == 4:
        rows.setdefault("+ 4 slices, blend (the note)", []).append(t_insert)
      r, t_gaps = ms(
        lambda: exact12.certify_gaps(su.family.knots, su.parameters),
        lambda: exact12.clear_cache(),
      )
      assert all(x is None for x in r)
      rows.setdefault(f"+ {S} slices, linear, exact", []).append(
        t_insert + t_gaps
      )
      P = np.array(su.parameters)
      m, t_filter = ms(lambda: cells_ok(su.family, P))
      c = cells.setdefault(S, [0, 0])
      c[0] += int(m.sum())
      c[1] += m.size
      rows.setdefault(f"+ {S} slices, linear, filter only", []).append(
        t_insert + t_filter
      )
  print(ds, len(next(iter(rows.values()))), "surfaces, median ms")
  for lab, x in rows.items():
    print(f"  {lab:42s} {np.median(x):7.1f}")
  for S, (ok, n) in cells.items():
    print(f"  S={S}: cells proven by the filter {100 * ok / n:.2f}% of {n}")
