"""Are CVI's slices natural cubic splines, i.e. in LSCW's function space?"""

import numpy as np
from scipy.interpolate import CubicSpline

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_cvi

worst_c = worst_f = 0
for key in [keys("btc-test")[10], keys("spx-test")[30], keys("spx-test")[90]]:
  mk = load(key)
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  t = _train(prep)
  tr = {}
  fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], slices=0, trace=tr)
  fam, rows = tr["family"], tr["fitted"]
  z = np.array(fam.knots)
  f, d, dd = fam.at(z, second=True)
  zz = np.linspace(z[0], z[-1], 4001)
  for r in rows:
    c = dd @ r[1:]
    worst_c = max(worst_c, abs(c[[0, -1]]).max())
    nat = CubicSpline(z, f @ r[1:], bc_type="natural")
    worst_f = max(worst_f, np.max(abs(nat(zz) - fam.at(zz)[0] @ r[1:])))
  print(key[-30:], len(rows), "slices, knots", len(z), "range", z[0], z[-1])
print(
  f"max |f''| at an end knot as fitted {worst_c:.2e}; max |CVI slice - natural spline through its knot values| {worst_f:.2e}"
)
