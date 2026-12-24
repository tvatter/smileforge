"""(1) an independent high-precision look at certified SPX surfaces; (2) is the filter's error bound valid?"""

import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
  os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import random
from fractions import Fraction as F

import float_filter as fl
import numpy as np

import smileforge.exact as ex
from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_cvi, fit_lscw

random.seed(0)
bad = chk = 0
worst = 0


def exact_eval(fam, row, k):
  g, t, div, m = ex._exact(fam)
  a = F(row[0])
  z = k / a
  b = [F(x) for x in row[1:]]
  kn = [F(x, g) for x in t]
  j = min(max(sum(z >= x for x in kn) - 1, 0), len(kn) - 2)
  inside = kn[0] <= z <= kn[-1]
  zz = min(max(z, kn[0]), kn[-1])
  h = kn[j + 1] - kn[j]
  s = (zz - kn[j]) / h
  c = [
    sum(F(m[4 * j + p][r], div) * b[r] for r in range(len(b)))
    + (fam.constant if p == 0 else 0)
    for p in range(4)
  ]
  f = c[0] + s * (c[1] + s * (c[2] + s * c[3]))
  d = (c[1] + 2 * s * c[2] + 3 * s * s * c[3]) / h
  dd = (2 * c[2] + 6 * s * c[3]) / h**2 if inside else 0
  return a * a * (f + d * (z - zz)), a * d, F(dd)


for key, model in (
  (keys("spx-test")[20], "lscw"),
  (keys("spx-test")[20], "cvi"),
  (keys("btc-test")[40], "lscw"),
  (keys("btc-test")[40], "cvi"),
):
  mk = load(key)
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  t = _train(prep)
  q = (
    fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err])
    if model == "lscw"
    else fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]])
  ).surface
  P = q.parameters
  n = len(P)
  for _ in range(1500):
    i = random.randrange(n - 1)
    k = F(random.uniform(-1, 1) * P[i][0] * random.choice([1, 4, 20, 60]))
    w, p, c = exact_eval(q.family, P[i], k)
    w2, _, _ = exact_eval(q.family, P[i + 1], k)
    chk += 1
    g = (1 - k * p / (2 * w)) ** 2 - p * p / 4 * (1 / w + F(1, 4)) + c / 2
    bad += w <= 0 or g < 0 or w2 < w
  # filter: float Bernstein coefficients of Q against the exact ones
  A = np.array(P)
  C, z = fl.mats(q.family)
  f, qq, mf, mq = None, None, None, None
  src = fl.slices_ok
  # recompute with the module's own code path
  n0 = len(z) - 1
  a2 = A[:, 0, None, None] ** 2
  b = A[:, 1:]
  h = np.diff(z)[None, :, None]
  l = z[None, :-1]

  def run(s0):
    AA, BB, LL = (C, b, l) if s0 else (abs(C), abs(b), abs(l))
    s = -1 if s0 else 1
    p = (BB @ AA.T).reshape(len(A), n0, 4).copy()
    p[..., 0] += q.family.constant
    d = p[..., 1:] * np.array([1, 2, 3.0])
    dd = d[..., 1:] * np.array([1, 2.0])
    zt = np.stack(np.broadcast_arrays(LL, h[..., 0]), -1)
    u = 2 * h * p + s * fl.conv(zt, d)
    pp = fl.conv(p, p)
    d2 = fl.conv(d, d)
    return (
      4 * fl.pad(fl.conv(u, u), 11)
      + s * fl.conv(fl.pad(4 * p, 7) + a2 * pp, d2)
      + 8 * fl.pad(fl.conv(pp, dd), 11)
    ) @ fl.W(10).T

  v, mg = run(True), run(False)
  g_, tk, div, _ = ex._exact(q.family)
  S = ex._weights(10)[0][0]
  for i in range(0, n, 7):
    a, ad, den, pcs, _ = ex._slice(q.family, P[i])
    for j, pc in enumerate(pcs):
      D = tk[j + 1] - tk[j]
      Q = ex._density(pc, tk[j], D, g_, den, a, ad)
      B = [sum(x * y for x, y in zip(Q, wt)) for wt in ex._weights(10)]
      sc = F(D * D * den**4 * ad * ad) * ex._weights(10)[0][0]
      hh = (
        F(D, g_) ** 2
      )  # exact Q/h^2 scale: coefficients of Q = B/sc, filter works with Q h^2
      for m in range(11):
        worst = max(
          worst,
          abs(float(F(v[i, j, m]) - F(B[m]) / sc * hh))
          / (mg[i, j, m] * 2**-53),
        )
print(
  "certified surfaces, exact rational evaluation at",
  chk,
  "random points: violations",
  bad,
)
print(
  f"largest float error of a Bernstein coefficient: {worst:.1f} units of 2^-53 x magnitude (the filter allows 256)"
)
