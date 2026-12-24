"""Vectorized float evaluation of the (4,10) tensor Bernstein coefficients of every gap: cost and pass share.
Not rigorous (breakpoints are rounded); it says what a filter in front of linear_certificate.py would cost."""

import os
import sys
import time
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
  os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import numpy as np
from float_filter import W, conv, mats, pad


def gaps_ok(fam, P):
  C, z = mats(fam)
  n = len(z) - 1
  h = np.diff(z)
  a = P[:, 0]
  m = len(P)
  p = (P[:, 1:] @ C.T).reshape(m, n, 4).copy()
  p[..., 0] += fam.constant
  # pieces 0..n+1 with affine wings, each with its base and width
  pw = np.zeros((m, n + 2, 4))
  pw[:, 1:-1] = p
  pw[:, 0, :2] = p[:, 0, :2]
  pw[:, -1, 0] = p[:, -1].sum(-1)
  pw[:, -1, 1] = p[:, -1] @ np.array([0, 1, 2, 3.0])
  base = np.r_[z[0], z]
  wid = np.r_[h[0], h, h[-1]]
  k = np.sort(np.concatenate([a[:-1, None] * z, a[1:, None] * z], 1), 1)
  l, r = k[:, :-1], k[:, 1:]
  mid = (l + r) / 2

  def local(i0):
    ai = a[i0, None]
    j = np.stack([np.searchsorted(z, x, side="right") for x in mid / ai])
    c = np.take_along_axis(pw[i0], j[..., None], 1)
    x = (l / ai - base[j]) / wid[j]
    d = (r - l) / (ai * wid[j])
    c0, c1, c2, c3 = np.moveaxis(c, -1, 0)
    return ai[..., None] ** 2 * np.stack(
      [
        ((c3 * x + c2) * x + c1) * x + c0,
        ((3 * c3 * x + 2 * c2) * x + c1) * d,
        (3 * c3 * x + c2) * d * d,
        c3 * d**3,
      ],
      -1,
    )

  A, B = local(np.arange(m - 1)), local(np.arange(1, m))
  D = np.array([1, 2, 3.0])
  E = np.array([1, 2.0])
  d = (r - l)[..., None]
  w = [A, B - A]
  w1 = [x[..., 1:] * D for x in w]
  w2 = [x[..., 1:] * E for x in w1]
  kt = np.stack([l, r - l], -1)
  H = [2 * d * x - conv(kt, y) for x, y in zip(w, w1)]

  def mu(p, q, deg):
    out = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
      for j, y in enumerate(q):
        out[i + j] = out[i + j] + conv(x, y)
    return [pad(x, deg + 1) for x in out]

  HH, WW, SS = mu(H, H, 10), mu(w, w, 6), mu(w1, w1, 4)
  lin = [4 * pad(x, 7) for x in w] + [0]
  V = [x + y for x, y in zip(lin, WW)]
  Q = [
    4 * x - y + 8 * v
    for x, y, v in zip([*HH, 0, 0], mu(V, SS, 10), [*mu(WW, w2, 10), 0])
  ]
  Q = np.stack(Q, -2) @ W(10).T  # (gaps, cells, u-power, t-coefficient)
  b = np.einsum("ij,gcjt->gcit", W(4), Q)
  s = abs(b).max((-1, -2))
  ok = (b > -1e-12 * s[..., None, None]).all((-1, -2)) | (d[..., 0] <= 0)
  return ok


if __name__ == "__main__":
  from experiments.benchmark.__main__ import keys, load
  from experiments.benchmark.models import _train
  from experiments.benchmark.prep import prepare
  from smileforge import fit_cvi, fit_lscw

  for ds, step in (("btc-test", 30), ("spx-test", 30)):
    for model in ("lscw", "cvi"):
      T = []
      o = c = 0
      for key in keys(ds)[::step]:
        mk = load(key)
        prep = prepare(mk, np.ones(len(mk.groups), bool))
        t = _train(prep)
        q = (
          fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], slices=0)
          if model == "lscw"
          else fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], slices=0)
        ).surface
        P = np.array(q.parameters)
        gaps_ok(q.family, P)
        t0 = time.perf_counter()
        m = gaps_ok(q.family, P)
        T.append(1e3 * (time.perf_counter() - t0))
        o += m.sum()
        c += m.size
      print(
        ds,
        model,
        f"cells with nonnegative tensor coefficients without subdivision {100 * o / c:.2f}% of {c}; {np.median(T):.1f} ms per surface",
      )
