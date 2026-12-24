"""How far are the gaps from failing? The theorem of proposal.tex: total variance linear in time is free of
butterfly arbitrage if beta <= (sqrt(r g0) + sqrt(g1))^2 at every strike, where beta and r = w1 / w0 depend on
the two slices only. Evaluated on a dense grid of strikes (floating point, not a proof), gap by gap."""

import os
import sys
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import numpy as np
from linear_certificate import linear_gap
from test_prototypes import GRID, PAIR

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_cvi, fit_lscw


def parts(family, row, k):
  a, b = row[0], np.array(row[1:])
  f, p, q = family.at(k / a, second=True)
  w, d, c = a * a * (family.constant + f @ b), a * (p @ b), q @ b
  h = 1 - k * d / (2 * w)
  return w, d, h, h * h - d * d / 4 * (1 / w + 0.25) + c / 2


def strikes(family, r0, r1):
  z = np.array(family.knots)
  ends = np.sort(np.r_[r0[0] * z, r1[0] * z])
  inner = np.unique(
    np.concatenate(
      [np.linspace(l, r, 60) for l, r in zip(ends, ends[1:]) if r > l]
    )
  )
  far = np.geomspace(1, 1e3, 60)
  return np.r_[ends[0] * far[::-1], inner, ends[-1] * far]


def ratio(family, r0, r1):
  """max over k of beta / (sqrt(r g0) + sqrt(g1))^2, and of beta / (r g0 + g1), a stronger condition but a
  polynomial one: below 1, the gap is safe. Here r = w1 / w0."""
  k = strikes(family, r0, r1)
  w0, _, h0, g0 = parts(family, r0, k)
  w1, _, h1, g1 = parts(family, r1, k)
  return ratios(w1 / w0, h0, h1, g0, g1)


def ratios(r, h0, h1, g0, g1):
  beta = (r - 1) * np.maximum(h0**2 - h1**2, 0) + r * (h0 - h1) ** 2
  a, b = r * np.maximum(g0, 0), np.maximum(g1, 0)
  return [
    np.max(beta / np.maximum(x, 1e-300))
    for x in ((np.sqrt(a) + np.sqrt(b)) ** 2, a + b)
  ]


if __name__ == "__main__":
  print("counterexample:", np.round(ratio(GRID, *PAIR), 2))
  for ds, step in (("btc-test", 4), ("spx-test", 9), ("synthetic", 1)):
    for model in ("lscw", "cvi"):
      out, left = [], []
      for key in keys(ds)[::step]:
        mk = load(key)
        t = _train(prepare(mk, np.ones(len(mk.groups), bool)))
        s = (
          fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], slices=0)
          if model == "lscw"
          else fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], slices=0)
        ).surface
        P = s.parameters
        for a, b in zip(P, P[1:]):
          out.append(ratio(s.family, a, b))
          if out[-1][0] >= 1:
            left.append(linear_gap(s.family, a, b)[0])
      out, plain = np.array(out).T
      print(
        f"{ds} {model}: {(out < 1).sum()} of {len(out)} gaps safe,",
        f"{(plain < 1).sum()} by the polynomial condition;",
        f"exact test of the others: {left};",
        "ratio, median, 90%, 99%, max:",
        np.round(np.quantile(out, [0.5, 0.9, 0.99, 1]), 3),
      )
