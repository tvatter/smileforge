"""A floating-point filter in front of the exact certificate (Shewchuk-style): accept a cell when every
Bernstein coefficient exceeds a rigorous bound on its rounding error, else fall back to exact integers."""

import os
import time

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
  os.environ.setdefault(v, "1")
from functools import lru_cache
from math import comb

import numpy as np

import smileforge.exact as ex

GAMMA = (
  256 * 2.0**-53
)  # more roundings than any path below, so |error| <= GAMMA * magnitude


def conv(p, q):
  out = np.zeros(
    (
      *np.broadcast_shapes(p.shape[:-1], q.shape[:-1]),
      p.shape[-1] + q.shape[-1] - 1,
    )
  )
  for i in range(p.shape[-1]):
    out[..., i : i + q.shape[-1]] += p[..., i : i + 1] * q
  return out


def pad(p, n):
  return np.concatenate([p, np.zeros((*p.shape[:-1], n - p.shape[-1]))], -1)


@lru_cache(None)
def W(n):
  return np.array(
    [
      [comb(i, j) / comb(n, j) if j <= i else 0.0 for j in range(n + 1)]
      for i in range(n + 1)
    ]
  )


@lru_cache(32)
def mats(fam):
  g, ticks, div, rows = ex._exact(fam)
  C = np.array([[x / div for x in r] for r in rows])
  z = np.array([t / g for t in ticks])
  return C, z


def slices_ok(fam, P):
  """(slices, cells) mask of cells whose f > 0 and Q >= 0 are proven in floating point; wings left to exact."""
  C, z = mats(fam)
  n = len(z) - 1
  a2 = P[:, 0, None, None] ** 2
  b = P[:, 1:]
  h = np.diff(z)[None, :, None]
  l = z[None, :-1]

  def run(sgn):
    A, B, L = (C, b, l) if sgn else (abs(C), abs(b), abs(l))
    s = -1 if sgn else 1
    p = (B @ A.T).reshape(len(P), n, 4).copy()
    p[..., 0] += fam.constant
    d = p[..., 1:] * np.array([1, 2, 3.0])
    dd = d[..., 1:] * np.array([1, 2.0])
    zt = np.stack(np.broadcast_arrays(L, h[..., 0]), -1)  # z = l + h t
    u = 2 * h * p + s * conv(zt, d)
    pp = conv(p, p)
    d2 = conv(d, d)
    q = (
      4 * pad(conv(u, u), 11)
      + s * conv(pad(4 * p, 7) + a2 * pp, d2)
      + 8 * pad(conv(pp, dd), 11)
    )
    return p @ W(3).T, q @ W(10).T

  (f, q), (mf, mq) = run(True), run(False)
  return (f > GAMMA * mf).all(-1) & (q > GAMMA * mq).all(-1)


if __name__ == "__main__":
  from experiments.benchmark.__main__ import keys, load
  from experiments.benchmark.models import _train
  from experiments.benchmark.prep import prepare
  from smileforge import fit_cvi, fit_lscw

  for ds, step in (("btc-test", 30), ("spx-test", 30), ("synthetic", 12)):
    for model in ("lscw", "cvi"):
      cells = ok = 0
      filter_ms = []
      exact_ms = []
      for key in keys(ds)[::step]:
        mk = load(key)
        prep = prepare(mk, np.ones(len(mk.groups), bool))
        t = _train(prep)
        q = (
          fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err])
          if model == "lscw"
          else fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]])
        ).surface
        P = np.array(q.parameters)
        slices_ok(q.family, P)
        t0 = time.perf_counter()
        m = slices_ok(q.family, P)
        filter_ms.append(1e3 * (time.perf_counter() - t0))
        ex._slice.cache_clear()
        t0 = time.perf_counter()
        [ex._slice(q.family, r) for r in q.parameters]
        exact_ms.append(1e3 * (time.perf_counter() - t0))
        cells += m.size
        ok += m.sum()
      print(
        f"{ds:10s} {model}: {100 * ok / cells:.2f}% of {cells} cells proven by the filter in {np.median(filter_ms):.1f} ms; exact cells and wings {np.median(exact_ms):.0f} ms"
      )
