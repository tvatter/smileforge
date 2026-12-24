"""Dupire local volatility along time at fixed k = log(K/F): call blend with and without inserted slices, and
total variance linear in time between the same fitted slices."""

import json

import numpy as np

from experiments.benchmark import black
from experiments.benchmark.__main__ import load
from experiments.benchmark.models import _train
from experiments.benchmark.prep import prepare
from smileforge import fit_lscw


def sl(s, i, k):
  a, *b = s.parameters[i]
  b = np.array(b)
  f, d, dd = s.family.at(np.array([k / a]), second=True)
  return a * a * (s.family.constant + f @ b)[0], a * (d @ b)[0], (dd @ b)[0]


def phi(d):
  return np.exp(-d * d / 2) / np.sqrt(2 * np.pi)


def blend(s, t, k):
  """sigma_loc^2 = 2 dc/dt / (x^2 c_xx); on the blend dc/dt = alpha'(t) (c+ - c)."""
  i = int(np.searchsorted(s.times, t))
  T0, T1 = s.times[i - 1], s.times[i]
  h = 1e-5 * (T1 - T0)
  al = s.weight(t, i)
  da = (s.weight(t + h, i) - s.weight(t - h, i)) / (2 * h)

  def dens(j):
    w, p, q = sl(s, j, k)
    g = (1 - k * p / (2 * w)) ** 2 - p * p / 4 * (1 / w + 0.25) + q / 2
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    return g * phi(d2) / np.sqrt(w)  # x^2 c_xx = x * density of k ;

  x = np.exp(k)
  c0, c1 = [
    black.otm(np.array([k]), np.array([sl(s, j, k)[0]]))[0] for j in (i - 1, i)
  ]
  return np.sqrt(
    2 * da * (c1 - c0) / (x * ((1 - al) * dens(i - 1) + al * dens(i)))
  )


def linear(s, t, k):
  i = int(np.searchsorted(s.times, t))
  T0, T1 = s.times[i - 1], s.times[i]
  u = (t - T0) / (T1 - T0)
  A, B = sl(s, i - 1, k), sl(s, i, k)
  w, p, q = [(1 - u) * a + u * b for a, b in zip(A, B)]
  g = (1 - k * p / (2 * w)) ** 2 - p * p / 4 * (1 / w + 0.25) + q / 2
  return np.sqrt((B[0] - A[0]) / (T1 - T0) / g)


if __name__ == "__main__":
  out = {}
  for name, key, k in (
    ("SPX", "snapshots/spx/SPX_thetadata_20250915T200000Z.parquet", -0.25),
    ("BTC", "snapshots/btc/BTC_ome-cache_20250915T120000Z.parquet", -0.35),
  ):
    mk = load(key)
    prep = prepare(mk, np.ones(len(mk.groups), bool))
    t = _train(prep)
    r = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err])
    s, q = r.fitted, r.surface
    T = []
    for a, b in zip(q.times, q.times[1:]):
      T += list(a + (b - a) * np.linspace(0.02, 0.98, 12))
    T = np.array(T)
    T = T[(0.25 if name == "SPX" else 0.03) < T]
    out[name] = dict(
      k=k,
      T=T.tolist(),
      expiries=list(s.times),
      slices=list(q.times),
      blend0=[blend(s, x, k) for x in T],
      blend4=[blend(q, x, k) for x in T],
      linear=[linear(s, x, k) for x in T],
      linear4=[linear(q, x, k) for x in T],
      iv0=[float(s.iv(x, [k])[0]) for x in T],
      iv4=[float(q.iv(x, [k])[0]) for x in T],
      ivlin=[
        float(
          np.sqrt(
            np.interp(x, s.times, [sl(s, i, k)[0] for i in range(len(s.times))])
            / x
          )
        )
        for x in T
      ],
    )
    o = out[name]
    print(name, "expiries", len(s.times), "from", round(T[0], 3))
    for c in ("blend0", "blend4", "linear", "linear4"):
      v = np.array(o[c])
      print(
        "  %-8s local vol min %.3f median %.3f max %.3f"
        % (c, v.min(), np.median(v), v.max())
      )
  json.dump(out, open("locvol.json", "w"))
