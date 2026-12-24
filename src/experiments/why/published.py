"""Where fast-vollib's own tensor P-spline, as published by the package,
violates static arbitrage: python -m experiments.why.published KEY ...

Shares of expiries with g < 0 between their own quotes, and beyond them but
inside the pooled strikes (outside of which it declines to answer); shares of
the gaps between expiries where total variance falls, between the expiries
themselves and along 8 maturities inside the gap, within the quotes common to
both and beyond them. g by central differences, as the package is a black
box here."""

import sys

import numpy as np

from ..benchmark.diagnose import gj
from ..benchmark.models import _train
from .run import _prep


def audit(key, inner=8, n=1500, eps=1e-4):
  from fast_vollib.surface import SurfaceObservations, SurfacePoints
  from fast_vollib.surface.fitting import SplineSurfaceCalibrator

  _, prep = _prep(key)
  t = _train(prep, 5)
  T, k = t["T"].to_numpy(), t.k.to_numpy()
  iv = t.mid_iv.to_numpy()
  wt = 1 / (2 * T * iv * t.err.to_numpy()) ** 2
  s = SplineSurfaceCalibrator().fit(
    SurfaceObservations(k=k, T=T, iv=iv, weight=wt / wt.mean())
  )

  def w(tau, x):
    p = s.evaluate(SurfacePoints(k=x, T=np.full(x.shape, tau)))
    return np.where(p.valid, p.iv, np.nan) ** 2 * tau

  times = np.unique(T)
  grid = np.linspace(k.min() + 2 * eps, k.max() - 2 * eps, n)
  by = t.groupby("T").k
  span = list(zip(by.min(), by.max()))
  r = dict(g_in=0, g_out=0, cal_in=0, cal_out=0, gap_in=0, gap_out=0, bad=0)
  W = [w(q, grid) for q in times]
  for i, q in enumerate(times):
    u, d = w(q, grid + eps), w(q, grid - eps)
    g = gj(grid, W[i], (u - d) / (2 * eps), (u - 2 * W[i] + d) / eps**2)
    m = (grid >= span[i][0]) & (grid <= span[i][1])
    r["g_in"] += bool((g[m] < -1e-6).any())
    r["g_out"] += bool((g[~m] < -1e-6).any())
    r["bad"] += bool((~np.isfinite(W[i])).any())
    if i + 1 == len(times):
      continue
    lo = max(span[i][0], span[i + 1][0])
    hi = min(span[i][1], span[i + 1][1])
    m = (grid >= lo) & (grid <= hi)
    fall = W[i + 1] - W[i] < -1e-12
    r["cal_in"] += bool(np.any(fall[m]))
    r["cal_out"] += bool(np.any(fall[~m]))
    path = [w(v, grid) for v in np.linspace(q, times[i + 1], inner + 2)]
    fall = np.any(np.diff(path, axis=0) < -1e-12, axis=0)
    r["gap_in"] += bool(np.any(fall[m]))
    r["gap_out"] += bool(np.any(fall[~m]))
  c = len(times)
  return {
    a: round(v / (c if a in ("g_in", "g_out", "bad") else c - 1), 3)
    for a, v in r.items()
  }


if __name__ == "__main__":
  for q in sys.argv[1:]:
    print(q.split("/")[-1], audit(q), flush=True)
