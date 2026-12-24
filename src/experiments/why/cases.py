"""Failing slices with their quotes and their density, next to LSCW's.
python -m experiments.why.cases OUT [KEY]"""

import sys

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

from ..benchmark.diagnose import gj, variance
from .arms import arms, name_of
from .run import _prep, run_fit

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
CASES = (
  ("bare", "LSCW without coupling,\nroughness and shape prior"),
  ("F00000", "Natural spline, GCV,\n16 even knots in $k$"),
  ("pspline-z-asinh", "P-spline, GCV,\n16 knots even in asinh $z$"),
  ("tensor", "Tensor P-spline\n(as fast-vollib)"),
)


def curve(f, i, k):
  W, W1, W2 = variance(f.family, f.rows)(i, k)
  return W, gj(k, W, W1, W2)


def worst(f, t):
  """The slice whose density is the most negative between its quotes."""
  low = []
  for i, T in enumerate(f.times):
    k = t[t["T"] == T].k
    low.append(curve(f, i, np.linspace(k.min(), k.max(), 1500))[1].min())
  return int(np.argmin(low))


def main(out, key="snapshots/spx/SPX_thetadata_20250219T210000Z.parquet"):
  _, prep = _prep(key)
  t = prep.t[prep.train]
  pool = {name_of(s): s for s, _ in arms()}
  ref = run_fit(pool["lscw"], prep)
  plt.rcParams.update(
    {"font.size": 7.5, "axes.edgecolor": SOFT, "axes.labelcolor": INK}
  )
  fig, ax = plt.subplots(2, 4, figsize=(9.6, 4.6), layout="constrained")
  for c, (name, title) in enumerate(CASES):
    f = run_fit(pool.get(name, name), prep)
    i = worst(f, t)
    T = f.times[i]
    j = int(np.abs(ref.times - T).argmin())
    q = t[t["T"] == T]
    a = ref.rows[j, 0]
    lo, hi = q.k.min(), q.k.max()
    k = np.linspace(lo - 0.35 * (hi - lo), hi + 0.6 * (hi - lo), 4000)
    top, low = ax[:, c]
    top.vlines(q.k / a, 100 * q.iv_bid, 100 * q.iv_ask, color=SOFT, lw=0.7)
    for g, n, col, lw in ((ref, j, BLUE, 1.0), (f, i, ORANGE, 1.2)):
      W, d = curve(g, n, k)
      with np.errstate(invalid="ignore"):
        iv = 100 * np.sqrt(np.where(W > 0, W, np.nan) / T)
      top.plot(k / a, iv, color=col, lw=lw)
      low.plot(k / a, np.where(W > 0, d, np.nan), color=col, lw=lw)
    iv = np.r_[q.iv_bid, q.iv_ask]
    iv = 100 * iv[np.isfinite(iv)]
    top.set_ylim(max(0, iv.min() - 6), iv.max() + 12)
    low.set_ylim(-1.5, 2.5)
    low.axhline(0, color=INK, lw=0.6)
    top.set_title(f"{title}\n{365 * T:.0f} days", loc="left", fontsize=7.5)
    low.set_xlabel("$z=k/a$")
    for x in (top, low):
      x.axvspan(lo / a, hi / a, color=GRID, alpha=0.45, lw=0)
      x.set_xlim(k[0] / a, k[-1] / a)
      x.tick_params(colors=SOFT, length=2)
      for s in ("top", "right"):
        x.spines[s].set_visible(False)
  ax[0, 0].set_ylabel("implied volatility (%)")
  ax[1, 0].set_ylabel("density factor $g$")
  ax[1, 0].plot([], [], color=ORANGE, label="the arm")
  ax[1, 0].plot([], [], color=BLUE, label="LSCW as fitted")
  ax[1, 0].legend(frameon=False, loc="lower left", fontsize=7)
  for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=180)


if __name__ == "__main__":
  main(*sys.argv[1:])
