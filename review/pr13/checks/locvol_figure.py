"""Two exhibits for the review: local vol inside one gap, and held-out error by interpolation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prototypes"))
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from locvol import *
from experiments.benchmark.models import _train

C = ["#2a78d6", "#eb6834", "#1baf7a"]
if len(sys.argv) > 1:
  C = sys.argv[1].split(",")
plt.rcParams.update(
  {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#999",
    "axes.labelcolor": "#333",
    "xtick.color": "#555",
    "ytick.color": "#555",
  }
)
mk = load("snapshots/btc/BTC_ome-cache_20250915T120000Z.parquet")
prep = prepare(mk, np.ones(len(mk.groups), bool))
t = _train(prep)
r = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err])
s, q = r.fitted, r.surface
i = next(j for j in range(len(s.times) - 1) if 0.27 < s.times[j] < 0.30)
a, b = s.times[i], s.times[i + 1]
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
for x, k in zip(ax, (-0.8, 0.6)):
  T = a + (b - a) * np.linspace(0.001, 0.999, 600)
  T = T[[min(abs(v - u) for u in q.times) > 1e-7 for v in T]]
  for f, S, c, l in (
    (blend, s, C[1], "call blend, no inserted slice"),
    (blend, q, C[0], "call blend, 4 inserted slices"),
    (linear, s, C[2], "total variance linear in time"),
  ):
    v = np.array([f(S, u, k) for u in T])
    cut = np.flatnonzero(np.abs(np.diff(v)) > 0.04)
    y = np.insert(v, cut + 1, np.nan)
    X = np.insert(T, cut + 1, np.nan)
    x.plot(365 * X, y, color=c, lw=2, label=l)
  x.set_title(
    f"log-forward strike k = {k:+.1f}", fontsize=9, color="#333", loc="left"
  )
  x.set_xlabel("days to expiry")
  x.grid(axis="y", color="#e6e6e6", lw=0.6)
  x.set_axisbelow(True)
ax[0].set_ylabel("local volatility")
ax[0].set_ylim(0.3, 1.45)
fig.legend(
  *ax[0].get_legend_handles_labels(),
  loc="lower center",
  ncol=3,
  frameon=False,
  fontsize=8.5,
)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("local-vol-gap.pdf")
fig.savefig("local-vol-gap.png", dpi=170)
print("gap", a, b)
