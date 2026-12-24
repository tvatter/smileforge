"""The figure of the report: the shapes of every expiry of one SPX day, with
and without what LSCW knows where there are no quotes.
python -m experiments.why.figure OUT [KEY]"""

import sys

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from .arms import arms, name_of  # noqa: E402
from .run import _prep, run_fit  # noqa: E402

# One hue, light to dark: maturity.
BLUE = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0b2f63"]
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"


def main(out, key="snapshots/spx/SPX_thetadata_20250219T210000Z.parquet"):
  _, prep = _prep(key)
  pool = {name_of(s): s for s, _ in arms()}
  t = prep.t[prep.train]
  cmap = LinearSegmentedColormap.from_list("maturity", BLUE)
  plt.rcParams.update(
    {"font.size": 8, "axes.edgecolor": SOFT, "axes.labelcolor": INK}
  )
  fig, ax = plt.subplots(
    1, 2, figsize=(7.2, 2.9), sharey=True, layout="constrained"
  )
  panels = (("bare", "Same spline, no penalty"), ("lscw", "LSCW as fitted"))
  norm = LogNorm(2, 1000)
  for x, (name, title) in zip(ax, panels):
    f = run_fit(pool[name], prep)
    lo, hi = f.family.knots[0], f.family.knots[-1]
    z = np.linspace(lo * 1.0, hi * 1.25, 3000)
    for i, T in enumerate(f.times):
      a = f.rows[i, 0]
      k = t[t["T"] == T].k
      y = f.family.constant + f.family.at(z)[0] @ f.rows[i, 1:]
      q = (z * a >= k.min()) & (z * a <= k.max())
      color = cmap(norm(365 * T))
      x.plot(z[~q & (z > 0)], y[~q & (z > 0)], color="#ec4647", lw=0.5)
      x.plot(z[~q & (z < 0)], y[~q & (z < 0)], color="#ec4647", lw=0.5)
      x.plot(z[q], y[q], color=color, lw=0.8)
    x.axhline(0, color=INK, lw=0.6)
    x.set_title(title, loc="left", fontsize=8.5, color=INK)
    x.set_xlabel(r"normalized moneyness $z=k/a$")
    x.set_xlim(-12, hi * 1.2)
    x.set_ylim(-1.5, 6)
    x.grid(color=GRID, lw=0.4)
    x.set_axisbelow(True)
    x.tick_params(colors=SOFT, length=2)
    for s in ("top", "right"):
      x.spines[s].set_visible(False)
  ax[0].set_ylabel(r"shape $f(z)=w(k)/a^2$")
  bar = fig.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.01, aspect=30
  )
  bar.set_label("days to expiry, within its quotes")
  bar.outline.set_visible(False)
  ax[0].plot([], [], color="#ec4647", lw=1, label="beyond its quotes")
  ax[0].legend(frameon=False, loc="upper right", fontsize=7.5)
  for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=200)


if __name__ == "__main__":
  main(*sys.argv[1:])
