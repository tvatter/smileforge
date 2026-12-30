"""Figure of the method note: certified fits, and a density between expiries.

    uv run python -m experiments.note_figure [--iv] [OUT]

OUT defaults to docs/figures/note-smiles.pdf. The y-axis of a smile is total
variance w = T sigma^2, or implied volatility with --iv. Panels:
- the smiles of a stock at two expiries, 21 and 42 days away: a company
  reports before the first one and a court rules between the two (REPORT,
  RULING), on top of lognormal returns. LSCW fits them where the option out
  of the money is worth more than 2e-4 of the forward, on knots 0.25 apart,
  without coupling or smoothing;
- the density halfway between these two slices, under total variance linear in
  time at equal strike (the usual rule) and along rays;
- SPX, 15 Sep 2025, ThetaData end of day: the whole surface; a few expiries
  and a subsample of their quotes are drawn;
- BTC, 15 Sep 2025, 12:00 UTC: the whole surface; every expiry is drawn.
The fits to SPX and BTC use every two-sided quote (no held-out split) and
fit_lscw's defaults throughout, the coverage grid included.

The SPX and BTC snapshots must be under $SMILEFORGE_DATA/snapshots.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from smileforge import fit_lscw

from . import DATA, REPO
from .benchmark import black
from .benchmark.prep import build_market, prepare
from .benchmark.stages import Slices

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm

FIT, TRUTH, QUOTE, TEXT, AXIS = (
  "#257de0",
  "#f47230",
  "#8c8c8c",
  "#191919",
  "#666666",
)


def style():
  """The look of the figures: Computer Modern, as in the text (cmr10 ships
  with matplotlib), and thin gray axes."""
  plt.rcParams.update(
    {
      "font.family": "serif",
      "font.serif": ["cmr10"],
      "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True,
      "font.size": 8,
      "axes.edgecolor": AXIS,
      "axes.linewidth": 0.6,
      "axes.labelcolor": TEXT,
      "xtick.color": AXIS,
      "ytick.color": AXIS,
      "xtick.major.width": 0.6,
      "ytick.major.width": 0.6,
    }
  )


# The moves of the two events, (probability, factor), with mean one.
REPORT = ((1 / 4, 0.8), (3 / 4, 16 / 15))
RULING = ((3 / 5, 0.88), (2 / 5, 1.18))


def event_w(k, v, moves):
  """Total variance of a price with these moves on top of lognormal returns
  of total volatility v."""
  c = sum(p * m * black.call(k - np.log(m), v * v) for p, m in moves)
  return black.implied_w(k, c - np.maximum(-np.expm1(k), 0))


def rays_w(s, k):
  """Total variance halfway between the two slices of s, averaged along rays.
  To be replaced by s.iv once Surface has this rule. Splines on fine grids of
  log-strikes g and of rays y, wide enough for the figure."""
  g = np.linspace(-10, 10, 200001)
  w = [t * s.iv(t, g) ** 2 for t in s.times]
  y = np.linspace(-9, 9, 180001)
  w = sum(CubicSpline(g / np.sqrt(v), v)(y) for v in w) / 2
  return CubicSpline(y * np.sqrt(w), w)(k)


def density(k, w):
  """The density of k, the slope of the distribution function 1 + dc/dx, at
  k[1:-1]."""
  slope = np.diff(black.call(k, w)) / np.diff(np.exp(k))
  return np.diff(slope) / np.diff((k[1:] + k[:-1]) / 2)


def events(days=(21, 42), vols=(0.02, 0.03), strikes=81):
  """Two certified slices around two events, and the density halfway."""
  both = [(p * q, m * n) for p, m in REPORT for q, n in RULING]
  T, truth, rows = np.array(days) / 365, [], []
  for t, v, moves in zip(T, vols, (REPORT, both)):
    a = np.sqrt(event_w(np.zeros(1), v, moves)[0])
    k = np.linspace(-4 * a, 3 * a, strikes)
    w = event_w(k, v, moves)
    k = k[black.otm(k, w) > 2e-4]
    iv = np.sqrt(event_w(k, v, moves) / t)
    truth.append((k, iv))
    rows.append(np.c_[np.full(len(k), t), k, iv, 0.003 * iv])
  s = fit_lscw(
    np.concatenate(rows),
    grid=np.arange(-4, 3.01, 0.25),
    term_sd=np.inf,
    roughness_sd=np.inf,
  ).surface
  k = np.linspace(-0.45, 0.4, 3401)
  t = T.mean()
  usual = t * Slices(np.array(s.times), s.parameters, s.family).iv(t, k) ** 2
  return dict(
    surface=s,
    T=T,
    truth=truth,
    k=k[1:-1],
    usual=density(k, usual),
    rays=density(k, rays_w(s, k)),
  )


def inside(surface, prep):
  """Whether each quote's fitted IV lies within its bid-ask IVs."""
  t = prep.t
  iv = np.empty(len(t))
  for e in np.unique(t.e):
    m = (t.e == e).to_numpy()
    iv[m] = surface.iv(prep.T[e], t.k.to_numpy()[m])
  return np.asarray((iv >= t.iv_bid) & (iv <= t.iv_ask))


def surface(path, days=None, per_slice=40, xlim=None):
  """Fit a whole snapshot; draw the expiries nearest to `days` (all if None),
  each with at most `per_slice` quotes evenly spread in k."""
  m = build_market(pd.read_parquet(DATA / path))
  prep = prepare(m, np.ones(len(m.groups), bool))
  t = prep.t
  s = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err]).surface
  shown = range(len(prep.T))
  if days is not None:
    shown = sorted({int(np.argmin(abs(prep.T * 365 - d))) for d in days})
  slices = []
  for e in shown:
    q = t[t.e == e].sort_values("k")
    if xlim is not None:
      q = q[(q.k >= xlim[0]) & (q.k <= xlim[1])]
    if len(q) > per_slice:
      q = q.iloc[np.unique(np.linspace(0, len(q) - 1, per_slice).astype(int))]
    lo, hi = q.k.min(), q.k.max()
    k = np.linspace(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo), 400)
    slices.append(
      dict(T=prep.T[e], q=q, k=k, fit=s.iv(prep.T[e], k)),
    )
  ins = inside(s, prep)
  return dict(
    surface=s,
    slices=slices,
    inside=float(ins.mean()),
    outside=int((~ins).sum()),
    expiries=len(prep.T),
    quotes=len(t),
    z=(s.family.knots[0], s.family.knots[-1]),
  )


def build():
  spx = surface(
    "snapshots/spx/SPX_thetadata_20250915T200000Z.parquet",
    days=(3, 10, 30, 90, 180, 365, 730),
    xlim=(-0.6, 0.25),
  )
  spx["title"] = "SPX, 15 Sep 2025"
  btc = surface("snapshots/btc/BTC_ome-cache_20250915T120000Z.parquet")
  btc["title"] = "BTC, 15 Sep 2025"
  return events(), spx, btc


def draw(panels, out, variance=True):
  """Total variance T sigma^2, or implied volatility in percent."""

  def y(T, iv):
    return T * np.asarray(iv) ** 2 if variance else 100 * np.asarray(iv)

  style()
  fig, axes = plt.subplots(
    2, 2, figsize=(7.7, 3.9), gridspec_kw=dict(wspace=0.17, hspace=0.45)
  )
  ax = axes.ravel()
  names = [p["title"] for p in panels[1:]]
  titles = ["Two events", "Density halfway", *names]
  for a, title in zip(ax, titles):
    a.axvline(0, color="#cccccc", lw=0.5, zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(length=2.5, pad=2)
    a.set_xlabel("$k=\\log(K/F)$", labelpad=2)
    a.set_title(title, fontsize=8.5, color=TEXT, pad=4)
    a.set_ylabel("total variance $w$" if variance else "implied volatility (%)")

  # One maturity scale for all smiles, light to dark; the lightest steps of
  # the ramp are too pale on white.
  days = np.array([s["T"] * 365 for p in panels[1:] for s in p["slices"]])
  norm = LogNorm(days.min(), days.max())
  cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.4, 0.95, 256)))

  def color(T):
    return cmap(norm(T * 365))

  e = panels[0]
  k = e["k"]
  for a in ax[:2]:
    a.set_xlim(k[0], k[-1])
  a = ax[0]
  for t, (at, iv) in zip(e["T"], e["truth"]):
    grid = np.linspace(at[0], at[-1], 600)
    a.plot(grid, y(t, e["surface"].iv(t, grid)), color=color(t), lw=1.1)
    a.plot(at, y(t, iv), ".", color=TEXT, ms=2.6, mew=0, zorder=3)
    a.annotate(
      f"{365 * t:.0f} days",
      (at[-1], y(t, iv[-1])),
      xytext=(3, 3),
      textcoords="offset points",
      fontsize=7,
      color=TEXT,
    )

  a = ax[1]
  a.axhline(0, color="#cccccc", lw=0.5, zorder=0)
  a.plot(k, e["usual"], color=TRUTH, lw=1.0, label="at equal strike")
  a.plot(k, e["rays"], color=FIT, lw=1.0, label="along rays")
  a.fill_between(k, np.minimum(e["usual"], 0), color=TRUTH, lw=0, alpha=0.5)
  a.set_ylabel("density of $k$")
  a.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.5)

  for a, p in zip(ax[2:], panels[1:]):
    for s in p["slices"]:
      q = s["q"]
      c = color(s["T"])
      lo, hi = y(s["T"], q.iv_bid), y(s["T"], q.iv_ask)
      a.vlines(q.k, lo, hi, color=c, lw=0.6, zorder=3)
      a.plot(s["k"], y(s["T"], s["fit"]), color=c, lw=0.9)
  sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
  bar = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.015, aspect=40)
  ticks = [
    d for d in (3, 10, 30, 100, 300, 1000) if days.min() <= d <= days.max()
  ]
  bar.set_ticks(ticks, labels=[str(d) for d in ticks])
  bar.ax.minorticks_off()
  bar.outline.set_linewidth(0.4)
  bar.ax.tick_params(labelsize=7, length=2, pad=1)
  bar.set_label("days to expiry", fontsize=7, color=TEXT, labelpad=2)
  fig.align_labels(ax)
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def parameters(s, days=30):
  """The slice of the surface s nearest to `days`, in words."""
  i = int(np.argmin(np.abs(365 * np.array(s.times) - days)))
  T, (a, *shape) = s.times[i], s.parameters[i]
  f = T * s.iv(T, -a / 2) ** 2 / a**2
  names = zip(s.family.names()[1:], shape)
  return (
    f"slice at {365 * T:.0f} days: ATM volatility {100 * a / np.sqrt(T):.1f}%,"
    f" f(-1/2) {f:.2f}, " + ", ".join(f"{n} {v:.2f}" for n, v in names)
  )


def main(argv=None):
  argv = sys.argv[1:] if argv is None else argv
  variance = "--iv" not in argv
  argv = [a for a in argv if a != "--iv"]
  out = Path(argv[0]) if argv else REPO / "docs/figures/note-smiles.pdf"
  panels = build()
  e, spx, btc = panels
  error = max(
    abs(e["surface"].iv(t, k) - iv).max()
    for t, (k, iv) in zip(e["T"], e["truth"])
  )
  print(f"Two events: the fits are within {100 * error:.2f} vol points")
  k = e["k"]
  for rule in ("usual", "rays"):
    low = np.minimum(e[rule], 0)
    print(
      f"Halfway, {rule}: probability {100 * low.sum() * (k[1] - k[0]):.2f}% at"
      f" the negative densities, K/F in {np.exp(k[low < 0][[0, -1]]).round(3)}"
      if low.any()
      else f"Halfway, {rule}: no negative density"
    )
  for p in (spx, btc):
    print(
      f"{p['title']}: {p['expiries']} expiries, {p['quotes']} quotes,"
      f" {100 * p['inside']:.0f}% inside the spread ({p['outside']} outside);"
      f" grid z from {p['z'][0]:g} to {p['z'][1]:g}"
    )
  print(f"{spx['title']}, {parameters(spx['surface'])}")
  draw(panels, out, variance)
  print(out)


if __name__ == "__main__":
  main()
