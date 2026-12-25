"""Figure of the method note: certified fits against bid-ask quotes.

    uv run python -m experiments.note_figure [--iv] [OUT]

OUT defaults to docs/figures/note-smiles.pdf. The y-axis is total
variance w = T sigma^2, or implied volatility with --iv. Every fit uses every
two-sided quote (no held-out split), on knots that cover the quoted
moneyness: fit's defaults throughout, the coverage grid included. Panels:
- a synthetic earnings smile: a 3-day expiry whose terminal law is a power-law
  SSVI smile (benchmark.synthetic.ssvi_w) scaled by an equiprobable jump of
  -8% or +8%, quoted with a fixed premium spread and tick (see earnings);
  one slice (its truth sets the axis limits but is not drawn);
- SPX, 15 Sep 2025, ThetaData end of day: the whole surface; a few expiries
  and a subsample of their quotes are drawn;
- BTC, 15 Sep 2025, 12:00 UTC: the whole surface; every expiry is drawn.

The SPX and BTC snapshots must be under $SMILEFORGE_DATA/snapshots.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from smileforge import fit_lscw

from . import DATA, REPO
from .benchmark import black
from .benchmark.prep import build_market, prepare
from .benchmark.synthetic import ssvi_w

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


def earnings_iv(T, k, jump=0.08):
  """Black IV of a power-law SSVI law scaled by a jump of -/+ jump."""
  c = 0.0
  for j in (1 - jump, 1 + jump):
    kk = k - np.log(j)
    c = c + 0.5 * j * black.call(kk, ssvi_w(T, kk))
  otm = c - np.maximum(-np.expm1(k), 0)
  return np.sqrt(black.implied_w(k, otm) / T)


def inside(surface, prep):
  """Whether each quote's fitted IV lies within its bid-ask IVs."""
  t = prep.t
  iv = np.empty(len(t))
  for e in np.unique(t.e):
    m = (t.e == e).to_numpy()
    iv[m] = surface.iv(prep.T[e], t.k.to_numpy()[m])
  return np.asarray((iv >= t.iv_bid) & (iv <= t.iv_ask))


def earnings(days=3, strikes=61, tick=1e-5, spread=0.004, seed=0):
  """A quoted 3-day earnings smile. Premiums are in forward units; the
  half-spread is fixed in premium, `spread` ATM vegas plus half a tick, so
  IV spreads widen in the wings as vega falls; bid and ask round outward to
  the tick. Quotes with a zero bid are drawn but not fitted."""
  T = days / 365
  a = float(earnings_iv(T, np.zeros(1))[0]) * np.sqrt(T)
  k = a * np.linspace(-3.2, 2.4, strikes)
  truth = earnings_iv(T, k)
  price = black.otm(k, T * truth**2)
  half = spread * black.vega(0.0, a * a, T) + tick / 2
  noise = 0.3 * half * np.random.default_rng(seed).normal(size=len(k))
  bid = np.floor((price + noise - half) / tick) * tick
  ask = np.ceil((price + noise + half) / tick) * tick
  two = bid > 0

  def iv(p):
    return np.sqrt(black.implied_w(k[two], p[two]) / T)

  lo = np.full(len(k), np.nan)
  hi = np.sqrt(black.implied_w(k, ask) / T)
  lo[two] = iv(bid)
  mid = iv((bid + ask) / 2)
  err = np.maximum(
    (ask - bid)[two] / 2 / black.vega(k[two], T * mid**2, T), 1e-4
  )
  s = fit_lscw(np.c_[np.full(two.sum(), T), k[two], mid, err]).surface
  grid = np.linspace(k[0], k[-1], 600)
  f = s.iv(T, k[two])
  return dict(
    title=f"Synthetic earnings, {days} days",
    T=T,
    k=k,
    lo=lo,
    hi=hi,
    grid=grid,
    fit=s.iv(T, grid),
    truth=earnings_iv(T, grid),
    quotes=int(two.sum()),
    inside=float(np.mean((f >= lo[two]) & (f <= hi[two]))),
  )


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
  return earnings(), spx, btc


def draw(panels, out, variance=True):
  """Total variance T sigma^2, or implied volatility in percent."""

  def y(T, iv):
    return T * np.asarray(iv) ** 2 if variance else 100 * np.asarray(iv)

  style()
  fig, ax = plt.subplots(
    1, 3, figsize=(6.9, 2.55), gridspec_kw=dict(wspace=0.3)
  )
  for a in ax:
    a.axvline(0, color="#cccccc", lw=0.5, zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(length=2.5, pad=2)
    a.set_xlabel("$k=\\log(K/F)$")
  ax[0].set_ylabel(
    "total variance $w$" if variance else "implied volatility (%)"
  )

  e = panels[0]
  T = e["T"]
  truth = y(T, e["truth"])
  span = truth.max() - truth.min()
  bottom, top = truth.min() - 0.25 * span, truth.max() + 0.25 * span
  # A zero bid has no implied volatility: its bar runs off the axis.
  lo = np.where(np.isfinite(e["lo"]), y(T, e["lo"]), bottom - span)
  ax[0].vlines(e["k"], lo, y(T, e["hi"]), color=QUOTE, lw=0.7)
  ax[0].plot(e["grid"], y(T, e["fit"]), color=FIT, lw=1.0)
  ax[0].set_xlim(e["grid"][0], e["grid"][-1])
  ax[0].set_ylim(bottom, top)
  ax[0].set_title(e["title"], fontsize=8.5, color=TEXT, pad=4)
  ax[0].plot([], [], color=QUOTE, lw=0.7, label="bid-ask")
  ax[0].plot([], [], color=FIT, lw=1.0, label="fit")
  ax[0].legend(frameon=False, fontsize=7, loc="lower center", handlelength=2)

  # One maturity scale for both surfaces, light to dark; the lightest steps
  # of the ramp are too pale on white.
  days = np.array([s["T"] * 365 for p in panels[1:] for s in p["slices"]])
  norm = LogNorm(days.min(), days.max())
  cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.4, 0.95, 256)))

  def color(T):
    return cmap(norm(T * 365))

  for a, p in zip(ax[1:], panels[1:]):
    for s in p["slices"]:
      q = s["q"]
      c = color(s["T"])
      lo, hi = y(s["T"], q.iv_bid), y(s["T"], q.iv_ask)
      a.vlines(q.k, lo, hi, color=c, lw=0.6, zorder=3)
      a.plot(s["k"], y(s["T"], s["fit"]), color=c, lw=0.9)
    a.set_title(p["title"], fontsize=8.5, color=TEXT, pad=4)
  sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
  bar = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.015, aspect=30)
  ticks = [
    d for d in (3, 10, 30, 100, 300, 1000) if days.min() <= d <= days.max()
  ]
  bar.set_ticks(ticks, labels=[str(d) for d in ticks])
  bar.ax.minorticks_off()
  bar.outline.set_linewidth(0.4)
  bar.ax.tick_params(labelsize=7, length=2, pad=1)
  bar.set_label("days to expiry", fontsize=7, color=TEXT, labelpad=2)
  fig.align_xlabels(ax)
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
  print(
    f"{e['title']}: {e['quotes']} two-sided quotes,"
    f" {100 * e['inside']:.0f}% inside the spread"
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
