"""Figure of the method note: certified fits against bid-ask quotes.

    uv run python -m experiments.note_figure [OUT]

OUT defaults to docs/figures/note-smiles.pdf. Every fit uses every
two-sided quote (no held-out split), on knots that cover the quoted
moneyness. Panels:
- a synthetic earnings smile: a 3-day expiry whose terminal law is a power-law
  SSVI smile (benchmark.synthetic.ssvi_w) scaled by an equiprobable jump of
  -8% or +8%, quoted on 46 strikes with the benchmark's spread and noise
  rules; one slice, grid DENSE, against the known truth;
- SPX, 19:30 UTC snapshot of 21 Dec 2026: the whole surface, grid PUTS with
  term smoothing; a few expiries and a subsample of their quotes are drawn;
- BTC, 15 Sep 2025, 12:00 UTC: the whole surface, grid WING with term
  smoothing; every expiry is drawn.

The SPX and BTC snapshots must be under $VOLFIT_DATA/snapshots.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from volfit import fit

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

# Knots in ATM standard deviations, chosen to cover the quoted moneyness:
# dense near the money for the earnings smile, symmetric and wide for BTC,
# and reaching the far puts of short SPX expiries (quoted down to z = -19).
DENSE = (-6.0, -4.0, -3.0, -2.25, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
DENSE += (2.25, 3.0, 4.0, 6.0)
WING = (-6.0, -3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25, 3.5, 6.0)
PUTS = (-24.0, -16.0, -10.0, -6.0, -3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25)
PUTS += (2.25, 4.0, 7.0)


def earnings_iv(T, k, jump=0.08):
  """Black IV of a power-law SSVI law scaled by a jump of -/+ jump."""
  c = 0.0
  for j in (1 - jump, 1 + jump):
    kk = k - np.log(j)
    c = c + 0.5 * j * black.call(kk, ssvi_w(T, kk))
  otm = c - np.maximum(-np.expm1(k), 0)
  return np.sqrt(black.implied_w(k, otm) / T)


def inside(surface, prep):
  """Share of quotes whose fitted IV lies within the bid-ask IVs."""
  t = prep.t
  iv = np.empty(len(t))
  for e in np.unique(t.e):
    m = (t.e == e).to_numpy()
    iv[m] = surface.iv(prep.T[e], t.k.to_numpy()[m])
  return float(np.mean((iv >= t.iv_bid) & (iv <= t.iv_ask)))


def earnings(days=3, strikes=46, seed=0):
  T = days / 365
  a = float(earnings_iv(T, np.zeros(1))[0]) * np.sqrt(T)
  z = np.linspace(-4.0, 3.0, strikes)
  k = a * z
  truth = earnings_iv(T, k)
  half = 0.004 * (1 + 0.25 * z * z)
  mid = truth + 0.3 * half * np.random.default_rng(seed).normal(size=len(k))
  s = fit(np.c_[np.full(len(k), T), k, mid, half], grid=DENSE).surface
  grid = np.linspace(1.15 * k[0], 1.15 * k[-1], 600)
  iv = s.iv(T, k)
  return dict(
    title=f"Synthetic earnings, {days} days",
    k=k,
    lo=mid - half,
    hi=mid + half,
    grid=grid,
    fit=s.iv(T, grid),
    truth=earnings_iv(T, grid),
    inside=float(np.mean(abs(iv - mid) <= half)),
  )


def surface(path, grid, days=None, per_slice=40, xlim=None):
  """Fit a whole snapshot; draw the expiries nearest to `days` (all if None),
  each with at most `per_slice` quotes evenly spread in k."""
  m = build_market(pd.read_parquet(DATA / path))
  prep = prepare(m, np.ones(len(m.groups), bool))
  t = prep.t
  s = fit(np.c_[t["T"], t.k, t.mid_iv, t.err], grid=grid, term_sd=0.15)
  s = s.surface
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
  return dict(
    slices=slices,
    inside=inside(s, prep),
    expiries=len(prep.T),
    quotes=len(t),
  )


def build():
  spx = surface(
    "snapshots/spx/SPX_yfinance_20261221T193000Z.parquet",
    PUTS,
    days=(3, 10, 30, 90, 180, 365, 730),
    xlim=(-0.6, 0.25),
  )
  spx["title"] = "SPX, 21 Dec 2026"
  btc = surface("snapshots/btc/BTC_ome-cache_20250915T120000Z.parquet", WING)
  btc["title"] = "BTC, 15 Sep 2025"
  return earnings(), spx, btc


def draw(panels, out):
  plt.rcParams.update(
    {
      # Computer Modern, as in the note (cmr10 ships with matplotlib).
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
  fig, ax = plt.subplots(
    1, 3, figsize=(6.9, 2.55), gridspec_kw=dict(wspace=0.3)
  )
  for a in ax:
    a.axvline(0, color="#cccccc", lw=0.5, zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(length=2.5, pad=2)
    a.set_xlabel("$k=\\log(K/F)$")
  ax[0].set_ylabel("implied volatility (%)")

  e, pct = panels[0], 100
  ax[0].vlines(e["k"], pct * e["lo"], pct * e["hi"], color=QUOTE, lw=0.7)
  ax[0].plot(e["grid"], pct * e["truth"], color=TRUTH, lw=1.2, ls=(0, (4, 2)))
  ax[0].plot(e["grid"], pct * e["fit"], color=FIT, lw=1.0)
  ax[0].set_xlim(e["grid"][0], e["grid"][-1])
  ax[0].set_title(e["title"], fontsize=8.5, color=TEXT, pad=4)
  ax[0].plot([], [], color=QUOTE, lw=0.7, label="bid-ask")
  ax[0].plot([], [], color=TRUTH, lw=1.2, ls=(0, (4, 2)), label="truth")
  ax[0].plot([], [], color=FIT, lw=1.0, label="fit")
  ax[0].legend(frameon=False, fontsize=7, loc="upper right", handlelength=2)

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
      a.vlines(q.k, pct * q.iv_bid, pct * q.iv_ask, color=c, lw=0.6, zorder=3)
      a.plot(s["k"], pct * s["fit"], color=c, lw=0.9)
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


def main(argv=None):
  argv = sys.argv[1:] if argv is None else argv
  out = Path(argv[0]) if argv else REPO / "docs/figures/note-smiles.pdf"
  panels = build()
  e, spx, btc = panels
  print(f"{e['title']}: {100 * e['inside']:.0f}% inside the spread")
  for p in (spx, btc):
    print(
      f"{p['title']}: {p['expiries']} expiries, {p['quotes']} quotes,"
      f" {100 * p['inside']:.0f}% inside the spread"
    )
  draw(panels, out)
  print(out)


if __name__ == "__main__":
  main()
