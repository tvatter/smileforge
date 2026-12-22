"""Figure of the method note: fitted smiles against bid-ask quotes, with the
fitted risk-neutral density of k below each smile.

    uv run python -m experiments.note_figure [OUT]

OUT defaults to docs/figures/note-smiles.pdf. Each panel fits one expiry
alone, with every two-sided quote (no held-out split), on knots that cover
its quoted moneyness:
- a synthetic event market (seed 0, base mode; benchmark.synthetic), first
  expiry after the event, against the known truth (grid WING);
- SPX, the 10-day expiry of the 19:30 UTC snapshot of 21 Dec 2026 (PUTS);
- BTC on 15 Sep 2025 at 12:00 UTC, the 46-day expiry (WING).

The SPX and BTC snapshots must be under $VOLFIT_DATA/snapshots.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from volfit import fit
from volfit.surface import basis

from . import DATA, REPO
from .benchmark.prep import build_market, prepare
from .benchmark.synthetic import TAU
from .benchmark.synthetic import market as synthetic_market

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIT, TRUTH, QUOTE, TEXT = "#257de0", "#f47230", "#8c8c8c", "#191919"

# Knots that cover the quoted moneyness, in ATM standard deviations: a
# symmetric wide grid, and one that reaches the far puts of a short SPX
# expiry (quoted down to z = -19).
WING = (-6.0, -3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25, 2.25, 3.5, 6.0)
PUTS = (-24.0, -16.0, -10.0, -6.0, -3.5, -2.25, -1.25, -0.5, 0.0, 0.5, 1.25)
PUTS += (2.25, 4.0, 7.0)


def density(surface, i, k):
  """Risk-neutral density of k = log(K/F) on slice i: g phi(d2) / sqrt(w)."""
  a, *beta = surface.parameters[i]
  z = k / a
  H, D, D2 = basis(surface.grid).at(z, second=True)
  f, fp, fpp = 1 + H @ beta, D @ beta, D2 @ beta
  w, w1, w2 = a * a * f, a * fp, fpp
  g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 1 / 4) + w2 / 2
  d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
  return g * np.exp(-0.5 * d2**2) / np.sqrt(2 * np.pi * w)


def event_density(T, k, b=0.45, jumps=(0.9, 1.1)):
  """True density of k for the synthetic event market after the jump."""
  v = b * np.sqrt(T)
  out = 0.0
  for j in jumps:
    m = np.log(j) - v * v / 2
    out = out + np.exp(-0.5 * ((k - m) / v) ** 2) / (v * np.sqrt(2 * np.pi))
  return out / len(jumps)


def full(market):
  """Prepare a snapshot with every quote in the training set."""
  return prepare(market, np.ones(len(market.groups), bool))


def panel(prep, e, grid, pad=0.15):
  """Fit expiry e alone on the given grid; return what the panels draw."""
  t = prep.t[prep.t.e.to_numpy() == e]
  T = prep.T[e]
  s = fit(np.c_[t["T"], t.k, t.mid_iv, t.err], grid=grid).surface
  lo, hi = t.k.min(), t.k.max()
  k = np.linspace(lo - pad * (hi - lo), hi + pad * (hi - lo), 600)
  iv = s.iv(T, t.k.to_numpy())
  return dict(
    T=T,
    t=t,
    k=k,
    iv=s.iv(T, k),
    p=density(s, 0, k),
    knots=s.parameters[0][0] * np.array(s.grid),
    inside=float(np.mean((iv >= t.iv_bid) & (iv <= t.iv_ask))),
  )


def build():
  df, truth = synthetic_market("event", "base", seed=0)
  prep = full(build_market(df, truth=truth))
  e = int(np.flatnonzero(prep.T > TAU)[0])
  event = panel(prep, e, WING)
  event["truth_iv"] = truth.iv(event["T"], event["k"])
  event["truth_p"] = event_density(event["T"], event["k"])
  event["title"] = "Synthetic event"

  spx = DATA / "snapshots/spx/SPX_yfinance_20261221T193000Z.parquet"
  prep = full(build_market(pd.read_parquet(spx)))
  index = panel(prep, int(np.argmin(abs(prep.T * 365 - 10))), PUTS)
  index["title"] = "SPX"

  btc = DATA / "snapshots/btc/BTC_ome-cache_20250915T120000Z.parquet"
  prep = full(build_market(pd.read_parquet(btc)))
  coin = panel(prep, int(np.argmin(abs(prep.T * 365 - 46))), WING)
  coin["title"] = "BTC"
  for d in (event, index, coin):
    d["title"] += f", {d['T'] * 365:.0f} days"
    print(d["title"], f"{100 * d['inside']:.0f}% inside the spread")
  return [event, index, coin]


def draw(panels, out):
  plt.rcParams.update(
    {
      # Computer Modern, as in the note (cmr10 ships with matplotlib).
      "font.family": "serif",
      "font.serif": ["cmr10"],
      "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True,
      "font.size": 8,
      "axes.edgecolor": "#666666",
      "axes.linewidth": 0.6,
      "axes.labelcolor": TEXT,
      "xtick.color": "#666666",
      "ytick.color": "#666666",
      "xtick.major.width": 0.6,
      "ytick.major.width": 0.6,
    }
  )
  fig, ax = plt.subplots(
    2,
    len(panels),
    figsize=(6.9, 3.5),
    sharex="col",
    gridspec_kw=dict(height_ratios=(2.2, 1), hspace=0.08, wspace=0.28),
  )
  for j, d in enumerate(panels):
    top, bottom = ax[0, j], ax[1, j]
    t = d["t"]
    pct = 100
    top.vlines(
      t.k,
      pct * t.iv_bid,
      pct * t.iv_ask,
      color=QUOTE,
      lw=0.7,
      label="bid-ask",
      zorder=3,
    )
    if "truth_iv" in d:
      top.plot(
        d["k"],
        pct * d["truth_iv"],
        color=TRUTH,
        lw=1.2,
        ls=(0, (4, 2)),
        label="truth",
      )
    top.plot(d["k"], pct * d["iv"], color=FIT, lw=1.2, label="fit")
    top.set_title(d["title"], fontsize=8.5, color=TEXT, pad=4)
    lo, hi = np.nanmin(t.iv_bid), np.nanmax(t.iv_ask)
    top.set_ylim(pct * (lo - 0.08 * (hi - lo)), pct * (hi + 0.08 * (hi - lo)))
    bottom.fill_between(d["k"], d["p"], color=FIT, alpha=0.18, lw=0)
    bottom.plot(d["k"], d["p"], color=FIT, lw=1.0)
    if "truth_p" in d:
      bottom.plot(d["k"], d["truth_p"], color=TRUTH, lw=1.0, ls=(0, (4, 2)))
    bottom.set_ylim(0, None)
    bottom.set_xlim(d["k"][0], d["k"][-1])
    bottom.set_xlabel("$k=\\log(K/F)$")
    inside = d["knots"][(d["knots"] > d["k"][0]) & (d["knots"] < d["k"][-1])]
    for a in (top, bottom):
      a.axvline(0, color="#bbbbbb", lw=0.5, zorder=0)
      a.spines[["top", "right"]].set_visible(False)
      a.tick_params(length=2.5, pad=2)
    bottom.plot(
      inside,
      np.zeros_like(inside),
      "|",
      color=TEXT,
      ms=5,
      mew=0.7,
      clip_on=False,
    )
  ax[0, 0].set_ylabel("implied volatility (%)")
  ax[1, 0].set_ylabel("density of $k$")
  ax[0, 0].legend(frameon=False, fontsize=7, loc="lower center", handlelength=2)
  fig.align_ylabels(ax[:, 0])
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def main(argv=None):
  argv = sys.argv[1:] if argv is None else argv
  out = Path(argv[0]) if argv else REPO / "docs/figures/note-smiles.pdf"
  draw(build(), out)
  print(out)


if __name__ == "__main__":
  main()
