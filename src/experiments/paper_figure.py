"""Figure of the paper on averages along rays: one SPX chain with few expiries.

    uv run python -m experiments.paper_figure [OUT]

OUT defaults to docs/figures/paper-hidden.pdf. The day is the middle one of
the 2026 sample, so that nobody picked it, and the chain is `thin-0.8`: each
kept expiry is at least five times as far as the one before (splits.between).
Both panels compare averages of V along rays, with the at-the-money level that
is a power of time, with the usual rule, total variance linear in time at a
fixed strike:
- the skew V'(0) at every expiry, from a fit to the whole chain, and what the
  two rules give between the kept expiries;
- the quotes of one hidden expiry, the one nearest to the middle of the last
  gap in log time, and the smiles that the two rules put there.

The snapshots must be under $SMILEFORGE_DATA/snapshots.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from . import DATA, REPO
from .benchmark import black
from .benchmark.models import _train
from .benchmark.prep import build_market, prepare, trading_time
from .benchmark.rules import Smile, average, strike
from .benchmark.rules_report import BASE, RULE, chords
from .benchmark.rules_run import MIN_QUOTES, level_between, lscw
from .benchmark.splits import between
from .note_figure import FIT, QUOTE, TEXT, TRUTH, style

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42  # no Type 3 fonts

DESIGN = "thin-0.8"
DAYS = 252  # trading days in a year of the clock
TICKS = [2, 5, 10, 20, 50, 100, 200]


def chain():
  """The middle day of 2026: its quotes, the expiries in use and their times
  on the clock."""
  days = sorted((DATA / "snapshots/spx").glob("SPX_thetadata_2026*.parquet"))
  market = build_market(pd.read_parquet(days[len(days) // 2]))
  prep = prepare(market, np.ones(len(market.groups), bool))
  t = _train(prep)
  count = t.groupby("e").size()
  e = count.index[count >= MIN_QUOTES].to_numpy()
  return market, prep, t, e, trading_time(market)[e]


def fit(t, e, times):
  """The smiles fitted to the expiries e, at the clock times `times`."""
  q = t[t.e.isin(e)]
  at = pd.Series(times, e).loc[q.e].to_numpy()
  scale = np.sqrt(q["T"].to_numpy() / at)[:, None]
  s = lscw(np.c_[at, q.k, q[["mid_iv", "err"]] * scale]).surface
  return [Smile(s.family, p) for p in s.parameters]


def money(smile):
  """V(0) and V'(0)."""
  v, p = smile(np.zeros(1))
  return float(v[0]), float(p[0])


def skews(ends, times, tau):
  """V'(0) at the clock times tau between two smiles: usual rule, rays."""
  (a0, m0), (a1, m1) = (money(q) for q in ends)
  linear, power = level_between(a0**2, a1**2, times, tau)
  b = a0 * m0, a1 * m1
  usual = chords(np.sqrt(linear), a0, a1, *b)[BASE]
  return usual, chords(np.sqrt(power), a0, a1, *b)[RULE]


def main(argv=None):
  argv = sys.argv[1:] if argv is None else argv
  out = Path(argv[0]) if argv else REPO / "docs/figures/paper-hidden.pdf"
  market, prep, t, e, tau = chain()
  kept, held = between(prep.T[e])[DESIGN]
  every, few = fit(t, e, tau), fit(t, e[kept], tau[kept])

  style()
  fig, (a, b) = plt.subplots(
    1, 2, figsize=(6.2, 2.5), gridspec_kw=dict(wspace=0.28)
  )
  for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, pad=2)

  usual = dict(color=TRUTH, lw=1.2, ls=(0, (4, 1.5)))
  rays = dict(color=FIT, lw=1.2)
  for i in range(len(kept) - 1):
    ends, times = few[i : i + 2], tau[kept[i : i + 2]]
    x = np.geomspace(*times, 200)
    y = skews(ends, times, x)
    a.plot(DAYS * x, -y[0], **usual, zorder=2)
    a.plot(DAYS * x, -y[1], **rays, zorder=2)
  inside = slice(kept[0], kept[-1] + 1)
  slope = np.array([-money(q)[1] for q in every])
  a.plot(DAYS * tau[inside], slope[inside], ".", color=QUOTE, ms=3.5, zorder=3)
  slope = [-money(q)[1] for q in few]
  a.plot(DAYS * tau[kept], slope, "o", color=TEXT, ms=3.5, zorder=4)
  a.set_xscale("log")
  a.set_xticks(TICKS, labels=[str(x) for x in TICKS])
  a.minorticks_off()
  a.set_xlabel("trading days to expiry")
  a.set_ylabel("skew $-V'(0)$")
  a.set_title("Skew at the money", fontsize=8.5, color=TEXT, pad=4)

  lo, hi = kept[-2:]
  held = held[(held > lo) & (held < hi)]
  middle = np.sqrt(tau[lo] * tau[hi])
  j = held[np.argmin(np.abs(np.log(tau[held] / middle)))]
  q = t[t.e == e[j]].sort_values("k")
  times, T = tau[[lo, hi]], prep.T[e[j]]
  q = q[q.k > -4 * few[-2].atm]
  k = np.linspace(q.k.min(), q.k.max(), 400)
  levels = level_between(few[-2].atm ** 2, few[-1].atm ** 2, times, tau[j])
  u = (tau[j] - times[0]) / (times[1] - times[0])
  b.vlines(q.k, 100 * q.iv_bid, 100 * q.iv_ask, color=QUOTE, lw=0.7, zorder=1)
  for rule, level, look in ((strike, 0, usual), (average, 1, rays)):
    price = rule(few[-2], few[-1], u, levels[level], k)
    b.plot(k, 100 * np.sqrt(black.implied_w(k, price) / T), **look, zorder=2)
  b.set_xlabel("$k=\\log(K/F)$")
  b.set_ylabel("implied volatility (%)")
  title = f"A hidden expiry, {365 * T:.0f} days away"
  b.set_title(title, fontsize=8.5, color=TEXT, pad=4)

  a.plot([], [], "o", color=TEXT, ms=3.5, label="kept expiry")
  a.plot([], [], ".", color=QUOTE, ms=3.5, label="hidden expiry")
  a.plot([], [], **usual, label="usual rule")
  a.plot([], [], **rays, label="$V$ along rays")
  a.legend(frameon=False, fontsize=7, loc="upper left", handlelength=2.2)
  b.plot([], [], color=QUOTE, lw=0.7, label="bid-ask")
  b.plot([], [], **usual, label="usual rule")
  b.plot([], [], **rays, label="$V$ along rays")
  b.legend(frameon=False, fontsize=7, loc="upper right", handlelength=2.2)
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
  day = f"{market.snapshot:%Y-%m-%d}"
  days = np.round(365 * prep.T[e[kept]]).astype(int)
  print(f"{day}: kept expiries at {days} days; {len(q)} quotes drawn; {out}")


if __name__ == "__main__":
  main()
