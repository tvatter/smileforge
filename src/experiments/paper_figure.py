"""Figures of the paper on averages along rays, from the quotes of its indexes.

    uv run python -m experiments.paper_figure [DIR] [--workers N]

DIR defaults to docs/figures. Every close of the data sets PAPER is fitted again
with the main fit, and the hidden expiries are those of the benchmark more than
two weeks away (both from rules_run.py). The two rules are averages of V along
rays and of V^2 at equal strike. Both have the volatility at the money of the
hidden expiry, cut to the range of its two neighbors, the level `own` of
rules_report.LEVELS.

- paper-hidden.pdf: how far the two rules are from the middle of the bid-ask
  spread if only four monthly expiries are kept (splits.cycle, all three
  cycles), in each of BINS, classes of k / V(0), with a panel for each index.
  The solid lines are means over days, where a day counts as in the tables of
  the paper: the mean over its hidden quotes for each cycle, and then over the
  cycles. The dotted ones are 95% intervals of these means, from the bootstrap
  of rules_report.py. In black the quotes: 0 is the middle of the spread, and
  the dotted lines are half a spread away, in the median over the hidden
  expiries, since a few days with broken quotes at the money dominate its mean.
  In basis points: 100 of them are one percentage point.
- paper-skew.pdf: the error of the skew V'(0) between expiries at least five
  times apart (`thin-0.8`), by the position of the hidden expiry between the two
  kept ones on the scale of log V(0), with a panel for each index: means over
  days, where a day counts with the mean over its hidden expiries, and their 95%
  intervals as above. The smiles are those of the fit to every expiry, and the
  expiries that have no skew are left out, both by rules_report.skew_errors.

The program prints the numbers that the paper types. It takes a few minutes.
The snapshots must be under $SMILEFORGE_DATA/snapshots.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .benchmark.__main__ import (
  PAPER,
  keys,
  load,
)  # caps the threads, so it is first

# isort: split
import matplotlib
import numpy as np
import pandas as pd

from . import REPO
from .benchmark import black
from .benchmark.rules import average, strike
from .benchmark.rules_report import (
  BASE,
  RULE,
  SHORT,
  WEEKS,
  blocks,
  bootstrap,
  skew_errors,
)
from .benchmark.rules_run import MAIN, chains, smiles_of
from .benchmark.rules_tex import NAMES
from .note_figure import FIT, TRUTH, style

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42  # no Type 3 fonts

CYCLES = "cycle-1", "cycle-2", "cycle-3"
SPARSE = "thin-0.8"
BINS = np.linspace(-3.25, 2, 22)  # of k / V(0)
PARTS = np.linspace(0, 1, 11)  # of the way between two kept expiries
LEVELS = "linear", "own"
BPS = 1e4  # basis points of volatility
LOOK = {
  BASE: dict(color=TRUTH, lw=1.2, label="$V^2$ at equal strike"),
  RULE: dict(color=FIT, lw=1.2, label="$V$ along rays"),
}
DOTS = dict(lw=0.8, ls=(0, (1, 1.6)))


def smiles(t, e):
  """The smiles fitted to the expiries e."""
  return smiles_of(MAIN, t[t.e.isin(e)])


def money(smile):
  """V(0) and V'(0)."""
  return np.concatenate(smile(np.zeros(1)))


def neighbors(kept, held, T):
  """The hidden expiries beyond SHORT, with the place of the kept one before."""
  return [(j, np.searchsorted(kept, j) - 1) for j in held if 365 * T[j] > SHORT]


def distances(prep, t, e, designs, atm):
  """For every hidden expiry of CYCLES and class of BINS, sums over its quotes:
  the distances of the two rules from the mid and the half-spread, in basis
  points, and the numbers of quotes with a mid, of all quotes, and of those with
  each rule inside the spread. every: V(0) and V'(0) of every expiry e."""
  T, out = prep.T[e], []
  for name in CYCLES:
    if name not in designs:
      continue
    kept, held = designs[name]
    few = smiles(t, e[kept])
    for j, i in neighbors(kept, held, T):
      ends, times = few[i : i + 2], T[kept[i : i + 2]]
      u = (T[j] - times[0]) / (times[1] - times[0])
      own = min(max(atm[j], ends[0].atm), ends[1].atm)
      q = t[t.e == e[j]]
      k, bid, ask = q[["k", "iv_bid", "iv_ask"]].to_numpy().T
      row = dict(half=BPS * (ask - bid) / 2, mids=np.isfinite(bid + ask))
      row["quotes"] = np.ones(len(k))
      for r, rule in (BASE, strike), (RULE, average):
        v = np.sqrt(black.implied_w(k, rule(*ends, u, own**2, k)) / T[j])
        row[r] = BPS * (v - (bid + ask) / 2)
        row[f"in_{r}"] = (bid <= v) & (v <= ask)
      x = np.digitize(k / own, BINS)
      g = pd.DataFrame(row).groupby(x).sum()
      out.append(g.rename_axis("bin").reset_index().assign(cycle=name))
  return out


def day(key):
  """From one snapshot the rows of the first figure, the smiles of the fit to
  every expiry, and the hidden expiries of SPARSE with their neighbors."""
  market = load(key)
  prep, t, e, designs = chains(market)
  every = np.array([money(s) for s in smiles(t, e)])
  date, T = f"{market.snapshot:%Y%m%d}", prep.T[e]
  hidden = [
    x.assign(day=date) for x in distances(prep, t, e, designs, every.T[0])
  ]
  at = dict(snapshot=key, day=date)
  fitted = pd.DataFrame(
    dict(at, fit=MAIN, T=T, atm=every.T[0], slope=every.T[1])
  )
  kept, held = designs.get(SPARSE, ((), ()))
  pairs = [
    dict(at, T=T[j], T0=T[kept[i]], T1=T[kept[i + 1]])
    for j, i in neighbors(kept, held, T)
  ]
  return hidden, fitted, pd.DataFrame(pairs)


def means(daily):
  """The mean over days of each rule, and its 95% interval: from a table with a
  row for each class and day and a column for each rule, a table for each rule
  with the columns mean, lo95 and hi95 and a row for each class."""
  out = {r: {} for r in LOOK}
  for b, d in daily.groupby(level=0):
    for r in LOOK:
      a = d[r].droplevel(0).dropna()
      at = blocks(a.index, WEEKS)
      out[r][b] = bootstrap(a.to_numpy(), np.zeros(len(a)), at)
  names = {"diff": "mean", "lo95": "lo95", "hi95": "hi95"}
  return {
    r: pd.DataFrame(t).T[[*names]].rename(columns=names) for r, t in out.items()
  }


def draw(ax, x, lines, ends=()):
  """The mean of both rules at x, solid, and its interval, dotted. All of them
  have the values `ends` at the first and the last x, if there are any."""
  for r, look in LOOK.items():
    mean, *interval = (
      np.r_[ends[:1], t, ends[1:]] for _, t in lines[r].items()
    )
    ax.plot(x, mean, **look)
    for end in interval:
      ax.plot(x, end, color=look["color"], **DOTS)


def trim(ax):
  ax.spines[["top", "right"]].set_visible(False)
  ax.tick_params(length=2.5, pad=2)


def panel(ax, x):
  """How far the two rules are from the quotes of one index: x has the rows of
  `distances` of all days. It returns the greatest height of a line."""
  inside = x[x.bin.between(1, len(BINS) - 1)]
  g = inside.groupby(["bin", "day", "cycle"])[[*LOOK, "mids"]].sum()
  lines = means(g[[*LOOK]].div(g.mids, axis=0).groupby(["bin", "day"]).mean())
  half = (inside.half / inside.mids).groupby(inside.bin).median()
  at = (BINS[1:] + BINS[:-1])[half.index - 1] / 2
  draw(ax, at, lines)
  ax.plot(at, 0 * at, color="black", lw=0.8, label="observations")
  for side in (-half, half):
    ax.plot(at, side, color="black", **DOTS)
  for r in LOOK:
    mean, share = lines[r]["mean"], x[f"in_{r}"].sum() / x.quotes.sum()
    lo, hi = (np.interp(0, at, lines[r][c]) for c in ("lo95", "hi95"))
    print(
      f"  {r}: means {mean.min():+.1f} to {mean.max():+.1f} bps from the mid, "
      f"{np.interp(0, at, mean):+.1f} [{lo:+.1f}, {hi:+.1f}] at the money; "
      f"{share:.1%} of {x.quotes.sum():,.0f} quotes inside the spread"
    )
  print(f"  half-spread: {half.min():.1f} to {half.max():.1f} bps, median")


def panels(data, title):
  """A figure with a panel for each index. The panels have the width of the text
  together, and one vertical axis."""
  fig, axes = plt.subplots(1, len(data), figsize=(6.2, 2.2), sharey=True)
  for ax, ds in zip(axes, data, strict=True):
    trim(ax)
    ax.set_title(NAMES[ds].replace("\\&", "&"), fontsize=8)
  axes[0].set_ylabel(title)
  return fig, axes


def quotes_figure(data, path):
  """data: for each index the rows of `distances` of all days."""
  fig, axes = panels(data, "interpolated volatility\nminus mid (bps)")
  for ax, (ds, x) in zip(axes, data.items(), strict=True):
    print(f"{ds}: {x.day.nunique()} closes")
    panel(ax, x)
    ax.set_xlabel("$k/V(0)$")
  axes[0].legend(frameon=False, fontsize=7, loc="upper left", handlelength=2)
  fig.tight_layout(w_pad=0.8)
  fig.savefig(path, bbox_inches="tight", pad_inches=0.02)


def skew_figure(data, path):
  """data: for each index the smiles and the hidden expiries of all days."""
  fig, axes = panels(data, "error of the skew (%)")
  middle = (PARTS[1:] + PARTS[:-1]) / 2
  for ax, (ds, (fitted, pairs)) in zip(axes, data.items(), strict=True):
    x = skew_errors(pairs, fitted)
    own = x[[f"{r}_own" for r in LOOK]].set_axis(list(LOOK), axis=1)
    lines = means(own.groupby([np.digitize(x["at"], PARTS), x.day]).mean())
    ax.axhline(0, color="black", lw=0.8)
    # both rules are exact at the kept expiries
    draw(ax, np.r_[0, middle, 1], lines, ends=(0, 0))
    ax.set_xticks([0, 0.5, 1], labels=["0", "1/2", "1"])
    ax.set_xlabel(r"position $\mu$")
    print(
      f"{ds}: {len(x)} of {len(pairs)} hidden expiries on {x.day.nunique()} "
      "closes"
    )
    for r in LOOK:
      size = ", ".join(f"{x[f'{r}_{n}'].abs().mean():.1f} {n}" for n in LEVELS)
      mean, lo, hi = (lines[r][c] for c in ("mean", "lo95", "hi95"))
      print(
        f"  {r}: mean size of the error of the skew in percent by level: "
        f"{size}; means {mean.min():+.1f} to {mean.max():+.1f}, at most "
        f"{(hi - lo).max() / 2:.1f} from the ends of their intervals"
      )
  axes[0].set_ylim(top=12)  # room for the legend
  axes[0].legend(frameon=False, fontsize=7, loc="upper left", handlelength=2)
  fig.tight_layout(w_pad=0.8)
  fig.savefig(path, bbox_inches="tight", pad_inches=0.02)


def main(argv=None):
  parser = argparse.ArgumentParser(prog="paper_figure")
  figures = REPO / "docs/figures"
  parser.add_argument("out", type=Path, nargs="?", default=figures)
  parser.add_argument("--workers", type=int, default=8)
  args = parser.parse_args(argv)
  data, skews = {}, {}
  with ProcessPoolExecutor(args.workers) as pool:
    for ds in PAPER:
      hidden, *sparse = zip(*pool.map(day, keys(ds), chunksize=2))
      data[ds] = pd.concat([x for d in hidden for x in d])
      skews[ds] = [pd.concat(x, ignore_index=True) for x in sparse]
  style()
  args.out.mkdir(parents=True, exist_ok=True)
  quotes_figure(data, args.out / "paper-hidden.pdf")
  skew_figure(skews, args.out / "paper-skew.pdf")


if __name__ == "__main__":
  main()
