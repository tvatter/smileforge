"""Figures of the paper on averages along rays, from the quotes of SPX in 2026.

    uv run python -m experiments.paper_figure [DIR] [--workers N]

DIR defaults to docs/figures. Every close of the data set `spx-2026` is fitted
again with the main fit, and the hidden expiries are those of the benchmark more
than two weeks away (both from rules_run.py). The two rules are averages of V
along rays, with the at-the-money level that is a power of time, and the usual
rule, total variance linear in time at a fixed strike.

- paper-hidden.pdf: how far the two rules are from the middle of the bid-ask
  spread if only four monthly expiries are kept (splits.cycle, all three
  cycles), in each of BINS, classes of k / V(0) with the level of our rule. The
  solid lines are means over days, where a day counts as in the tables of the
  paper: the mean over its hidden quotes for each cycle, and then over the
  cycles. The dotted ones are 95% intervals of these means, from the bootstrap
  of rules_report.py. In black the quotes: 0 is the middle of the spread, and
  the dotted lines are half a spread away, in the median over the hidden
  expiries. Its mean is no guide, since most of it comes from two weeks of
  October with broken quotes at the money. In basis points: 100 of them are one
  percentage point.
- paper-skew.pdf: the error of the skew V'(0) between expiries at least five
  times apart (`thin-0.8`), by the position of the hidden expiry between the two
  kept ones on the scale of log V(0), as medians and quartiles over the hidden
  expiries. The smiles are those of the fit to every expiry, and both rules have
  the level of the hidden expiry, as in rules_report.skews.

The program prints the numbers that the paper types. It takes about a minute.
The snapshots must be under $SMILEFORGE_DATA/snapshots.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .benchmark.__main__ import keys, load  # caps the threads, so it is first

# isort: split
import matplotlib
import numpy as np
import pandas as pd

from . import REPO
from .benchmark import black
from .benchmark.prep import trading_time
from .benchmark.rules import average, strike
from .benchmark.rules_report import (
  BASE,
  RULE,
  SHORT,
  WEEKS,
  blocks,
  bootstrap,
  chords,
)
from .benchmark.rules_run import MAIN, chains, level_between, smiles_of
from .note_figure import FIT, QUOTE, TRUTH, style

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42  # no Type 3 fonts

DATASET = "spx-2026"
CYCLES = "cycle-1", "cycle-2", "cycle-3"
SPARSE = "thin-0.8"
BINS = np.linspace(-3.25, 2, 22)  # of k / V(0)
PARTS = np.linspace(0, 1, 11)  # of the way between two kept expiries
LEVELS = "linear", "power", "own"
BPS = 1e4  # basis points of volatility
LOOK = {
  BASE: dict(color=TRUTH, lw=1.2, ls=(0, (4, 1.5)), label="usual rule"),
  RULE: dict(color=FIT, lw=1.2, label="$V$ along rays"),
}


def smiles(t, e, tau):
  """The smiles fitted to the expiries e, at the clock times tau."""
  q = t[t.e.isin(e)]
  return smiles_of(MAIN, q, pd.Series(tau, e).loc[q.e].to_numpy())[0]


def money(smile):
  """V(0) and V'(0)."""
  return np.concatenate(smile(np.zeros(1)))


def between(kept, held, T):
  """The hidden expiries beyond SHORT, with the place of the kept one before."""
  return [(j, np.searchsorted(kept, j) - 1) for j in held if 365 * T[j] > SHORT]


def distances(prep, t, e, tau, designs):
  """For every hidden expiry of CYCLES and class of BINS, sums over its quotes:
  the distances of the two rules from the mid and the half-spread, in basis
  points, and the numbers of quotes with a mid, of all quotes, and of those with
  each rule inside the spread."""
  T, out = prep.T[e], []
  for name in CYCLES:
    if name not in designs:
      continue
    kept, held = designs[name]
    few = smiles(t, e[kept], tau[kept])
    for j, i in between(kept, held, T):
      ends, times = few[i : i + 2], tau[kept[i : i + 2]]
      u = (tau[j] - times[0]) / (times[1] - times[0])
      linear, power = level_between(*(s.atm**2 for s in ends), times, tau[j])
      q = t[t.e == e[j]]
      k, bid, ask = q[["k", "iv_bid", "iv_ask"]].to_numpy().T
      row = dict(half=BPS * (ask - bid) / 2, mids=np.isfinite(bid + ask))
      row["quotes"] = np.ones(len(k))
      for r, rule, w in (BASE, strike, linear), (RULE, average, power):
        v = np.sqrt(black.implied_w(k, rule(*ends, u, w, k)) / T[j])
        row[r] = BPS * (v - (bid + ask) / 2)
        row[f"in_{r}"] = (bid <= v) & (v <= ask)
      x = np.digitize(k / np.sqrt(power), BINS)
      g = pd.DataFrame(row).groupby(x).sum()
      out.append(g.rename_axis("bin").reset_index().assign(cycle=name))
  return out


def errors(every, T, tau, kept, held):
  """The relative error of the skew in percent at the hidden expiries of SPARSE,
  under each rule and each of LEVELS, and their position between the two kept
  expiries on the scale of log V(0). An expiry whose level is not between those
  of its neighbors has none."""
  out = []
  for j, i in between(kept, held, T):
    ends = kept[i : i + 2]
    (a0, m0), (a1, m1), (a, m) = every[ends[0]], every[ends[1]], every[j]
    if not (a0 < a < a1 and m < 0):
      continue
    row = dict(at=np.log(a / a0) / np.log(a1 / a0))
    levels = *level_between(a0**2, a1**2, tau[ends], tau[j]), a * a
    for name, w in zip(LEVELS, levels):
      got = chords(np.sqrt(w), a0, a1, a0 * m0, a1 * m1)
      row |= {f"{r}_{name}": 100 * (got[r] / m - 1) for r in LOOK}
    out.append(row)
  return pd.DataFrame(out)


def day(key):
  """The rows of both figures from one snapshot."""
  market = load(key)
  prep, t, e, designs = chains(market)
  tau = trading_time(market)[e]
  every = [money(s) for s in smiles(t, e, tau)]
  date = f"{market.snapshot:%Y%m%d}"
  return (
    [x.assign(day=date) for x in distances(prep, t, e, tau, designs)],
    errors(every, prep.T[e], tau, *designs[SPARSE]),
  )


def quartiles(g):
  """The three quartiles of every column of a grouped table."""
  return [g.quantile(q) for q in (0.25, 0.5, 0.75)]


def draw(ax, x, parts, ends=()):
  """The median of both rules at x, and a band between the other quartiles."""
  for r, look in LOOK.items():
    lo, mid, hi = (np.r_[ends[:1], p[r], ends[1:]] for p in parts)
    ax.fill_between(x, lo, hi, color=look["color"], alpha=0.16, lw=0)
    ax.plot(x, mid, **look)


def frame():
  """Axes of half the width of the text."""
  fig, ax = plt.subplots(figsize=(2.9, 2.4))
  ax.spines[["top", "right"]].set_visible(False)
  ax.tick_params(length=2.5, pad=2)
  return fig, ax


def means(x):
  """The mean over days of the distance of each rule from the mid, by bin, and
  its 95% interval: a table with the columns mean, lo95 and hi95 per rule."""
  g = x.groupby(["bin", "day", "cycle"])[[*LOOK, "mids"]].sum()
  daily = g[[*LOOK]].div(g.mids, axis=0).groupby(["bin", "day"]).mean()
  out = {r: {} for r in LOOK}
  for b, d in daily.groupby("bin"):
    for r in LOOK:
      a = d[r].droplevel("bin").dropna()
      at = blocks(a.index, WEEKS)
      out[r][b] = bootstrap(a.to_numpy(), np.zeros(len(a)), at)
  names = {"diff": "mean", "lo95": "lo95", "hi95": "hi95"}
  return {
    r: pd.DataFrame(t).T[[*names]].rename(columns=names) for r, t in out.items()
  }


def quotes_figure(x, path):
  """x: the rows of `distances` of all days."""
  inside = x[x.bin.between(1, len(BINS) - 1)]
  lines = means(inside)
  half = (inside.half / inside.mids).groupby(inside.bin).median()
  at = (BINS[1:] + BINS[:-1]) / 2
  dots = dict(lw=0.8, ls=(0, (1, 1.6)))
  fig, ax = frame()
  for r, look in LOOK.items():
    ax.plot(at, lines[r]["mean"], **look | dict(ls="-"))
    for end in ("lo95", "hi95"):
      ax.plot(at, lines[r][end], color=look["color"], **dots)
  ax.plot(at, 0 * at, color="black", lw=0.8, label="observations")
  for side in (-half, half):
    ax.plot(at, side, color="black", **dots)
  ax.set_ylim(-27, 39)
  ax.set_xlabel("$k/V(0)$")
  ax.set_ylabel("interpolated volatility minus mid (bps)")
  ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=2.2)
  fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
  for r in LOOK:
    mean, share = lines[r]["mean"], x[f"in_{r}"].sum() / x.quotes.sum()
    lo, hi = (np.interp(0, at, lines[r][c]) for c in ("lo95", "hi95"))
    print(
      f"{r}: means {mean.min():+.1f} to {mean.max():+.1f} bps from the mid, "
      f"{np.interp(0, at, mean):+.1f} [{lo:+.1f}, {hi:+.1f}] at the money; "
      f"{share:.1%} of {x.quotes.sum():,.0f} quotes inside the spread"
    )
  print(f"half-spread: {half.min():.1f} to {half.max():.1f} bps in the median")


def skew_figure(x, path):
  """x: the rows of `errors` of all days."""
  own = x[[f"{r}_own" for r in LOOK]].set_axis(list(LOOK), axis=1)
  parts = quartiles(own.groupby(np.digitize(x["at"], PARTS)))
  at = np.r_[0, (PARTS[1:] + PARTS[:-1]) / 2, 1]
  fig, ax = frame()
  ax.axhline(0, color=QUOTE, lw=0.7)
  draw(ax, at, parts, ends=(0, 0))  # both rules are exact at kept expiries
  ax.set_ylim(-17, 9)
  names = "earlier\nkept expiry", "halfway", "later\nkept expiry"
  ax.set_xticks([0, 0.5, 1], labels=names)
  ax.set_ylabel("error of the skew (%)")
  ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
  fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
  for r in LOOK:
    size = ", ".join(f"{x[f'{r}_{n}'].abs().mean():.1f} {n}" for n in LEVELS)
    lo, mid, hi = (p[r] for p in parts)
    print(
      f"{r}: mean size of the error of the skew in percent by level: {size}; "
      f"medians {mid.min():+.1f} to {mid.max():+.1f}, quartiles "
      f"{lo.min():+.1f} to {hi.max():+.1f}"
    )


def main(argv=None):
  parser = argparse.ArgumentParser(prog="paper_figure")
  figures = REPO / "docs/figures"
  parser.add_argument("out", type=Path, nargs="?", default=figures)
  parser.add_argument("--workers", type=int, default=8)
  args = parser.parse_args(argv)
  days = keys(DATASET)
  with ProcessPoolExecutor(args.workers) as pool:
    hidden, skews = zip(*pool.map(day, days, chunksize=2))
  style()
  args.out.mkdir(parents=True, exist_ok=True)
  hidden = [x for d in hidden for x in d]
  print(f"{len(days)} days, {len(hidden)} hidden expiries with four kept")
  quotes_figure(pd.concat(hidden), args.out / "paper-hidden.pdf")
  skews = pd.concat(skews, ignore_index=True)
  print(f"{len(skews)} hidden expiries between two at least five times apart")
  skew_figure(skews, args.out / "paper-skew.pdf")


if __name__ == "__main__":
  main()
