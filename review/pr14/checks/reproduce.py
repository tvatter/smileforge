"""Compare a rerun of the paper's comparison with its table of errors, split
the gain into level and coordinate, and widen the blocks of the bootstrap."""

import sys

import numpy as np
import pandas as pd

from experiments.benchmark import rules_report as rep


def blocks(a, b, days, weeks, seed=0, n=10_000):
  """95% interval of mean(a) / mean(b) - 1 from blocks of `weeks` weeks."""
  t = pd.to_datetime(days)
  w = ((t - t.min()).days // (7 * weeks)).to_numpy()
  w = np.unique(w, return_inverse=True)[1]
  s = np.array([np.bincount(w, x) for x in (a, b)])
  draw = np.random.default_rng(seed).integers(0, s.shape[1], (n, s.shape[1]))
  A, B = s[:, draw].sum(axis=2)
  return np.percentile(A / B - 1, [2.5, 97.5])


def daily(x, value):
  """Mean error over the quotes of a day, per rule."""
  g = x.groupby(["day", "rule"], observed=True)[[value, "n"]].sum()
  return (g[value] / g.n).unstack("rule")


def show(folder, name, fit="lscw"):
  x = pd.read_parquet(f"{folder}/errors.parquet")
  x = x[(x.fit == fit) & (x["T"] * 365 > rep.SHORT)]
  x = x[x.clock == rep.main_clock(x)]
  print(f"\n{name}, {fit}")
  for design, g in x.groupby("design", observed=True):
    e, p, o = (daily(g, v) for v in ("err", "power", "own"))
    d = p.assign(usual=e["strike"], own_rays=o["rays"], own_strike=o["strike"])
    d = d.dropna(axis=1, how="all").dropna()
    m = d.mean()
    lo, hi = blocks(d.rays.to_numpy(), d.usual.to_numpy(), d.index, 1)
    lo4, hi4 = blocks(d.rays.to_numpy(), d.usual.to_numpy(), d.index, 4)
    s1 = blocks(d.rays.to_numpy(), d["strike"].to_numpy(), d.index, 1)
    s4 = blocks(d.rays.to_numpy(), d["strike"].to_numpy(), d.index, 4)
    print(
      f"{design:10s} usual {m.usual:.3f}  V^2 at k {m.strike:.3f}  rays"
      f" {m.rays:.3f}  rays V^2 {m['rays-variance']:.3f}  normal"
      f" {m.get('normal', np.nan):.3f} | rays/usual"
      f" {m.rays / m.usual - 1:+.0%} [{lo:+.0%}, {hi:+.0%}], 4 weeks"
      f" [{lo4:+.0%}, {hi4:+.0%}] | rays/strike"
      f" {m.rays / m.strike - 1:+.0%} [{s1[0]:+.0%}, {s1[1]:+.0%}], 4 weeks"
      f" [{s4[0]:+.0%}, {s4[1]:+.0%}] | days"
      f" {(d.rays < d.usual).sum()}/{len(d)}, {(d.rays < d['strike']).sum()}"
      f" | true level: {m.own_strike:.3f} {m.own_rays:.3f}"
    )


if __name__ == "__main__":
  for arg in sys.argv[1:]:
    folder, name, fit = arg.split(",")
    show(folder, name, fit)
