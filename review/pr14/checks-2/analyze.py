"""analyze.py FOLDER [near]: what score.py wrote.

Errors by chain and rule beyond two weeks, or within them with `near`, with
95% intervals that resample weeks, the share of days with arbitrage, and
White's rule with rays as its fallback."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from experiments.benchmark import rules_report as rep

root, near = Path(sys.argv[1]), len(sys.argv) > 2


def read(name):
  return pd.concat(
    [pd.read_parquet(f) for f in sorted(root.glob(f"*/{name}.parquet"))],
    ignore_index=True,
  )


x, gaps = read("errors"), read("gaps")
far = x["T"] * 365 > rep.SHORT
x = x[~far if near else far].copy()
x["e_"] = x.power
usual = x[x.rule == "strike"].assign(rule="usual", e_=lambda t: t.err)
x = pd.concat([x, usual])
# White's rule where its pair has no arbitrage at any weight, else rays.
gaps["bad_white"] = np.minimum(gaps.g_white, gaps.growth_white) < -1e-9
key = ["snapshot", "design", "T0", "T1"]
bad = gaps.set_index(key).bad_white
at = pd.MultiIndex.from_frame(x[key])
fails = bad.reindex(at).to_numpy()
both = x[((x.rule == "white") & ~fails) | ((x.rule == "rays") & fails)]
x = pd.concat([x, both.assign(rule="hybrid")])


def interval(a, b, days, n=10_000):
  t = pd.to_datetime(days)
  w = ((t - t.min()).days // 7).to_numpy()
  w = np.unique(w, return_inverse=True)[1]
  s = np.array([np.bincount(w, y) for y in (a, b)])
  draw = np.random.default_rng(0).integers(0, s.shape[1], (n, s.shape[1]))
  A, B = s[:, draw].sum(axis=2)
  return np.percentile(A / B - 1, [2.5, 97.5])


x["chain"] = x.design.str.replace(r"^cycle-\d$", "cycle", regex=True)
for chain, c in x.groupby("chain", observed=True):
  g = c.groupby(["design", "day", "rule"], observed=True)[["e_", "n"]].sum()
  d = (g.e_ / g.n).groupby(["day", "rule"]).mean().unstack("rule").dropna()
  print(f"\n{chain}: {len(d)} days")
  rays = d.rays.to_numpy()
  for rule in d.mean().sort_values().index:
    lo, hi = interval(rays, d[rule].to_numpy(), d.index)
    print(
      f"  {rule:14s}{d[rule].mean():.3f}   rays against it"
      f" {rays.mean() / d[rule].mean() - 1:+.0%} [{lo:+.0%}, {hi:+.0%}]"
    )
  if chain == "cycle":
    print("  by cycle:")
    print(
      (g.e_ / g.n)
      .groupby(["design", "rule"])
      .mean()
      .unstack("rule")[
        [
          "rays",
          "usual",
          "strike",
          "white",
          "normal",
          "quantiles",
          "rays-log",
          "rays-variance",
        ]
      ]
      .round(3)
      .to_string()
    )
gaps["chain"] = gaps.design.str.replace(r"^cycle-\d$", "cycle", regex=True)
print(
  "\nshare of the days (%) with arbitrage at some weight, in brackets"
  " between quoted strikes; pairs"
)
for chain, g in gaps.groupby("chain", observed=True):
  out = []
  for rule in ("rays", "strike", "white", "shape", "d1", "d2", "rays-log"):
    if f"g_{rule}" not in g:
      continue
    v, w = g[f"g_{rule}"], g[f"inner_{rule}"]
    if f"growth_{rule}" in g:
      v = np.minimum(v, g[f"growth_{rule}"])
      w = np.minimum(w, g[f"growth_inner_{rule}"])
    b, q = v < -1e-9, w < -1e-9
    out.append(
      f"{rule} {b.groupby(g.snapshot).any().mean():.0%}"
      f" ({q.groupby(g.snapshot).any().mean():.0%}) {b.sum()}/{len(b)}"
    )
  print(f"  {chain}: " + "; ".join(out))
if "near" in gaps:
  print(
    "largest V^2 - k V V'",
    gaps[[c for c in gaps if c in ("near", "reach")]].max().to_dict(),
  )
