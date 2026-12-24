"""Two checks of CVI's design on the development sets. Neither is an arm of
the benchmark, and this file can go without the rest noticing.

    python -m experiments.benchmark.cvi_checks knots|ask-only [--workers N]

Both score every held-out design of splits.py by the distance outside the
spread, in half-spreads, on the quotes that every model of the check prices:
the mean per snapshot, averaged over the snapshots. They write to
$SMILEFORGE_DATA/results/cvi-knots and cvi-ask-only, and print their tables.
The designs and the rule below were fixed before any run.

knots: CVI as fitted on crypto-dev and spx-dev, with three sets of knots,
each spanning the training quotes, with 0 among them, and rounded to
multiples of 1/64, the end knots outward:
- CVI: the default of fit_cvi, 15 knots evenly spaced in asinh(z);
- CVI-asinh20: 20 of them;
- CVI-quant20: 20 at quantiles of the quoted z, on each side of 0.
Rule: the lowest average of the two sets' scores over all the designs.

ask-only: what the quotes with an ask and no bid bring to CVI on spx-dev.
The paper keeps them, as it says that they carry information in the tails;
prep.py drops them for every model. CVI+asks and CVI+asks+ops are CVI and
CVI+ops with these quotes, out of the money, added to the training quotes
(`asks`), on the knots of CVI, which span the quotes with both sides only:
beyond them the penalty above the ask acts on the linear wing. The held-out
quotes are the same as without them, and the comparison is with CVI, CVI+ops
and LSCW (smileforge) without them. An ask-only quote between two held-out
quotes is held out with them, but one beyond the outermost quote always
trains, even where a design holds out the quotes next to it: all of the wing
design, and some strike blocks. CVI then sees information beyond the
held-out quotes that the other models do not, so its gain is an upper bound
on what these quotes bring. Nothing is selected.
"""

import argparse
import json

import numpy as np
import pandas as pd

from smileforge.build import _central
from smileforge.cvi import _knots

from . import black
from .__main__ import ROOT, keys, load
from .models import CVI, CVIOps, Smileforge, _train
from .report import DESIGNS, block_ci, iso_week


def normalized(prep):
  """z = k / (sigma* sqrt(T)) of CVI's training quotes, in fit_cvi's sigma*."""
  t = _train(prep).sort_values(["T", "k"])
  T, k, iv = t[["T", "k", "mid_iv"]].to_numpy().T
  _, e = np.unique(T, return_inverse=True)
  return k / np.sqrt(_central(T, k, T * iv**2))[e]


def quantile_knots(z, n=20):
  """n knots at quantiles of z on each side of 0, which is one of them; the
  sides share the n - 1 intervals in proportion to their quotes. The range
  and the rounding are those of fit_cvi's own knots, ties merged."""
  ends = _knots(z, 3)
  neg, pos = z[z < 0], z[z > 0]
  left = int(np.clip(round((n - 1) * len(neg) / len(z)), 1, n - 2))
  inner = np.r_[
    np.quantile(neg, np.linspace(0, 1, left + 1)[1:-1]),
    np.quantile(pos, np.linspace(0, 1, n - left)[1:-1]),
  ]
  return np.unique(np.r_[ends, np.round(64 * inner) / 64])


class Quantile(CVI):
  def run(self, prep, slices):
    self.options["knots"] = quantile_knots(normalized(prep))
    return super().run(prep, slices)


def load_asks(key):
  """load(key), and in its attribute asks the out-of-the-money quotes with an
  ask and no bid, which build_market drops: e, strike, side, ask."""
  market, df = load(key), pd.read_parquet(ROOT / key)
  exp = market.expiries
  df = df.merge(exp.reset_index()[["e", "expiry_utc"]], on="expiry_utc")
  df["side"] = np.where(df.strike < exp.spot.to_numpy()[df.e], "P", "C")
  df = df[(df.option_type == df.side) & (df.ask > 0) & ~(df.bid > 0)]
  market.asks = df.drop_duplicates(["e", "strike"])
  return market


def asks(prep):
  """Rows [T, k, mid IV, bid IV, ask IV] of the ask-only quotes that train:
  at the expiries that CVI fits, those not between two held-out targets."""
  g, x = prep.market.groups, prep.market.asks
  keep = np.zeros(len(x), bool)
  e, strike = x.e.to_numpy(), x.strike.to_numpy()
  for j in _train(prep).e.unique():
    order = np.argsort(g.strike[g.e == j].to_numpy())
    known = np.r_[True, prep.train[g.e == j][order], True]
    at = np.searchsorted(np.sort(g.strike[g.e == j]), strike[e == j])
    keep[e == j] = known[at] | known[at + 1]
  x, e = x[keep], e[keep]
  T, k = prep.T[e], np.log(x.strike.to_numpy() / prep.F[e])
  inside = np.expm1(k) * np.where(x.side == "P", 1, -1)
  price = x.ask.to_numpy() / prep.scale[e] - np.maximum(inside, 0)
  iv = np.sqrt(black.implied_w(k, price) / T)
  rows = np.c_[T, k, np.full((len(k), 2), np.nan), iv]
  return rows[np.isfinite(iv)]


class Asks(CVI):
  def quotes(self, prep):
    return np.r_[super().quotes(prep), asks(prep)]

  def run(self, prep, slices):
    self.options["knots"] = _knots(normalized(prep), 15)
    return super().run(prep, slices)


class AsksOps(Asks, CVIOps):
  pass


def knot_models():
  return [CVI(), CVI("CVI-asinh20", knots=20), Quantile("CVI-quant20")]


def ask_models():
  arms = [Smileforge(), CVI(), CVIOps()]
  return [*arms, Asks("CVI+asks"), AsksOps("CVI+asks+ops")]


# Sets, models, loader and the pairs of models compared, per check.
CHECKS = {
  "knots": (
    ("crypto-dev", "spx-dev"),
    knot_models,
    load,
    (("CVI-asinh20", "CVI"), ("CVI-quant20", "CVI")),
  ),
  "ask-only": (
    ("spx-dev",),
    ask_models,
    load_asks,
    (
      ("CVI+asks", "CVI"),
      ("CVI+asks+ops", "CVI+ops"),
      ("CVI+asks", "smileforge"),
      ("CVI+asks+ops", "smileforge"),
      ("CVI+ops", "smileforge"),
    ),
  ),
}


def scores(path):
  """One snapshot: mean distance per model and design, and over all the
  designs, on the quotes that every model prices; and the number of quotes,
  of those, and of each model's own."""
  t = pd.read_parquet(path, columns=["split", "fold", "model", "dist"])
  t = t[t.split != "full"]
  t["i"] = t.groupby(["split", "fold", "model"]).cumcount()
  d = t.pivot(index=["split", "fold", "i"], columns="model", values="dist")
  both = d.dropna()
  out = pd.concat(
    {"all": both.mean(), **{s: both.loc[s].mean() for s in DESIGNS}}, axis=1
  )
  return out, dict(quotes=len(d), common=len(both), **d.notna().sum())


def times(dest, name):
  """Per model: fits, failures, and medians of the time of the fit, of its
  solver and of all the stages (ms, under the run's parallel load)."""
  f = pd.concat(map(pd.read_parquet, sorted((dest / name).glob("*.fits*"))))
  st = f.status.map(lambda s: json.loads(s) if isinstance(s, str) else {})
  f["fit"] = st.map(lambda s: s.get("stages", {}).get("fit"))
  f["solver"] = st.map(lambda s: s.get("solve_ms"))
  f["stages"] = st.map(lambda s: sum(s.get("stages", {}).values()))
  g = f.groupby("model")
  out = g[["fit", "solver", "stages"]].median()
  return out.assign(fits=g.size(), failed=g.ok.apply(lambda x: (~x).sum()))


def tables(dest, name, pairs):
  """Print the tables of one set; the per-snapshot scores."""
  s, n = {}, {}
  for p in sorted((dest / name).glob("*.targets*")):
    s[p.name], n[p.name] = scores(p)
  s = pd.concat(s, names=["snapshot"]).swaplevel().sort_index()
  subsets = {name: s}
  if name == "crypto-dev":
    btc = s.index.get_level_values("snapshot").str.contains("BTC")
    subsets["btc-dev"] = s[btc]
  for label, x in subsets.items():
    size = x.index.get_level_values("snapshot").nunique()
    print(f"\n## {label}: {size} snapshots, mean distance\n")
    print(x.groupby("model").mean().to_markdown(floatfmt=".5f"))
    print("\nPaired difference [95% interval, whole ISO weeks resampled]\n")
    for a, b in pairs:
      d = x.loc[a] - x.loc[b]
      week = iso_week(d.index)
      ci = [block_ci(d[c].to_numpy(), week) for c in d]
      row = [
        f"{c} {m:+.5f} [{l:+.5f}, {u:+.5f}]" for c, (m, l, u) in zip(d, ci)
      ]
      print(f"{a} - {b}: " + "; ".join(row))
  print("\nquotes priced:", pd.DataFrame(n).sum(axis=1).to_dict(), "\n")
  print(times(dest, name).to_markdown(floatfmt=".1f"))
  return s


def main():
  from .run import run_many

  ap = argparse.ArgumentParser()
  ap.add_argument("check", choices=CHECKS)
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument("--limit", type=int)
  a = ap.parse_args()
  sets, models, loader, pairs = CHECKS[a.check]
  dest = ROOT / "results" / f"cvi-{a.check}"
  score = {}
  for name in sets:
    todo = keys(name)[: a.limit]
    for key, _, err in run_many(loader, todo, dest / name, models, a.workers):
      if err:
        print(key, err, flush=True)
    score[name] = tables(dest, name, pairs)["all"].groupby("model").mean()
  if a.check == "knots":
    t = pd.DataFrame(score)
    print("\n## Rule: the lowest average\n")
    print(t.assign(average=t.mean(axis=1)).to_markdown(floatfmt=".5f"))


if __name__ == "__main__":
  main()
