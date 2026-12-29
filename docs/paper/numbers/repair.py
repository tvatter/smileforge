"""How much the repair changes the smiles of the main fit, on every day of a
data set, on the chain that hides nothing.

  PYTHONPATH=SRC python -B docs/paper/numbers/repair.py RESULTS [--workers N]

A fit whose smiles fail the check of arbitrage is changed until they pass
(smileforge.build). This program fits the smiles of `spx-2026` again, keeps
those from before the repair, and compares the implied volatilities of both at
the quotes that the fit uses. It writes RESULTS/repair.csv, which
make_numbers.py reads: quantiles over all quotes of the size of the change in
basis points of volatility, where a smile that does not change counts with
zeros, and the share of the smiles that change by more than MORE at some quote.
It also writes how far the final smiles are from the quotes at expiries more
than two weeks away, as svi_report.py does for raw SVI: the median distance from
the middle of the spread, in basis points, and the share of the quotes with the
smile inside the spread. It fails if a day does not have the number of repairs
that RESULTS stores. It takes about a minute.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest import mock

from experiments.benchmark.__main__ import load  # caps the threads: first

# isort: split
import numpy as np
import pandas as pd

from experiments.benchmark import rules_run
from experiments.benchmark.rules import Smile
from experiments.benchmark.rules_report import SHORT
from experiments.benchmark.rules_run import FITS, MAIN

DATA = "spx-2026"
QUANTILES = 0.5, 0.95, 0.99, 1.0
MORE = 1.0  # basis point


def day(key):
  """A row for each quote of the fit to a snapshot, with its expiry, the size of
  the change of the smile there and the distance of the final smile from the
  middle of the spread, both in basis points, and whether it is inside the
  spread; and the number of repairs."""
  market = load(key)
  _, t, e, _ = rules_run.chains(market)
  tau = next(iter(rules_run.clocks(market).values()))[e]
  q, trace = t[t.e.isin(e)], {}
  solve, cols = FITS[MAIN]
  traced = {MAIN: (partial(solve, trace=trace), cols)}
  with mock.patch.dict(FITS, traced):
    times = pd.Series(tau, e).loc[q.e].to_numpy()
    after, _, repairs = rules_run.smiles_of(MAIN, q, times)
  rows = []
  for i, (_, x) in enumerate(q.groupby("e")):
    k, T = x.k.to_numpy(), x["T"].to_numpy()
    before = Smile(trace["family"], trace["fitted"][i])
    iv, old = (smile(k)[0] / np.sqrt(T) for smile in (after[i], before))
    row = dict(expiry=i, far=365 * T > SHORT, size=1e4 * np.abs(iv - old))
    row["off"] = 1e4 * np.abs(iv - x.mid_iv.to_numpy())
    row["inside"] = ((x.iv_bid <= iv) & (iv <= x.iv_ask)).to_numpy()
    rows.append(pd.DataFrame(row))
  return pd.concat(rows).assign(snapshot=key), repairs


def main():
  parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
  parser.add_argument("results", type=lambda p: Path(p).expanduser())
  parser.add_argument("--workers", type=int, default=8)
  args = parser.parse_args()
  f = pd.read_parquet(args.results / f"rules-{DATA}" / "fits.parquet")
  f = f[(f.fit == MAIN) & (f.clock == "trading") & (f.design == "all")]
  f = f.set_index("snapshot").repairs
  with ProcessPoolExecutor(args.workers) as pool:
    x, repairs = zip(*pool.map(day, f.index, chunksize=2))
  off = np.flatnonzero(f.to_numpy() != np.array(repairs))
  if len(off):
    raise SystemExit(f"other repairs than in the run: {list(f.index[off])}")
  x = pd.concat(x)
  assert x.notna().all(axis=None)
  most = x.groupby(["snapshot", "expiry"])["size"].max()
  out = dict(days=len(f), repaired=(f > 0).mean(), quotes=len(x))
  out |= {f"q{100 * q:g}": x["size"].quantile(q) for q in QUANTILES}
  out |= dict(smiles=len(most), more=(most > MORE).mean())
  out |= dict(off=x.off[x.far].median(), inside=x.inside[x.far].mean())
  out = pd.Series(out, name=DATA)
  out.to_frame().T.to_csv(args.results / "repair.csv", index_label="data")
  print(out.to_string())


if __name__ == "__main__":
  main()
