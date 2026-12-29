"""The fitted smiles themselves, on every chain that the benchmark fits: the
paper's conditions, their densities, and the distance from the quotes.

  PYTHONPATH=SRC python -B docs/paper/numbers/smiles.py DATA... --out RESULTS
    [--workers N] [--limit N]

It writes RESULTS/smiles-DATA.csv for each data set, with a row for each fit:

- fits, failed: the fits, and those without a solution;
- smiles, and those among them with a negative density at some strike
  (negative), and those that do not satisfy the condition of the paper's theorem
  on averages of V at every strike (without_volatility), that of the theorem on
  averages of V^2 (without_variance), or either (without). For raw SVI all this
  is decided at every strike (svi.conditions), for CVI on a dense grid;
- quotes, and the median distance of the smile from the middle of the spread in
  basis points of volatility (off) and the share of the quotes with the smile
  inside the spread (inside), on the chain that hides nothing, at expiries more
  than two weeks away.

Times count in the main clock.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.benchmark.__main__ import (  # caps the threads: first
  check_manifest,
  keys,
  load,
)

# isort: split
import numpy as np
import pandas as pd

from experiments.benchmark import rules_run, svi
from experiments.benchmark.rules import BOUND
from experiments.benchmark.rules_log import CONVEX, g_of, grid
from experiments.benchmark.rules_report import SHORT

FITS = rules_run.MAIN, rules_run.SECOND


def conditions(smile):
  """Those of svi.conditions for a smile of either fit."""
  if isinstance(smile, svi.SVI):
    return svi.conditions(smile)
  k = grid(smile)
  v, p, c = smile.jet(k)
  w, w1, w2, g = v * v, 2 * v * p, 2 * (p * p + v * c), g_of(smile, k)
  wing = (k * w1 >= -1e-12) & (2 * g >= w2 - CONVEX) & (w2 >= -CONVEX)
  most = 48 - 4 * w + 4 * np.sqrt(w * w - 12 * w + 144)
  return dict(
    density=bool((g >= -1e-9).all()),
    volatility=bool(((w - k * w1 / 2 <= BOUND) | wing).all()),
    variance=bool((-k * w1 <= most).all()),
  )


def day(key):
  """For one snapshot, a row for each fit of a chain, one for each smile, and
  the distances and places of the quotes by fit."""
  market = load(key)
  _, t, e, designs = rules_run.chains(market)
  tau = next(iter(rules_run.clocks(market).values()))[e]
  fits, smiles, quotes = [], [], {fit: [] for fit in FITS}
  if (np.diff(tau) <= 0).any():
    return fits, smiles, quotes
  for design, (kept, _) in designs.items():
    q = t[t.e.isin(e[kept])]
    times = pd.Series(tau, e).loc[q.e].to_numpy()
    for fit in FITS:
      try:
        found = rules_run.smiles_of(fit, q, times)
      except (ValueError, ArithmeticError):  # rules_run counts these
        fits.append(dict(fit=fit, failed=True))
        continue
      fits.append(dict(fit=fit, failed=False))
      smiles += [dict(fit=fit, **conditions(s)) for s in found]
      if design == "all":
        for smile, (_, x) in zip(found, q.groupby("e"), strict=True):
          if 365 * x["T"].iloc[0] > SHORT:
            iv = smile(x.k.to_numpy())[0] / np.sqrt(x["T"].to_numpy())
            off = 1e4 * np.abs(iv - x.mid_iv.to_numpy())
            inside = (x.iv_bid <= iv) & (iv <= x.iv_ask)
            quotes[fit].append(np.array([off, inside]))
  return fits, smiles, quotes


def rows(parts):
  """The row of each fit, from the results of `day`."""
  f, s = (pd.DataFrame([r for p in parts for r in p[i]]) for i in (0, 1))
  for fit in FITS:
    g, x = f[f.fit == fit], s[s.fit == fit]
    off, inside = np.hstack([y for *_, q in parts for y in q[fit]])
    either = x.volatility.astype(bool) | x.variance.astype(bool)
    yield dict(
      fit=fit,
      fits=len(g),
      failed=int(g.failed.sum()),
      smiles=len(x),
      negative=int((~x.density.astype(bool)).sum()),
      without_volatility=int((~x.volatility.astype(bool)).sum()),
      without_variance=int((~x.variance.astype(bool)).sum()),
      without=int((~either).sum()),
      quotes=len(off),
      off=np.median(off),
      inside=inside.mean(),
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
  parser.add_argument("data", nargs="+")
  parser.add_argument(
    "--out", type=lambda p: Path(p).expanduser(), required=True
  )
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  for ds in args.data:
    snapshots = keys(ds)[: args.limit]
    check_manifest(snapshots)
    with ProcessPoolExecutor(args.workers) as pool:
      parts = list(pool.map(day, snapshots, chunksize=2))
    out = pd.DataFrame(rows(parts)).assign(data=ds).set_index("data")
    out.to_csv(args.out / f"smiles-{ds}.csv", mode="x")
    print(out.to_string(), flush=True)


if __name__ == "__main__":
  main()
