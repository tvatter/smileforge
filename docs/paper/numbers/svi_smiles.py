"""The raw SVI smiles of a data set, on every chain that the benchmark fits: the
paper's conditions, the crossings, and the distance from the quotes.

  PYTHONPATH=SRC python -B docs/paper/numbers/svi_smiles.py DATA OUT
    [--workers N] [--limit N]

It writes two tables into the new directory OUT. `smiles` has a row for each
smile of each chain: the conditions of the paper, decided at every strike by
svi.conditions, whether the smile crossed the next one after the first step of
the fit, whether the second step changed it, and by how much at most at its
quotes, in basis points of volatility. `quotes` has a row for each quote of the
chain that hides nothing: its distance from the smile in basis points, whether
the smile is inside the spread, and the change of the second step there.

Times count in the main clock. The smiles are the same on the others, because
the fit sees only total volatilities and the order of the expiries.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.benchmark.__main__ import keys, load  # caps the threads: first

# isort: split
import numpy as np
import pandas as pd

from experiments.benchmark import rules_run
from experiments.benchmark.svi import conditions, crossings, fit_svi


def day(key):
  """The rows of `smiles` and `quotes` of one snapshot."""
  market = load(key)
  prep, t, e, designs = rules_run.chains(market)
  tau = next(iter(rules_run.clocks(market).values()))[e]
  smiles, quotes = [], []
  if (np.diff(tau) <= 0).any():
    return smiles, quotes
  _, cols = rules_run.FITS[rules_run.THIRD]
  for design, (kept, _) in designs.items():
    q = t[t.e.isin(e[kept])]
    times = pd.Series(tau, e).loc[q.e].to_numpy()
    scale = np.sqrt(q["T"].to_numpy() / times)[:, None]
    try:
      r = fit_svi(np.c_[times, q.k, q[cols].to_numpy() * scale])
    except (ValueError, ArithmeticError):  # rules_run counts these
      continue
    crossed = set(crossings(r.alone))
    parts = [x for _, x in q.groupby("e")]
    for i, (old, new, x) in enumerate(zip(r.alone, r.surface.slices, parts)):
      k, T = x.k.to_numpy(), prep.T[x.e.iloc[0]]
      iv, before = (s(k)[0] / np.sqrt(T) for s in (new, old))
      change = 1e4 * np.abs(iv - before)
      at = dict(snapshot=key, design=design, e=int(x.e.iloc[0]), T=T)
      moved = new.raw != old.raw
      row = dict(at, crossed=i in crossed, moved=moved, change=change.max())
      smiles.append(row | conditions(new))
      if design == "all":
        inside = (x.iv_bid <= iv) & (iv <= x.iv_ask)
        off = 1e4 * np.abs(iv - x.mid_iv.to_numpy())
        quotes.append(
          pd.DataFrame(dict(at, k=k, off=off, inside=inside, change=change))
        )
  return smiles, quotes


def main():
  parser = argparse.ArgumentParser(description=__doc__.partition("\n\n")[0])
  parser.add_argument("data")
  parser.add_argument("out", type=lambda p: Path(p).expanduser())
  parser.add_argument("--workers", type=int, default=6)
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  args.out.mkdir(parents=True)
  with ProcessPoolExecutor(args.workers) as pool:
    parts = list(pool.map(day, keys(args.data)[: args.limit], chunksize=2))
  smiles = pd.DataFrame([row for rows, _ in parts for row in rows])
  quotes = pd.concat([x for _, xs in parts for x in xs], ignore_index=True)
  smiles.to_parquet(args.out / "smiles.parquet", index=False)
  quotes.to_parquet(args.out / "quotes.parquet", index=False)
  print(smiles.groupby("design").mean(numeric_only=True).to_string())


if __name__ == "__main__":
  main()
