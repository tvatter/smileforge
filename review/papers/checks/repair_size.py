"""How far does the repair move the volatilities at the quotes?

The four fits of the note to all quotes of the S&P 500, July to December 2025.

Usage, from the root of the repository at d47f142, with SMILEFORGE_DATA set and
src on PYTHONPATH:
  python review/papers/checks/repair_size.py run FOLDER [FIRST LAST]
  python review/papers/checks/repair_size.py report FOLDER
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import default
from experiments.benchmark.prep import prepare, price_of
from experiments.benchmark.run import half_spread, predict
from experiments.benchmark.stages import drafts

SET = "spx-test"


def one_day(key):
  market = load(key)
  prep = prepare(market, np.ones(len(market.groups), bool))
  rows = np.flatnonzero(np.isfinite(prep.t.mid_iv))
  quotes = prep.t.iloc[rows]
  out = []
  for model in default():
    stages = drafts(model.fit(prep))
    if "repair" not in stages:
      continue
    vols = [predict(stages[s], prep, rows) for s in ("fit", "repair")]
    prices = [price_of(prep, rows, v) for v in vols]
    deviations = quotes.k / (vols[0] * np.sqrt(quotes["T"]))
    move = dict(
      day=key,
      model=model.name,
      deviations=deviations.to_numpy(),
      points=1e4 * np.abs(vols[1] - vols[0]),
      spreads=np.abs(prices[1] - prices[0]) / half_spread(quotes),
    )
    out.append(pd.DataFrame(move))
  return pd.concat(out, ignore_index=True)


def run(folder, first=0, last=None):
  folder.mkdir(parents=True, exist_ok=True)
  days = keys(SET)[first:last]
  with ProcessPoolExecutor(2) as pool:
    rows = pd.concat(pool.map(one_day, days), ignore_index=True)
  rows.to_parquet(folder / f"{first:03d}.parquet", index=False)
  print(f"{len(days)} days, {len(rows)} rows")


def report(folder):
  files = sorted(folder.glob("*.parquet"))
  rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
  near = rows[rows.deviations.abs() < 1]
  by, by_near = (x.groupby("model") for x in (rows, near))
  table = pd.DataFrame(
    {
      "median (bp)": by.points.median(),
      "99% (bp)": by.points.quantile(0.99),
      "99% near the money (bp)": by_near.points.quantile(0.99),
      "largest (bp)": by.points.max(),
      "largest (half-spreads)": by.spreads.max(),
    }
  )
  print(f"{rows.day.nunique()} days, {len(rows)} moves")
  print(table.round(2).to_string())


if __name__ == "__main__":
  command, folder, *days = sys.argv[1:]
  if command == "run":
    run(Path(folder), *map(int, days))
  else:
    report(Path(folder))
