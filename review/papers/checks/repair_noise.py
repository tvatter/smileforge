"""Does the repair add noise? Every mid is redrawn between its bid and its ask.

The same draws go to each fit with and without the repair: 14 days of the
S&P 500 between July and December 2025, four draws a day.

Usage, from the root of the repository at d47f142, with SMILEFORGE_DATA set and
src on PYTHONPATH:
  python review/papers/checks/repair_noise.py [NUMBER OF DAYS]
"""

import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiments.benchmark.__main__ import keys, load
from experiments.benchmark.models import default
from experiments.benchmark.prep import prepare, price_of
from experiments.benchmark.run import half_spread, predict
from experiments.benchmark.stability import redraw
from experiments.benchmark.stages import drafts

DRAWS = 4


def one_day(key):
  market = load(key)
  prep = prepare(market, np.ones(len(market.groups), bool))
  rows = np.flatnonzero(np.isfinite(prep.t.mid_iv))
  spreads = half_spread(prep.t.iloc[rows])
  rng = np.random.default_rng([0, zlib.crc32(key.encode())])
  samples = [prep, *(redraw(prep, rng) for _ in range(DRAWS))]
  out = []
  for model in default():
    fits = [drafts(model.fit(sample)) for sample in samples]
    for stage in ("fit", "repair"):
      prices = []
      for fit in fits:
        vols = predict(fit[stage], prep, rows) if stage in fit else np.nan
        price = price_of(prep, rows, np.where(np.isfinite(vols), vols, 0.01))
        prices.append(np.where(np.isfinite(vols), price, np.nan))
      moves = np.abs(np.array(prices[1:]) - prices[0]) / np.array(spreads)
      out.append(dict(model=model.name, stage=stage, move=np.nanmean(moves)))
  return out


if __name__ == "__main__":
  number = int(sys.argv[1]) if len(sys.argv) > 1 else None
  days = keys("spx-test")[4::9][:number]
  with ProcessPoolExecutor(2) as pool:
    rows = [row for day in pool.map(one_day, days) for row in day]
  table = pd.DataFrame(rows).groupby(["model", "stage"], sort=False).move.mean()
  print(f"{len(days)} days, mean move in half-spreads")
  print(table.unstack().round(4).to_string())
