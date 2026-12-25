"""How far a surface moves when each mid is redrawn between its bid and its
ask.

A draw replaces every mid by a price uniform between bid and ask, the same
draws for every model. Bids, asks, weights, forwards and discounts stay. The
move is the mean change of the price of the surface at the quotes, in
half-spreads, from the fit to the mids to the fits to the redrawn ones: over
all quotes (all), and over those that the wings design holds out (wing). A
surface through every mid moves by 0.5. Refused fits are left out and counted
(failed).
"""

import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd

from . import black
from .models import build_models
from .prep import prepare, price_of
from .report import fmt, moves
from .run import half_spread, predict
from .splits import wings


def redraw(prep, rng):
  """prep with each mid volatility replaced by that of a price uniform between
  bid and ask. The mid stays where this price has no volatility."""
  t = prep.t
  P = (t.bid + rng.uniform(size=len(t)) * (t.ask - t.bid)).to_numpy()
  P, k = P / prep.scale[t.e], t.k.to_numpy()
  itm = (t.side == "C").to_numpy() != (k >= 0)
  w = black.implied_w(k, P - np.where(itm, np.abs(np.expm1(k)), 0))
  iv = np.sqrt(w / t["T"].to_numpy())
  iv = np.where(np.isfinite(iv * t.mid_iv), iv, t.mid_iv)
  return replace(prep, t=t.assign(mid_iv=iv))


def redrawn(load, spec, redraws, key):
  """The moves of the models of spec on one snapshot, a row per model."""
  market = load(key)
  prep = prepare(market, np.ones(len(market.groups), bool))
  idx = np.flatnonzero(np.isfinite(prep.t.mid_iv))
  wing = np.logical_or(*(m for _, _, m in wings(market.groups)))[idx]
  rng = np.random.default_rng([0, zlib.crc32(key.encode())])
  draws = [prep, *(redraw(prep, rng) for _ in range(redraws))]
  rows = []
  for model in build_models(spec):
    P = np.full((len(draws), len(idx)), np.nan)
    for i, q in enumerate(draws):
      f = model.fit(q)
      if not f["refused"]:
        P[i] = price_of(prep, idx, predict(f["surface"], prep, idx))
    d = pd.DataFrame(np.abs(P[1:] - P[0]) / half_spread(prep.t.iloc[idx]))
    row = dict(snapshot=key, model=model.name)
    row |= dict(all=d.stack().mean(), wing=d.loc[:, wing].stack().mean())
    rows.append(row | dict(failed=np.isnan(P).all(axis=1).sum()))
  return rows


def stability(load, keys, spec, path, workers=6, redraws=4):
  """Write the moves on the snapshots `keys` to the table `path`."""
  with ProcessPoolExecutor(workers) as ex:
    parts = ex.map(partial(redrawn, load, spec, redraws), keys)
    t = pd.DataFrame([row for rows in parts for row in rows])
  path.parent.mkdir(parents=True, exist_ok=True)
  t.to_parquet(path, index=False)
  print(fmt(moves(t).reset_index()))
