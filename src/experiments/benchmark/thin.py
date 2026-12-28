"""Thin markets: the fits to a few wide quotes per expiry, taken from a chain.

Of each expiry with at least twice as many quotes as KEPT, only these are kept,
evenly spaced by rank from the first strike to the last. Their spreads become
WIDE times as wide, in volatility, and each mid is drawn uniformly so that the
original bid and ask stay inside: a wide quote around a tight market. A quote
whose bid volatility is then not positive has no bid, and is dropped. The draws
are the same for every model; forwards and discounts stay those of the chain.

Each surface, after the steps, is compared with the chain it comes from, at
the expiries of the fit and between the outermost quotes that it saw:

- error: the mean distance of its volatility to the mids of the quotes that
  were left out, in basis points, over the quotes of the snapshot;
- peaks: the slices whose density of log K/F has two peaks or more, each at
  least PROMINENCE of the largest above the valleys next to it. One is what a
  smile without an event shows; more are wiggles that the quotes do not
  settle.

Both fits of CVI take their anchor from a first fit (models.anchored).

Next to them, for kept = 0, the fits to the whole chain: peaks alone.
"""

import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .audit import density
from .models import anchored, build_models
from .prep import prepare
from .report import fmt, thinned
from .run import predict
from .stages import variance

KEPT = (5, 10)  # quotes per expiry
WIDE = 3
PROMINENCE = 0.05


def thin(prep, kept, rng):
  """prep with `kept` quotes per expiry to train on, and the quotes that were
  left out between them."""
  t = prep.t
  train, between = np.zeros(len(t), bool), np.zeros(len(t), bool)
  seen = np.isfinite(t.mid_iv.to_numpy())
  for e in np.unique(t.e):
    i = np.flatnonzero(seen & (t.e.to_numpy() == e))
    if len(i) < 2 * kept:
      continue
    i = i[np.argsort(t.k.to_numpy()[i])]
    at = np.round(np.linspace(0, len(i) - 1, kept)).astype(int)
    train[i[at]], between[i] = True, True
  u, err = rng.uniform(-1, 1, len(t)), t.err.to_numpy()
  iv = t.mid_iv.to_numpy() + u * (WIDE - 1) * err
  err = WIDE * err
  train &= iv > err
  t = t.assign(mid_iv=iv, err=err, iv_bid=iv - err, iv_ask=iv + err)
  return replace(prep, t=t, train=train), np.flatnonzero(between & ~train)


def peaks(s, i, lo, hi):
  """The number of peaks of the density of slice i of s on [lo, hi]."""
  k = np.linspace(lo, hi, 2001)
  w, w1, w2 = (x[0] for x in variance(s, k, [i]))
  d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
  p = density(k, w, w1, w2) * np.exp(-(d2**2) / 2) / np.sqrt(w)
  p = np.r_[0, p / p.max(), 0]  # an end can be a peak
  return len(find_peaks(p, prominence=PROMINENCE)[0])


def thinning(load, spec, key):
  """The rows of one snapshot, one per model and number of quotes kept."""
  market = load(key)
  whole = prepare(market, np.ones(len(market.groups), bool))
  mid = whole.t.mid_iv.to_numpy()
  rng = np.random.default_rng([1, zlib.crc32(key.encode())])
  cases = [(0, whole, np.array([], int))]
  cases += [(n, *thin(whole, n, rng)) for n in KEPT]
  models = [
    replace(m, run=partial(anchored, m.run)) if "CVI" in m.name else m
    for m in build_models(spec)
  ]
  rows = []
  for n, prep, left in cases:
    t = prep.t[prep.train & np.isfinite(prep.t.mid_iv.to_numpy())]
    ends = t.groupby("T").k.agg(["min", "max"])
    for model in models if len(t) else ():
      f = model.fit(prep)
      row = dict(snapshot=key, kept=n, model=model.name, refused=f["refused"])
      if not f["refused"]:
        s = f["surface"]
        iv = predict(s, whole, left)
        # Not beyond the outermost quotes, if one of these lost its bid.
        q = whole.t.iloc[left]
        lo, hi = ends.reindex(q["T"]).to_numpy().T
        iv = np.where((q.k > lo) & (q.k < hi), iv, np.nan)
        off = np.abs(iv - mid[left])
        own = [(i, *ends.loc[T]) for i, T in enumerate(s.times)]
        many = [peaks(s, *x) > 1 for x in own if x[1] < x[2]]
        row |= dict(error=1e4 * np.nanmean(off) if n else np.nan)
        row |= dict(slices=len(many), peaked=sum(many))
      rows.append(row)
  return rows


def run(load, keys, spec, path, workers=6):
  """Write the rows of the snapshots `keys` to the table `path`."""
  with ProcessPoolExecutor(workers) as ex:
    parts = ex.map(partial(thinning, load, spec), keys)
    t = pd.DataFrame([row for rows in parts for row in rows])
  path.parent.mkdir(parents=True, exist_ok=True)
  t.to_parquet(path, index=False)
  print(fmt(thinned(t).reset_index()))
