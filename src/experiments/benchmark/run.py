"""Fit every model on every design of a snapshot, score each stage of each fit
at the held-out quotes, and audit the fits to all quotes.

A run writes three tables per snapshot into its directory:

- fits: one row per fit, with the check that refused it (refused, "" for
  none), the one that rejected its slices as fitted (fitted_check), the
  repair's steps and the time of each step;
- errors: one row per fit, stage (stages.STAGES) and held-out expiry, with
  its quotes, those that the stage prices, and the sum of their errors. A
  refused fit has none, at any stage;
- audits: one row per fit to all quotes, as fitted and after the steps: the
  audit (audit.audit), and how close the surface is to these quotes (misfit).
"""

import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from smileforge.exact import clear_cache

from .audit import audit
from .models import build_models
from .prep import prepare, price_of
from .splits import all_splits
from .stages import drafts

STEPS = ("fit_ms", "certify_fitted_ms", "repair_ms", "certify_repaired_ms")
KEPT = ("refused", "fitted_check", "repairs", "ms", *STEPS, "solve_ms")
DESIGNS = ("full", "strike_block", "wing", "expiry")


def predict(s, prep, idx):
  """Implied volatility of the surface s at the quotes idx, NaN where it has
  none: outside its expiries, or where a slice has no positive variance."""
  t = prep.t.iloc[idx]
  e, k = t.e.to_numpy(), t.k.to_numpy()
  iv = np.full(len(idx), np.nan)
  for i in np.unique(e):
    if s.times[0] <= prep.T[i] <= s.times[-1]:
      iv[e == i] = s.iv(prep.T[i], k[e == i])
  return iv


def half_spread(t):
  """The unit of the errors: half the spread, at least half a tick."""
  return np.maximum(t.ask - t.bid, t.tick).to_numpy() / 2


def errors(prep, idx, iv, truth=None):
  """The errors of iv at the quotes idx: how far its price is outside the
  spread, in half-spreads, or the squared difference to the true volatility,
  in basis points, if there is one."""
  if truth is not None:
    return (1e4 * (iv - truth)) ** 2
  t = prep.t.iloc[idx]
  P = np.where(np.isfinite(iv), price_of(prep, idx, iv), np.nan)
  out = np.maximum(t.bid.to_numpy() - P, P - t.ask.to_numpy())
  return np.maximum(out, 0) / half_spread(t)


def misfit(s, prep):
  """At all quotes of prep that s prices: the mean error, and the share of
  prices inside the spread, in percent."""
  every = np.arange(len(prep.t))
  x = errors(prep, every, predict(s, prep, every))
  x = x[np.isfinite(x)]
  return dict(misfit=x.mean(), inside=100 * np.mean(x == 0))


def run_snapshot(market, models, designs=DESIGNS):
  """The tables of a run on one snapshot."""
  fits, scores, audits = [], [], []
  none = np.zeros(len(market.groups), bool)
  splits = [("full", 0, none), *all_splits(market.groups, market.expiries)]
  for split, fold, test in splits:
    if split not in designs:
      continue
    prep, idx = prepare(market, ~test), np.flatnonzero(test)
    t, truth = prep.t.iloc[idx], None
    if market.truth is not None:
      s = SimpleNamespace(times=(0, np.inf), iv=market.truth.iv)
      truth = predict(s, prep, idx)
    for model in models:
      clear_cache()  # no fit takes the proofs of another
      f = model.fit(prep)
      row = dict(split=split, fold=fold, model=model.name)
      fits.append(row | dict(quotes=len(idx)) | {c: f.get(c) for c in KEPT})
      for stage, s in drafts(f).items():
        if split == "full" and stage in ("fit", "final"):
          found = audit(s, prep) | misfit(s, prep)
          audits.append(row | dict(stage=stage) | found)
        elif split != "full" and not f["refused"]:
          x = errors(prep, idx, predict(s, prep, idx), truth)
          g = pd.Series(x).groupby([t.e.to_numpy(), t["T"].to_numpy()])
          x = g.agg(["size", "count", "sum"]).reset_index()
          x.columns = ["e", "T", "quotes", "priced", "error"]
          scores.append(x.assign(**row, stage=stage))
  return dict(
    errors=pd.concat(scores, ignore_index=True) if scores else pd.DataFrame(),
    audits=pd.DataFrame(audits),
    fits=pd.DataFrame(fits),
  )


def _worker(args):
  load, key, out, spec, designs = args
  try:
    tables = run_snapshot(load(key), build_models(spec), designs)
  except Exception:
    return key, traceback.format_exc()
  for name, x in tables.items():  # fits last: it says that the key is done
    x.assign(snapshot=key).to_parquet(_path(out, key, name), index=False)
  return key, None


def _path(out, key, name):
  return Path(out) / f"{key.replace('/', '_')}.{name}.parquet"


def run_many(load, keys, out, spec="default", workers=6, designs=DESIGNS):
  """Run the snapshots that `out` does not have yet, and yield each key with
  its error, None if it went well."""
  Path(out).mkdir(parents=True, exist_ok=True)
  todo = [k for k in keys if not _path(out, k, "fits").exists()]
  jobs = [(load, k, out, spec, designs) for k in todo]
  with ProcessPoolExecutor(workers) as ex:
    yield from ex.map(_worker, jobs)
