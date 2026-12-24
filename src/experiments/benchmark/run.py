"""Run every model on every split of a snapshot; record per-target and per-fit
rows.

A failed fit (exception or Fitted.ok False) yields no predictions: its test
targets count as unavailable, never as predictions from another surface.

For a successful fit of a certified arm, the surfaces after the stages of
its pipeline (stages.SCORED) are scored on the same targets after the fit,
outside its timer, into per-stage target rows (column stage; "final" is
the published surface, the rows of the targets themselves), and whether
each certifies goes to the fit's row (certifies_{stage}).
"""

from __future__ import annotations

import contextlib
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from smileforge.exact import clear_cache

from . import audit as audit_mod
from . import splits as splits_mod
from .models import plain
from .prep import prepare, price_of
from .stages import drafts

MATURITY = [0, 7, 30, 90, 365, 1e9]
MLABEL = ["<7d", "7-30d", "30-90d", "90d-1y", ">1y"]


def _strata(prep_full):
  t = prep_full.t
  sig = prep_full.sigma_star[t.e]
  z = t.k.to_numpy() / (sig * np.sqrt(t["T"].to_numpy()))
  region = np.where(
    np.abs(z) <= 1, "core", np.where(np.abs(z) <= 2.5, "shoulder", "wing")
  )
  side = np.where(t.k.to_numpy() < 0, "put", "call")
  mat = pd.cut(t["T"] * 365, MATURITY, labels=MLABEL, right=False).astype(str)
  return (
    z,
    np.char.add(np.char.add(side.astype(str), "-"), region.astype(str)),
    mat,
  )


def pillar_sigma(prep, fitted):
  """ATM vol at each fitted expiry, for the audit's grid. A model may skip
  expiries (CVI needs five training quotes), so its pillars can be fewer
  than the expiries with a training quote."""
  p = np.asarray(fitted.pillars, float)
  return prep.sigma_star[np.abs(prep.T[:, None] - p[None, :]).argmin(axis=0)]


def _predict(prep, idx, fitted):
  """IV of fitted at the targets idx; NaN where it does not price."""
  iv = np.full(len(idx), np.nan)
  t = prep.t.iloc[idx]
  for e in np.unique(t.e):
    m = (t.e == e).to_numpy()
    with np.errstate(all="ignore"), contextlib.suppress(Exception):
      iv[m] = fitted.iv(prep.T[e], t.k.to_numpy()[m])
  return iv


def _scored(base, half, prep, idx, iv):
  """Target rows: base, and the price, IV, inside and distance (in
  half-spreads) of the predictions iv."""
  with np.errstate(all="ignore"):
    P = price_of(prep, idx, np.where(np.isfinite(iv), iv, 0.0))
  P = np.where(np.isfinite(iv), P, np.nan)
  B, A = base["bid"], base["ask"]
  row = dict(base, pred=P)
  row.update(
    pred_iv=iv,
    inside=(P >= B) & (P <= A),
    dist=np.maximum.reduce([B - P, np.zeros_like(P), P - A]) / half,
  )
  if "true_iv" in base:  # last, as before
    row["true_iv"] = row.pop("true_iv")
  return pd.DataFrame(row)


def run_snapshot(market, models, snapshot_id, splits=None, do_audit=True):
  g = market.groups
  full = prepare(market, np.ones(len(g), bool))
  z, region, mat = _strata(full)
  designs = [("full", 0, np.zeros(len(g), bool))]
  designs += (
    splits_mod.all_splits(g, market.expiries) if splits is None else splits
  )
  targets, fits, staged = [], [], []
  for name, fold, test in designs:
    t0 = time.perf_counter()
    prep = prepare(market, ~test)
    prep_ms = (time.perf_counter() - t0) * 1e3
    idx = np.flatnonzero(test)
    for model in models:
      rec = dict(
        snapshot=snapshot_id,
        source=market.source,
        underlying=market.underlying,
        split=name,
        fold=fold,
        model=model.name,
        family=model.family,
        guarantee=model.guarantee,
        time_interp=model.time_interp,
        n_train=int((~test).sum()),
        n_test=len(idx),
        prep_ms=prep_ms,
      )
      clear_cache()  # no model reuses another's proofs
      t1 = time.perf_counter()
      try:
        fitted = model.fit(prep)
        rec["fit_ms"] = (time.perf_counter() - t1) * 1e3
        rec["ok"] = bool(fitted.ok)
        rec["status"] = json.dumps(plain(fitted.status), default=str)
      except Exception as exc:
        rec["fit_ms"] = (time.perf_counter() - t1) * 1e3
        rec["ok"], fitted = False, None
        rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
        rec["error_class"] = type(exc).__name__
      iv = np.full(len(idx), np.nan)
      if fitted is not None and rec["ok"] and len(idx):
        iv = _predict(prep, idx, fitted)
      rec["n_pred"] = int(np.isfinite(iv).sum())
      # After the fit and its timer: the surfaces after each stage.
      stage_iv = {}
      for stage, (draft, ok) in (drafts(fitted) if fitted else {}).items():
        rec[f"certifies_{stage}"] = ok
        if len(idx):
          stage_iv[stage] = (
            iv if stage == "final" else _predict(prep, idx, draft)
          )
      if name == "full" and do_audit and rec["ok"]:
        t2 = time.perf_counter()
        try:
          a = audit_mod.audit(fitted, pillar_sigma(prep, fitted))
          for c in ("bounds", "slope", "convexity", "calendar"):
            rec[f"audit_{c}_n"] = a[c]["count"]
            rec[f"audit_{c}_worst"] = a[c]["worst"]
            rec[f"audit_{c}_checks"] = a[c]["checks"]
          rec["audit_unavailable"] = a["unavailable"]
          rec["audit_points"] = a["points"]
        except Exception as exc:
          rec["audit_error"] = f"{type(exc).__name__}: {exc}"[:200]
        rec["audit_ms"] = (time.perf_counter() - t2) * 1e3
      fits.append(rec)
      if not len(idx):
        continue
      t = prep.t.iloc[idx]
      B, A = t.bid.to_numpy(), t.ask.to_numpy()
      base = dict(
        snapshot=snapshot_id,
        split=name,
        fold=fold,
        model=model.name,
        e=t.e.to_numpy(),
        T=t["T"].to_numpy(),
        k=t.k.to_numpy(),
        z=z[idx],
        region=region[idx],
        maturity=mat[idx],
        side=t.side.to_numpy(),
        bid=B,
        ask=A,
        pred=None,
        mid_iv=t.mid_iv.to_numpy(),
      )
      if market.truth is not None:
        tv = np.full(len(idx), np.nan)
        for e in np.unique(t.e):
          m = (t.e == e).to_numpy()
          tv[m] = market.truth.iv(prep.T[e], t.k.to_numpy()[m])
        base["true_iv"] = tv
      half = np.maximum((A - B) / 2, t.tick.to_numpy() / 2)
      targets.append(_scored(base, half, prep, idx, iv))
      for stage, x in stage_iv.items():
        staged.append(_scored(base, half, prep, idx, x).assign(stage=stage))
  return (
    pd.concat(targets, ignore_index=True) if targets else pd.DataFrame(),
    pd.DataFrame(fits),
    pd.concat(staged, ignore_index=True) if staged else pd.DataFrame(),
  )


def _worker(args):
  load, key, out, model_spec = args
  os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
  from .models import build_models

  try:
    market = load(key)
    models = model_spec() if callable(model_spec) else build_models(model_spec)
    t, f, s = run_snapshot(market, models, key)
    stem = Path(out) / key.replace("/", "_")
    t.to_parquet(f"{stem}.targets.parquet", index=False)
    if len(s):
      s.to_parquet(f"{stem}.stages.parquet", index=False)
    f.to_parquet(f"{stem}.fits.parquet", index=False)
    return key, len(t), None
  except Exception:
    return key, 0, traceback.format_exc()[-800:]


def run_many(load, keys, out, model_spec="default", workers=6):
  Path(out).mkdir(parents=True, exist_ok=True)
  todo = [
    k
    for k in keys
    if not (Path(out) / f"{k.replace('/', '_')}.fits.parquet").exists()
  ]
  jobs = [(load, k, out, model_spec) for k in todo]
  if workers <= 1:
    for j in jobs:
      yield _worker(j)
    return
  with ProcessPoolExecutor(workers) as ex:
    yield from ex.map(_worker, jobs)
