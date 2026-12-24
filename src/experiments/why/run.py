"""python -m experiments.why.run SET --out DIR [--workers N] [--every N]
[--arms GROUP] [--held-out]

Fits every arm to every snapshot of SET (synthetic, btc-dev, spx-dev), with
its repairs, and writes one JSON line per arm and repair, and the slices as
fitted and as repaired. --held-out scores HELD_OUT on the splits instead."""

import argparse
import contextlib
import json
import os
import pickle
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from ..benchmark import splits as splits_mod  # noqa: E402
from ..benchmark.__main__ import keys, load  # noqa: E402
from ..benchmark.models import _train  # noqa: E402
from ..benchmark.prep import prepare  # noqa: E402
from ..benchmark.run import _predict, _scored  # noqa: E402
from ..benchmark.stages import Draft  # noqa: E402
from .arms import HELD_OUT, arms, name_of  # noqa: E402
from .engine import fit, mend, release  # noqa: E402
from .measure import proved, repaired, violations  # noqa: E402
from .other import cvi, tensor  # noqa: E402

DEV = ("synthetic", "btc-dev", "spx-dev")


@lru_cache(maxsize=2)
def _prep(key):
  mk = load(key)
  return mk, prepare(mk, np.ones(len(mk.groups), bool))


def quotes(prep, least):
  t = _train(prep, least)
  return np.c_[t["T"], t.k, t.mid_iv, t.err]


def run_fit(s, prep):
  if s == "cvi":
    return cvi(s, _train(prep, 5))
  if s == "cvi-free":
    return cvi(s, _train(prep, 5), "none")
  if s == "tensor":
    return tensor(s, _train(prep, 5))
  return fit(s, quotes(prep, s.min_quotes))


def held(f, hold):
  return f.spec.level != "free" if hold is None else hold


def small(v):
  if isinstance(v, (np.floating, np.integer)):
    return v.item()
  return v


def job(args):
  key, i, group = args
  s, reps = arms(group)[i]
  name = name_of(s)
  base = dict(key=key, arm=name)
  try:
    _, prep = _prep(key)
    f = run_fit(s, prep)
    keep = dict(times=f.times, family=f.family, fitted=f.x, own=f.info["own"])
    head = base | {
      c: small(f.info[c])
      for c in ("fit_ms", "steps", "converged", "last_step", "knots")
      if c in f.info
    }
    if "rough_sd" in f.info:
      head["rough_sd"] = float(np.median(f.info["rough_sd"]))
    head.update(violations(prep, f))
    head["cert0"] = proved(f, f.x)
    out, rows = [], {}
    for r, (kind, hold, damping, budget) in reps.items():
      g = f
      if kind == "released":
        g, kind = release(f, quotes(prep, s.min_quotes)), "hessian"
      rec, y = repaired(prep, g, kind, held(g, hold), damping, budget, 120.0)
      out.append(head | dict(repair=r) | rec)
      if r in ("own", "undamped"):
        rows[r] = y
    return out, (key, name, keep | rows)
  except Exception:
    return [base | dict(error=traceback.format_exc()[-600:])], None


def held_job(args):
  """One split of one snapshot, every arm of HELD_OUT."""
  key, d, names = args
  mk, _ = _prep(key)
  g = mk.groups
  name, fold, test = splits_mod.all_splits(g, mk.expiries)[d]
  prep = prepare(mk, ~test)
  idx = np.flatnonzero(test)
  t = prep.t.iloc[idx]
  B, A = t.bid.to_numpy(), t.ask.to_numpy()
  half = np.maximum((A - B) / 2, t.tick.to_numpy() / 2)
  base = dict(bid=B, ask=A)
  if mk.truth is not None:
    tv = np.full(len(idx), np.nan)
    for e in np.unique(t.e):
      m = (t.e == e).to_numpy()
      tv[m] = mk.truth.iv(prep.T[e], t.k.to_numpy()[m])
    base["true_iv"] = tv
  pool = {name_of(s): s for s, _ in arms()}
  out = []
  for a in names:
    rec = dict(key=key, split=name, fold=fold, arm=a, n=len(idx))
    try:
      f = run_fit(pool[a], prep)
      hold = held(f, None)
      stages = {"fit": (f.x, f.family)}
      _, y, _, _, message, _ = mend(f, "hessian", hold, 10, 20.0)
      check = proved(f, y)
      rec["ok"], rec["check"] = check == "", check or message
      stages["repair"] = (y, f.family) if rec["ok"] else None
      if rec["ok"]:
        from smileforge import Surface
        from smileforge.insert import insert

        r = y.copy()
        r[:, 0] = np.exp(r[:, 0])
        rec["blend"] = 0
        ins = insert(Surface(f.times, r, f.family), 4, bool(hold))
        rec["blend"] = len(ins.rejected)
        stages["final"] = ins.surface
      for st, x in stages.items():
        if x is None:
          continue
        if st == "final":
          sf = x
        else:
          r = x[0].copy()
          r[:, 0] = np.exp(r[:, 0])
          sf = Draft(f.times, r, x[1])
        iv = _predict(prep, idx, sf)
        q = _scored(base, half, prep, idx, iv)
        ok = np.isfinite(q["dist"].to_numpy())
        # Nonfinite predictions count as outside, as in the harness.
        rec[f"dist_{st}"] = float(q["dist"][ok].mean()) if ok.any() else None
        rec[f"dist_cap_{st}"] = float(q["dist"][ok].clip(upper=10).mean())
        rec[f"inside_{st}"] = float(q["inside"].mean())
        rec[f"npred_{st}"] = int(ok.sum())
        if mk.truth is not None:
          v = (q["pred_iv"] - q["true_iv"]) ** 2
          rec[f"sse_{st}"] = float(v[ok].sum())
    except Exception:
      rec["error"] = traceback.format_exc()[-400:]
    out.append(rec)
  return out


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("set", choices=DEV)
  ap.add_argument("--out", required=True)
  ap.add_argument("--workers", type=int, default=15)
  ap.add_argument("--every", type=int, default=1)
  ap.add_argument("--arms", default="all")
  ap.add_argument("--only", help="comma list of arm names")
  ap.add_argument("--held-out", action="store_true")
  ap.add_argument("--resume", action="store_true")
  a = ap.parse_args(argv)
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  ks = keys(a.set)[:: a.every]
  if a.held_out:
    names = tuple(a.only.split(",")) if a.only else HELD_OUT
    jobs = []
    for k in ks:
      mk = load(k)
      n = len(splits_mod.all_splits(mk.groups, mk.expiries))
      jobs += [(k, d, names) for d in range(n)]
    call, stem = held_job, f"heldout-{a.set}"
  else:
    pool = arms(a.arms)
    only = set(a.only.split(",")) if a.only else None
    ids = [i for i, (s, _) in enumerate(pool) if not only or name_of(s) in only]
    jobs = [(k, i, a.arms) for k in ks for i in ids]
    call, stem = job, f"{a.arms}-{a.set}"
  path, done_before = out / f"{stem}.jsonl", ""
  if a.resume and path.exists() and not a.held_out:
    # Keep the complete arms of an interrupted run.
    pool = arms(a.arms)
    want = {(j[0], name_of(pool[j[1]][0])): len(pool[j[1]][1]) for j in jobs}
    seen: dict = {}
    for line in path.read_text().splitlines():
      with contextlib.suppress(ValueError):
        r = json.loads(line)
        seen.setdefault((r["key"], r["arm"]), []).append(line)
    full = {q for q, v in seen.items() if len(v) == want.get(q)}
    done_before = "".join(l + "\n" for q in full for l in seen[q])
    jobs = [j for j in jobs if (j[0], name_of(pool[j[1]][0])) not in full]
  print(f"{len(ks)} snapshots, {len(jobs)} jobs", flush=True)
  t0, kept, done = time.time(), {}, 0
  with (
    open(path, "w") as fh,
    ProcessPoolExecutor(a.workers) as ex,
  ):
    fh.write(done_before)
    for q in as_completed([ex.submit(call, j) for j in jobs]):
      res = q.result()
      recs = res
      if not a.held_out:
        recs, state = res
        if state:
          kept.setdefault(state[0], {})[state[1]] = state[2]
      for r in recs:
        fh.write(json.dumps(r, default=small) + "\n")
      done += 1
      if done % 50 == 0:
        fh.flush()
        print(f"{done}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
  if kept:
    with open(out / f"{stem}.pkl", "wb") as fh:
      pickle.dump(kept, fh)
  print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
  main()
