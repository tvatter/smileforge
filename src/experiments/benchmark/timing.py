"""Latency on frozen inputs: same process, one thread, models interleaved.

Measured from common prepared observations to a usable surface, so each
adapter's own preparation (slices, containers, z, vegas), solver construction,
repairs and mandatory validation (smileforge's exact certificate in the Surface
constructor) are inside the timer. The common prep (forwards, IVs) is timed
separately, as is the external audit. Also:
- first call: a fresh interpreter per (model, input), imports timed apart;
- batched queries: 10,000 strikes at a pillar and between two pillars;
- sequential updates (smileforge): cold, start-only, prior-only and both, on
  successive noisy markets with fixed expiries, with truth errors so the
  statistical effect of the prior is visible apart from the speed-up.
Run the whole command pinned to one performance core, e.g. taskset -c 2.
"""

import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from smileforge.exact import clear_cache

from .models import Smileforge, build_models
from .prep import build_market, prepare

INPUTS = [
  "syn/smooth/base/0",
  "syn/event/base/0",
  "syn/skew/sparse/0",
  "snapshots/btc/BTC_ome-cache_20250701T120000Z.parquet",
  "snapshots/eth/ETH_ome-cache_20250901T120000Z.parquet",
  "snapshots/btc/BTC_ome-cache_20251103T120000Z.parquet",
]


def _inputs(root):
  from .__main__ import load

  keys = list(INPUTS)
  spx = sorted((root / "snapshots" / "spx").glob("*yfinance*"))
  if spx:
    keys.append(str(spx[0].relative_to(root)))
  return [k for k in keys if k.startswith("syn/") or (root / k).exists()], load


def cpu_info():
  info: dict[str, Any] = dict(
    python=platform.python_version(), machine=platform.machine()
  )
  try:
    with open("/proc/cpuinfo") as cpuinfo:
      info["cpu"] = next(
        l.split(":", 1)[1].strip()
        for l in cpuinfo
        if l.startswith("model name")
      )
    info["governor"] = (
      Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
      .read_text()
      .strip()
    )
  except Exception:
    pass
  import os

  info["affinity"] = sorted(os.sched_getaffinity(0))
  import numpy
  import scipy

  info["numpy"], info["scipy"] = numpy.__version__, scipy.__version__
  return info


def first_call(key, model):
  code = (
    "import time;t=time.perf_counter();"
    "import experiments.benchmark.models as M, "
    "experiments.benchmark.__main__ as B;"
    "from experiments.benchmark.prep import prepare;import numpy as np;"
    f"m=[x for x in M.build_models('{model}')][0];mk=B.load('{key}');"
    "p=prepare(mk,np.ones(len(mk.groups),bool));t1=time.perf_counter();m.fit(p);"
    "t2=time.perf_counter();print(1e3*(t1-t),1e3*(t2-t1))"
  )
  out = subprocess.run(
    [sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True
  )
  a, b = map(float, out.stdout.split()[-2:])
  return dict(import_and_prep_ms=a, first_fit_ms=b)


def main(out, reps=15, models=None, match=None, tag="timing"):
  """Full run by default. With models (a build_models spec) and match (a
  substring of the input key), an extra run saved as TAG.json; the report
  adds its rows for models the main run lacks."""
  root = Path(out).parent
  keys, load = _inputs(root)
  keys = [k for k in keys if match is None or match in k]
  extra = models is not None
  models = (
    build_models("default") + build_models("refined")
    if models is None
    else build_models(models)
  )
  rows, audits, queries, firsts, certs = [], [], [], [], []
  rng = random.Random(0)
  for key in keys:
    market = load(key)
    t0 = time.perf_counter()
    prep = prepare(market, np.ones(len(market.groups), bool))
    prep_ms = 1e3 * (time.perf_counter() - t0)
    fitted = {}
    for m in models:  # warm-up: libraries and caches
      try:
        fitted[m.name] = m.fit(prep)
      except Exception as exc:
        fitted[m.name] = exc
    for r in range(reps):
      order = models[:]
      rng.shuffle(order)
      for m in order:
        clear_cache()  # time every certificate from scratch
        t1 = time.perf_counter()
        try:
          m.fit(prep)
          ok = True
        except Exception:
          ok = False
        rows.append(
          dict(
            input=key,
            model=m.name,
            rep=r,
            ok=ok,
            prep_ms=prep_ms,
            ms=1e3 * (time.perf_counter() - t1),
            targets=len(prep.t),
            expiries=int(np.isfinite(prep.sigma_star).sum()),
          )
        )
    from .audit import audit
    from .run import pillar_sigma

    for name, f in fitted.items():
      if isinstance(f, Exception) or not f.ok:
        continue
      t1 = time.perf_counter()
      audit(f, pillar_sigma(prep, f))
      audits.append(
        dict(input=key, model=name, audit_ms=1e3 * (time.perf_counter() - t1))
      )
      p = f.pillars
      k = (
        np.linspace(-0.5, 0.5, 10000)
        * np.nanmax(prep.sigma_star * np.sqrt(prep.T))
        * 4
      )
      for where, T in (
        ("pillar", p[len(p) // 2]),
        ("between", (p[len(p) // 2 - 1] + p[len(p) // 2]) / 2),
      ):
        ts = []
        for _ in range(5):
          t1 = time.perf_counter()
          f.iv(T, k)
          ts.append(1e3 * (time.perf_counter() - t1))
        queries.append(
          dict(
            input=key,
            model=name,
            where=where,
            n=len(k),
            ms=float(np.median(ts)),
          )
        )
    for name, f in fitted.items():  # certificate share of the smileforge fit
      if isinstance(f, Exception) or not name.startswith("smileforge"):
        continue
      from smileforge.exact import certify

      sf = f.status["surface"]
      ts = []
      for _ in range(reps):
        clear_cache()
        t1 = time.perf_counter()
        certify(sf.grid, sf.parameters)
        ts.append(1e3 * (time.perf_counter() - t1))
      certs.append(
        dict(
          input=key,
          model=name,
          certify_ms=float(np.median(ts)),
          expiries=len(sf.times),
        )
      )
    if not extra and (key == keys[0] or "BTC_ome-cache_20250701" in key):
      for m in models:
        try:
          firsts.append(
            dict(input=key, model=m.name, **first_call(key, m.name))
          )
        except Exception as exc:
          firsts.append(dict(input=key, model=m.name, error=repr(exc)[:200]))
    print(f"timed {key}", flush=True)
  seq = [] if extra else sequential()
  res = dict(
    cpu=cpu_info(),
    fits=rows,
    audits=audits,
    queries=queries,
    first=firsts,
    certify=certs,
    sequential=seq,
  )
  (Path(out) / f"{tag}.json").write_text(json.dumps(res, default=float))


def sequential(n=12, reps=3):
  """Successive noisy markets with fixed expiries; smileforge warm-start
  variants."""
  from .synthetic import market

  rows = []
  variants = ("cold", "start", "prior", "previous")
  for v in variants:
    prev = None
    for i in range(n):
      df, truth = market("smooth", "base", seed=100 + i)
      mk = build_market(df, truth=truth)
      prep = prepare(mk, np.ones(len(mk.groups), bool))
      kw = (
        {}
        if prev is None or v == "cold"
        else {
          "start": dict(start=prev),
          "prior": dict(prior_center=prev),
          "previous": dict(previous=prev),
        }[v]
      )
      ts = []
      for _ in range(reps):
        clear_cache()
        t1 = time.perf_counter()
        f = Smileforge().fit(prep, **kw)
        ts.append(1e3 * (time.perf_counter() - t1))
      s = f.status["surface"]
      t = prep.t
      err = np.concatenate(
        [
          f.iv(prep.T[e], g.k.to_numpy()) - truth.iv(prep.T[e], g.k.to_numpy())
          for e, g in t.groupby("e")
        ]
      )
      rows.append(
        dict(
          variant=v,
          step=i,
          ms=float(np.median(ts)),
          steps=f.status["steps"],
          repairs=f.status["repairs"],
          truth_rmse_bp=1e4 * float(np.sqrt(np.mean(err**2))),
        )
      )
      prev = s
  return rows
