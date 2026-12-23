"""Single-core time from the quotes to a usable surface, models interleaved.

Measured from common prepared observations (forwards, IVs), so each
adapter's own preparation (slices, containers, z, vegas), solver
construction, repairs and mandatory validation are inside the timer; for
smileforge, that is the fit, the inserted slices and the exact certificate
of the published surface. The common preparation is timed apart, and so is
certifying the published surface alone, from an empty proof cache. Each
smileforge fit is also split (stopwatch) into the fit of the expiries
(fit_ms), building the inserted slices (slices_ms), every repair, of the
fitted slices and of each gap's inserted slices (repair_ms), and every
exact certificate, refine's per-gap re-checks included (certify_ms); the
four add up to the fit's time.

Inputs: three synthetic markets and two BTC test days, `reps` fits of each
model; the SPX test days spx-test[::18] (seven days of 52 to 56 expiries),
`spx_reps` fits. One warm-up fit per model and input comes first. Run the
whole command pinned to one core, e.g. taskset -c 2.
"""

import contextlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from smileforge.exact import certify, clear_cache

from .. import DATA
from .models import default_models
from .prep import prepare

SMALL = [
  "syn/smooth/base/0",
  "syn/event/base/0",
  "syn/skew/sparse/0",
  "snapshots/btc/BTC_ome-cache_20250701T120000Z.parquet",
  "snapshots/btc/BTC_ome-cache_20251103T120000Z.parquet",
]


def inputs():
  """(key, repetitions) of every input whose snapshot is present."""
  from .__main__ import keys

  spx = keys("spx-test")[::18]
  out = [(k, "reps") for k in SMALL] + [(k, "spx_reps") for k in spx]
  return [(k, r) for k, r in out if k.startswith("syn/") or (DATA / k).exists()]


@contextlib.contextmanager
def stopwatch():
  """Exclusive time (ms) and calls of smileforge's repair, refine and exact
  certificate, every call counted. Every Surface certifies through
  smileforge.surface.certify, every repair is smileforge.repair.repair as
  fit and refine call it, and the adapter calls smileforge.refine: those
  names are wrapped while the block runs; the method is unchanged."""
  import smileforge

  mods = {
    m: sys.modules[f"smileforge.{m}"] for m in ("surface", "fit", "refine")
  }
  wrap = [
    (vars(mods["surface"]), "certify", "certify"),
    (vars(mods["fit"]), "repair", "repair"),
    (vars(mods["refine"]), "repair", "repair"),
    # Callers that look repair up on its module (cvi_layer.CVILayer).
    (vars(sys.modules["smileforge.repair"]), "repair", "repair"),
    (vars(smileforge), "refine", "refine"),
  ]
  ms = dict.fromkeys(("certify", "repair", "refine"), 0.0)
  calls = dict.fromkeys(ms, 0)
  stack = []  # [label, start, time in nested wrapped calls]

  def timed(label, real):
    def call(*a, **kw):
      stack.append([label, time.perf_counter(), 0.0])
      try:
        return real(*a, **kw)
      finally:
        _, t0, inner = stack.pop()
        spent = 1e3 * (time.perf_counter() - t0)
        ms[label] += spent - inner
        calls[label] += 1
        if stack:
          stack[-1][2] += spent

    return call

  saved = [(ns, name, ns[name]) for ns, name, _ in wrap]
  for ns, name, label in wrap:
    ns[name] = timed(label, ns[name])
  try:
    yield ms, calls
  finally:
    for ns, name, real in saved:
      ns[name] = real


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
  info["affinity"] = sorted(os.sched_getaffinity(0))
  import numpy
  import scipy

  info["numpy"], info["scipy"] = numpy.__version__, scipy.__version__
  return info


# Models whose fits are split into f, r and c like smileforge's: the
# adapter's own work (the fit of the expiries), building the inserted
# slices, every repair and every exact certificate.
SPLIT = ("smileforge", "CVI+layer")


def main(out, reps=15, spx_reps=3, keys=None, tag="timing", models=None):
  """Time every default model (or models) on every input (or on keys, as
  (key, "reps" | "spx_reps") pairs) and write OUT/TAG.json."""
  from .__main__ import load

  n = dict(reps=reps, spx_reps=spx_reps)
  models = default_models() if models is None else models
  fits, certs = [], []
  rng = random.Random(0)
  for key, r in inputs() if keys is None else keys:
    market = load(key)
    t0 = time.perf_counter()
    prep = prepare(market, np.ones(len(market.groups), bool))
    prep_ms = 1e3 * (time.perf_counter() - t0)
    warm = {}
    for m in models:  # warm-up: libraries and caches
      try:
        warm[m.name] = m.fit(prep)
      except Exception as exc:
        warm[m.name] = exc
    for rep in range(n[r]):
      order = models[:]
      rng.shuffle(order)
      for m in order:
        clear_cache()  # time every certificate from scratch
        with stopwatch() as (spent, calls):
          t1 = time.perf_counter()
          try:
            ok = bool(m.fit(prep).ok)
          except Exception:
            ok = False
          ms = 1e3 * (time.perf_counter() - t1)
        row = dict(
          input=key,
          model=m.name,
          rep=rep,
          ok=ok,
          prep_ms=prep_ms,
          ms=ms,
          expiries=int(np.isfinite(prep.sigma_star).sum()),
        )
        if m.name in SPLIT:
          # fit_ms: the rest, the fit of the expiries in the adapter (its
          # selection of training rows included, the common prep not);
          # slices_ms: refine's own work, building the inserted slices.
          row.update(
            fit_ms=ms - sum(spent.values()),
            slices_ms=spent["refine"],
            repair_ms=spent["repair"],
            certify_ms=spent["certify"],
            repair_calls=calls["repair"],
            certify_calls=calls["certify"],
          )
        fits.append(row)
    f = warm.get("smileforge")
    if f is not None and not isinstance(f, Exception):
      q = f.status["published"]
      ts = []
      for _ in range(n[r]):
        clear_cache()
        t1 = time.perf_counter()
        certify(q.family, q.parameters)
        ts.append(1e3 * (time.perf_counter() - t1))
      certs.append(
        dict(
          input=key,
          model="smileforge",
          certify_ms=float(np.median(ts)),
          slices=len(q.times),
          expiries=len(f.pillars),
        )
      )
    print(f"timed {key}", flush=True)
  res = dict(cpu=cpu_info(), fits=fits, certify=certs)
  (Path(out) / f"{tag}.json").write_text(json.dumps(res, default=float))
  return res
