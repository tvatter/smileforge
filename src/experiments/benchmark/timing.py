"""Single-core time from the quotes to a usable surface, models interleaved.

Measured from common prepared observations (forwards, IVs), so each
adapter's own preparation (slices, containers, z, vegas), solver
construction, repairs and mandatory validation are inside the timer; for
smileforge, that is the fit, the inserted slices and the exact certificate
of the published surface. The common preparation is timed apart, and so is
certifying the published surface alone, from an empty proof cache. Each
smileforge fit also records the time spent in exact certification, every
call of the Surface constructor's certificate counted (those of rejected
candidates, which refine retries per gap, included), so that its total
splits into certification and the rest (fit, repair, inserted slices).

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
def certificate_clock():
  """Accumulate the time and calls of every exact certificate. Every Surface
  certifies through smileforge.surface.certify, wrapped here; the method is
  unchanged."""
  import smileforge.surface as S

  real, spent = S.certify, [0.0, 0]

  def timed(grid, parameters):
    t = time.perf_counter()
    try:
      return real(grid, parameters)
    finally:
      spent[0] += 1e3 * (time.perf_counter() - t)
      spent[1] += 1

  vars(S)["certify"] = timed
  try:
    yield spent
  finally:
    vars(S)["certify"] = real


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


def main(out, reps=15, spx_reps=3, keys=None, tag="timing"):
  """Time every default model on every input (or on keys, as
  (key, "reps" | "spx_reps") pairs) and write OUT/TAG.json."""
  from .__main__ import load

  n = dict(reps=reps, spx_reps=spx_reps)
  models = default_models()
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
        with certificate_clock() as spent:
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
        if m.name == "smileforge":
          row.update(certify_ms=spent[0], certify_calls=spent[1])
        fits.append(row)
    f = warm.get("smileforge")
    if f is not None and not isinstance(f, Exception):
      q = f.status["published"]
      ts = []
      for _ in range(n[r]):
        clear_cache()
        t1 = time.perf_counter()
        certify(q.grid, q.parameters)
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
