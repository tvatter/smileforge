"""Single-core time from the quotes to a usable surface, models interleaved.

Measured from common prepared observations (forwards, IVs), so each
adapter's own preparation (slices, containers, z, vegas), solver
construction, repairs and mandatory validation are inside the timer; for
the certified arms, that is the fit, the inserted slices and the exact
certificate of the published surface. A diagnostic that an adapter runs
after its method, and reports as status["diagnostic_ms"] (CVI+ops:
whether CVI's slices as fitted certify), is taken out of the time. The
common preparation is timed apart, and so is certifying smileforge's
published surface alone, from an empty proof cache.

Before every timed fit, exact.clear_cache empties the caches of proofs
(the certificates of each slice and of each pair of slices), so that every
certificate is proved again. The caches that depend on the knots alone
stay warm from the warm-up fit: the family's exact coefficients
(exact._exact, basis_coefficients, bspline's), the repair's matrices
(repair._system) and the basis (family.basis), about 2 ms on a new set of
knots, the same for every arm.

The arms (ARMS): smileforge (LSCW), CVI and CVI+ops.
For the certified ones, each fit also records the time of every stage of
the pipeline (stages.STAGES, as `{stage}_ms`, timed by the adapters and
smileforge's trace), their counts, and other_ms, the rest of the fit (the
adapter's selection of training rows, the fit's own residuals). Every CVI
arm also records CVI's own clock (CLOCK: cvi_total_ms, compile_ms,
solve_ms, rows_ms and passes, see cvi_fast). No surface is scored here.

Inputs: three synthetic markets and two BTC test days, `reps` fits of each
model; the SPX test days spx-test[::18] (seven days of 52 to 56 expiries),
`spx_reps` fits. One warm-up fit per model and input comes first. Run the
whole command pinned to one core, e.g. taskset -c 2, alone on the machine.
"""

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
from .models import build_models
from .prep import prepare
from .stages import COUNTS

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


# The timed arms (a build_models spec), and the clock of the CVI arms.
ARMS = "smileforge,CVI,CVI+ops"
CLOCK = ("cvi_total_ms", "build_ms", "compile_ms", "solve_ms", "rows_ms")
CLOCK += ("passes",)


def main(out, reps=15, spx_reps=3, keys=None, tag="timing", models=None):
  """Time the ARMS (or models) on every input (or on keys, as
  (key, "reps" | "spx_reps") pairs) and write OUT/TAG.json."""
  from .__main__ import load

  n = dict(reps=reps, spx_reps=spx_reps)
  models = build_models(ARMS) if models is None else models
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
        clear_cache()  # prove every certificate again (module docstring)
        t1 = time.perf_counter()
        try:
          fitted = m.fit(prep)
          ok = bool(fitted.ok)
        except Exception:
          fitted, ok = None, False
        ms = 1e3 * (time.perf_counter() - t1)
        st = {} if fitted is None else fitted.status
        ms -= st.get("diagnostic_ms", 0.0)
        row = dict(
          input=key,
          model=m.name,
          rep=rep,
          ok=ok,
          prep_ms=prep_ms,
          ms=ms,
          expiries=int(np.isfinite(prep.sigma_star).sum()),
        )
        if "stages" in st:
          row.update({f"{k}_ms": v for k, v in st["stages"].items()})
          row["other_ms"] = ms - sum(st["stages"].values())
          row.update({c: st[c] for c in COUNTS if c in st})
        if m.name.startswith("CVI"):
          row.update({c: st[c] for c in CLOCK if c in st})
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
