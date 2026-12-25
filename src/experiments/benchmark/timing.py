"""Single-core time of each fit to all quotes of a snapshot, and of its steps.

Every snapshot of a data set is prepared once, outside the timer. The models
then take turns in random order, `reps` fits each after one that is not timed.
Before each fit, exact.clear_cache empties the caches of proofs, so that every
certificate is proved again; what depends on the knots alone stays (the
families' exact coefficients and matrices). On new knots a fit takes about
2 ms more, CVI, which has more knots, 3 to 4 ms.

Run it alone on the machine and pinned to one core, as in taskset -c 2.
"""

import os
import platform
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from smileforge.exact import clear_cache

from .prep import prepare
from .report import fmt, steps
from .run import KEPT


def machine():
  cpu = platform.processor()
  info = Path("/proc/cpuinfo")
  if info.exists():
    lines = (x for x in info.read_text().splitlines() if "model name" in x)
    cpu = next(lines, cpu).split(":")[-1].strip()
  packages = {x: version(x) for x in ("numpy", "scipy", "clarabel")}
  core = str(sorted(os.sched_getaffinity(0)))
  return dict(cpu=cpu, core=core, python=platform.python_version()) | packages


def timing(load, keys, models, path, reps=3):
  """Write the times of the models on the snapshots `keys` to the table
  `path`, a row per fit."""
  rows, rng = [], random.Random(0)
  for key in keys:
    market = load(key)
    prep = prepare(market, np.ones(len(market.groups), bool))
    for m in models:
      m.fit(prep)
    for rep in range(reps):
      for m in rng.sample(models, len(models)):
        clear_cache()
        f = m.fit(prep)
        row = dict(snapshot=key, model=m.name, rep=rep)
        rows.append(row | {c: f.get(c) for c in KEPT})
    print(f"timed {key}", flush=True)
  t = pd.DataFrame(rows).assign(**machine())
  path.parent.mkdir(parents=True, exist_ok=True)
  t.to_parquet(path, index=False)
  print(fmt(steps(t).reset_index()))
