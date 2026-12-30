"""The sparse chains of five closes again, with grids twice as fine for the
local volatility that is constant in time, the implicit step and the Bass model.

  PYTHONPATH=SRC python -B docs/paper/numbers/refine.py RESULTS

It needs the evaluation code in SRC and the quotes, and the stored errors in
RESULTS. The finer rules are a copy of experiments.benchmark.rules with other
grids. The program fails if the stored errors do not come out again, or if a
finer grid changes an error by more than the supplement says.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.benchmark import rules, rules_run
from experiments.benchmark.__main__ import load
from experiments.benchmark.rules_report import LEVELS

VALUES = [*LEVELS.values()]
MOST = 0.004  # half-spreads, in the supplement
# CVI's solver gives slightly different smiles on another machine, so the finer
# grids are compared on the same smiles.
AGAIN = 0.001
MODELS = ["diffusion", "implicit", "bass"]
CLOSES = {
  "spx": ["20260213T210000Z", "20260625T200000Z", "20261019T200000Z"],
  "ndx": ["20250612T200000Z"],
  "rut": ["20250612T200000Z"],
}
FINER = {
  "int(100 * np.arcsinh(x / unit))": "int(200 * np.arcsinh(x / unit))",
  "np.sinh(0.01 * np.arange": "np.sinh(0.005 * np.arange",
  "self.h = min(0.1, sd / 6)": "self.h = min(0.05, sd / 12)",
  "6001))": "24001))",
  "if not miss > 3e-4": "if not miss > 3e-5",
}

code = Path(rules.__file__).read_text()
for old, new in FINER.items():
  if code.count(old) != 1:
    sys.exit(f"rules.py has changed: {old}")
  code = code.replace(old, new)
fine = types.ModuleType("experiments.benchmark.rules_fine")
fine.__package__ = "experiments.benchmark"
exec(compile(code, "rules_fine", "exec"), fine.__dict__)


def errors(*pair):
  """The mean errors of each model at a hidden expiry, with either volatility
  at the money."""
  x = pd.DataFrame(rules_run.score_expiry(*pair, MODELS))
  return means(x)


def means(x):
  x = x.groupby("rule")[[*VALUES, "n"]].sum(min_count=1)
  return x[VALUES].div(x.n, axis=0).stack(future_stack=True)


rows = []
for data, closes in CLOSES.items():
  stored = pd.read_parquet(
    Path(sys.argv[1]).expanduser() / f"rules-{data}" / "errors.parquet",
    columns=["snapshot", "design", "e", "rule", "n", *VALUES],
    filters=[("fit", "==", rules_run.MAIN), ("rule", "in", MODELS)],
  )
  for close in closes:
    key = next(k for k in stored.snapshot.unique() if close in k)
    market = load(key)
    prep, t, e, designs = rules_run.chains(market)
    was = stored[stored.snapshot == key]
    for design in ("thin-0.4", "thin-0.8"):
      kept, hidden = designs[design]
      q = t[t.e.isin(e[kept])]
      smiles = rules_run.smiles_of(rules_run.MAIN, q)
      for j in hidden:
        if 365 * prep.T[e[j]] <= 14:
          continue
        i = int(np.searchsorted(kept, j))
        ends = prep.T[e[kept[i - 1 : i + 1]]]
        pair = prep, e[j], smiles[i - 1], smiles[i], ends
        now = errors(*pair)
        rules_run.RULES = fine.RULES
        try:
          finer = errors(*pair)
        finally:
          rules_run.RULES = rules.RULES
        old = means(was[(was.design == design) & (was.e == e[j])])
        rows.append(
          pd.DataFrame(
            dict(again=now - old, finer=finer - now, error=now)
          ).assign(data=data)
        )
x = pd.concat(rows)
print(
  len(x),
  "errors with either volatility at the money, missing:",
  int(x.isna().any(axis=1).sum()),
)
most = x[["again", "finer"]].abs().groupby(x.index).max()
print(most.to_string())
sys.exit(not (most.again.max() < AGAIN and most.finer.max() < MOST))
