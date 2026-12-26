"""Score the rules with the evaluation code of paper/evidence, a block of days
at a time: score.py DATASET CHAINS OUT START STOP STEP [all]

  score.py spx-test cycle r2-cycle 0 21 1          and so on, to 105 126
  score.py spx-test one-out,thin,month r2-spx 0 21 1
  score.py btc-test one-out,thin r2-btc 0 46 1
  score.py spx-test none r2-all 0 126 6 all        only the chain `all`

Without `all` it needs a copy of rules_run.py that does not score the chain of
all expiries. In src/experiments/benchmark:

  sed 's/^  designs = {"all": .*/  designs = {}/' rules_run.py > rules_run_x.py
"""

# ruff: noqa: E402  (the threads have to be set before NumPy loads)
import os

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ[v] = "1"
import sys
from pathlib import Path

from experiments.benchmark import rules_run
from experiments.benchmark.__main__ import check_manifest, keys, load

name, chains, out = sys.argv[1:4]
start, stop, step = map(int, sys.argv[4:7])
if sys.argv[7:] == ["all"]:
  run = rules_run
else:
  from experiments.benchmark import rules_run_x as run
RULES = [
  "rays",
  "rays-variance",
  "rays-log",
  "normal",
  "quantiles",
  "strike",
  "shape",
  "white",
  "d1",
  "d2",
]
run.FITS = {"lscw": run.FITS["lscw"]}
_clocks, _between = run.clocks, run.between
run.clocks = lambda m: dict(list(_clocks(m).items())[:1])
run.between = lambda T, month: {
  n: x
  for n, x in _between(T, month).items()
  if n.startswith(tuple(chains.split(",")))
}

if __name__ == "__main__":
  root = Path(os.environ["SMILEFORGE_DATA"]) / "results" / out
  snapshots = keys(name)[start:stop:step]
  check_manifest(snapshots)
  run.run(load, snapshots, root / f"{start}", 2, RULES)
