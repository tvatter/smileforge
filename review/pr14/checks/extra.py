"""Score the frozen rule on SPX, July to December 2025, which the paper left
out, and the averages of the normal volatility on SPX and bitcoin."""

# ruff: noqa: E402  (the threads have to be set before NumPy loads)
import os

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ[v] = "1"
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from normal_rule import normal

from experiments.benchmark import rules_run as run
from experiments.benchmark.__main__ import check_manifest, keys, load

KEEP = ("rays", "rays-variance", "strike")
run.RULES = {r: run.RULES[r] for r in KEEP} | {"normal": normal}
run.FITS = {"lscw": run.FITS["lscw"]}
_clocks, _between = run.clocks, run.between
run.clocks = lambda m: dict(list(_clocks(m).items())[:1])

if __name__ == "__main__":
  out = Path(os.environ["SMILEFORGE_DATA"]) / "results"
  for name in sys.argv[1:]:
    snapshots = keys(name)
    check_manifest(snapshots)
    run.run(load, snapshots, out / f"extra-{name}", 2)
    print(name, "DONE", flush=True)
