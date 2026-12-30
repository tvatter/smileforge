"""The reports that make_numbers.py reads, from the results of the runs.

  make paper-numbers RESULTS=DIR
  python -B docs/paper/numbers/reports.py RESULTS OUT

RESULTS is a folder that `python -m experiments.benchmark.combine` has written,
with one data set for each index and one for the single stocks. This program
does not change it: OUT (DIR-reports in the Makefile) gets links to its files
and what the three reports write: rules-report/, rules-log/, the tables in
stocks/, and the rows of the paper's tables in tables/. It needs about eight
minutes and 12 GB, and it does nothing if the runs and the evaluation code are
those of the last time.

It cannot add smiles-DATA.csv, which needs the snapshots and many cores
(smiles.py), and names those that are missing.
"""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.benchmark import rules_log, rules_report, stocks
from experiments.benchmark.__main__ import PAPER


def state(root):
  """A hash of the evaluation code and of the names, sizes and dates of the
  runs in the folder root."""
  code = sorted(Path(rules_report.__file__).parent.glob("*.py"))
  runs = sorted(root.rglob("*.parquet"))
  stats = [(p.relative_to(root), p.stat()) for p in runs]
  parts = [p.read_bytes() for p in code]
  parts += [f"{p} {s.st_size} {s.st_mtime_ns}".encode() for p, s in stats]
  return hashlib.sha256(b"\n".join(parts)).hexdigest()


def link(results, out):
  """Links in the folder out to the runs in the folder results: its own files
  and the tables in its folders. The reports write no file of these names."""
  if out == results or results in out.parents:
    sys.exit(f"{out} must not be in {results}, which stays as it is")
  for path in (*results.glob("*.*"), *results.glob("*/*.parquet")):
    at = out / path.relative_to(results)
    at.parent.mkdir(parents=True, exist_ok=True)
    at.unlink(missing_ok=True)
    at.symlink_to(path)


def main(results, root):
  link(results, root)
  tables = root / "tables"
  if missing := [
    name for ds in PAPER if not (root / (name := f"smiles-{ds}.csv")).exists()
  ]:
    print(f"{root} lacks {', '.join(missing)}: see numbers/smiles.py")
  done, now = tables / "done", state(root)
  if done.exists() and done.read_text() == now:
    print(f"the reports in {root} are up to date")
    return
  # one after the other in each process, since they are large
  with ProcessPoolExecutor(3) as pool:
    jobs = [
      pool.submit(
        rules_report.main, root, [*PAPER], root / "rules-report", tables
      ),
      pool.submit(rules_log.report, root, tables),
      pool.submit(stocks.report, root / "stocks", tables),
    ]
    for job in jobs:
      job.result()
  done.write_text(now)


if __name__ == "__main__":
  if len(sys.argv) != 3:
    sys.exit("usage: reports.py RESULTS OUT (see its docstring)")
  main(*(Path(x).expanduser().resolve() for x in sys.argv[1:]))
