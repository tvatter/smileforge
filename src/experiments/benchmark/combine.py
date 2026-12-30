"""Put the results of several runs together, one data set for each index and one
for the single stocks, with the days of the paper (__main__.PERIOD).

    python -m experiments.benchmark.combine OUT RUN [RUN ...]

A RUN is a directory with results as the commands of the benchmark write them.
It can have a data set in parts, such as rules-spx-2026 and rules-spx-test:
every name that starts with that of the index counts. A run is never changed,
and OUT must not exist. In OUT each data set has the name spx, ndx, rut or
stocks, in

- rules-NAME/, rules-log-NAME.parquet and rules-local-NAME.parquet, but
  stocks/ and rules-log-stocks.parquet for the stocks, and for spx also
  rules-money-spx.parquet with its summary in the .csv next to it;
- smiles-NAME.csv, which has medians over all days: it is taken from the first
  run that has it for just the fits of OUT, and else left out;
- sources.csv, with the snapshots that each table has from each file.

A snapshot that several runs have is taken from the first of them. It prints how
many snapshots each table has, and the first ones that it has not: no run has
them, or they have no rows there, as a day on which two expiries have the same
trading time.
"""

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import __main__ as cli
from . import rules_money, rules_run, stocks

STOCKS = "stocks"
MONEY = "spx"  # the index whose products have prices
DAY = re.compile("[0-9]{8}")
COLUMNS = ("snapshot", "announcement", "window", "day")


def wanted(name):
  """The snapshots of a data set: their files, or for the stocks the
  announcement, the window and the day of each close."""
  if name != STOCKS:
    return cli.keys(name)
  return [
    f"{a['symbol']} {a['day']}, {w}, {k[-24:-16]}" for k, a, w in stocks.jobs()
  ]


def snapshots(path):
  """The snapshot of each row of a file, as in `wanted`."""
  at = [c for c in COLUMNS if c in pq.read_schema(path).names]
  x = pd.read_parquet(path, columns=at)
  if "snapshot" in x:
    return x.snapshot
  return x.announcement + ", " + x.window + ", " + x.day


def tables(name):
  """The tables of a data set: the path in OUT and the pattern in a run."""
  folder = STOCKS if name == STOCKS else f"rules-{name}"
  inside = stocks.TABLES if name == STOCKS else rules_run.TABLES
  found = {f"{folder}/{t}.parquet": f"{folder}*/{t}.parquet" for t in inside}
  kinds = ["log"] if name == STOCKS else ["log", "local"]
  kinds += ["money"] if name == MONEY else []
  return found | {
    f"rules-{kind}-{name}.parquet": f"rules-{kind}-{name}*.parquet"
    for kind in kinds
  }


def join(out, pattern, runs, want):
  """Write the rows of the snapshots `want` from the files of the `runs` that
  match the pattern into the new file out, in the order of their first day.
  Returns {file: its snapshots in out}."""
  left, parts = set(want), []
  for run in runs:
    for path in sorted(run.glob(pattern)):
      take = left.intersection(snapshots(path).unique())
      if take:
        parts.append((path, take))
        left -= take
  if not parts:
    return {}
  parts.sort(key=lambda part: min(DAY.findall(x)[-1] for x in part[1]))
  schema = pa.unify_schemas(
    [pq.read_schema(path).remove_metadata() for path, _ in parts],
    promote_options="permissive",
  )
  out.parent.mkdir(parents=True, exist_ok=True)
  with pq.ParquetWriter(out, schema) as writer:
    for path, take in parts:
      keep = snapshots(path).isin(take).to_numpy()
      table = pq.read_table(path).filter(pa.array(keep))
      writer.write_table(table.select(schema.names).cast(schema))
  return dict(parts)


def smiles(out, name, runs):
  """Copy smiles-NAME.csv from the first of the runs that has it for the fits of
  the run in out, with as many without a solution. Returns its path, or None."""
  f = pd.read_parquet(out / f"rules-{name}" / "fits.parquet")
  f = f[(f.clock == "trading") & f.fit.isin((rules_run.MAIN, rules_run.SECOND))]
  f = f[f.error != "two expiries at one time"]
  want = f.groupby("fit").ok.agg(["size", lambda ok: (~ok).sum()])
  for run in runs:
    path = run / f"smiles-{name}.csv"
    if path.exists():
      have = pd.read_csv(path).set_index("fit")[["fits", "failed"]]
      if (have.reindex(want.index).to_numpy() == want.to_numpy()).all():
        shutil.copyfile(path, out / path.name)
        return path
  return None


def combine(out, runs):
  """Write the directory out from the `runs`."""
  out, runs = Path(out), [Path(run) for run in runs]
  out.mkdir(parents=True)
  sources = []
  for name in (*cli.PAPER, STOCKS):
    want = wanted(name)
    for file, pattern in tables(name).items():
      parts = join(out / file, pattern, runs, want)
      for path, take in parts.items():
        sources.append(dict(table=file, source=path, snapshots=len(take)))
      none = sorted(set(want).difference(*parts.values()))
      print(f"{file}: {len(want) - len(none)} of {len(want)} snapshots")
      for x in none[:5]:
        print(f"  not {Path(x).stem}")
    if name != STOCKS and (out / f"rules-{name}").exists():
      path = smiles(out, name, runs)
      if path:
        sources.append(dict(table=path.name, source=path, snapshots=len(want)))
      print(f"smiles-{name}.csv: {path or 'no run has it for these fits'}")
  money = out / f"rules-money-{MONEY}.parquet"
  if money.exists():
    tab = rules_money.summary(pd.read_parquet(money))
    tab.to_csv(money.with_suffix(".csv"))
  pd.DataFrame(sources).to_csv(out / "sources.csv", index=False)


def main(argv=None):
  ap = argparse.ArgumentParser(
    prog="python -m experiments.benchmark.combine",
    description="Put the results of several runs together.",
  )
  ap.add_argument("out")
  ap.add_argument("runs", nargs="+")
  a = ap.parse_args(argv)
  combine(a.out, a.runs)


if __name__ == "__main__":
  main()
