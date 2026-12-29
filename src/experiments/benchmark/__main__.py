"""Benchmark CLI. Run in the project environment (`uv run`).

    python -m experiments.benchmark run DATASET [--models SPEC] [--workers N]
    python -m experiments.benchmark settings
    python -m experiments.benchmark timing DATASET ... [--models SPEC]
        [--reps N]
    python -m experiments.benchmark stability DATASET ... [--models SPEC]
        [--workers N]
    python -m experiments.benchmark report [DATASET ...]
    python -m experiments.benchmark rules DATASET [--workers N] [--name NAME]
        [--rules RULE ...] [--fits FIT ...] [--designs DESIGN ...]
    python -m experiments.benchmark rules-report DATASET ... [--out DIR]
        [--tex DIR]
    python -m experiments.benchmark rules-money DATASET [--workers N]
    python -m experiments.benchmark rules-local DATASET [--workers N]

`run` fits the models of SPEC (models.build_models: `default`, the four fits)
to every snapshot of the data set, and resumes where it stopped (run.py).
`settings` applies the rule that chooses their settings (report.settings) to
the runs of `tuning` on spx-dev and crypto-dev. `timing` times the fits on one
core (timing.py) and `stability` measures how far they move when the quotes
do (stability.py), by default without the P-splines. `report` makes the
tables of the note (report.py).

`rules` scores the rules between expiries (rules_run.py), on snapshots that
match data/manifest.csv, into the new directory results/rules-NAME (default
DATASET), and with --rules only some of them, which is much faster. --fits and
--designs restrict the fits and the chains.
`rules-report` writes the tables and claims of such runs (rules_report.py) into
results/rules-report, and the rows of the paper's tables (rules_tex.py) into
the directory --tex; DATASET:calendar takes the rows in calendar time only.
`rules-money` prices digitals, variance swaps, forward starts and local
volatilities under these rules (rules_money.py) into
results/rules-money-DATASET.parquet and their summary into the .csv next to
it. `rules-local` compares the local volatility of sparse chains with that of
the full chain, into results/rules-local-DATASET.parquet. Both take --fits.

Snapshots are read from $SMILEFORGE_DATA (default: the repository's data/) and
must be those of data/manifest.csv; results go to $SMILEFORGE_DATA/results.
--limit N takes N snapshots only, to try a command: spread evenly over the
data set, but the first N for `rules`, `rules-money` and `rules-local`. Thread
pools are capped at one thread.
"""

import argparse
import os
import sys

for _v in (
  "OPENBLAS_NUM_THREADS",
  "OMP_NUM_THREADS",
  "MKL_NUM_THREADS",
  "NUMEXPR_NUM_THREADS",
):
  os.environ.setdefault(_v, "1")

# Thread caps must precede the NumPy import (pandas imports it).
import pandas as pd  # noqa: E402

from .. import DATA as ROOT  # noqa: E402
from .. import REPO  # noqa: E402

KINDS = ("smooth", "skew", "event")
MODES = ("base", "sparse", "outliers", "no_call_wing")


def load(key):
  from .prep import build_market

  if key.startswith("syn/"):
    from .synthetic import market

    _, kind, mode, seed = key.split("/")
    df, truth = market(kind, mode, seed=int(seed))
    return build_market(df, truth=truth)
  return build_market(pd.read_parquet(ROOT / key))


# Early-close sessions (13:00 ET): their end-of-day chains are near empty.
EARLY_CLOSE = (
  *("20230703", "20231124", "20240703", "20241129", "20241224"),
  *("20250703", "20251128", "20251224", "20261127", "20261224"),
)
# Days on which no expiry of an index has enough quotes for a forward.
NO_FORWARD = {"ndx": ("20240425",), "rut": ()}
# Whole ISO weeks on each side, like the weekly blocks of the bootstrap.
SPX_TEST_FROM = pd.Timestamp("2025-06-30")  # Monday of ISO week 2025-W27


def spx(snap, *years):
  """ThetaData SPX end-of-day chains of the years, early-close days
  excluded."""
  return [
    p
    for year in years
    for p in (snap / "spx").glob(f"*thetadata_{year}*")
    if p.stem.split("_")[-1][:8] not in EARLY_CLOSE
  ]


def dev(p):
  """Development dates: ISO weeks 1 to 26 of 2025 (2025-01-02..06-27),
  every trading day; test: ISO weeks from 27 on (2025-06-30..12-31). As for
  crypto, the first half of the year is for development, the second for
  the test; the split falls between ISO weeks."""
  return pd.Timestamp(p.stem.split("_")[-1][:8]) < SPX_TEST_FROM


def keys(dataset):
  if dataset == "synthetic":
    return [f"syn/{k}/{m}/{s}" for k in KINDS for m in MODES for s in range(5)]
  snap = ROOT / "snapshots"

  def rel(ps):
    return sorted(str(p.relative_to(ROOT)) for p in ps)

  if dataset in ("spx-dev", "spx-test"):
    return rel(p for p in spx(snap, 2025) if (dataset == "spx-dev") == dev(p))
  if dataset == "spx-2023-24":  # from June 2023 on, where the source starts
    return rel(spx(snap, 2023, 2024))
  # Chains of 21 December 2026 on were looked at before the protocol's second
  # round, so its data stop on the Friday before.
  if dataset == "spx-2026":
    return rel(
      p for p in spx(snap, 2026) if p.stem.split("_")[-1][:8] <= "20261218"
    )
  # From 2 June 2023, after the day that tested the access to the source.
  if dataset in ("ndx", "rut"):
    return rel(
      p
      for p in (snap / dataset).glob("*thetadata_*")
      if "20230602" <= (d := p.stem.split("_")[-1][:8]) <= "20261218"
      and d not in (*EARLY_CLOSE, *NO_FORWARD[dataset])
    )
  coin, _, part = dataset.partition("-")
  coins = {"btc": ["btc"], "eth": ["eth"], "crypto": ["btc", "eth"]}
  if coin in ("btc", "eth") and part == "2022-24":  # every day
    return rel((snap / coin).glob("*ome-cache_202[234]*"))
  if coin not in coins or part not in ("dev", "test"):
    raise SystemExit(f"Unknown dataset {dataset}")
  files = [p for c in coins[coin] for p in (snap / c).glob("*ome-cache_2025*")]

  def day(p):
    return pd.Timestamp(p.stem.split("_")[-1])

  if part == "dev":  # January to June, every 14th day
    return rel(
      p for p in files if day(p).month <= 6 and (day(p).dayofyear - 1) % 14 == 0
    )
  return rel(p for p in files if day(p).month >= 7)  # July to December


DATASETS = (
  "synthetic",
  "btc-dev",
  "btc-test",
  "eth-dev",
  "eth-test",
  "crypto-dev",
  "crypto-test",
  "btc-2022-24",
  "eth-2022-24",
  "spx-dev",
  "spx-test",
  "spx-2023-24",
  "spx-2026",
  "ndx",
  "rut",
)


def check_manifest(keys):
  """Refuse a snapshot that is not the one the tracked manifest records."""
  from ..collect.common import sha256

  want = pd.read_csv(REPO / "data" / "manifest.csv").set_index("file").sha256
  bad = [k for k in keys if want.get(k) != sha256(ROOT / k)]
  if bad:
    raise SystemExit(f"Not the snapshots of data/manifest.csv: {bad[:3]} ...")


# The snapshots that a complete data set has.
SIZES = {
  "synthetic": 60,
  "btc-dev": 13,
  "crypto-dev": 26,
  "spx-dev": 121,
  "btc-test": 184,
  "spx-test": 126,
  "btc-2022-24": 1096,
  "spx-2026": 242,
}
# Days whose hidden expiries belong to the paper on averages along rays.
NO_EXPIRIES = ("btc-2022-24", "spx-2026")


def snapshots(dataset, limit=None):
  """The keys of a complete data set, or `limit` of them, evenly spread. The
  longest ones first, so that no worker is left alone with one."""
  ks = keys(dataset)
  if len(ks) != SIZES.get(dataset, len(ks)):
    raise SystemExit(f"{dataset}: {len(ks)} of {SIZES[dataset]} snapshots")
  if limit:
    ks = ks[:: max(1, len(ks) // limit)][:limit]
  if dataset != "synthetic":
    check_manifest(ks)
    ks.sort(key=lambda k: -(ROOT / k).stat().st_size)
  return ks


def main(argv=None):
  ap = argparse.ArgumentParser(
    prog="python -m experiments.benchmark", description=__doc__.splitlines()[0]
  )
  sub = ap.add_subparsers(dest="cmd", required=True)
  sub.add_parser("settings")
  sub.add_parser("report").add_argument("datasets", nargs="*")
  r = sub.add_parser("run")
  r.add_argument("dataset")
  r.add_argument("--models", default="default")
  t = sub.add_parser("timing")
  t.add_argument("datasets", nargs="+")
  t.add_argument("--models", default="default")
  t.add_argument("--reps", type=int, default=3)
  s = sub.add_parser("stability")
  s.add_argument("datasets", nargs="+")
  s.add_argument("--models", default="CVI,CVI-optimized,LSCW")
  h = sub.add_parser("thin")
  h.add_argument("datasets", nargs="+")
  h.add_argument("--models", default="default")
  for p in (r, s, h):
    p.add_argument("--workers", type=int, default=6)
  for p in (r, t, s, h):
    p.add_argument("--limit", type=int)
  b = sub.add_parser("rules")
  b.add_argument("dataset")
  b.add_argument("--workers", type=int, default=6)
  b.add_argument("--name", help="results/rules-NAME, default: the data set")
  b.add_argument("--rules", nargs="+", help="names of rules.RULES")
  b.add_argument("--fits", nargs="+", help="names of rules_run.FITS")
  b.add_argument("--designs", nargs="+", help="chains of rules_run.chains")
  b.add_argument("--limit", type=int)
  c = sub.add_parser("rules-report")
  c.add_argument("datasets", nargs="+")
  c.add_argument("--out", help="default: $SMILEFORGE_DATA/results/rules-report")
  c.add_argument("--tex", help="directory for the rows of the paper's tables")
  for name in ("rules-money", "rules-local"):
    m = sub.add_parser(name)
    m.add_argument("dataset")
    m.add_argument("--workers", type=int, default=6)
    m.add_argument("--fits", nargs="+", help="names of rules_run.FITS")
    m.add_argument("--limit", type=int)
  a = ap.parse_args(argv)
  out = ROOT / "results"

  if a.cmd == "run":
    from .run import DESIGNS, run_many

    designs = [
      d
      for d in DESIGNS
      if not (d == "expiry" and a.dataset in NO_EXPIRIES)
      and not (d == "full" and a.models == "tuning")
    ]
    ks = snapshots(a.dataset, a.limit)
    dest = out / f"{a.dataset}-{a.models}".replace("/", "_")
    print(f"{len(ks)} snapshots -> {dest}", flush=True)
    failed = 0
    for key, error in run_many(load, ks, dest, a.models, a.workers, designs):
      print(key, error or "", flush=True)
      failed += error is not None
    return f"{failed} snapshots failed" if failed else 0
  if a.cmd == "settings":
    from .report import fmt, settings

    t = settings(out)
    (out / "report").mkdir(exist_ok=True)
    t.to_csv(out / "report" / "settings.csv")
    print(fmt(t.reset_index()))
  elif a.cmd == "timing":
    from .models import build_models
    from .timing import timing

    for ds in a.datasets:
      path = out / "timing" / f"{ds}.parquet"
      timing(load, snapshots(ds, a.limit), build_models(a.models), path, a.reps)
  elif a.cmd == "stability":
    from .stability import stability

    for ds in a.datasets:
      path = out / "stability" / f"{ds}.parquet"
      stability(load, snapshots(ds, a.limit), a.models, path, a.workers)
  elif a.cmd == "thin":
    from .thin import run as thin

    for ds in a.datasets:
      name = ds if a.models == "default" else f"{ds}-{a.models}"
      path = out / "thin" / f"{name}.parquet"
      thin(load, snapshots(ds, a.limit), a.models, path, a.workers)
  elif a.cmd == "report":
    from .report import report

    report(out, a.datasets)
  elif a.cmd == "rules":
    from .rules_run import run

    ks = keys(a.dataset)[: a.limit]
    if a.dataset != "synthetic":
      check_manifest(ks)
    dest = out / f"rules-{a.name or a.dataset}"
    print(f"{len(ks)} snapshots -> {dest}", flush=True)
    only = dict(rules=a.rules, fits=a.fits, designs=a.designs)
    run(load, ks, dest, a.workers, **only)
  elif a.cmd == "rules-report":
    from .rules_report import main as rules_report

    rules_report(out, a.datasets, a.out, a.tex)
  elif a.cmd in ("rules-money", "rules-local"):
    from . import rules_money

    ks = keys(a.dataset)[: a.limit]
    if a.dataset != "synthetic":
      check_manifest(ks)
    dest = out / f"{a.cmd}-{a.dataset}.parquet"
    only = dict(fits=a.fits) if a.fits else {}
    if a.cmd == "rules-local":
      rules_money.run(load, ks, dest, a.workers, rules_money.local, **only)
    else:
      rules_money.run(load, ks, dest, a.workers, **only)
      tab = rules_money.summary(pd.read_parquet(dest))
      tab.to_csv(dest.with_suffix(".csv"))
      print(tab.round(3).to_string())


if __name__ == "__main__":
  sys.exit(main())
