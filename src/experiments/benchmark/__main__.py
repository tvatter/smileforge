"""Benchmark CLI. Run in the project environment (`uv run`).

    python -m experiments.benchmark controls  # Section-3 controls
    python -m experiments.benchmark calendar  # CVI calendar convention
    python -m experiments.benchmark run DATASET [--models SPEC] [--workers N]
        [--name NAME]
    python -m experiments.benchmark timing [--reps N] [--models SPEC
        --match KEY --name NAME]
    python -m experiments.benchmark report

DATASET: synthetic, spx, spx-dev, spx-dev3, spx-test, crypto-live,
crypto-dev, crypto-test. Snapshots are read from $SMILEFORGE_DATA (default: the
repository's data/), results go to $SMILEFORGE_DATA/results/NAME. Thread
pools are capped at one thread.
"""

import argparse
import json
import os
import sys

for _v in (
  "OPENBLAS_NUM_THREADS",
  "OMP_NUM_THREADS",
  "MKL_NUM_THREADS",
  "NUMEXPR_NUM_THREADS",
):
  os.environ.setdefault(_v, "1")

# Thread caps must precede the NumPy import.
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import DATA as ROOT  # noqa: E402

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
EARLY_CLOSE = ("20250703", "20251128", "20251224")
# Whole ISO weeks on each side, like the weekly blocks of the bootstrap.
SPX_TEST_FROM = pd.Timestamp("2025-06-30")  # Monday of ISO week 2025-W27


def spx_2025(snap):
  """ThetaData SPX end-of-day chains of 2025, early-close days excluded."""
  return [
    p
    for p in (snap / "spx").glob("*thetadata_2025*")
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

  if dataset == "spx":
    return rel((snap / "spx").glob("*yfinance*"))
  if dataset == "spx-dev3":  # every third development day, for comparators
    return keys("spx-dev")[::3]
  if dataset in ("spx-dev", "spx-test"):
    return rel(p for p in spx_2025(snap) if (dataset == "spx-dev") == dev(p))
  if dataset == "crypto-live":
    return rel(
      list((snap / "btc").glob("*deribit-public*"))
      + list((snap / "eth").glob("*deribit-public*"))
    )
  files = list((snap / "btc").glob("*ome-cache_2025*")) + list(
    (snap / "eth").glob("*ome-cache_2025*")
  )

  def day(p):
    return pd.Timestamp(p.stem.split("_")[-1])

  if dataset == "crypto-dev":  # January to June, every 14th day
    return rel(
      p for p in files if day(p).month <= 6 and (day(p).dayofyear - 1) % 14 == 0
    )
  if dataset == "crypto-test":  # July to December, every day
    return rel(p for p in files if day(p).month >= 7)
  raise SystemExit(f"Unknown dataset {dataset}")


def main(argv=None):
  ap = argparse.ArgumentParser(
    prog="python -m experiments.benchmark", description=__doc__.splitlines()[0]
  )
  sub = ap.add_subparsers(dest="cmd", required=True)
  sub.add_parser("controls")
  c = sub.add_parser("calendar")
  c.add_argument("--seeds", type=int, default=10)
  r = sub.add_parser("run")
  r.add_argument("dataset")
  r.add_argument("--models", default="default")
  r.add_argument("--workers", type=int, default=6)
  r.add_argument("--name")
  r.add_argument("--limit", type=int)
  t = sub.add_parser("timing")
  t.add_argument("--reps", type=int, default=15)
  t.add_argument("--models", help="extra run: build_models spec")
  t.add_argument(
    "--match", help="extra run: only inputs whose key contains this"
  )
  t.add_argument("--name", default="timing")
  sub.add_parser("report")
  a = ap.parse_args(argv)
  out = ROOT / "results"
  out.mkdir(parents=True, exist_ok=True)

  if a.cmd == "controls":
    from smileforge import G8

    from . import controls
    from .models import CVI, SSVI, SVI, Smileforge, Spline, legacy

    res = controls.run(
      [
        Smileforge("smileforge"),
        legacy("smileforge-G8", G8),
        CVI(),
        SVI(),
        SVI("SVI-pen1", butterfly_penalty=1.0),
        SSVI(),
        Spline(),
      ]
    )
    (out / "controls.json").write_text(json.dumps(res, indent=1, default=str))
    for case, v in res.items():
      print(case, "truth", np.round(v["truth"], 8))
      for name, x in v.items():
        if isinstance(x, dict):
          print(f"  {name:12s} {x.get('errors_bp', x.get('error'))}")
      if "convex_bound_bp" in v:
        print(f"  SVI/SSVI convexity bound: {v['convex_bound_bp']:.2f} bp")
  elif a.cmd == "calendar":
    from . import calendar

    frames = [
      calendar.run(range(a.seeds), mu=mu).assign(mu=mu) for mu in (0.3, 1.0)
    ]
    df = pd.concat(frames)
    df.to_csv(out / "calendar.csv", index=False)
    print(
      df.groupby(["mu", "case", "model"])
      .mean(numeric_only=True)
      .drop(columns="seed")
      .to_string()
    )
  elif a.cmd == "run":
    from .run import run_many

    ks = keys(a.dataset)[: a.limit]
    dest = out / (a.name or f"{a.dataset}-{a.models}")
    print(f"{len(ks)} snapshots -> {dest}", flush=True)
    for key, n, err in run_many(load, ks, dest, a.models, a.workers):
      print(f"{key}: {n} target rows" + (f"\n{err}" if err else ""), flush=True)
  elif a.cmd == "timing":
    from .timing import main as timing

    timing(out, a.reps, a.models, a.match, a.name)
  elif a.cmd == "report":
    from .report import main as report

    report(out)


if __name__ == "__main__":
  sys.exit(main())
