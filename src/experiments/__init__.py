"""Experiments around the volfit package: data collection and benchmarks.

- `experiments.collect`: collectors that freeze option snapshots (SPX from
  yfinance, Deribit live and from OME quote caches).
- `experiments.benchmark`: comparator adapters, splits, metrics, audit, timing
  and report (`python -m experiments.benchmark`).
- `experiments.demo`, `experiments.replay`: a small synthetic market and the
  regression benchmark on the replay fixtures.

The volfit package never imports anything from here. Snapshots and raw results
live under DATA (`$VOLFIT_DATA`, default the repository's `data/`), outside
version control except the fixtures and the snapshot manifest.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("VOLFIT_DATA", REPO / "data"))
