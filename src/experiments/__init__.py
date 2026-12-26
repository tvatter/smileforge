"""Experiments around the smileforge package: data collection and benchmarks.

- `experiments.collect`: collectors that freeze option snapshots (SPX from
  yfinance, SPX, NDX and RUT from ThetaData, Deribit live and from OME quote
  caches).
- `experiments.benchmark`: the four fits, splits, stages, audit, timing,
  stability and report (`python -m experiments.benchmark`).
- `experiments.demo`, `experiments.replay`: a small synthetic market and the
  regression benchmark on the replay fixtures.
- `experiments.note_figure`, `experiments.note_basis`: the figures of the
  note (docs/figures/note-*.pdf).

The smileforge package never imports anything from here. Snapshots and raw
results live under DATA (`$SMILEFORGE_DATA`, default the repository's `data/`),
outside version control except the fixtures and the snapshot manifest.
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SMILEFORGE_DATA", REPO / "data"))
