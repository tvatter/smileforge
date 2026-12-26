# Experiments: data collection and benchmarks

This package supports the research around `smileforge` and is never imported by it.

- `collect/`: collectors that freeze option snapshots in one schema (`collect/common.py`). They never fit, filter or fill quotes.
- `benchmark/`: the evidence of the note `docs/note/certified-surfaces.tex`: what the steps repair, certify and interpolate do for four fits of spline slices. The fits (`benchmark/models.py`) are `P-splines`, `CVI` with the settings of its paper, `CVI-optimized` and `LSCW`. All get the same frozen observations and take the same steps after their own fit.
- `demo.py`: small synthetic markets. `replay.py`: the regression benchmark on `data/fixtures` (its non-timing outputs must match `replay_measured.json`). `note_figure.py`, `note_basis.py`: the note's figures.

The `smileforge` package itself depends on NumPy and SciPy, and on Clarabel for `fit_cvi`. All commands below run from the repository root in the project environment (`uv run`, or with it activated).

## Environment

The runs used Python 3.12 on Linux x86-64; `data/fixtures/replay_measured.json` and the tables of times record the exact versions. `uv.lock` reproduces the packages on any Python 3.12:

```sh
uv sync --locked --python 3.12
```

The dependencies live in two groups of `pyproject.toml`: `collect` (pandas, pyarrow, yfinance, and on Python 3.12+ the ThetaData client) and `bench` (`collect` plus Clarabel, matplotlib and tabulate). Both are installed by default. Clarabel is pinned to 0.11.1, the version that CVI was measured with.

## Data

Everything is read from and written to `$SMILEFORGE_DATA`, which defaults to the repository's `data/`:

- `snapshots/{spx,btc,eth}/*.parquet`: frozen snapshots, one file each, never overwritten;
- `manifest.csv`: each snapshot with its SHA-256 (tracked in git);
- `results/DATASET-SPEC/`: the tables of a run, three files per snapshot; `results/timing/`, `results/stability/`: one table per data set; `results/report/`: the tables of the note.

`snapshots/` and `results/` are not tracked. The harness reads snapshots and never fetches data itself.

```sh
uv run python -m experiments.collect.yf_spx                    # ^SPX chain from Yahoo (US market hours)
# daily end-of-day SPX and SPXW chains from ThetaData (THETADATA_API_KEY in the
# environment or in the repository's untracked .env; the free tier covers
# 2023-06-01 onward with a one-day delay). Resumes where an interrupted run stopped.
uv run python -m experiments.collect.theta_spx --start 2025-01-01 --end 2025-12-31
uv run python -m experiments.collect.deribit_public --currency BTC
# daily 2025 Deribit snapshots from the OME quote caches. This collector runs
# outside the uv environment, with OME's interpreter, which has the `ome` package:
PYTHONPATH=src $OME/.venv/bin/python -m experiments.collect.ome_export --asset BTC \
    --start 2025-01-01 --end 2025-12-31 --time 12:00
```

## Commands

Thread pools are capped at one thread. A run resumes where it stopped, and refuses snapshots that are not those of `data/manifest.csv`. Add `--limit 3` to try a command on three snapshots.

```sh
bench() { uv run python -m experiments.benchmark "$@"; }
# 1. The settings of the fits, on January to June 2025 -> results/report/settings.csv
bench run spx-dev --models tuning
bench run crypto-dev --models tuning
bench settings
# 2. The four fits
bench run synthetic
bench run synthetic --models squared  # LSCW with a squared loss
for d in synthetic btc-test spx-test; do
  bench run $d --models slices          # repaired from the slices alone, without the fits' metric
done
bench run btc-test                    # BTC, July to December 2025
bench run spx-test                    # SPX, 30 June to 31 December 2025
bench run btc-2022-24                 # new days, at held-out strikes and wings only
bench run spx-2026
# 3. Single-core times, on an idle machine, and the moves of the surfaces when the quotes move
taskset -c 2 uv run python -m experiments.benchmark timing synthetic btc-test spx-test
bench stability synthetic btc-test spx-test
bench report                          # results/report: note_tables.tex, RESULTS.md, CSV files
# 4. The certified surfaces of January to June 2025, all quotes used: the largest
# w - k w'/2 between the end knots (bound), and the cells left to the exact test
uv run python - <<'EOF'
from experiments.benchmark.__main__ import ROOT, load, snapshots
from experiments.benchmark.run import run_many
import pandas as pd

out = ROOT / "results" / "dev-full"
days = snapshots("spx-dev") + snapshots("crypto-dev")
print("failed:", [x for x in run_many(load, days, out, designs=("full",)) if x[1]])
a = pd.concat(map(pd.read_parquet, out.glob("*.audits.parquet")))
a = a[a.stage == "final"].groupby("model")
print(a.agg({"bound": "max", "cells": "sum", "exact_cells": "sum"}))
EOF
```

How it scores:

- `benchmark/prep.py` estimates forwards, discounts and IV errors from training rows only. The forward and the discount of an expiry come from put-call parity at three strikes or more within 12% of the spot; pairs whose two spreads add up to more than 5% of the spot are left out, and so is a discount that implies a rate far from 0 to 10%. `benchmark/splits.py` holds out blocks of strikes, wings and interior expiries; a call and a put at the same strike stay together.
- `benchmark/stages.py`: each fit is scored as fitted, after the repair, and as published. Averages along rays need slices that certify, so the slices as fitted, and those repaired, are joined by the usual rule, total variance linear in time.
- All fits and stages are scored at the same held-out expiries, those that every fit prices. A fit that the certificate still rejects after the repair counts as refused and prices none; P-splines leave expiries with fewer than five quotes to the interpolation, so they have no price before the second expiry if the first one is that short. `DATASET_left_out.csv` has the share of the quotes that this leaves out, by design.
- `benchmark/audit.py` looks at a surface from outside: arbitrage on a grid, its value over its trading cost, and strikes without a local volatility. `report` stops if it finds anything in a certified surface. For the same fits to all quotes, `run.misfit` gives the error at these quotes and the share priced inside the spread.
- The settings follow a rule, `report.settings`: among the candidates `models.tuning`, the one whose errors after the steps are never far from the best on SPX wings and on BTC and ETH wings and strikes.
