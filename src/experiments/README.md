# Experiments: data collection and benchmarks

This package supports the research around `smileforge` and is never imported by it.

- `collect/`: collectors that freeze option snapshots in one schema (`collect/common.py`). They never fit, filter or fill quotes.
- `benchmark/`: the comparison of the note `docs/note/certified-surfaces.tex`, a 2x2: two fits of spline slices, LSCW (smileforge's fit) and CVI, each as fitted and followed by the three operations (repair, insert, certify). The models are `smileforge` (LSCW with the operations; its per-stage scores give LSCW as fitted), `CVI` (CVI as its paper prescribes) and `CVI+ops` (CVI's slices followed by the operations, `benchmark/cvi_ops.py`). `CVI-fine` (`--models cvi-fine`, not in the default set) is CVI with 50 constrained strikes and up to five passes, to check whether a finer discretization and more passes remove its violations. All models get the same frozen observations, and the harness keeps each implementation's own objective, constraints and diagnostics. The one exception is stated: CVI's pinned implementation is not its author's, and the adapter follows the paper where the implementation departs from it or leaves a choice (knot range, calendar convention, extrapolation; `benchmark/models.py`). CVI's knots are rounded outward to multiples of 1/64, so that the certificate's rationals stay small and one CVI fit serves both CVI arms.
- `demo.py`: small synthetic markets. `replay.py`: the regression benchmark on `data/fixtures` (its non-timing outputs must match `replay_measured.json`). `note_figure.py`, `note_basis.py`: the note's figures.

Third-party code is only needed here. The `smileforge` package itself depends on NumPy and SciPy alone. All commands below run from the repository root in the project environment (`uv run`, or with it activated).

## Environment

The pinned runs used Python 3.12.11 on Linux x86-64, as recorded in `data/fixtures/replay_measured.json` and the timing runs. `uv.lock` reproduces that environment on any Python 3.12:

```sh
uv sync --locked --python 3.12
```

The dependencies live in two groups of `pyproject.toml`: `collect` (pandas, pyarrow, yfinance, and on Python 3.12+ the ThetaData client) and `bench` (`collect` plus CVI and its solvers). Both are installed by default. CVI comes from git at a pinned commit (`[tool.uv.sources]`). Its plotly dependency is dropped by an override, because only its unused plotting module needs it. CVI solves with cvxpy 1.8.2 and Clarabel 0.11.1, the versions in its own lock file.

## Data

Everything is read from and written to `$SMILEFORGE_DATA`, which defaults to the repository's `data/`:

- `snapshots/{spx,btc,eth}/*.parquet`: frozen snapshots, one file each, never overwritten;
- `manifest.csv`: each snapshot with its SHA-256 (tracked in git);
- `results/<run>/`: raw per-snapshot outputs of the benchmark, `results/timing.json`, and `results/report/` for the tables.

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

Thread pools are capped at one thread. The note's evidence comes from these runs; `report` pools the runs of a data set (directories `results/DATASET` and `results/DATASET-*`).

```sh
bench() { uv run python -m experiments.benchmark "$@"; }
bench run synthetic                   # smileforge, CVI and CVI+ops -> results/synthetic-default
bench run btc-test                    # BTC, July to December 2025 (crypto-test adds ETH)
bench run spx-test                    # SPX, ISO weeks 27 to 53 of 2025
taskset -c 2 uv run python -m experiments.benchmark timing   # single-core times, results/timing.json
bench report                          # tables in results/report: synthetic, btc-test, spx-test
bench controls                        # the two reproducibility controls
bench calendar                        # CVI calendar convention: fixed K/F against fixed strike
```

The settings were chosen on the development dates (January to June 2025): `bench run crypto-dev --models sweep` (and `spx-dev`) for smileforge's grid and prior, and CVI's knot placement among four candidates on the same dates; `bench report crypto-dev spx-dev` tabulates the sweep.

Implementation notes:

- `benchmark/prep.py` estimates forwards, discounts, IV error scales and anchors from training rows only.
- `benchmark/splits.py` holds out contiguous strike blocks, whole wings and interior expiries (round robin over five folds). Calls and puts at the same strike stay grouped.
- `benchmark/audit.py` is the common finite-grid check in normalized calls.
- `benchmark/models.py` contains the thin adapters.
