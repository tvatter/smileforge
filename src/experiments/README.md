# Experiments: data collection and benchmarks

This package supports the research around `smileforge` and is never imported by it.

- `collect/`: collectors that freeze option snapshots in one schema (`collect/common.py`). They never fit, filter or fill quotes.
- `benchmark/`: compares smileforge with CVI and with fast-vollib's SVI, SSVI and spline fitters. All models get the same frozen observations, and the harness keeps each implementation's own objective, constraints and diagnostics.
- `demo.py`: small synthetic markets. `replay.py`: the regression benchmark on `data/fixtures` (its non-timing outputs must match `replay_measured.json`). `legacy_projection.py`: an earlier projection, kept as a comparison in the replay.

Third-party code is only needed here. The `smileforge` package itself depends on NumPy and SciPy alone. All commands below run from the repository root in the project environment (`uv run`, or with it activated).

## Environment

The pinned run used Python 3.12.16 on Linux x86-64. `uv.lock` reproduces that environment on Python 3.12:

```sh
uv sync --locked --python 3.12.16
```

The dependencies live in two groups of `pyproject.toml`: `collect` (pandas, pyarrow, yfinance, and on Python 3.12+ the ThetaData client) and `bench` (`collect` plus the solvers and the comparators). Both are installed by default. CVI and fast-vollib come from git at pinned commits (`[tool.uv.sources]`). CVI's plotly dependency is dropped by an override, because only its unused plotting module needs it. CVI solves with cvxpy 1.8.2 and Clarabel 0.11.1, the versions in its own lock file. fast-vollib is installed as its core package only, without the torch, jax or numba extras.

## Data

Everything is read from and written to `$SMILEFORGE_DATA`, which defaults to the repository's `data/`:

- `snapshots/{spx,btc,eth}/*.parquet`: frozen snapshots, one file each, never overwritten;
- `manifest.csv`: each snapshot with its SHA-256 (tracked in git);
- `results/<run>/`: raw per-snapshot outputs of the benchmark, and `results/report/` for the tables.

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

Thread pools are capped at one thread.

```sh
bench() { uv run python -m experiments.benchmark "$@"; }
bench controls                        # the two reproducibility controls
bench calendar                        # CVI calendar-convention check
bench run synthetic                   # also: spx, crypto-live, crypto-test
bench run crypto-dev --models tuning  # equal-budget tuning on development dates
bench run crypto-test --models <frozen choice> --name crypto-test-tuned
bench run DATASET --models refined --name DATASET-refined   # certified time refinement
bench run spx --models wide --name spx-wide                 # wider knot range
taskset -c 2 uv run python -m experiments.benchmark timing             # latency on one performance core
bench report                          # tables in data/results/report, plot in docs/figures
```

Implementation notes:

- `benchmark/prep.py` estimates forwards, discounts, IV error scales and anchors from training rows only.
- `benchmark/splits.py` holds out contiguous strike blocks, whole wings and interior expiries. Calls and puts at the same strike stay grouped.
- `benchmark/audit.py` is the common finite-grid check in normalized calls.
- `benchmark/models.py` contains the thin adapters.
