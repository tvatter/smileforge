# Experiments: data collection and benchmarks

This package supports the research around `smileforge` and is never imported by it.

- `collect/`: collectors that freeze option snapshots in one schema (`collect/common.py`). They never fit, filter or fill quotes.
- `benchmark/`: the comparison of the note `docs/note/certified-surfaces.tex`, a 2x2: two fits of spline slices, LSCW (`smileforge.fit_lscw`) and CVI, each as fitted and followed by the three operations (repair, insert, certify). The models are `smileforge` (LSCW with the operations; its per-stage scores give LSCW as fitted, and the baseline without inserted slices, total variance linear in time), `CVI` (the slices of `smileforge.fit_cvi` before its repair) and `CVI+ops` (its published surface). `CVI-fine` (`--models cvi-fine`, not in the default set) is CVI with 50 constrained strikes and five passes, to check whether a finer discretization and more passes remove its violations. All models get the same frozen observations. CVI is written from its paper; the docstring of `fit_cvi` lists the choices that the paper leaves open.
- `demo.py`: small synthetic markets. `replay.py`: the regression benchmark on `data/fixtures` (its non-timing outputs must match `replay_measured.json`). `note_figure.py`, `note_basis.py`: the note's figures.

The `smileforge` package itself depends on NumPy and SciPy, and on Clarabel for `fit_cvi`. All commands below run from the repository root in the project environment (`uv run`, or with it activated).

## Environment

The pinned runs used Python 3.12.11 on Linux x86-64, as recorded in `data/fixtures/replay_measured.json` and the timing runs. `uv.lock` reproduces that environment on any Python 3.12:

```sh
uv sync --locked --python 3.12
```

The dependencies live in two groups of `pyproject.toml`: `collect` (pandas, pyarrow, yfinance, and on Python 3.12+ the ThetaData client) and `bench` (`collect` plus Clarabel, matplotlib and tabulate). Both are installed by default. Clarabel is pinned to 0.11.1, the version that CVI was measured with.

## Data

Everything is read from and written to `$SMILEFORGE_DATA`, which defaults to the repository's `data/`:

- `snapshots/{spx,ndx,rut,btc,eth}/*.parquet`, and a folder for each single stock: frozen snapshots, one file each, never overwritten;
- `manifest.csv`: each snapshot with its SHA-256 (tracked in git);
- `announcements.csv`: the quarterly results of the round on single stocks, with the source of each date and how it was checked (tracked in git);
- `results/<run>/`: raw per-snapshot outputs of the benchmark, `results/timing.json`, and `results/report/` for the tables.

`snapshots/` and `results/` are not tracked. The harness reads snapshots and never fetches data itself.

```sh
uv run python -m experiments.collect.yf_spx                    # ^SPX chain from Yahoo (US market hours)
# daily end-of-day SPX and SPXW chains from ThetaData (THETADATA_API_KEY in the
# environment or in the repository's untracked .env; the free tier covers
# 2023-06-01 onward with a one-day delay). Resumes where an interrupted run stopped.
uv run python -m experiments.collect.theta_spx --start 2025-01-01 --end 2025-12-31
# the same for the options on the Nasdaq-100 (NDX, NDXP) and Russell 2000 (RUT, RUTW)
uv run python -m experiments.collect.theta_spx --index NDX --start 2023-06-02 --end 2026-12-18
# and for single stocks, on the days around the results in announcements.csv
uv run python -m experiments.collect.theta_stock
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
```

The settings of both fits (smileforge's grid spacing and prior, CVI's knot placement) were chosen on development data, January to June 2025, which the test sets do not use.

### Rules between expiries

`rules` compares rules for the smile between two expiries: it hides expiries from the fit and prices their quotes from the two fitted neighbors. [docs/paper/protocol.md](../../docs/paper/protocol.md) defines the data, designs, rules, errors and claims of its rounds, each fixed before its new data was requested. Every table comes from these commands:

```sh
sets="spx-dev spx-2023-24 spx-2026 spx-test crypto-dev eth-test btc-test btc-2022-24 eth-2022-24 ndx rut"
for d in $sets; do
  bench rules $d --workers 34         # results/rules-DATASET
  bench rules-local $d --workers 34   # local volatility of the sparse chains
done
for d in spx-2023-24 spx-2026; do
  bench rules-money $d --workers 34   # what the choice of rule is worth
done
# results/rules-report, and the rows of the paper's tables. The coins are also
# reported in calendar time.
calendar="btc-test:calendar eth-test:calendar btc-2022-24:calendar eth-2022-24:calendar"
bench rules-report $sets $calendar --tex docs/paper/tables
```

`claims.csv`, `second.csv`, `third.csv` and `fourth.csv` hold the claims of the four rounds.

The round on single stocks has an evaluation of its own, `benchmark/stocks.py`: its options are American, and its designs depend on the announcements. The last command writes its tables next to the run, with the claims in `claims.csv`, and the rows of the paper's two tables on single stocks:

```sh
uv run python -m experiments.benchmark.stocks run --workers 34   # results/stocks
uv run python -m experiments.benchmark.stocks report --tex docs/paper/tables
```

`rules` refuses snapshots that differ from `data/manifest.csv` and never overwrites a run. An SPX day takes about 100 s on one core, most of it for the dense arbitrage checks of every gap.

Implementation notes:

- `benchmark/prep.py` estimates forwards, discounts, IV error scales and anchors from training rows only.
- `benchmark/prep.py` also holds the trading clock of the SPX snapshots (`trading_time`), with the exchange's holidays.
- `benchmark/splits.py` holds out contiguous strike blocks, whole wings and interior expiries (round robin over five folds). Calls and puts at the same strike stay grouped. `between` hides the expiries that score the rules between expiries.
- `benchmark/rules.py` defines these rules on its own, without the library's interpolation, and checks the conditions and the densities of the averages. `rules_run.py` runs them, `rules_money.py` prices products and local volatilities, `rules_report.py` writes the tables and evaluates the claims, and `rules_tex.py` turns tables into rows for the paper.
- `benchmark/audit.py` is the common finite-grid check in normalized calls.
- `benchmark/models.py` contains the thin adapters.
