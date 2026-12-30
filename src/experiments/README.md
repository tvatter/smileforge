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

- `snapshots/{spx,ndx,rut,btc,eth}/*.parquet`, and a folder for each single stock: frozen snapshots, one file each, never overwritten;
- `manifest.csv`: each snapshot with its SHA-256 (tracked in git);
- `announcements.csv`: the quarterly results of the round on single stocks, with the source of each date and how it was checked (tracked in git);
- `results/DATASET-SPEC/`: the tables of a run, three files per snapshot; `results/timing/`, `results/stability/`, `results/thin/`: one table per data set; `results/report/`: the tables of the note. The commands on the rules between expiries, below, name their own.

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
taskset -c 2 uv run python -m experiments.benchmark timing spx-2026 --models CVI,CVI-optimized,LSCW
bench stability synthetic btc-test spx-test
bench thin btc-test spx-test          # a few wide quotes per expiry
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
- `benchmark/thin.py` makes these: five or ten quotes per expiry out of a chain, three times as wide. It gives the error against the quotes left out, and the share of the slices whose density has several peaks.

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
# The smiles of all runs once more, for what no run stores, and a finer search
# for falls of the total variance of White's rule, which both reports take:
# results/rules-log-DATASET.
uv run python -m experiments.benchmark.rules_log run $sets stocks --workers 34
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
uv run python -m experiments.benchmark.rules_log report --tex docs/paper/tables
# the conditions on each smile, and its distance from the quotes: results/smiles-DATASET.csv
PYTHONPATH=src uv run python docs/paper/numbers/smiles.py $sets --workers 34 --out data/results
# the tables of the protocol's section "Additions after a review", from all reports
uv run python -m experiments.benchmark.additions
```

`rules` refuses snapshots that differ from `data/manifest.csv` and never overwrites a run. An SPX day takes about 100 s on one core, most of it for the dense search of arbitrage in every gap. With `--rules` it scores and checks some of the rules only, which takes less than half as long.

Implementation notes:

- `benchmark/prep.py` also holds the trading clock of the indexes (`trading_time`), with the exchange's holidays, and that of the coins (`weekend_time`). `between` in `benchmark/splits.py` hides the expiries.
- `rules_run.py` takes the smiles as the fits give them: `cvi` is the program of `fit_cvi` without the check and the repair that the library adds to it, and `svi.py` fits a raw SVI smile to each expiry. The runs of the protocol before 29 December 2026 had checked smiles and the smoothing spline of `fit_lscw`, and are at the tags that it names.
- `benchmark/rules.py` defines these rules on its own, without the library's interpolation, and looks at the conditions and the densities of the averages, where the two smiles have no arbitrage of their own. `rules_run.py` runs them, `rules_money.py` prices products and local volatilities, `rules_report.py` writes the tables and evaluates the claims, and `rules_tex.py` turns tables into rows for the paper. The intervals of the tables resample blocks of four weeks, and those of the claims single weeks, as the protocol fixed them. `fallback.py` scores White's rule where its pair of expiries passes a test and rays elsewhere, from the errors and densities of a run.
