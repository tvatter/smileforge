# Benchmark harness

The harness compares volfit with CVI and with fast-vollib's SVI, SSVI and spline fitters. All models get the same frozen observations, and the harness keeps each implementation's own objective, constraints and diagnostics. Third-party code is only needed here. The `volfit` package itself depends on NumPy and SciPy alone.

## Environment

The pinned run used Python 3.12.16 on Linux x86-64. Build the environment as follows:

```sh
uv venv --python 3.12.16 ~/.venvs/volfit-bench
export VIRTUAL_ENV=~/.venvs/volfit-bench
uv pip install -r bench/requirements.txt
uv pip install --no-deps \
  "cvi @ git+https://github.com/Mathis-14/vol-surface-cvi@401a12b03ee2f900f9e4ee9344783daed371d084" \
  "fast-vollib @ git+https://github.com/raeidsaqur/fast-vollib@ea4f7dddefc9911d3412543af7a80afb09042c21"
uv pip install -e .
```

Install CVI without its dependencies. Its declared dependencies (yfinance, plotly, matplotlib) are only used by its data and plotting modules. It solves with cvxpy 1.8.2 and Clarabel 0.11.1, the versions in its own lock file. fast-vollib is installed as its core package only, without the torch, jax or numba extras.

## Data

Snapshots are written to `$VOLFIT_DATA`, which defaults to `~/Dropbox/thibault/paper_data/volfit`. The `collect/` scripts produce them, and `manifest.csv` lists each snapshot with its SHA-256. The harness reads these files and never fetches data itself.

## Commands

Run from the repository root. Thread pools are capped at one thread.

```sh
python -m bench controls                        # Section-3 controls
python -m bench calendar                        # CVI calendar-convention check
python -m bench run synthetic                   # also: spx, crypto-live, crypto-test
python -m bench run crypto-dev --models tuning  # equal-budget tuning on development dates
python -m bench run crypto-test --models <frozen choice> --name crypto-test-tuned
python -m bench run DATASET --models refined --name DATASET-refined   # certified time refinement
python -m bench run spx --models wide --name spx-wide                 # wider knot range
taskset -c 2 python -m bench timing             # latency on one performance core
python -m bench report                          # tables and figures in research/results
```

Implementation notes:

- `bench/prep.py` estimates forwards, discounts, IV error scales and anchors from training rows only.
- `bench/splits.py` holds out contiguous strike blocks, whole wings and interior expiries. Calls and puts at the same strike stay grouped.
- `bench/audit.py` is the common finite-grid check in normalized calls.
- `bench/models.py` contains the thin adapters.
