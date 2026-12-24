# AGENTS.md

Conventions and invariants for contributors and coding agents. The method and
its guarantee are in [README.md](README.md) and
[docs/certificate.md](docs/certificate.md); the benchmark findings are in the
note [docs/note/certified-surfaces.tex](docs/note/certified-surfaces.tex).

## Layout

- `src/smileforge/`: the method only. It depends on NumPy and SciPy and never
  imports `experiments`; `fit_cvi` alone also needs Clarabel, the extra
  `cvi`, imported when it runs. It is the only package in the wheel. Spline
  families live in `family.py` (the `Family` interface, `Natural` for LSCW,
  and `family_of`, which reads a bare knot grid as `Natural`) and
  `bspline.py` (`Clamped`, CVI's cubic B-splines). `exact.py`, `surface.py`,
  `repair.py`, `insert.py` and `build.py` (the operations in sequence) take a
  family; only `fit.py` is specific to LSCW and only `cvi.py` to CVI.
- `fit`, `repair` and `insert` are functions that hide the modules of the
  same name: write `from smileforge.insert import ...`, and
  `importlib.import_module("smileforge.insert")` for the module itself (to
  patch it in a test), never `import smileforge.insert as ...`.
- `src/experiments/`: research support: snapshot collectors (`collect/`), the
  comparison harness (`benchmark/`), the demo and the replay benchmark.
- `tests/`: pytest suite. `test_bench.py` needs the `bench` dependency group
  and skips without it.
- `data/`: `fixtures/` and `manifest.csv` are tracked. `snapshots/` and
  `results/` are not; `$SMILEFORGE_DATA` points elsewhere when needed (for
  example from a worktree to the main checkout's `data/`).

## Environment and commands

[uv](https://docs.astral.sh/uv/) manages the environment from `uv.lock`.
The default groups (`dev`, `bench`) give one environment for tests, lint and
benchmarks. On Python 3.12 the lock reproduces the reference stack (NumPy
2.3.5, SciPy 1.17.0, the pinned CVI and its solvers).

| Command | What it runs |
|---|---|
| `make sync` | `uv sync --locked`, then installs the pre-commit hooks |
| `make check` | ruff check, ruff format check, codespell, ty |
| `make format` | ruff fixes and formatting |
| `make test` | pytest with coverage |
| `make test-lowest` | core tests against the lowest allowed NumPy, SciPy and Clarabel |
| `make replay` | the regression benchmark |
| `make build` | sdist and wheel |
| `make note` | typesets the note `docs/note/certified-surfaces.tex` (latexmk) |

Add or change a dependency with `uv add` (with `--group` for a group) so that
`uv.lock` follows; the `uv-lock` hook and CI refuse a stale lock.

## Invariants

- **The certificate is the contract.** A `Surface` exists only if the exact
  check passed. On `Rejected`, never publish a fallback surface; do not add a
  code path that returns an uncertified one.
- **`src/smileforge/exact.py` stays exact.** It works in Python integers and
  fractions; no floating point enters a decision there.
- **Numerical changes are deliberate.** Formatting, lint and type fixes must
  not move any number: the non-timing output of `make replay` must stay
  identical. A change that does move numbers says why, regenerates
  `data/fixtures/replay_measured.json` and any expected values in the tests,
  and never widens a tolerance to pass.
- **Benchmarks compare like with like.** Every model gets the same frozen
  observations; adapters keep each implementation's own objective,
  constraints and diagnostics. The one exception is CVI: its pinned
  implementation is not its author's, so the adapter follows the paper
  where the two differ (knots spanning the quotes, calendar order at fixed
  K/F, linear extrapolation beyond the edge knots, 20 points per
  discretized constraint, two passes, a failed last solve counted as a
  failure), and solves the implementation's problem compiled once, without
  its cvxpy overhead (`cvi_fast.py`). Its knots are rounded outward to
  multiples of 1/64, so that one fit serves CVI as fitted and CVI followed
  by the three operations. Snapshots are never overwritten, and
  `data/manifest.csv` records each one with its SHA-256.
- **Generated results stay out of git**, except the figures the note uses
  (`docs/figures/note-*.pdf`).

## Style

- ruff, 80 columns, 2-space indent; `make format` before committing (the
  hooks do it too). Rule exceptions live in `pyproject.toml` with a reason.
- Single-letter names follow the mathematics (`k`, `w`, `T`, `F`).
- Type annotations where they carry information; `ty check` must pass. A
  `# ty: ignore[rule]` needs a comment saying why ty is wrong.
- American English in code, comments and docs (codespell enforces it).
- Tests are plain pytest functions; prefer exact or tight checks and
  independent references (rational arithmetic, SciPy) over structural ones.

## Git and pull requests

- Work on a branch; change `main` only through pull requests. One request,
  one pull request; follow-ups go to the one still open.
- Commit subjects are `type(scope): subject`, e.g. `fix(fit): ...`,
  `build: ...`, `docs: ...`, `ci: ...`, `test: ...`.
- Pull requests are squashed on merge, so the squashed message has to stand
  on its own.
- Never merge, push to `main` or change repository settings without the
  maintainer's explicit consent. A green CI run is not consent.
