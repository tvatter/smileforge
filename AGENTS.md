# AGENTS.md

Conventions and invariants for contributors and coding agents. The method and
its guarantee are in [README.md](README.md) and
[docs/certificate.md](docs/certificate.md); the benchmark findings are in the
note [docs/note/certified-surfaces.tex](docs/note/certified-surfaces.tex).

## Layout

- `src/smileforge/`: the method only. It depends on NumPy and SciPy and never
  imports `experiments`. It is the only package in the wheel.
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
2.3.5, SciPy 1.17.0, the pinned comparators).

| Command | What it runs |
|---|---|
| `make sync` | `uv sync --locked`, then installs the pre-commit hooks |
| `make check` | ruff check, ruff format check, codespell, ty |
| `make format` | ruff fixes and formatting |
| `make test` | pytest with coverage |
| `make test-lowest` | core tests against the lowest allowed NumPy and SciPy |
| `make replay` | the regression benchmark |
| `make build` | sdist and wheel |
| `make note` | typesets the note `docs/note/certified-surfaces.tex` (latexmk) |
| `make paper` | typesets the article and its supplement in `docs/paper/` |
| `make paper-checks` | the scripts in `docs/paper/checks` |
| `make paper-numbers RESULTS=...` | writes the numbers and tables of the paper from a complete run |
| `make paper-figures` | draws the figures of the paper from the quotes of one day |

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
  K/F, linear extrapolation beyond the edge knots, a failed last solve
  counted as a failure). Snapshots are never overwritten, and
  `data/manifest.csv` records each one with its SHA-256.
- **Generated results stay out of git**, except what the note and the paper
  need to be typeset: their figures (`docs/figures/note-*.pdf`,
  `docs/figures/paper-*.pdf`), and `docs/paper/numbers.tex` and
  `docs/paper/tables/`, which `make paper-numbers` writes in one go from one
  complete set of results. Their first lines have its hash and its commits, and
  have to agree (`docs/paper/checks/headers.py`). Never edit these files by
  hand.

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
