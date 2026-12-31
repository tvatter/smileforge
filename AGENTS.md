# AGENTS.md

Conventions and invariants for contributors and coding agents. The method and
its guarantee are in [README.md](README.md) and
[docs/certificate.md](docs/certificate.md); the evidence is in the note
[docs/note/certified-surfaces.tex](docs/note/certified-surfaces.tex).

## Layout

- `src/smileforge/`: the method, the only package in the wheel. It depends on
  NumPy and SciPy and never imports `experiments`; `fit_cvi` imports Clarabel,
  the extra `cvi`, when it runs. `build.py` runs the steps: `exact.py` (with
  `filter.py`), `_repair.py` and `surface.py`. They take any spline family
  (interface: `family.py`), such as `natural.py` and `bspline.py`. Only
  `lscw.py` is specific to LSCW and only `cvi.py` to CVI.
- `src/experiments/`: research support: snapshot collectors (`collect/`), the
  benchmark (`benchmark/`), the demo, the replay and the note's figures.
- `tests/`: `test_bench.py` skips without the `bench` group,
  `test_cvi.py` without the extra `cvi`.
- `data/`: `fixtures/` and `manifest.csv` are tracked, `snapshots/` and
  `results/` are not. `$SMILEFORGE_DATA` points elsewhere, for example
  from a worktree to the main checkout's `data/`.

## Environment and commands

[uv](https://docs.astral.sh/uv/) manages the environment from `uv.lock`.
The default groups (`dev`, `bench`) give one environment for tests, lint and
benchmarks. On Python 3.12 the lock reproduces the reference stack (NumPy
2.3.5, SciPy 1.17.0, Clarabel 0.11.1).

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
| `make paper` | typesets the article and its supplement in `docs/paper/` |
| `make paper-checks` | the scripts in `docs/paper/checks` |
| `make paper-numbers RESULTS=...` | writes the numbers and tables of the paper from a complete run |
| `make paper-figures` | draws the figures of the paper from the SPX quotes of 2026 (a minute, 8 processes) |

Add or change a dependency with `uv add` (with `--group` for a group) so that
`uv.lock` follows; the `uv-lock` hook and CI refuse a stale lock.

## Invariants

- **The certificate is the contract.** A `Surface` exists only if its
  certificate passed. On `Rejected`, never publish a fallback surface; do not
  add a code path that returns an uncertified one.
- **`src/smileforge/exact.py` stays exact.** It works in Python integers and
  fractions, on coefficients that a family computes in the same way. Floating
  point decides in `filter.py` only: it may accept a sign, under an error bound
  proved in [docs/certificate.md](docs/certificate.md), and never rejects one.
  A change there needs a new proof.
- **Numerical changes are deliberate.** Formatting, lint and type fixes must
  not move any number: the non-timing output of `make replay` must stay
  identical. A change that does move numbers says why, regenerates
  `data/fixtures/replay_measured.json` and any expected values in the tests,
  and never widens a tolerance to pass. The replay sees only LSCW at its
  fitted expiries; the tests and the benchmark cover the rest.
- **Benchmarks compare like with like.** Every fit gets the same frozen
  observations. LSCW and CVI run with the defaults of `fit_lscw` and
  `fit_cvi`; P-splines and CVI with optimized settings may run next to them.
  Settings are chosen on development data only, by one rule for every fit.
  CVI is our own implementation, written from the paper; the docstring of
  `fit_cvi` lists the choices that the paper leaves open. Snapshots are never
  overwritten, and `data/manifest.csv` records each one with its SHA-256.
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
- Commit subjects are `type(scope): subject`, e.g. `fix(repair): ...`,
  `build: ...`, `docs: ...`, `ci: ...`, `test: ...`.
- Pull requests are squashed on merge, so the squashed message has to stand
  on its own.
- Never merge, push to `main` or change repository settings without the
  maintainer's explicit consent. A green CI run is not consent.
