# Thin wrappers around uv. Run `make` for the list.
.PHONY: help sync lint typecheck check format test test-lowest replay build note paper paper-checks paper-numbers paper-figures clean
.DEFAULT_GOAL := help

UV := uv

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-13s\033[0m %s\n", $$1, $$2}'

sync: ## Install the locked environment and the git hooks
	$(UV) sync --locked
	$(UV) run --no-sync pre-commit install

lint: ## Lint, format check and spelling
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run codespell

typecheck: ## Type check with ty
	$(UV) run ty check

check: lint typecheck ## lint + typecheck

format: ## Apply ruff fixes and formatting
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

test: ## Run the test suite with coverage
	$(UV) run pytest --cov

# The bench group pins Clarabel for the whole resolution, so its lower bound
# (of the extra cvi) is given apart.
test-lowest: ## Run the core tests against the lowest allowed NumPy, SciPy and Clarabel
	$(UV) run --python 3.11 --isolated --no-default-groups --group test --extra cvi --resolution lowest-direct --with clarabel==0.9.0 pytest

replay: ## Regression benchmark; non-timing output must match data/fixtures/replay_measured.json
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(UV) run python -m experiments.replay

build: ## Build the sdist and wheel into dist/
	$(UV) build

note: ## Typeset the method note (latexmk, pdfLaTeX) into docs/note/
	latexmk -pdf -cd -interaction=nonstopmode docs/note/certified-surfaces.tex

# The article and the supplement read each other's labels. So the first two
# rounds may leave references undefined, and the last one, which always runs
# LaTeX (-g), stops on them.
PAPER := docs/paper/averaging-smiles.tex docs/paper/supplement.tex
paper: ## Typeset the paper and its supplement; fails on an undefined reference
	latexmk -pdf -cd -interaction=nonstopmode $(PAPER)
	latexmk -pdf -cd -interaction=nonstopmode $(PAPER)
	latexmk -g -pdf -cd -interaction=nonstopmode -Werror $(PAPER)

PAPER_CHECKS := $(filter-out %/tools.py,$(wildcard docs/paper/checks/*.py))
.PHONY: $(PAPER_CHECKS)

paper-checks: ## Check the theorems of the paper and the headers of its numbers
	$(UV) run --isolated --only-group paper $(MAKE) --no-print-directory -k -j3 -O $(PAPER_CHECKS)

$(PAPER_CHECKS):
	python $@

# The one command from a folder of results to the numbers of the paper: reports.py
# writes the reports to RESULTS-reports if they are not up to date, and
# make_numbers.py writes what the texts use (DRAFT=--draft: also if a number is
# missing). PYTHON is any interpreter with this package and the packages of the
# group bench. make_numbers.py ends with 3 if the files are written but
# contradict the text; the other checks run then, too.
PYTHON ?= $(UV) run python
RESULTS ?=
CBOE ?=
DRAFT ?=
paper-numbers: REPORTS = $(patsubst %/,%,$(RESULTS))-reports
paper-numbers: ## Write numbers.tex and tables/ of the paper from RESULTS=DIR, a complete run; with CBOE=DIR, check the typed numbers
	@test -n "$(RESULTS)" || { echo "usage: make paper-numbers RESULTS=<complete run> [CBOE=<Cboe's two lists>]"; exit 2; }
	@$(PYTHON) -B docs/paper/numbers/reports.py "$(RESULTS)" "$(REPORTS)" || exit 1; \
	$(PYTHON) -B docs/paper/numbers/make_numbers.py "$(REPORTS)" $(DRAFT); bad=$$?; \
	case $$bad in 0|3) ;; *) exit $$bad ;; esac; \
	$(PYTHON) -B docs/paper/checks/headers.py || bad=1; \
	if [ -n "$(CBOE)" ]; then \
	  $(PYTHON) -B docs/paper/numbers/check_typed.py "$(REPORTS)" "$(CBOE)" || bad=1; \
	else \
	  echo "The numbers typed in the texts are not checked: this needs CBOE=<folder>, see docs/paper/numbers/check_typed.py"; \
	fi; exit $$bad

# The figures do not depend on a run: they fit the quotes of the three indexes again.
# numbers/refine.py, which the supplement cites, is run by hand: see its docstring.
paper-figures: ## Draw the two figures of the paper from the quotes in SMILEFORGE_DATA
	$(PYTHON) -B -m experiments.paper_figure "$(CURDIR)/docs/figures"

clean: ## Remove build artifacts and caches
	rm -rf build/ dist/ htmlcov/ .coverage coverage.xml .pytest_cache/ .ruff_cache/
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	cd docs/note && latexmk -C -bibtex certified-surfaces.tex
	cd docs/paper && latexmk -C -bibtex averaging-smiles.tex supplement.tex
