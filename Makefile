# Thin wrappers around uv. Run `make` for the list.
.PHONY: help sync lint typecheck check format test test-lowest replay build note paper paper-checks clean
.DEFAULT_GOAL := help

UV := uv

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-12s\033[0m %s\n", $$1, $$2}'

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

test-lowest: ## Run the core tests against the lowest allowed NumPy and SciPy
	$(UV) run --python 3.11 --isolated --no-default-groups --group test --resolution lowest-direct pytest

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

paper-checks: ## Check the theorems of the paper, three scripts at a time
	$(UV) run --isolated --only-group paper $(MAKE) --no-print-directory -k -j3 -O $(PAPER_CHECKS)

$(PAPER_CHECKS):
	python $@

clean: ## Remove build artifacts and caches
	rm -rf build/ dist/ htmlcov/ .coverage coverage.xml .pytest_cache/ .ruff_cache/
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	cd docs/note && latexmk -C -bibtex certified-surfaces.tex
	cd docs/paper && latexmk -C -bibtex averaging-smiles.tex supplement.tex
