# Thin wrappers around uv. Run `make` for the list.
.PHONY: help sync lint typecheck check format test test-lowest replay build note clean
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

clean: ## Remove build artifacts and caches
	rm -rf build/ dist/ htmlcov/ .coverage coverage.xml .pytest_cache/ .ruff_cache/
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	cd docs/note && latexmk -C -bibtex certified-surfaces.tex
