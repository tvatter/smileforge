"""Certified normalized-variance splines for European options."""

from ._repair import repair
from .build import Built, Result, build_surface
from .cvi import fit_cvi
from .exact import (
  Inconclusive,
  Rejected,
  Violation,
  certify,
)
from .family import Clamped, Family, Natural, family_of
from .lscw import coverage_grid, fit_lscw, project
from .surface import Surface

__all__ = [
  "Built",
  "Clamped",
  "Family",
  "Inconclusive",
  "Natural",
  "Rejected",
  "Result",
  "Surface",
  "Violation",
  "build_surface",
  "certify",
  "coverage_grid",
  "family_of",
  "fit",
  "fit_cvi",
  "fit_lscw",
  "project",
  "repair",
]

MODELS = {"lscw": fit_lscw, "cvi": fit_cvi}


def fit(quotes, model="lscw", **options):
  """Fit quotes with a model, "lscw" or "cvi", and return the Result of its
  function, fit_lscw or fit_cvi, which documents the options. Both take rows
  [T, k, IV, IV error], and "cvi" also [T, k, mid IV, bid IV, ask IV]."""
  if model not in MODELS:
    raise ValueError(f"Expected a model among {sorted(MODELS)}, not {model!r}")
  return MODELS[model](quotes, **options)
