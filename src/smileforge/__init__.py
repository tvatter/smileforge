"""Certified normalized-variance splines for European options.

fit and repair are functions that hide the modules of the same name.
`from smileforge.fit import ...` still reads the module; the module object is
importlib.import_module("smileforge.fit").
"""

from .build import Built, Result, build_surface
from .cvi import fit_cvi
from .exact import (
  Inconclusive,
  Rejected,
  Violation,
  certify,
)
from .family import Clamped, Family, Natural, family_of
from .fit import coverage_grid, fit, fit_lscw, project
from .repair import repair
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
