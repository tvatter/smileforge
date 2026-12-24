"""Certified normalized-variance splines for European options.

fit, repair and insert are functions that hide the modules of the same name.
`from smileforge.insert import ...` still reads the module; the module object
is importlib.import_module("smileforge.insert").
"""

from .build import Built, Result, build_surface
from .cvi import fit_cvi
from .exact import (
  Inconclusive,
  Rejected,
  Violation,
  certify,
  parameter_names,
)
from .family import Clamped, Family, Natural, family_of
from .fit import coverage_grid, fit, fit_lscw, project
from .insert import Inserted, insert
from .repair import repair
from .surface import Surface

__all__ = [
  "Built",
  "Clamped",
  "Family",
  "Inconclusive",
  "Inserted",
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
  "insert",
  "parameter_names",
  "project",
  "repair",
]
