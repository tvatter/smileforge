"""The stages of the certified arms' pipeline, timed and scored apart.

smileforge (LSCW), CVI+layer and CVI-bern run the same pipeline after
their own fit, each stage timed with time.perf_counter into a trace (a
dict; smileforge.fit and smileforge.refine fill it with trace=):

1. fit: the model's own fit (CVI-bern: its quadratic program, every pass);
2. repair: the repair of the fitted slices (CVI+layer and CVI-bern: with
   the computation of its metric; CVI-bern repairs only if the
   certificate rejects its slices);
3. certify: the certificate of the fitted slices (CVI-bern: before and
   after its repair);
4. insert: building the inserted slices of every gap (refine);
5. certify_inserted: the certificate of the surface with all of them,
   then of each gap on its own if it is rejected;
6. gap_repair: the repair of the inserted slices of each failing gap;
7. gap_certify: the certificates of the repaired candidates, and of the
   published surface, where a gap that still fails keeps the plain blend.

The trace also keeps the parameter rows after the fit, after the repair
and as inserted. Scoring comes after the fit, outside every timer: the
intermediate surfaces are not certified, so they are evaluated by Draft,
which uses the code of smileforge.Surface without its certificate, and
are never published.
"""

import time

import numpy as np

from smileforge import Rejected, certify
from smileforge.family import family_of
from smileforge.surface import Surface

from .models import Fitted

STAGES = (
  "fit",
  "repair",
  "certify",
  "insert",
  "certify_inserted",
  "gap_repair",
  "gap_certify",
)
COUNTS = ("gaps", "spacing", "failing", "rescued", "blend")
# Surfaces scored: as fitted, as repaired (both joined by the plain blend),
# with the inserted slices as built, and as published.
SCORED = ("fit", "repair", "insert", "final")


def lap(trace, key, t0):
  """Add the wall time since t0 (ms) to trace[key]; return the time now."""
  now = time.perf_counter()
  trace[key] = trace.get(key, 0.0) + 1e3 * (now - t0)
  return now


def record(status, trace):
  """Status entries of a trace: the time of every stage (stages, ms, 0 for
  a stage not reached), its counts, the coarse split of the report (f_ms:
  fit and insert; r_ms: both repairs; c_ms: every certificate) and the
  trace itself (dropped from the stored status by models.plain)."""
  ms = {s: float(trace.get(f"{s}_ms", 0.0)) for s in STAGES}
  status["stages"] = ms
  status.update({c: trace[c] for c in COUNTS if c in trace})
  status["f_ms"] = ms["fit"] + ms["insert"]
  status["r_ms"] = ms["repair"] + ms["gap_repair"]
  status["c_ms"] = ms["certify"] + ms["certify_inserted"] + ms["gap_certify"]
  status["trace"] = trace


class Draft:
  """Slices of a family at increasing times, evaluated between them by the
  blend of normalized calls exactly as smileforge.Surface does (its own
  methods), but without the certificate: for scoring the stages that come
  before it. Never a Surface, never published."""

  __slots__ = ("family", "parameters", "times")

  def __init__(self, times, parameters, family):
    self.times = tuple(map(float, times))
    self.parameters = tuple(tuple(map(float, r)) for r in parameters)
    self.family = family_of(family)

  _at = Surface._at
  _slice = Surface._slice
  atm = Surface.atm
  weight = Surface.weight

  def iv(self, t, k):
    # Surface's code needs only these attributes and methods; ty types
    # its self as a Surface.
    return Surface.iv(self, t, k)  # ty: ignore[invalid-argument-type]


def _fitted(name, p, at, between):
  """A Fitted with smiles at the expiries p from `at` and, strictly
  between them, from `between` (anything with iv(T, k))."""
  return Fitted(
    name,
    True,
    p,
    lambda j, k: at.iv(p[j], k),
    lambda T, k: (
      between.iv(T, k) if p[0] < T < p[-1] else np.full(np.shape(k), np.nan)
    ),
  )


def certifies(family, rows):
  """Whether rows pass the exact certificate; None if it cannot be run."""
  try:
    certify(family, tuple(map(tuple, rows)))
  except Rejected:
    return False
  except Exception:
    return None
  return True


def drafts(fitted):
  """{stage: (Fitted, certifies)} for the SCORED stages of a successful
  fit of a certified arm, from its trace; {} for any other fit. The fit
  stage's certificate is the arm's own when it ran one (CVI+layer's
  cvi_check, CVI-bern's certified), else it is checked here, after the
  fit."""
  st = fitted.status
  tr = st.get("trace")
  if not fitted.ok or tr is None or "repaired" not in tr:
    return {}
  s, q = st["surface"], st["published"]
  p = np.array(s.times)
  fam = s.family
  first = st.get("cvi_check", st.get("certified"))
  if first is None:
    first = certifies(fam, tr["fitted"])
  elif isinstance(first, str):
    first = first == ""
  raw = Draft(p, tr["fitted"], fam)
  rep = Draft(p, tr["repaired"], fam)
  out = dict(
    fit=(_fitted(fitted.model, p, raw, raw), first),
    repair=(_fitted(fitted.model, p, rep, rep), True),
  )
  if "inserted" in tr:
    ins = Draft(*tr["inserted"], fam)
    ok = tr.get("inserted_certified")
    out["insert"] = (_fitted(fitted.model, p, s, ins), ok)
  out["final"] = (_fitted(fitted.model, p, s, q), True)
  return out
