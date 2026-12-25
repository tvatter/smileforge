"""The stages of the certified arms' pipeline, timed and scored apart.

smileforge (LSCW) and CVI+ops run the same pipeline after their own fit,
the three operations (repair, insert, certify), each stage timed with
the stopwatch of smileforge.build_surface and insert (insert._lap) into
a trace (a dict; they fill it with trace=):

1. fit: the model's own fit;
2. certify_fitted: the certificate of the slices as fitted; if it rejects
   them,
3. repair: their repair, all together, and
4. certify_repaired: the certificate of the repaired slices;
5. insert: building the inserted slices of every gap (insert);
6. certify_inserted: the certificate of the surface with all of them,
   then of each gap on its own if it is rejected;
7. gap_repair: the repair of the inserted slices of each failing gap;
8. gap_certify: the certificates of the repaired candidates, and of the
   published surface, where a gap that still fails keeps the plain blend.

The trace also keeps the parameter rows after the fit, after the repair (as
fitted if they certify) and as inserted, and the check that rejects the
slices as fitted. Scoring comes after the fit, outside every timer: the
intermediate surfaces are not certified, so they are evaluated by Draft,
which uses the code of smileforge.Surface without its certificate, and
are never published. CVI, as fitted, records its fit only.

One more surface is scored next to the stages, as a baseline for the inserted
slices (linear): the slices at the expiries, repaired if need be, joined by
total variance linear in time at fixed K/F, which the certificate does not
cover.
"""

import numpy as np

from smileforge.family import family_of
from smileforge.surface import Surface

from .models import Fitted

STAGES = (
  "fit",
  "certify_fitted",
  "repair",
  "certify_repaired",
  "insert",
  "certify_inserted",
  "gap_repair",
  "gap_certify",
)
COUNTS = ("gaps", "spacing", "failing", "rescued", "blend")
# Surfaces scored: as fitted, as repaired (both joined by the plain blend),
# the same joined by linear total variance, with the inserted slices as built,
# and as published.
SCORED = ("fit", "repair", "linear", "insert", "final")


def record(status, trace):
  """Status entries of a trace: the time of every stage (stages, ms, 0 for
  a stage not reached), the time of CVI's solver in its fit (solve_ms), the
  check that rejects the slices as fitted, "" if they certify
  (fitted_check), the counts, the coarse split of the report (f_ms: fit and
  insert; r_ms: both repairs; c_ms: every certificate) and the trace itself
  (dropped from the stored status by models.plain)."""
  ms = {s: float(trace.get(f"{s}_ms", 0.0)) for s in STAGES}
  status["stages"] = ms
  kept = ("solve_ms", "fitted_check", *COUNTS)
  status.update({c: trace[c] for c in kept if c in trace})
  status["f_ms"] = ms["fit"] + ms["insert"]
  status["r_ms"] = ms["repair"] + ms["gap_repair"]
  status["c_ms"] = sum(v for s, v in ms.items() if "certify" in s)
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


class Linear(Draft):
  """A Draft with total variance linear in time at fixed K/F between its
  slices, instead of the blend. Free of calendar arbitrage if the slices are
  in order, but not of butterfly arbitrage in general."""

  __slots__ = ()

  def iv(self, t, k):
    T = self.times
    i = int(np.searchsorted(T, t))
    if i in (0, len(T)) or t == T[i]:
      return super().iv(t, k)
    k = np.asarray(k, float)
    u = (t - T[i - 1]) / (T[i] - T[i - 1])
    # As in Draft.iv, for ty.
    lo, hi = (self._at(j, k) for j in (i - 1, i))  # ty: ignore[invalid-argument-type]
    return np.sqrt(((1 - u) * lo + u * hi) / t)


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


def drafts(fitted):
  """{stage: (Fitted, certifies)} for the SCORED stages of a successful
  fit of a certified arm, from its trace; {} for any other fit. Nothing
  certifies the surface linear between its slices: None there."""
  st = fitted.status
  tr = st.get("trace")
  if not fitted.ok or tr is None or "repaired" not in tr:
    return {}
  s, q = st["surface"], st["published"]
  p = np.array(s.times)
  fam = s.family
  raw = Draft(p, tr["fitted"], fam)
  rep = Draft(p, tr["repaired"], fam)
  out = dict(
    fit=(_fitted(fitted.model, p, raw, raw), tr["fitted_check"] == ""),
    repair=(_fitted(fitted.model, p, rep, rep), True),
    linear=(
      _fitted(fitted.model, p, rep, Linear(p, tr["repaired"], fam)),
      None,
    ),
  )
  if "inserted" in tr:
    ins = Draft(*tr["inserted"], fam)
    ok = tr.get("inserted_certified")
    out["insert"] = (_fitted(fitted.model, p, s, ins), ok)
  out["final"] = (_fitted(fitted.model, p, s, q), True)
  return out
