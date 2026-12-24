"""The stages of the certified arms' pipeline, timed and scored apart.

smileforge (LSCW) and CVI+ops run the same pipeline after their own fit,
each stage timed with the stopwatch of smileforge.build_surface into a trace
(a dict; they fill it with trace=):

1. fit: the model's own fit;
2. certify_fitted: the certificate of the slices as fitted; if it rejects
   them,
3. repair: their repair, all together, and
4. certify_repaired: the certificate of the repaired slices.

The trace also keeps the parameter rows after the fit and after the repair
(as fitted if they certify), and the check that rejects the slices as
fitted. Scoring comes after the fit, outside every timer: the slices as
fitted are not certified, so they are evaluated by models.smiles, and are
never published. CVI, as fitted, records its fit only.

One more surface is scored next to the stages, as a baseline for the averages
along rays (linear): the slices at the expiries, repaired if need be, joined
by total variance linear in time at fixed K/F, which the certificate does not
cover.
"""

import numpy as np

from .models import Fitted, smiles

STAGES = ("fit", "certify_fitted", "repair", "certify_repaired")
# Surfaces scored: the slices as fitted and as repaired, both joined by the
# benchmark's interpolation (Fitted.iv), as CVI's; the repaired ones joined
# by linear total variance; and the published surface, which joins them along
# rays.
SCORED = ("fit", "repair", "linear", "final")


def record(status, trace):
  """Status entries of a trace: the time of every stage (stages, ms, 0 for
  a stage not reached), the time of CVI's solver in its fit (solve_ms), the
  check that rejects the slices as fitted, "" if they certify
  (fitted_check), the coarse split of the report (f_ms: fit; r_ms: repair;
  c_ms: every certificate) and the trace itself (dropped from the stored
  status by models.plain)."""
  ms = {s: float(trace.get(f"{s}_ms", 0.0)) for s in STAGES}
  status["stages"] = ms
  kept = ("solve_ms", "fitted_check")
  status.update({c: trace[c] for c in kept if c in trace})
  status["f_ms"], status["r_ms"] = ms["fit"], ms["repair"]
  status["c_ms"] = sum(v for s, v in ms.items() if "certify" in s)
  status["trace"] = trace


def linear(p, smile):
  """iv(T, k) with total variance linear in time at fixed K/F between the
  smiles iv(j, k) of the expiries p. Free of calendar arbitrage if they are
  in order, but not of butterfly arbitrage in general."""

  def iv(T, k):
    if not p[0] < T < p[-1]:
      return np.full(np.shape(k), np.nan)
    i = int(np.searchsorted(p, T))
    u = (T - p[i - 1]) / (p[i] - p[i - 1])
    lo, hi = (p[j] * smile(j, k) ** 2 for j in (i - 1, i))
    return np.sqrt(((1 - u) * lo + u * hi) / T)

  return iv


def drafts(fitted):
  """{stage: (Fitted, certifies)} for the SCORED stages of a successful
  fit of a certified arm, from its trace; {} for any other fit. Nothing
  certifies the surface linear between its slices: None there."""
  tr = fitted.status.get("trace")
  if not fitted.ok or tr is None or "repaired" not in tr:
    return {}
  p, smile = fitted.pillars, fitted.iv_pillar
  raw = smiles(p, tr["fitted"], tr["family"])
  line = Fitted(fitted.model, True, p, smile, linear(p, smile))
  return dict(
    fit=(Fitted(fitted.model, True, p, raw), tr["fitted_check"] == ""),
    repair=(Fitted(fitted.model, True, p, smile), True),
    linear=(line, None),
    final=(fitted, True),
  )
