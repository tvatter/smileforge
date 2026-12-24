"""Thin adapters with one interface: fit(prepared) -> Fitted.

Every adapter gives smileforge's own fits (fit_lscw, fit_cvi) the training
targets of a Prepared snapshot, and nothing else. A Fitted evaluates IV at any
training expiry (native) and between them: natively for a certified surface,
else by the benchmark interpolation of normalized calls at fixed K/F with a
strike-independent weight (labeled `time_interp="bench"`). Failures raise or
return Fitted(ok=False); the runner never substitutes another surface.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from smileforge import Rejected, certify, fit_cvi, fit_lscw

from . import black


@dataclass
class Fitted:
  model: str
  ok: bool
  pillars: np.ndarray  # expiry times with a native smile
  # (j, k) -> IV on pillar j
  iv_pillar: Callable[[int, np.ndarray], np.ndarray] | None = None
  # (T, k) -> IV, native time interpolation, or None
  iv_native: Callable[[float, np.ndarray], np.ndarray] | None = None
  status: dict = field(default_factory=dict)

  def _pillar(self, j, k):
    if self.iv_pillar is None:
      raise TypeError(f"{self.model} has no pillar smiles")
    return self.iv_pillar(j, k)

  def iv(self, T, k):
    k = np.asarray(k, float)
    p = self.pillars
    j = np.flatnonzero(np.isclose(p, T, rtol=0, atol=1e-12))
    if len(j):
      return self._pillar(int(j[0]), k)
    if self.iv_native is not None:
      return self.iv_native(T, k)
    if not p[0] < T < p[-1]:
      return np.full(k.shape, np.nan)
    # Benchmark interpolation in normalized calls at fixed K/F, with the
    # strike-independent weight that makes ATM total variance exactly linear
    # in T (after Gatheral-Jacquier Lemma 5.1), the same rule smileforge uses.
    i = int(np.searchsorted(p, T))
    u = (T - p[i - 1]) / (p[i] - p[i - 1])
    th = [
      p[j] * float(self._pillar(j, np.zeros(1))[0]) ** 2 for j in (i - 1, i)
    ]

    def atm(th):
      return black.call(0.0, th)

    a = (
      u
      if not th[1] > th[0]
      else (atm(th[0] + u * (th[1] - th[0])) - atm(th[0]))
      / (atm(th[1]) - atm(th[0]))
    )
    lo = black.otm(k, p[i - 1] * self._pillar(i - 1, k) ** 2)
    hi = black.otm(k, p[i] * self._pillar(i, k) ** 2)
    return np.sqrt(black.implied_w(k, (1 - a) * lo + a * hi) / T)


def plain(status):
  """A status without the surfaces and the stage trace (stages.record) that
  the certified arms keep in it."""
  drop = ("surface", "published", "trace")
  return {k: v for k, v in status.items() if k not in drop}


# Slices inserted in each gap between expiries by the certified arms.
SLICES = 4


def _train(prep, min_per_expiry=5):
  t = prep.t[prep.train & np.isfinite(prep.t.mid_iv.to_numpy())]
  counts = t.groupby("e").size()
  return t[t.e.isin(counts[counts >= min_per_expiry].index)]


def published(name, r, status):
  """The Fitted of the published surface of a fit's Result r. The status gets
  the surface at the fitted expiries (surface) and with the inserted slices
  (published), the counts of the fit, and those of insert: the gaps that keep
  no inserted slice (insert_rejected), the check that failed last in each of
  them (insert_checks) and the gaps that a repair changed (insert_repaired)."""
  s, q, inserted = r.fitted, r.surface, r.insertion
  p = np.array(s.times)
  status.update(
    steps=r.steps,
    repairs=r.repairs,
    knots=len(s.family.knots),
    surface=s,
    published=q,
    insert_rejected=len(inserted.rejected),
    insert_checks=",".join(inserted.checks),
    insert_repaired=sum(n != 0 for n in inserted.repairs),
  )
  return Fitted(
    name,
    True,
    p,
    lambda j, k: s.iv(p[j], k),
    lambda T, k: (
      q.iv(T, k) if p[0] < T < p[-1] else np.full(np.shape(k), np.nan)
    ),
    status,
  )


class Smileforge:
  """smileforge.fit_lscw on the training quotes, with its defaults (the coverage
  grid of the training quotes, the roughness prior, term smoothing) and
  SLICES inserted slices per gap. Every stage is timed and its parameters
  kept (stages.record)."""

  family, guarantee, time_interp = (
    "smileforge",
    "continuous certificate",
    "native",
  )

  def __init__(self, name="smileforge"):
    self.name = name

  def fit(self, prep):
    from .stages import record

    trace = {}
    t = _train(prep, 1)
    rows = np.c_[t["T"], t.k, t.mid_iv, t.err]
    r = fit_lscw(rows, slices=SLICES, trace=trace)
    status = {}
    record(status, trace)
    return published(self.name, r, status)


class CVI:
  """CVI as fitted: the slices of smileforge.fit_cvi on the training quotes
  before any repair, not certified. The program, its defaults and the choices
  that the paper leaves open are documented there. Two rules are the
  benchmark's: an expiry needs five training quotes, and between expiries
  the slices are blended as Fitted.iv does.

  fit_cvi repairs and certifies after its program. The arm keeps only what
  the trace has of the program, and diagnostic_ms, for timing to take out,
  is the time of the rest."""

  family, guarantee, time_interp = "CVI", "finite grid", "bench"

  def __init__(self, name="CVI", strikes=20, **options):
    self.name, self.options = name, dict(options, strikes=strikes)

  def quotes(self, prep):
    return _train(prep)[["T", "k", "mid_iv", "iv_bid", "iv_ask"]].to_numpy()

  def run(self, prep, slices):
    """fit_cvi's Result, or None and the check that rejected the fit, with
    its trace."""
    trace = {}
    try:
      r = fit_cvi(self.quotes(prep), **self.options, slices=slices, trace=trace)
      return r, None, trace
    except Rejected as e:
      return None, e.check, trace

  def fit(self, prep):
    from .stages import record

    t0 = time.perf_counter()
    _, check, trace = self.run(prep, 0)
    ms = 1e3 * (time.perf_counter() - t0)
    if "fitted" not in trace:  # the program itself failed
      return Fitted(self.name, False, np.array([]), status=dict(check=check))
    own = ("times", "fitted", "family", "fit_ms", "solve_ms", "objective")
    status = {}
    record(status, {c: trace[c] for c in own})
    status["diagnostic_ms"] = ms - trace["fit_ms"]
    family, p = trace["family"], trace["times"]
    a, weights = np.split(trace["fitted"], [1], axis=1)

    def iv(j, k):
      f = family.at(np.asarray(k) / a[j])[0] @ weights[j]
      return a[j] * np.sqrt(np.where(f > 0, f, np.nan) / p[j])

    return Fitted(self.name, True, p, iv, None, status)


class CVIOps(CVI):
  """CVI with the operations: the published surface of smileforge.fit_cvi,
  with SLICES inserted slices per gap. If the slices are rejected after
  their repair, the fit is a failed one (check).

  cvi_check is the check that rejects CVI's slices as fitted, "" when they
  certify as they are. fit_cvi repairs without it, so it runs after the
  timed fit, and diagnostic_ms is its time."""

  family, guarantee, time_interp = "CVI", "continuous certificate", "native"

  def __init__(self, name="CVI+ops"):
    super().__init__(name)

  def fit(self, prep):
    from .stages import record

    r, check, trace = self.run(prep, SLICES)
    status = {}
    record(status, trace)
    t0 = time.perf_counter()
    if "fitted" in trace:
      try:
        certify(trace["family"], trace["fitted"])
        status["cvi_check"] = ""
      except Rejected as e:
        status["cvi_check"] = e.check
    status["diagnostic_ms"] = 1e3 * (time.perf_counter() - t0)
    if r is None:
      status["check"] = check
      return Fitted(self.name, False, np.array([]), status=status)
    return published(self.name, r, status)


def cvi_fine():
  """CVI with 50 strikes per discretized constraint and five passes: whether
  a finer discretization and more passes remove CVI's violations."""
  return [CVI("CVI-fine", strikes=50, passes=5)]


def default_models():
  """The 2x2 of the paper: two fits of spline slices, LSCW and CVI, each as
  fitted and followed by the three operations (repair, insert, certify).
  smileforge is LSCW with them, and its per-stage scores give LSCW as fitted
  (stages.py); CVI is CVI as fitted and CVI+ops CVI with them."""
  return [Smileforge(), CVI(), CVIOps()]


def build_models(spec="default"):
  """default, cvi-ops, cvi-fine, or a comma list of names from those."""
  specs = {
    "default": default_models,
    "cvi-ops": lambda: [CVIOps()],
    "cvi-fine": cvi_fine,
  }
  if spec in specs:
    return specs[spec]()
  pool = {m.name: m for make in specs.values() for m in make()}
  return [pool[n] for n in spec.split(",")]
