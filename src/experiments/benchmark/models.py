"""Thin adapters with one interface: fit(prepared) -> Fitted.

Every adapter receives only training targets of a Prepared snapshot and keeps
the native objective, constraints and diagnostics of its implementation (CVI
with its paper's rules where its implementation departs from them, see CVI). A
Fitted evaluates IV at any training expiry (native) and between them: natively
where the library interpolates in time, else by the benchmark interpolation of
normalized calls at fixed K/F with a strike-independent weight (labeled
`time_interp="bench"`). Failures raise or return Fitted(ok=False); the runner
never substitutes another surface.
"""

from __future__ import annotations

import contextlib
import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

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


def _train(prep, min_per_expiry=5):
  t = prep.t[prep.train & np.isfinite(prep.t.mid_iv.to_numpy())]
  counts = t.groupby("e").size()
  return t[t.e.isin(counts[counts >= min_per_expiry].index)]


class Smileforge:
  """smileforge.fit on the training quotes, on fit's default grid: the grid
  of a warm start, else the coverage grid of the training quotes. fit_kw go
  to fit. Refinement is applied separately (refine slices), so
  that it is timed and counted apart. Every stage is timed and its
  parameters kept (stages.record)."""

  family, guarantee, time_interp = (
    "smileforge",
    "continuous certificate",
    "native",
  )

  def __init__(self, name="smileforge", refine=4, **fit_kw):
    self.name, self.refine, self.fit_kw = name, refine, fit_kw
    self.grid = None  # fit's default; CoverageH sets its own

  def fit(self, prep, start=None, prior_center=None, previous=None):
    from smileforge import fit

    from .stages import record

    trace = {}
    t = _train(prep, 1)
    rows = np.c_[t["T"], t.k, t.mid_iv, t.err]
    r = fit(
      rows,
      grid=self.grid,
      start=start,
      prior_center=prior_center,
      previous=previous,
      slices=0,  # refined below, timed and labeled apart
      trace=trace,
      **self.fit_kw,
    )
    s = r.surface
    p = np.array(s.times)
    # surface: the fitted expiries; published: with the inserted slices.
    status = dict(
      steps=r.steps, repairs=r.repairs, surface=s, knots=len(s.grid)
    )
    q = s
    if self.refine:
      from smileforge import refine

      r = refine(s, self.refine, trace=trace)
      q, status["refine_rejected"] = r.surface, len(r.rejected)
      # For counting failures by obligation and the repair's work.
      status["refine_checks"] = ",".join(r.checks)
      status["refine_repaired"] = int(sum(n != 0 for n in r.repairs))
    status["published"] = q
    record(status, trace)
    return Fitted(
      self.name,
      True,
      p,
      lambda j, k: s.iv(p[j], k),
      lambda T, k: (
        q.iv(T, k) if p[0] < T < p[-1] else np.full(np.shape(k), np.nan)
      ),
      status,
    )


def cvi_knots(n=20, lo=-6.0, hi=6.0):
  """Knot rule of the pinned CVI tests and scripts: linspace with 0 inserted.
  The benchmark's CVI used it until December 2026 (now `CVI-repo`)."""
  z = np.linspace(lo, hi, n)
  z[np.argmin(np.abs(z))] = 0.0
  return z


# A quote counts as inside the knots up to this slack in z: an end knot is
# sinh(arcsinh(z)) of the outermost quote, which can miss it by an ulp.
KNOT_SLACK = 1e-12


def cvi_paper_knots(z, n=20, spacing="even"):
  """n knots as the CVI paper asks: they span every quoted normalized
  log-moneyness z, and 0 is one of them. The n - 1 intervals are shared
  between the two sides of 0 in proportion to each side's length on the
  spacing's scale (for quantiles, to each side's share of quotes), at least
  one per side. Spacing on each side:
  - "even": evenly in z;
  - "asinh": evenly in asinh(z), denser within about one ATM standard
    deviation of the money;
  - "quantile": at quantiles of that side's quoted z.
  The range is at least [-1, 1], so 0 stays inside if every quote lies on
  one side."""
  z = np.asarray(z, float)
  z = z[np.isfinite(z)]
  lo, hi, m = min(z.min(), -1.0), max(z.max(), 1.0), n - 1
  if spacing == "quantile":
    neg, pos = z[z < 0], z[z > 0]
    a = int(
      np.clip(round(m * len(neg) / max(len(neg) + len(pos), 1)), 1, m - 1)
    )
    left = (
      np.quantile(neg, np.linspace(0, 1, a + 1))
      if len(neg) > a
      else np.linspace(lo, 0, a + 1)
    )
    right = (
      np.quantile(pos, np.linspace(0, 1, m - a + 1))
      if len(pos) > m - a
      else np.linspace(0, hi, m - a + 1)
    )
    left[0], right[-1] = lo, hi
  else:
    f, g = (np.arcsinh, np.sinh) if spacing == "asinh" else (_same, _same)
    ulo, uhi = f(lo), f(hi)
    a = int(np.clip(round(m * -ulo / (uhi - ulo)), 1, m - 1))
    left = g(np.linspace(ulo, 0, a + 1))
    right = g(np.linspace(0, uhi, m - a + 1))
  knots = np.r_[left[:-1], 0.0, right[1:]]
  # Tied quantiles would repeat a knot; the basis needs them increasing.
  return knots[np.r_[True, np.diff(knots) > 1e-9]]


def _same(x):
  return x


class CVI:
  """Convex volatility interpolation (Deschatres, Risk, February 2026)
  through the pinned vol-surface-cvi solver, which is not the author's. Its
  objective, constraints and iteration are kept; where the implementation
  leaves a choice to the caller or departs from the paper, the paper's rule
  is used (paper=True):
  - knots: n_knots per surface, spanning every training quote's
    z = k / (sigma* sqrt(T)), with 0 among them (cvi_paper_knots); 15
    evenly in asinh(z) by default, chosen on the development sets among
    the placements of cvi_knot_models;
  - calendar order at fixed K/F, the paper's eq. (1): every slice gets
    F = 1. The solver uses F only to shift log-strikes between expiries by
    log(F_i / F_i+1), which compares a fixed absolute strike; with F = 1 the
    shift is 0. The vegas keep the true forward, which cancels in their
    per-expiry normalization;
  - quotes outside [z_0, z_n-1] are left out of the least-squares and
    below-bid penalties (none with these knots);
  - variance linear in z beyond the edge knots, where the implementation
    evaluates the edge value (it clamps z).
  lambda_reg 0.05 is the paper's; the solver runs a first pass without the
  linearized butterfly constraints and up to max_iter - 1 linearized ones
  (the paper's examples run one). A fit whose last solve failed is a failed
  fit: the solver would return the previous pass's weights.

  paper=False keeps the implementation's own rules (knots evenly on [-6, 6],
  fixed absolute strike, flat beyond the edge knots, no exclusion), the
  benchmark's CVI before December 2026; fixed_k=True then gives the
  fixed-K/F calendar alone."""

  family, guarantee, time_interp = "CVI", "finite grid", "bench"

  def __init__(
    self,
    name="CVI",
    n_knots=15,
    spacing="asinh",
    lambda_reg=0.05,
    max_iter=5,
    paper=True,
    knots=None,
    fixed_k=None,
  ):
    self.name, self.n_knots, self.spacing = name, n_knots, spacing
    self.lambda_reg, self.max_iter, self.paper = lambda_reg, max_iter, paper
    self.knots = (
      cvi_knots()
      if knots is None and not paper
      else None
      if knots is None
      else np.asarray(knots, float)
    )
    self.fixed_k = paper if fixed_k is None else fixed_k

  def knots_for(self, prep):
    if self.knots is not None:
      return self.knots
    t = _train(prep)
    e = t.e.to_numpy()
    z = t.k.to_numpy() / (prep.sigma_star[e] * np.sqrt(prep.T[e]))
    return cvi_paper_knots(z, self.n_knots, self.spacing)

  def slices(self, prep, knots=None):
    from cvi.types import MarketSlice

    knots = self.knots_for(prep) if knots is None else knots
    t = _train(prep)
    out = []
    for e, g in t.groupby("e"):
      T, F, sig = prep.T[e], prep.F[e], prep.sigma_star[e]
      k = g.k.to_numpy()
      z = k / (sig * np.sqrt(T))
      vb, va = g.iv_bid.to_numpy() ** 2, g.iv_ask.to_numpy() ** 2
      hb, ha = np.isfinite(vb), np.isfinite(va)
      if self.paper:
        # Outside the knots a quote only enters the above-ask penalty.
        hb &= (z >= knots[0] - KNOT_SLACK) & (z <= knots[-1] + KNOT_SLACK)

      def vega(v, F=F, T=T, k=k, g=g):
        return F * black.vega(
          k, T * np.where(np.isfinite(v), v, g.mid_iv**2), T
        )

      out.append(
        MarketSlice(
          T=T,
          F=1.0 if self.fixed_k else F,
          sigma_star=sig,
          z=z,
          k=k,
          v_mid=g.mid_iv.to_numpy() ** 2,
          v_bid=np.where(hb, vb, np.nan),
          v_ask=np.where(ha, va, np.nan),
          vega_bid=vega(vb),
          vega_ask=vega(va),
          has_bid=hb,
          has_ask=ha,
        )
      )
    return out

  def fit(self, prep):
    from cvi.solver import CVISolver
    from cvi.types import CVIConfig

    t0 = time.perf_counter()
    knots = self.knots_for(prep)
    sl = self.slices(prep, knots)
    cfg = CVIConfig(
      knots=knots, lambda_reg=self.lambda_reg, max_iter=self.max_iter
    )
    with _cvi_clock() as clock:
      r = CVISolver().calibrate(sl, cfg)
    status = dict(
      solver_status=r.solver_status,
      converged=r.converged,
      iterations=r.iterations,
      objective=r.objective_value,
      butterfly_violations=int(sum(r.butterfly_violations.values())),
      knots=len(knots),
      z_range=(float(knots[0]), float(knots[-1])),
    )
    solved = r.solver_status in ("optimal", "optimal_inaccurate")
    ok = solved and bool(r.weights) and len(r.weights) == len(sl)
    fitted = self.fitted(knots, sl, r.weights, status, ok)
    status.update(clock, cvi_total_ms=1e3 * (time.perf_counter() - t0))
    return fitted

  def fitted(self, knots, sl, weights, status, ok=True):
    """The Fitted of weights ({T: B-spline weights}) on the slices sl."""
    from cvi.basis import CVIBasis

    if not ok:
      return Fitted(self.name, False, np.array([]), status=status)
    basis = CVIBasis(knots)
    p = np.array([s.T for s in sl])
    sig = np.array([s.sigma_star for s in sl])
    linear = self.paper

    def iv(j, k):
      z = np.asarray(k) / (sig[j] * np.sqrt(p[j]))
      w = weights[sl[j].T]
      v = basis.eval(z, w, deriv=0)
      if linear:  # basis.eval clamps z to the knots
        zc = np.clip(z, knots[0], knots[-1])
        v = v + basis.eval(zc, w, deriv=1) * (z - zc)
      return np.sqrt(np.where(v > 0, v, np.nan))

    return Fitted(self.name, True, p, iv, None, status)


@contextlib.contextmanager
def _cvi_clock():
  """Time the pinned solver's passes without changing them: while the block
  runs, the solver builds its program through a subclass of its builder
  that times construction and records, at each solve, cvxpy's compile time
  and Clarabel's own solve time (setup included). Yields the totals (ms):
  build_ms, constructing the cvxpy program; compile_ms, build_ms plus
  every canonicalization (get_problem_data); solve_ms, Clarabel's; and
  passes, the solves."""
  import cvi.solver

  clock = dict(build_ms=0.0, compile_ms=0.0, solve_ms=0.0, passes=0)
  real = cvi.solver.CVIQPBuilder

  class Problem:
    def __init__(self, problem):
      self._problem = problem

    def solve(self, *a, **kw):
      try:
        return self._problem.solve(*a, **kw)
      finally:
        q = self._problem
        clock["passes"] += 1
        clock["compile_ms"] += 1e3 * (q.compilation_time or 0.0)
        stats = q.solver_stats
        clock["solve_ms"] += 1e3 * ((stats and stats.solve_time) or 0.0)

    def __getattr__(self, name):
      return getattr(self._problem, name)

  class Timed(real):
    def __init__(self, *a, **kw):
      t0 = time.perf_counter()
      super().__init__(*a, **kw)
      ms = 1e3 * (time.perf_counter() - t0)
      clock["build_ms"] += ms
      clock["compile_ms"] += ms
      self.problem = Problem(self.problem)

  # ty takes the module attribute for the class itself, not its type.
  cvi.solver.CVIQPBuilder = Timed  # ty: ignore[invalid-assignment]
  try:
    yield clock
  finally:
    cvi.solver.CVIQPBuilder = real


def cvi_repo(name="CVI-repo", **kw):
  """CVI with the pinned implementation's own rules (paper=False)."""
  return CVI(name, paper=False, **kw)


def _observations(prep):
  from fast_vollib.surface import SurfaceObservations

  t = _train(prep)
  T, k, iv = t["T"].to_numpy(), t.k.to_numpy(), t.mid_iv.to_numpy()
  # Same scaling as smileforge: residual in total variance over
  # 2 T sigma dsigma.
  wt = 1 / (2 * T * iv * t.err.to_numpy()) ** 2
  return SurfaceObservations(k=k, T=T, iv=iv, weight=wt / wt.mean())


class SSVI:
  """fast-vollib's SSVI calibrator: the power-law family with its
  sufficient no-butterfly restrictions enforced, three starts."""

  family, guarantee, time_interp = "SSVI", "analytic sufficient", "native"

  def __init__(self, name="SSVI"):
    self.name = name

  def fit(self, prep):
    from fast_vollib.surface import SurfacePoints
    from fast_vollib.surface.fitting import SSVICalibrator

    obs = _observations(prep)
    s = SSVICalibrator(
      phi_family="power_law", n_starts=3, enforce_no_butterfly=True
    ).fit(obs)
    p = np.unique(np.asarray(obs.T))
    # SSVI keys pillars by T rounded to 9 decimals and only evaluates a
    # lone pillar at its stored key, so evaluate pillars at those keys.
    keys = np.asarray(getattr(s, "maturities", p), float)
    keys = keys if len(keys) == len(p) else p

    def native(T, k):
      k = np.atleast_1d(np.asarray(k, float))
      pred = s.evaluate(SurfacePoints(k=k, T=np.full(k.shape, T)))
      return np.where(pred.valid, pred.iv, np.nan)

    return Fitted(
      self.name,
      True,
      p,
      lambda j, k: native(keys[j], k),
      native,
      self.diagnostics(s),
    )

  def diagnostics(self, s):
    d = dict(s.diagnostics)
    try:
      sufficient = [
        bool(
          np.all(np.asarray(list(s.sufficient_butterfly_condition(T).values())))
        )
        for T in s.maturities
      ]
    except Exception as exc:  # diagnostics only
      sufficient = repr(exc)
    return dict(
      cost=float(d.get("cost", np.nan)),
      status=int(d.get("status", -99)),
      min_g=float(d.get("min_durrleman_g", np.nan)),
      phi="power_law",
      sufficient=sufficient,
    )


def default_models():
  """The method as published (coverage grid, roughness prior, term
  smoothing, four inserted slices) and the comparators."""
  return [Smileforge("smileforge"), CVI(), SSVI()]


def all_models():
  """The default models and the method without its inserted slices."""
  return [*default_models(), Smileforge("smileforge-r0", refine=0)]


def cvi_knot_models():
  """The four knot placements of the paper-faithful CVI compared on the
  development sets (the paper fixes neither n nor the spacing): 20 knots
  evenly, 20 evenly in asinh(z), 20 at quantiles of the quoted z, and 15
  evenly in asinh(z), the default."""
  return [
    CVI("CVI-even20", 20, "even"),
    CVI("CVI-asinh20", 20, "asinh"),
    CVI("CVI-quant20", 20, "quantile"),
    CVI("CVI-asinh15", 15, "asinh"),
  ]


class CoverageH(Smileforge):
  """Smileforge on the coverage grid of the training quotes with inner
  spacing h instead of the default."""

  def __init__(self, name, h, **kw):
    super().__init__(name, **kw)
    self.h = h

  def fit(self, prep, start=None, prior_center=None, previous=None):
    from smileforge import coverage_grid

    t = _train(prep, 1)
    m = copy.copy(self)
    m.grid = coverage_grid(np.c_[t["T"], t.k, t.mid_iv], self.h)
    return Smileforge.fit(m, prep, start, prior_center, previous)


def sweep_models():
  """The default and one-at-a-time changes of its grid spacing (h 0.5),
  term scale (0.35 per square-root year) and roughness scale (3)."""
  return [
    Smileforge("smileforge"),
    CoverageH("smileforge-h0.375", 0.375),
    CoverageH("smileforge-h0.75", 0.75),
    Smileforge("smileforge-term0.125", term_sd=0.125),
    Smileforge("smileforge-term0.25", term_sd=0.25),
    Smileforge("smileforge-term0.5", term_sd=0.5),
    Smileforge("smileforge-term1", term_sd=1.0),
    Smileforge("smileforge-rough1.5", roughness_sd=1.5),
    Smileforge("smileforge-rough6", roughness_sd=6.0),
  ]


def cvi_layer_models():
  """CVI with smileforge's layer, and CVI on its rounded knots
  (cvi_layer.py)."""
  from .cvi_layer import models

  return models()


def build_models(spec="default"):
  """default, all (default and smileforge-r0), sweep, cvi-knots, cvi-layer,
  cvi-bern, cvi-fast, or a comma list of names from those."""
  from .cvi_bern import cvi_bern_models
  from .cvi_fast import cvi_fast_models

  specs = {
    "all": all_models,
    "default": default_models,
    "sweep": sweep_models,
    "cvi-knots": cvi_knot_models,
    "cvi-layer": cvi_layer_models,
    "cvi-bern": cvi_bern_models,
    "cvi-fast": cvi_fast_models,
  }
  if spec in specs:
    return specs[spec]()
  pool = {m.name: m for make in specs.values() for m in make()}
  return [pool[n] for n in spec.split(",")]
