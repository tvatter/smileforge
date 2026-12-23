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


# Slices inserted in each gap between expiries by the certified arms.
SLICES = 4


def _train(prep, min_per_expiry=5):
  t = prep.t[prep.train & np.isfinite(prep.t.mid_iv.to_numpy())]
  counts = t.groupby("e").size()
  return t[t.e.isin(counts[counts >= min_per_expiry].index)]


class Smileforge:
  """smileforge.fit on the training quotes, on fit's default grid: the grid
  of a warm start, else the coverage grid of the training quotes. fit_kw go
  to fit. The SLICES inserted slices per gap are applied separately
  (refine), so that they are timed and counted apart. Every stage is timed
  and its parameters kept (stages.record)."""

  family, guarantee, time_interp = (
    "smileforge",
    "continuous certificate",
    "native",
  )

  def __init__(self, name="smileforge", **fit_kw):
    self.name, self.fit_kw = name, fit_kw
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
      steps=r.steps, repairs=r.repairs, surface=s, knots=len(s.family.knots)
    )
    from smileforge import refine

    r = refine(s, SLICES, trace=trace)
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


# A quote counts as inside the knots up to this slack in z: an end knot is
# sinh(arcsinh(z)) of the outermost quote, which can miss it by an ulp.
KNOT_SLACK = 1e-12
N_KNOTS = 15  # CVI's knots per surface
DYADIC = 64  # CVI's knots on the grid 1 / DYADIC


def cvi_knots(z, n=N_KNOTS):
  """n knots as the CVI paper asks: they span every quoted normalized
  log-moneyness z, and 0 is one of them. They are evenly spaced in
  asinh(z), denser within about one ATM standard deviation of the money;
  the n - 1 intervals are shared between the two sides of 0 in proportion
  to each side's length in asinh(z), at least one per side. The range is
  at least [-1, 1], so 0 stays inside if every quote lies on one side."""
  z = np.asarray(z, float)
  z = z[np.isfinite(z)]
  lo, hi, m = min(z.min(), -1.0), max(z.max(), 1.0), n - 1
  ulo, uhi = np.arcsinh(lo), np.arcsinh(hi)
  a = int(np.clip(round(m * -ulo / (uhi - ulo)), 1, m - 1))
  left = np.sinh(np.linspace(ulo, 0, a + 1))
  right = np.sinh(np.linspace(0, uhi, m - a + 1))
  knots = np.r_[left[:-1], 0.0, right[1:]]
  return knots[np.r_[True, np.diff(knots) > 1e-9]]


def dyadic(z, scale=DYADIC):
  """Knots z rounded to the grid 1/scale: the end knots outward, so that
  they still span every quote, the others to the nearest point; ties
  merged. 0 stays a knot (it is on the grid)."""
  z = np.asarray(z, float)
  r = np.round(z * scale) / scale
  r[0], r[-1] = np.floor(z[0] * scale) / scale, np.ceil(z[-1] * scale) / scale
  r = np.unique(r)
  if len(r) < 4 or 0.0 not in r:
    raise ValueError("Rounded knots need 0 and at least four knots")
  return r


class CVI:
  """Convex volatility interpolation (Deschatres, Risk, February 2026),
  the problem of the pinned vol-surface-cvi solver, which is not the
  author's. Its objective, constraints and iteration are kept; where the
  implementation leaves a choice to the caller or departs from the paper,
  the paper's rule is used:
  - knots: 15 per surface, evenly spaced in asinh(z), spanning every
    training quote's z = k / (sigma* sqrt(T)), with 0 among them
    (cvi_knots; the paper fixes neither their number nor their spacing),
    then rounded to the grid 1/64, the end knots outward (dyadic): the
    certificate's integers grow with the knots' denominators, about 1,800
    bits on raw asinh knots and about 90 on these, and the same fit then
    serves CVI as fitted and CVI followed by the three operations
    (CVI+ops, cvi_ops.py);
  - the discretized constraints (the paper's Table 1: positive variance,
    calendar order, butterfly) on `points` = 20 points each
    ("Discretized constraints are applied across 20 strikes"), placed as
    the solver places them: evenly on [z_0, z_n-1] for positivity (first
    expiry) and calendar order, evenly strictly inside it for the
    butterfly; the solver's own counts are 100, 20 and 50;
  - `passes` = 2, as in the paper's numerical results: the first without
    the linearized butterfly constraints, the second with them,
    linearized at the first; a later pass stops early when the weights
    change by less than 1e-6 (the solver's rule);
  - calendar order at fixed K/F, the paper's eq. (1): every slice gets
    F = 1. The solver uses F only to shift log-strikes between expiries by
    log(F_i / F_i+1), which compares a fixed absolute strike; with F = 1 the
    shift is 0. The vegas keep the true forward, which cancels in their
    per-expiry normalization;
  - quotes outside [z_0, z_n-1] are left out of the least-squares and
    below-bid penalties (none with these knots);
  - variance linear in z beyond the edge knots, where the implementation
    evaluates the edge value (it clamps z).
  LAMBDA_REG 0.05 is the paper's. A fit whose last solve failed is a
  failed fit: the solver would return the previous pass's weights.
  CVI-fine (cvi_fine) is the same fit with 50 points and up to five
  passes, to check whether a finer discretization and more passes remove
  CVI's violations.

  The problem is solved as cvi_fast.calibrate does: compiled once per fit
  and solved by Clarabel directly, without the overhead of the solver's
  cvxpy layer; it agrees with the pinned solver to the solver's tolerance
  (tests/test_bench.py). The status records cvi_total_ms (the whole fit),
  build_ms, compile_ms (build and compilation), solve_ms (Clarabel's own
  time) and passes."""

  family, guarantee, time_interp = "CVI", "finite grid", "bench"
  LAMBDA_REG = 0.05

  def __init__(self, name="CVI", points=20, passes=2):
    self.name, self.points, self.passes = name, points, passes

  def knots_for(self, prep):
    t = _train(prep)
    e = t.e.to_numpy()
    z = t.k.to_numpy() / (prep.sigma_star[e] * np.sqrt(prep.T[e]))
    return dyadic(cvi_knots(z))

  def slices(self, prep, knots):
    from cvi.types import MarketSlice

    t = _train(prep)
    out = []
    for e, g in t.groupby("e"):
      T, F, sig = prep.T[e], prep.F[e], prep.sigma_star[e]
      k = g.k.to_numpy()
      z = k / (sig * np.sqrt(T))
      vb, va = g.iv_bid.to_numpy() ** 2, g.iv_ask.to_numpy() ** 2
      hb, ha = np.isfinite(vb), np.isfinite(va)
      # Outside the knots a quote only enters the above-ask penalty.
      hb &= (z >= knots[0] - KNOT_SLACK) & (z <= knots[-1] + KNOT_SLACK)

      def vega(v, F=F, T=T, k=k, g=g):
        return F * black.vega(
          k, T * np.where(np.isfinite(v), v, g.mid_iv**2), T
        )

      out.append(
        MarketSlice(
          T=T,
          F=1.0,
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

  def config(self, knots):
    """The solver's configuration (cvi_fast.Config) for these knots."""
    from .cvi_fast import Config

    p = self.points
    return Config(
      knots=knots,
      lambda_reg=self.LAMBDA_REG,
      max_iter=self.passes,
      n_positivity_points=p,
      n_calendar_strikes=p,
      n_butterfly_points=p,
    )

  def calibrate(self, prep):
    """CVI's fit of the training quotes: (knots, slices in expiry order,
    {T: B-spline weights} or None if it failed, status)."""
    from .cvi_fast import calibrate

    t0 = time.perf_counter()
    knots = self.knots_for(prep)
    sl = sorted(self.slices(prep, knots), key=lambda s: s.T)
    weights, status = calibrate(sl, self.config(knots))
    status.update(knots=len(knots), z_range=(float(knots[0]), float(knots[-1])))
    status["cvi_total_ms"] = 1e3 * (time.perf_counter() - t0)
    return knots, sl, weights, status

  def fit(self, prep):
    t0 = time.perf_counter()
    knots, sl, weights, status = self.calibrate(prep)
    fitted = self.fitted(knots, sl, weights, status)
    status["cvi_total_ms"] = 1e3 * (time.perf_counter() - t0)
    return fitted

  def fitted(self, knots, sl, weights, status):
    """The Fitted of weights ({T: B-spline weights}, None for a failed
    fit) on the slices sl."""
    from cvi.basis import CVIBasis

    if weights is None:
      return Fitted(self.name, False, np.array([]), status=status)
    basis = CVIBasis(knots)
    p = np.array([s.T for s in sl])
    sig = np.array([s.sigma_star for s in sl])

    def iv(j, k):
      z = np.asarray(k) / (sig[j] * np.sqrt(p[j]))
      w = weights[sl[j].T]
      # basis.eval clamps z to the knots: continue along the tangent.
      zc = np.clip(z, knots[0], knots[-1])
      v = basis.eval(z, w, deriv=0) + basis.eval(zc, w, deriv=1) * (z - zc)
      return np.sqrt(np.where(v > 0, v, np.nan))

    return Fitted(self.name, True, p, iv, None, status)


def cvi_fine():
  """CVI with 50 points per discretized constraint and up to five passes,
  on the same rounded knots: whether a finer discretization and more
  passes remove CVI's violations."""
  return [CVI("CVI-fine", points=50, passes=5)]


def default_models():
  """The 2x2 of the paper: two fits of spline slices, LSCW (smileforge: the
  method as published, coverage grid, roughness prior, term smoothing)
  and CVI, each as fitted and followed by the three operations (repair,
  insert, certify). smileforge applies them itself, and its per-stage
  scores give LSCW as fitted (stages.py); CVI is CVI as fitted and
  CVI+ops CVI followed by them."""
  return [Smileforge("smileforge"), CVI(), *cvi_ops()]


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


def cvi_ops():
  """CVI followed by the three operations (cvi_ops.py)."""
  from .cvi_ops import models

  return models()


def build_models(spec="default"):
  """default, sweep, cvi-ops, cvi-fine, or a comma list of names from
  those."""
  specs = {
    "default": default_models,
    "sweep": sweep_models,
    "cvi-ops": cvi_ops,
    "cvi-fine": cvi_fine,
  }
  if spec in specs:
    return specs[spec]()
  pool = {m.name: m for make in specs.values() for m in make()}
  return [pool[n] for n in spec.split(",")]
