"""Thin adapters with one interface: fit(prepared) -> Fitted.

Every adapter receives only training targets of a Prepared snapshot and keeps
the native objective, constraints and diagnostics of its implementation. A
Fitted evaluates IV at any training expiry (native) and between them: natively
where the library interpolates in time, else by the benchmark interpolation of
normalized calls at fixed K/F with a strike-independent weight (labeled
`time_interp="bench"`). Failures raise or return Fitted(ok=False); the runner
never substitutes another surface.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import black

GUARANTEE = {
  "continuous certificate": (
    "exact proof for all strikes and times through the last expiry"
  ),
  "analytic sufficient": (
    "parameter restrictions sufficient for some conditions"
  ),
  "finite grid": "constraints imposed on a finite set of points",
  "none": "no arbitrage constraint",
}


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


def _train(prep, min_per_expiry=5):
  t = prep.t[prep.train & np.isfinite(prep.t.mid_iv.to_numpy())]
  counts = t.groupby("e").size()
  return t[t.e.isin(counts[counts >= min_per_expiry].index)]


class Smileforge:
  """smileforge.fit on the training quotes. Without grid, fit's default:
  the grid of a warm start, else the coverage grid of the training quotes.
  fit_kw go to fit; a scalar prior_sd is the shape scale (the level keeps
  0.15). Refinement is applied separately (refine slices), so that it is
  timed and counted apart."""

  family, guarantee, time_interp = (
    "smileforge",
    "continuous certificate",
    "native",
  )

  def __init__(self, name="smileforge", grid=None, refine=4, **fit_kw):
    self.name, self.refine, self.fit_kw = name, refine, fit_kw
    self.grid = None if grid is None else tuple(grid)

  def fit(self, prep, start=None, prior_center=None, previous=None):
    from smileforge import fit

    t = _train(prep, 1)
    rows = np.c_[t["T"], t.k, t.mid_iv, t.err]
    kw = dict(self.fit_kw)
    flat = kw.pop("flat_term_sd", None)
    if flat is not None:  # one scale per gap, whatever its length
      kw["term_sd"] = flat / np.sqrt(np.diff(np.unique(rows[:, 0])))[:, None]
    sd = kw.get("prior_sd")
    if sd is not None and np.ndim(sd) == 0:
      if self.grid is None:
        raise ValueError("A scalar prior_sd needs an explicit grid")
      kw["prior_sd"] = [0.15] + [float(sd)] * (len(self.grid) - 1)
    r = fit(
      rows,
      grid=self.grid,
      start=start,
      prior_center=prior_center,
      previous=previous,
      slices=0,  # refined below, timed and labeled apart
      **kw,
    )
    s = r.surface
    p = np.array(s.times)
    status = dict(
      steps=r.steps, repairs=r.repairs, surface=s, knots=len(s.grid)
    )
    q = s
    if self.refine:
      from smileforge import refine

      r = refine(s, self.refine)
      q, status["refine_rejected"] = r.surface, len(r.rejected)
      # For counting failures by obligation and the repair's work.
      status["refine_checks"] = ",".join(r.checks)
      status["refine_repaired"] = int(sum(n != 0 for n in r.repairs))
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


def legacy(name, grid, term_sd=np.inf, refine=0, prior_sd=0.5):
  """The draft method of the first benchmark: a fixed grid, independent
  priors (sd 0.5 on the shape parameters), no roughness prior
  (roughness_sd=inf), and term smoothing and refinement only where named.
  Its term_sd is one scale per gap, whatever the gap's length, as in the
  draft; fit's own term_sd grows with the square root of the gap."""
  return Smileforge(
    name,
    grid,
    refine=refine,
    flat_term_sd=term_sd,
    prior_sd=prior_sd,
    roughness_sd=np.inf,
  )


def cvi_knots(n=20, lo=-6.0, hi=6.0):
  """Knot rule of the pinned CVI tests and scripts: linspace with 0 inserted.
  The benchmark's CVI used it until December 2026 (now `CVI-repo`)."""
  z = np.linspace(lo, hi, n)
  z[np.argmin(np.abs(z))] = 0.0
  return z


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
        hb &= (z >= knots[0] - 1e-12) & (z <= knots[-1] + 1e-12)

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
    from cvi.basis import CVIBasis
    from cvi.solver import CVISolver
    from cvi.types import CVIConfig

    knots = self.knots_for(prep)
    sl = self.slices(prep, knots)
    cfg = CVIConfig(
      knots=knots, lambda_reg=self.lambda_reg, max_iter=self.max_iter
    )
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
    if not solved or not r.weights or len(r.weights) != len(sl):
      return Fitted(self.name, False, np.array([]), status=status)
    basis = CVIBasis(knots)
    p = np.array([s.T for s in sl])
    sig = np.array([s.sigma_star for s in sl])
    linear = self.paper

    def iv(j, k):
      z = np.asarray(k) / (sig[j] * np.sqrt(p[j]))
      w = r.weights[sl[j].T]
      v = basis.eval(z, w, deriv=0)
      if linear:  # basis.eval clamps z to the knots
        zc = np.clip(z, knots[0], knots[-1])
        v = v + basis.eval(zc, w, deriv=1) * (z - zc)
      return np.sqrt(np.where(v > 0, v, np.nan))

    return Fitted(self.name, True, p, iv, None, status)


def cvi_repo(name="CVI-repo", **kw):
  """CVI with the pinned implementation's own rules (paper=False)."""
  return CVI(name, paper=False, **kw)


def _observations(prep, weighted=True):
  from fast_vollib.surface import SurfaceObservations

  t = _train(prep)
  T, k, iv = t["T"].to_numpy(), t.k.to_numpy(), t.mid_iv.to_numpy()
  # Same scaling as smileforge: residual in total variance over
  # 2 T sigma dsigma.
  wt = 1 / (2 * T * iv * t.err.to_numpy()) ** 2
  return SurfaceObservations(
    k=k, T=T, iv=iv, weight=wt / wt.mean() if weighted else None
  )


class _FVL:
  time_interp = "native"
  name: str
  kw: dict[str, Any]

  def calibrator(self) -> Any:
    raise NotImplementedError

  def diagnostics(self, s) -> dict:
    raise NotImplementedError

  def fit(self, prep):
    from fast_vollib.surface import SurfacePoints

    obs = _observations(prep)
    s = self.calibrator().fit(obs)
    p = np.unique(np.asarray(obs.T))
    # SVI/SSVI key pillars by T rounded to 9 decimals and only evaluate a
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


class SVI(_FVL):
  family, guarantee = "SVI", "none"

  def __init__(self, name="SVI", butterfly_penalty=0.0, n_starts=3):
    self.name, self.kw = (
      name,
      dict(butterfly_penalty=butterfly_penalty, n_starts=n_starts),
    )
    if butterfly_penalty > 0:
      self.guarantee = "finite grid"

  def calibrator(self):
    from fast_vollib.surface.fitting import SVICalibrator

    return SVICalibrator(**self.kw)

  def diagnostics(self, s):
    d = [x.to_dict() for x in s.diagnostics]
    return dict(
      cost=float(sum(x["cost"] for x in d)),
      status=[int(x["status"]) for x in d],
      min_g=float(min(x["min_durrleman_g"] for x in d)),
      starts=self.kw["n_starts"],
      butterfly_penalty=self.kw["butterfly_penalty"],
    )


class SSVI(_FVL):
  family, guarantee = "SSVI", "analytic sufficient"

  def __init__(
    self,
    name="SSVI",
    phi_family="power_law",
    enforce_no_butterfly=True,
    n_starts=3,
  ):
    self.name, self.kw = (
      name,
      dict(
        phi_family=phi_family,
        n_starts=n_starts,
        enforce_no_butterfly=enforce_no_butterfly,
      ),
    )

  def calibrator(self):
    from fast_vollib.surface.fitting import SSVICalibrator

    return SSVICalibrator(**self.kw)

  def diagnostics(self, s):
    d = dict(s.diagnostics)
    out = dict(
      cost=float(d.get("cost", np.nan)),
      status=int(d.get("status", -99)),
      min_g=float(d.get("min_durrleman_g", np.nan)),
      phi=self.kw["phi_family"],
    )
    try:
      out["sufficient"] = [
        bool(
          np.all(np.asarray(list(s.sufficient_butterfly_condition(T).values())))
        )
        for T in s.maturities
      ]
    except Exception as exc:  # diagnostics only
      out["sufficient"] = repr(exc)
    return out


class Spline(_FVL):
  family, guarantee = "spline", "none"

  def __init__(self, name="Spline", **kw):
    self.name, self.kw = name, kw

  def calibrator(self):
    from fast_vollib.surface.fitting import SplineSurfaceCalibrator

    return SplineSurfaceCalibrator(**self.kw)

  def diagnostics(self, s):
    return dict(
      n_basis=(int(s.n_basis_k), int(s.n_basis_t)),
      smoothing=(
        self.kw.get("smoothing_k", 1e-6),
        self.kw.get("smoothing_t", 1e-6),
      ),
    )


def default_models():
  """The method as published (coverage grid, roughness prior, term
  smoothing, four inserted slices), the draft method as a reference, and
  the comparators."""
  from ..grids import G8

  return [
    Smileforge("smileforge"),
    legacy("smileforge-G8-smooth-r4", G8, term_sd=0.15, refine=4),
    CVI(),
    SVI(),
    SSVI(),
    Spline(),
  ]


def legacy_models():
  """The first benchmark's smileforge rows and comparators (its CVI is
  CVI-repo)."""
  from ..grids import G5, G7, G8

  return [
    legacy("smileforge-G8", G8),
    legacy("smileforge-G8-smooth", G8, term_sd=0.15),
    legacy("smileforge-G7", G7),
    legacy("smileforge-G7-smooth", G7, term_sd=0.15),
    legacy("smileforge-G5", G5),
    cvi_repo(),
    SVI(),
    SSVI(),
    Spline(),
  ]


def refined_models():
  """The method without its inserted slices, and the draft method with
  certified time refinement."""
  from ..grids import G8

  return [
    Smileforge("smileforge-r0", refine=0),
    legacy("smileforge-G8-r4", G8, refine=4),
    legacy("smileforge-G8-smooth-r4", G8, term_sd=0.15, refine=4),
  ]


def wide_models():
  """Wider knot range (diagnostic for far equity put wings)."""
  from ..grids import W10

  return [
    legacy("smileforge-W10", W10),
    legacy("smileforge-W10-smooth-r4", W10, term_sd=0.15, refine=4),
  ]


def slice_models():
  """Certified refinement with 1, 2 and 4 inserted slices per gap."""
  from ..grids import G8, W10

  return [
    legacy(f"smileforge-{g}-smooth-r{n}", grid, term_sd=0.15, refine=n)
    for g, grid in (("G8", G8), ("W10", W10))
    for n in (1, 2, 4)
  ]


def tuning_models():
  """The first benchmark's equal budget: four configurations per family
  (defaults first). CVI then ran with the implementation's own rules; its
  rows, labeled CVI, CVI-l0.01, CVI-l0.2 and CVI-n12 in frozen.json, are
  the CVI-repo ones here."""
  from ..grids import G8, W10

  return [
    legacy("smileforge-G8", G8),
    legacy("smileforge-G8-smooth", G8, term_sd=0.15),
    legacy("smileforge-W10", W10),
    legacy("smileforge-G8-loose", G8, prior_sd=1.0),
    cvi_repo(),
    cvi_repo("CVI-repo-l0.01", lambda_reg=0.01),
    cvi_repo("CVI-repo-l0.2", lambda_reg=0.2),
    cvi_repo("CVI-repo-n12", knots=cvi_knots(12)),
    SVI(),
    SVI("SVI-pen1", butterfly_penalty=1.0),
    SVI("SVI-s6", n_starts=6),
    SVI("SVI-pen1-s6", butterfly_penalty=1.0, n_starts=6),
    SSVI(),
    SSVI("SSVI-free", enforce_no_butterfly=False),
    SSVI("SSVI-heston", phi_family="heston_like"),
    SSVI("SSVI-s6", n_starts=6),
    Spline(),
    Spline("Spline-s1e-3", smoothing_k=1e-3, smoothing_t=1e-3),
    Spline("Spline-s1e-1", smoothing_k=1e-1, smoothing_t=1e-1),
    Spline("Spline-k10", n_interior_knots_k=10),
  ]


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


def all_models():
  """Every model of the published benchmark: default, refined, legacy and
  wide, each once."""
  pool = {}
  for make in (default_models, refined_models, legacy_models, wide_models):
    for m in make():
      pool.setdefault(m.name, m)
  return list(pool.values())


def build_models(spec="default"):
  """default, all, fast (no SVI), legacy, tuning, refined, wide, slices,
  sweep, cvi-knots, or a comma list of names from those."""
  specs = {
    "all": all_models,
    "default": default_models,
    "legacy": legacy_models,
    "tuning": tuning_models,
    "refined": refined_models,
    "wide": wide_models,
    "slices": slice_models,
    "sweep": sweep_models,
    "cvi-knots": cvi_knot_models,
  }
  if spec in specs:
    return specs[spec]()
  if spec == "fast":
    return [m for m in default_models() if m.family != "SVI"]
  pool = {m.name: m for make in specs.values() for m in make()}
  return [pool[n] for n in spec.split(",")]
