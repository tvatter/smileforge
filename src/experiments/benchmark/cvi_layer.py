"""CVI followed by smileforge's layer: repair, certify, inserted slices.

CVI's slice is a spline slice in smileforge's sense: total variance
w(k) = T v(z), z = k / (sigma* sqrt T), with v a clamped cubic B-spline in z
and affine beyond the end knots (the paper's rule, models.CVI). With level
a = sigma* sqrt T and shape f = v / sigma*^2, w(k) = a^2 f(k / a), and f is
the family smileforge.Clamped on CVI's knots with parameters CVI's B-spline
weights divided by sigma*^2. So CVI's fit can go through the steps that
follow LSCW's fit, unchanged:

1. CVI's fit as in models.CVI (paper knots, lambda 0.05, max_iter 5, the
   pinned solver), on its knots rounded to the dyadic grid 1/64 (`dyadic`):
   the certificate's integers grow with the knots' denominators, about
   1,800 bits on raw asinh knots and about 90 on these;
2. repair in the metric of CVI's own objective (`metric`), each slice's
   level held (a is data, not a parameter of CVI), then the exact
   certificate (smileforge.Surface). A fit that the certificate rejects
   after the repair is a failed fit: no uncertified surface is published;
3. smileforge.refine with four inserted slices per gap and the levels of
   the inserted slices held at their interpolated values: insert, certify,
   repair the failing gaps, certify. Between expiries the surface is the
   certified surface's own interpolation of normalized calls, as for LSCW.

CVI-r64 is CVI on the same rounded knots without the layer, to isolate the
effect of rounding. Neither arm is tuned: the design is fixed before any
run and no rule selects among variants.
"""

import time
from typing import Any

import numpy as np

from smileforge import Clamped, Rejected, Surface, certify

from .models import CVI, Fitted

DYADIC = 64  # knots on the grid 1 / DYADIC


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


class CVIr64(CVI):
  """CVI (models.CVI, paper rules) on its paper knots rounded by `dyadic`."""

  def __init__(self, name="CVI-r64", **kw):
    super().__init__(name, **kw)

  def knots_for(self, prep):
    return dyadic(super().knots_for(prep))


def metric(basis, sl, weights, lambda_reg):
  """Per-slice Hessian of CVI's objective (cvi.qp_builder._build_objective)
  in (log a, theta), theta = w / sigma*^2, at CVI's weights w.

  The objective of slice T, in w: the spread-weighted least squares on the
  mid variance (1/N) sum (B w - v_mid)^2 / spread^2 over two-sided quotes,
  the vega-weighted squared excess above the ask of ask-only quotes and
  below the bid of bid-only quotes (their Hessian counts the quotes where
  the excess is positive at w), and the roughness lambda sum |D w|, D the
  differences of the normalized convexities w'' / sigma*^2 at the knots.
  The roughness is piecewise linear, with zero Hessian; its quadratic
  counterpart lambda sum (D w)^2 stands in for it, so that directions the
  quotes leave free (cells without quotes) cost what CVI's roughness makes
  them cost rather than nothing. With w = sigma*^2 theta, the Hessian in
  theta is sigma*^4 times the one in w. The level is held during the
  repair, so its row is the identity and is never used."""
  B2 = basis.design_matrix(basis.knots, deriv=2)
  out = []
  for s in sl:
    w, vs = weights[s.T], s.sigma_star**2
    H = np.zeros((basis.n_basis, basis.n_basis))
    both = s.has_bid & s.has_ask
    q = 1.0
    if both.any():
      B = basis.design_matrix(s.z[both])
      pen = 1 / np.maximum(s.v_ask[both] - s.v_bid[both], 1e-10) ** 2
      H += 2 / both.sum() * B.T @ (pen[:, None] * B)
      q = float(pen.sum())
    for only, v, vega, sign in (
      (s.has_ask & ~s.has_bid, s.v_ask, s.vega_ask, 1),
      (s.has_bid & ~s.has_ask, s.v_bid, s.vega_bid, -1),
    ):
      if only.any():
        B = basis.design_matrix(s.z[only])
        wt = q * vega[only] / (vega[only].sum() + 1e-20)
        act = sign * (B @ w - v[only]) > 0
        H += 2 / only.sum() * B[act].T @ (wt[act, None] * B[act])
    D = np.diff(B2, axis=0) / vs
    H += 2 * lambda_reg * D.T @ D
    H *= vs * vs
    m = np.eye(1 + basis.n_basis)
    # A relative ridge keeps the Cholesky factor of the repair defined.
    m[1:, 1:] = H + 1e-12 * np.trace(H) * np.eye(basis.n_basis)
    out.append(m)
  return np.array(out)


class CVILayer(CVIr64):
  """CVI's fit on dyadic knots, then smileforge's repair, certificate and
  inserted slices (module docstring). The status records CVI's own
  diagnostics, the steps of the repair of the fitted slices (repairs) and
  the largest change of a shape parameter (moved), the check that rejects
  CVI's slices as fitted, if any (cvi_check, "" when they certify as they
  are; checked after the timed fit, which repairs either way, as
  smileforge.fit does), the failed check of a failed fit (check),
  refine's counts as for smileforge (refine_rejected, refine_checks,
  refine_repaired) and the length in days of each gap that keeps the
  plain blend (refine_days), the time of every stage of the pipeline
  (stages.record; fit: CVI's fit and the conversion to rows) and that of
  the cvi_check diagnostic (diagnostic_ms), which is in none."""

  family, guarantee, time_interp = "CVI", "continuous certificate", "native"

  def __init__(self, name="CVI+layer", refine=4, **kw):
    super().__init__(name, **kw)
    self.refine = refine

  def fit(self, prep):
    from .stages import record

    trace = {}
    fitted, raw = self._fit(prep, trace)
    record(fitted.status, trace)
    t1 = time.perf_counter()
    if raw is not None:
      # Outside the timer: whether CVI's slices as fitted certify.
      try:
        certify(*raw)
        fitted.status["cvi_check"] = ""
      except Rejected as e:
        fitted.status["cvi_check"] = e.check
    # For timing.main, which times the whole call.
    fitted.status["diagnostic_ms"] = 1e3 * (time.perf_counter() - t1)
    return fitted

  def _fit(self, prep, trace):
    from cvi.basis import CVIBasis
    from cvi.solver import CVISolver
    from cvi.types import CVIConfig

    import smileforge
    import smileforge.repair as rp

    from .stages import lap

    t0 = time.perf_counter()
    knots = self.knots_for(prep)
    sl = sorted(self.slices(prep, knots), key=lambda s: s.T)
    cfg = CVIConfig(
      knots=knots, lambda_reg=self.lambda_reg, max_iter=self.max_iter
    )
    r = CVISolver().calibrate(sl, cfg)
    status: dict[str, Any] = dict(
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
      lap(trace, "fit_ms", t0)
      return Fitted(self.name, False, np.array([]), status=status), None
    family = Clamped(knots)
    p = np.array([s.T for s in sl])
    sig = np.array([s.sigma_star for s in sl])
    a = sig * np.sqrt(p)
    theta = np.array([r.weights[s.T] / s.sigma_star**2 for s in sl])
    raw = family, np.c_[a, theta]
    t0 = lap(trace, "fit_ms", t0)
    H = metric(CVIBasis(knots), sl, r.weights, self.lambda_reg)
    try:
      with np.errstate(over="raise", invalid="raise", divide="raise"):
        y, status["repairs"] = rp.repair(
          family, np.c_[np.log(a), theta], H, fixed_level=True
        )
    except (
      ValueError,
      RuntimeError,
      np.linalg.LinAlgError,
      FloatingPointError,
    ) as exc:
      lap(trace, "repair_ms", t0)
      status["check"] = f"repair: {type(exc).__name__}"
      return Fitted(self.name, False, np.array([]), status=status), raw
    t0 = lap(trace, "repair_ms", t0)
    # The level is held: use a itself, not exp(log a).
    trace.update(times=p, fitted=raw[1], repaired=np.c_[a, y[:, 1:]])
    status["moved"] = float(np.max(np.abs(y[:, 1:] - theta)))
    t0 = time.perf_counter()
    try:
      s = Surface(p, trace["repaired"], family)
    except Rejected as e:
      lap(trace, "certify_ms", t0)
      status["check"] = e.check
      return Fitted(self.name, False, np.array([]), status=status), raw
    lap(trace, "certify_ms", t0)
    status["surface"] = q = s
    if self.refine:
      rf = smileforge.refine(s, self.refine, fixed_level=True, trace=trace)
      q, status["refine_rejected"] = rf.surface, len(rf.rejected)
      status["refine_checks"] = ",".join(rf.checks)
      status["refine_repaired"] = int(sum(n != 0 for n in rf.repairs))
      # Length in days of each gap left on the plain blend.
      status["refine_days"] = [
        365 * float(p[i + 1] - p[i]) for i in rf.rejected
      ]
    status["published"] = q
    fitted = Fitted(
      self.name,
      True,
      p,
      lambda j, k: s.iv(p[j], k),
      lambda T, k: (
        q.iv(T, k) if p[0] < T < p[-1] else np.full(np.shape(k), np.nan)
      ),
      status,
    )
    return fitted, raw


def models():
  """The CVI arms of this module: CVI with smileforge's layer, and CVI on
  the same rounded knots without it."""
  return [CVILayer(), CVIr64()]
