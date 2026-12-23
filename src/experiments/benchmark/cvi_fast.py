"""CVI-fast: CVI's problem and passes, as models.CVI fits them, without
the modeling layer's overhead. A timing reference, not another method.

The pinned solver builds its program in cvxpy with the linearized
butterfly constraints (C7, C8) as Parameters, about 900 parameter entries
per expiry, and solves it through cvxpy at every pass. The first solve
canonicalizes the parametrized program: cvxpy extracts the quadratic
objective's coefficients for every parameter entry, with the least-squares
term lifted to one auxiliary variable per quote. Most of a fit's time goes
there, not into Clarabel. CVI-fast solves the same problem:

- the same slices, knots, objective, constraints C1 to C8 and their values
  at every pass (the solver's own builder computes them: its first pass
  keeps C7 and C8 at their loose initial values, the later ones linearize
  them at the previous pass), the same passes and stopping rule, and the
  same solver with its default settings (Clarabel, as through cvxpy);
- the least-squares term, (1/N) sum p (B w - v)^2, as |R w - d|^2 plus a
  constant, from the thin QR factorization of sqrt(p / N) B: its size
  grows with the knots, not the quotes, as the P of the paper's Table 3
  (fewer nonzeros than quotes);
- the program without C7 and C8 compiled once, with no Parameters; each
  pass appends C7 and C8 as rows and calls Clarabel directly
  (cvi_bern.Program);
- the basis's derivative matrices in one vectorized SciPy call, equal bit
  for bit to the solver's loop over basis functions.

Its weights agree with CVI's to the solver's tolerance (Clarabel's iterates
differ with the formulation); the fit is evaluated as CVI's. Its status has
CVI's timings (cvi_total_ms, build_ms, compile_ms, solve_ms, passes) and
rows_ms, building C7 and C8 at every pass.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .models import CVI


def _basis(knots):
  """CVIBasis with its derivative design matrices vectorized."""
  from cvi.basis import CVIBasis
  from scipy.interpolate import BSpline

  class Basis(CVIBasis):
    def design_matrix(self, z_eval, deriv=0):
      if deriv == 0:
        return super().design_matrix(z_eval, 0)
      z = np.asarray(z_eval, np.float64).ravel()
      z = np.clip(z, self.knots[0], self.knots[-1])
      spline = BSpline(self.t, np.eye(self.n_basis), self.k, extrapolate=True)
      return spline.derivative(deriv)(z)

  return Basis(knots)


def _builder(basis, slices, config):
  """The solver's builder with the least-squares term in the weights and
  without C7, C8 in the cvxpy program (rows gives them)."""
  import cvxpy as cp
  from cvi.qp_builder import CVIQPBuilder

  class Builder(CVIQPBuilder):
    def _build_objective(self):
      """CVIQPBuilder._build_objective, term by term, with term 1 as
      |R w - d|^2 plus a constant (self.constant)."""
      terms, cons = [], []
      self.constant = 0.0
      knots = self.basis.knots
      B2 = self.basis.design_matrix(knots, deriv=2)
      for s in self.slices:
        w = self.w[s.T]
        both = s.has_bid & s.has_ask
        q = 1.0
        if both.any():  # term 1, least squares on the mid
          spread = np.maximum(s.v_ask[both] - s.v_bid[both], 1e-10)
          p = 1.0 / spread**2
          r = np.sqrt(p / float(both.sum()))
          B = self.basis.design_matrix(s.z[both], deriv=0)
          Q, R = np.linalg.qr(r[:, None] * B)
          y = r * s.v_mid[both]
          d = Q.T @ y
          terms.append(cp.sum_squares(R @ w - d))
          self.constant += float(y @ y - d @ d)
          q = float(p.sum())
        for mask, v, vega, sign in (
          # term 2, above the ask, and term 3, below the bid
          (s.has_ask & ~s.has_bid, s.v_ask, s.vega_ask, 1.0),
          (s.has_bid & ~s.has_ask, s.v_bid, s.vega_bid, -1.0),
        ):
          if not mask.any():
            continue
          weight = q * vega[mask] / (float(np.sum(vega[mask])) + 1e-20)
          B = self.basis.design_matrix(s.z[mask], deriv=0)
          slack = cp.Variable(int(mask.sum()), nonneg=True)
          cons.append(slack >= sign * (B @ w - v[mask]))
          terms.append(
            (1.0 / float(mask.sum()))
            * cp.sum(cp.multiply(weight, cp.square(slack)))
          )
        # term 4, total variation of the normalized convexities
        u = cp.Variable(len(knots) - 1, nonneg=True)
        dc = ((B2[1:] - B2[:-1]) / s.sigma_star**2) @ w
        cons += [u >= dc, u >= -dc]
        terms.append(self.config.lambda_reg * cp.sum(u))
      return cp.sum(terms), cons

    def _build_butterfly_constraints(self):
      return []

  return Builder(basis, slices, config)


def rows(builder):
  """C7 and C8 at the builder's current Parameter values, as R w >= h over
  the expiries' weights in order."""
  import scipy.sparse as sp

  R, h = [], []
  for P in (builder._bf_params[T] for T in builder.expiries):
    left, right = P["a_edge_left"].value, P["a_edge_right"].value
    R.append(np.vstack([P["A_bf"].value, left, -right]))
    h.append(
      np.r_[P["b_bf"].value, P["b_edge_left"].value, -P["b_edge_right"].value]
    )
  return sp.csr_array(sp.block_diag(R)), np.concatenate(h)


class CVIFast(CVI):
  """CVI-fast (module docstring): CVI's problem and passes, compiled once
  and solved by Clarabel directly."""

  def __init__(self, name="CVI-fast", **kw):
    super().__init__(name, **kw)

  def fit(self, prep):
    from cvi.solver import _relative_weight_change, check_butterfly_violations
    from cvi.types import CVIConfig

    from .cvi_bern import Program

    t0 = time.perf_counter()
    knots = self.knots_for(prep)
    sl = self.slices(prep, knots)
    cfg = CVIConfig(
      knots=knots, lambda_reg=self.lambda_reg, max_iter=self.max_iter
    )
    t1 = time.perf_counter()
    basis = _basis(knots)
    builder = _builder(basis, sl, cfg)
    t2 = time.perf_counter()
    program = Program(builder, np.ones(len(builder.expiries)))
    status: dict[str, Any] = dict(
      converged=False,
      knots=len(knots),
      z_range=(float(knots[0]), float(knots[-1])),
      build_ms=1e3 * (t2 - t1),
      compile_ms=1e3 * (time.perf_counter() - t1),
      solve_ms=0.0,
      rows_ms=0.0,
      passes=0,
    )
    prev, curr = None, {}
    for it in range(cfg.max_iter):
      t3 = time.perf_counter()
      if prev is not None:
        builder.update_butterfly_params(prev)
      R = rows(builder)
      status["rows_ms"] += 1e3 * (time.perf_counter() - t3)
      solver, w = program.solve(R)
      status["solve_ms"] += 1e3 * program.last.solve_time
      status.update(passes=it + 1, solver_status=solver)
      if w is None:  # a failed solve is a failed fit, as for CVI
        status["cvi_total_ms"] = 1e3 * (time.perf_counter() - t0)
        return self.fitted(knots, sl, {}, status, ok=False)
      curr = dict(zip(builder.expiries, w))
      if prev is not None:
        change = _relative_weight_change(prev, curr)
        if change < cfg.convergence_tol:
          status["converged"] = True
          break
      prev = curr
    status.update(
      iterations=status["passes"] if status["converged"] else cfg.max_iter,
      objective=program.last.obj_val + program.offset + builder.constant,
      butterfly_violations=int(
        sum(check_butterfly_violations(curr, basis, sl).values())
      ),
    )
    fitted = self.fitted(knots, sl, curr, status)
    status["cvi_total_ms"] = 1e3 * (time.perf_counter() - t0)
    return fitted


def cvi_fast_models():
  return [CVIFast()]
