"""CVI's fit (models.CVI): the pinned solver's problem and passes, without
its modeling layer's overhead.

The pinned solver (vol-surface-cvi) builds its program in cvxpy with the
linearized butterfly constraints (C7, C8) as Parameters, about 20 to 50
rows of B-spline weights per expiry, and solves it through cvxpy at every
pass. Its first solve canonicalizes the parametrized program: cvxpy
extracts the quadratic objective's coefficients for every parameter entry,
with the least-squares term lifted to one auxiliary variable per quote.
Most of a fit's time goes there, not into Clarabel; on SPX, seconds where
the paper reports Clarabel's 0.15 s. `calibrate` solves the same problem:

- the same slices, knots, objective, constraints C1 to C8 and their values
  at every pass (the solver's own builder computes them: the first pass
  keeps C7 and C8 at their loose initial values, the later ones linearize
  them at the previous pass), the same passes and stopping rule, and the
  same solver with its default settings (Clarabel, as through cvxpy);
- the least-squares term, (1/N) sum p (B w - v)^2, as |R w - d|^2 plus a
  constant, from the thin QR factorization of sqrt(p / N) B: its size
  grows with the knots, not the quotes, as the P of the paper's Table 3
  (fewer nonzeros than quotes);
- the program without C7 and C8 compiled once per fit, with no
  Parameters; each pass appends C7 and C8 as rows and calls Clarabel
  directly (Program);
- the basis's derivative matrices in one vectorized SciPy call, equal bit
  for bit to the solver's loop over basis functions.

Its fits agree with the pinned solver's (`calibrate_pinned`) to the
solver's tolerance; Clarabel's iterates differ with the formulation.

Both take a `Config`: the solver's CVIConfig with the number of points of
the positivity constraint (C2), which the solver fixes at 100 (Builder).
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import cvxpy as cp
import numpy as np
from cvi.basis import CVIBasis
from cvi.qp_builder import CVIQPBuilder
from cvi.types import CVIConfig


@dataclass
class Config(CVIConfig):
  """CVIConfig and the number of points of C2 (the solver's 100)."""

  n_positivity_points: int = 100


class Builder(CVIQPBuilder):
  """The solver's builder with C2, positive variance on the first expiry,
  at config.n_positivity_points points evenly on [z_0, z_n-1], where the
  solver places 100; the rest of _build_constraints is the solver's."""

  def _build_constraints(self):
    out = []
    z0, zn = self.basis.knots[0], self.basis.knots[-1]
    B2 = self.basis.design_matrix(np.array([z0, zn]), deriv=2)
    B1l, B1r = self.basis.design_matrix(np.array([z0, zn]), deriv=1)
    n = getattr(self.config, "n_positivity_points", 100)
    for i, s in enumerate(self.slices):
      w = self.w[s.T]
      out.append(B2 @ w == 0)  # C1, linear beyond the end knots
      if i == 0:  # C2, positive variance (the first expiry)
        grid = self.basis.design_matrix(np.linspace(z0, zn, n), deriv=0)
        out.append(grid @ w >= 0)
      out += [B1l @ w <= 0, B1r @ w >= 0]  # C3, positive in the tails
      lee = 0.999 * 2.0 * np.sqrt(s.sigma_star**2 / s.T)  # C6, Lee
      out += [B1r @ w <= lee, B1l @ w >= -lee]
    out += self._build_calendar_constraints()  # C4
    out += self._build_tail_calendar_constraints()  # C5
    return out


class Basis(CVIBasis):
  """CVIBasis with its derivative design matrices vectorized."""

  def design_matrix(self, z_eval, deriv=0):
    if deriv == 0:
      return super().design_matrix(z_eval, 0)
    from scipy.interpolate import BSpline

    z = np.asarray(z_eval, np.float64).ravel()
    z = np.clip(z, self.knots[0], self.knots[-1])
    spline = BSpline(self.t, np.eye(self.n_basis), self.k, extrapolate=True)
    return spline.derivative(deriv)(z)


class FastBuilder(Builder):
  """Builder with the least-squares term in the weights and without C7,
  C8 in the cvxpy program (rows gives them)."""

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


class Program:
  """CVI's program compiled once (cvxpy to Clarabel's standard form); each
  pass appends rows R w >= h on the expiries' weights and solves it with
  Clarabel directly."""

  def __init__(self, builder):
    import scipy.sparse as sp

    data, _, inverse = builder.problem.get_problem_data(cp.CLARABEL)
    dims = data["dims"]
    if dims.soc or dims.psd or dims.exp or dims.p3d:
      raise ValueError("Expected a quadratic program")
    # Offsets of the variables in the solver's vector: the last reduction
    # that records them (matrix stuffing).
    offsets = [i.var_offsets for i in inverse if hasattr(i, "var_offsets")][-1]
    size = builder.basis.n_basis
    self.columns = np.concatenate(
      [offsets[builder.w[T].id] + np.arange(size) for T in builder.expiries]
    )
    self.P = sp.triu(data["P"]).tocsc()
    self.q, self.A, self.b = data["c"], data["A"], data["b"]
    self.zero, self.nonneg = dims.zero, dims.nonneg
    self.offset = float(inverse[-1]["offset"])  # objective's constant
    self.last: Any = None  # Clarabel's last solution
    self.n, self.size = len(builder.expiries), size

  def solve(self, rows):
    """(status, the weights as an n x size array, or None)."""
    import scipy.sparse as sp

    # A compiled extension whose package hides its members from ty.
    clarabel: Any = import_module("clarabel")

    R, h = rows
    R = sp.csr_array(R)
    full = sp.csr_array(
      (R.data, self.columns[R.indices], R.indptr),
      shape=(R.shape[0], self.A.shape[1]),
    )
    A = sp.vstack([self.A, -full]).tocsc()
    b, nonneg = np.r_[self.b, -h], self.nonneg + len(h)
    cones = []
    if self.zero:
      cones.append(clarabel.ZeroConeT(self.zero))
    cones.append(clarabel.NonnegativeConeT(nonneg))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    sol = clarabel.DefaultSolver(self.P, self.q, A, b, cones, settings).solve()
    self.last = sol
    status = str(sol.status)
    if status not in ("Solved", "AlmostSolved"):
      return status, None
    return status, np.asarray(sol.x)[self.columns].reshape(self.n, self.size)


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


def calibrate(slices, config):
  """The pinned solver's calibration (CVISolver.calibrate) of slices, as
  above: ({T: weights}, or None if a solve failed; status). The status
  has the solver's diagnostics and the time split (ms): build_ms,
  constructing the program; compile_ms, build_ms and its compilation;
  solve_ms, Clarabel's own time (setup included); rows_ms, C7 and C8 at
  every pass; passes."""
  from cvi.solver import _relative_weight_change, check_butterfly_violations

  t0 = time.perf_counter()
  basis = Basis(config.knots)
  builder = FastBuilder(basis, slices, config)
  t1 = time.perf_counter()
  program = Program(builder)
  status: dict[str, Any] = dict(
    converged=False,
    build_ms=1e3 * (t1 - t0),
    compile_ms=1e3 * (time.perf_counter() - t0),
    solve_ms=0.0,
    rows_ms=0.0,
    passes=0,
  )
  prev, curr = None, {}
  for it in range(config.max_iter):
    t2 = time.perf_counter()
    if prev is not None:
      builder.update_butterfly_params(prev)
    R = rows(builder)
    status["rows_ms"] += 1e3 * (time.perf_counter() - t2)
    solver, w = program.solve(R)
    status["solve_ms"] += 1e3 * program.last.solve_time
    status.update(passes=it + 1, iterations=it + 1, solver_status=solver)
    if w is None:  # the solver would keep the previous pass: a failure
      return None, status
    curr = dict(zip(builder.expiries, w))
    if prev is not None:
      change = _relative_weight_change(prev, curr)
      if change < config.convergence_tol:
        status["converged"] = True
        break
    prev = curr
  status.update(
    objective=program.last.obj_val + program.offset + builder.constant,
    butterfly_violations=int(
      sum(check_butterfly_violations(curr, basis, slices).values())
    ),
  )
  return curr, status


def calibrate_pinned(slices, config):
  """calibrate through the pinned solver itself (CVISolver.calibrate, its
  builder with C2 as Builder places it), with the same time split, rows_ms
  aside (the solver updates its Parameters inside its passes)."""
  from cvi.solver import CVISolver

  with _clock() as status:
    r = CVISolver().calibrate(slices, config)
  status.update(
    solver_status=r.solver_status,
    converged=r.converged,
    iterations=r.iterations,
    objective=r.objective_value,
    butterfly_violations=int(sum(r.butterfly_violations.values())),
  )
  solved = r.solver_status in ("optimal", "optimal_inaccurate")
  ok = solved and bool(r.weights) and len(r.weights) == len(slices)
  return (r.weights if ok else None), status


@contextlib.contextmanager
def _clock():
  """While the block runs, the pinned solver builds its program through a
  timed Builder whose problem records, at each solve, cvxpy's compile time
  and Clarabel's own solve time; the passes are unchanged. Yields the
  totals (ms) as calibrate's status names them."""
  import cvi.solver

  clock: dict[str, Any] = dict(build_ms=0.0, compile_ms=0.0, solve_ms=0.0)
  clock["passes"] = 0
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

  class Timed(Builder):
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
