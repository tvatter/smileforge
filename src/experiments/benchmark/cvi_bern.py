"""CVI-bern: CVI's quadratic program with smileforge's sufficient rows in
place of its sampled no-arbitrage constraints, then the certificate and
inserted slices.

A CVI slice is a slice of the clamped cubic B-spline family
(smileforge.Clamped): total variance T v(z), z = k / (sigma* sqrt T), is
a^2 f(k / a) with a = sigma* sqrt T and f = v / sigma*^2, so the B-spline
weights over sigma*^2 are the family's parameters theta, and the level a is
data. The arm keeps from CVI (the pinned solver and the paper's rules, as
models.CVI applies them):

- the knots (models.cvi_paper_knots, 15 evenly in asinh z), rounded to the
  dyadic grid 1/64 so that the certificate's rationals stay small;
- the objective, from the solver's own builder as models.CVI writes it
  (cvi_fast.FastBuilder): least squares on variance weighted by inverse
  squared spreads, the above-ask and below-bid penalties, and lambda =
  0.05 times the total variation of the normalized convexities at the
  knots;
- C1, variance linear beyond the end knots (structure, not arbitrage);
- the passes: the paper's two, a first one without the linearized
  conditions, then one linearized at the first (max_iter 2); a failed
  solve is a failed fit.

It replaces C2 to C8 (positive variance on a grid of the first expiry,
outward tail slopes, the 20-point calendar order, tail calendar order,
Lee's bound, the 50-point butterfly and the edge butterfly) with the rows
of smileforge's repair (repair._cuts, every obligation): positive
Bernstein coefficients of f on every cell, of Q / 16 = f^2 g in degree ten
on every cell, the sufficient tail condition, Q at each end knot from the
wing side (the clamped basis curves there), outward slopes in [0, 2 / a),
tail order and calendar order on the merged partition of every pair of
expiries, each with repair's margin. With the level held, every row is
linear in theta except the butterfly (Q), tail and end-knot rows; the first
pass imposes the linear ones (as CVI's first pass keeps C2 to C6), the later
passes all of them, linearized at the previous pass.

After the last pass the rows (a, theta) must pass the certificate
(Surface). If they do not, one repair with the level held, in the metric
of the Hessian of CVI's objective in theta at the last pass
(cvi_layer.hessian: the least squares, the active above-ask and below-bid
terms and the quadratic counterpart of the roughness), plus a small ridge,
then the certificate again; a surface that still fails is a failed fit (no
uncertified fallback). Then refine(surface, 4, fixed_level=True) inserts
four certified slices in each gap, as for smileforge. The surface is
interpolated in time natively (smileforge's Surface).

Quotes are those of models.CVI.slices; its exclusion of quotes beyond the
knots uses CVI's own (unrounded) knots, which span every quote, so none is
left out, and the basis continues along its tangents beyond the rounded
end knots, as the certified slice does.
"""

from __future__ import annotations

import time
from importlib import import_module
from typing import Any

import numpy as np

from .models import CVI, Fitted

RULE = """CVI-bern design, fixed before any run (no tuning, no selection):
CVI's knots rounded to 1/64, objective, lambda 0.05, C1 and pass count
(the paper's two passes, max_iter 2); C2-C8 replaced by every row of
smileforge.repair._cuts (margin repair.PAD) with the level a = sigma* sqrt T
held, the linear rows in the first pass, all rows linearized at the
previous pass in the later ones; then the certificate, one level-held
repair in the Hessian of CVI's objective if it fails, the certificate again (a
failure is a failed fit), and refine(slices=4, fixed_level=True). It is
reported as is: accuracy by design and maturity, paired differences
against smileforge (LSCW) and CVI on pairwise support with the report's
seeded weekly-block bootstrap, certification and fallback rates, audit,
fallback gaps and the fit / repair / certify times."""

# Obligations whose rows are linear in theta with the level held.
LINEAR = ("pos", "m", "lee", "slope", "cal")
# Ridge of the repair metric, relative to the mean diagonal of the Hessian.
RIDGE = 1e-6


def dyadic(knots, scale=64):
  """Knots rounded to multiples of 1 / scale, ties merged; 0 stays a knot."""
  z = np.unique(np.round(np.asarray(knots, float) * scale) / scale)
  if 0.0 not in z or len(z) < 4:
    raise ValueError("Rounded knots need 0 and at least 4 knots")
  return z


class Basis:
  """The CVIBasis interface the solver's builder uses, on the Clamped
  family: tangent beyond the end knots where CVIBasis clamps."""

  def __init__(self, family):
    self.family = family
    self.knots = np.array(family.knots)
    self.n = len(self.knots)
    self.n_basis = family.size

  def design_matrix(self, z, deriv=0):
    z = np.asarray(z, float).ravel()
    return self.family.at(z, second=deriv == 2)[deriv]


def _builder(basis, slices, config):
  """CVI's program as models.CVI builds it (cvi_fast.FastBuilder: the
  least-squares term in the weights) with C1 only among its
  constraints."""
  from .cvi_fast import FastBuilder

  class Builder(FastBuilder):
    def _build_constraints(self):
      out = []
      ends = self.basis.design_matrix(self.basis.knots[[0, -1]], deriv=2)
      for T in self.expiries:
        out.append(ends @ self.w[T] == 0)  # C1
      return out

  return Builder(basis, slices, config)


class Program:
  """CVI's program compiled once (cvxpy to Clarabel's standard form);
  each pass appends the rows A theta >= b and solves it with Clarabel."""

  def __init__(self, builder, sigma):
    import cvxpy as cp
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
    # theta = w / sigma*^2, so a row on theta acts on w through 1 / sigma*^2.
    self.sigma = np.asarray(sigma, float)
    self.scale = np.repeat(1 / self.sigma**2, size)

  def solve(self, rows=None):
    """(status, theta as an n x size array, or None)."""
    import scipy.sparse as sp

    # A compiled extension whose package hides its members from ty.
    clarabel: Any = import_module("clarabel")

    A, b, nonneg = self.A, self.b, self.nonneg
    if rows is not None:
      R, h = rows
      R = sp.csr_array(R.multiply(self.scale[None, :]))
      full = sp.csr_array(
        (R.data, self.columns[R.indices], R.indptr),
        shape=(R.shape[0], A.shape[1]),
      )
      A = sp.vstack([A, -full]).tocsc()
      b, nonneg = np.r_[b, -h], nonneg + len(h)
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
    w = np.asarray(sol.x)[self.columns].reshape(self.n, self.size)
    return status, w * self.scale.reshape(self.n, self.size)


def rows(family, a, theta, keys=None):
  """Every row of repair._cuts at (a, theta) with the level held: A, b with
  A theta' >= b the linearization at theta of each obligation's gap being
  at least 4 PAD; keys keeps only those obligations. Also the count per
  obligation."""
  import scipy.sparse as sp

  from smileforge.repair import PAD, _cuts

  x = np.c_[np.log(a), theta]
  n, dim = x.shape
  A, h, names = _cuts(family, x, PAD, every=True)
  if keys is not None:
    keep = np.isin(names, keys)
    A, h, names = A[keep], h[keep], names[keep]
  A = sp.csr_array(A.reshape(len(h), n, dim)[:, :, 1:].reshape(len(h), -1))
  key, count = np.unique(names, return_counts=True)
  return (A, h + A @ theta.ravel()), dict(zip(key.tolist(), count.tolist()))


class CVIBern(CVI):
  """CVI-bern (module docstring): CVI's program with smileforge's rows,
  certified, with four inserted slices per gap."""

  family, guarantee, time_interp = "CVI", "continuous certificate", "native"

  def __init__(self, name="CVI-bern", refine=4, **kw):
    super().__init__(name, **kw)
    self.refine = refine

  def fit(self, prep):
    from cvi.solver import _relative_weight_change
    from cvi.types import CVIConfig

    import smileforge
    from smileforge import Clamped

    from .stages import lap, record

    trace = {}
    t0 = time.perf_counter()
    raw = self.knots_for(prep)
    sl = sorted(self.slices(prep, raw), key=lambda s: s.T)
    knots = dyadic(raw)
    family = Clamped(knots)
    cfg = CVIConfig(
      knots=knots, lambda_reg=self.lambda_reg, max_iter=self.max_iter
    )
    p = np.array([s.T for s in sl])
    sig = np.array([s.sigma_star for s in sl])
    a = sig * np.sqrt(p)
    t1 = time.perf_counter()
    program = Program(_builder(Basis(family), sl, cfg), sig)
    status: dict[str, Any] = dict(
      knots=len(knots), z_range=(knots[0], knots[-1]), passes=0
    )
    status.update(
      converged=False, compile_ms=1e3 * (time.perf_counter() - t1), solve_ms=0.0
    )
    theta = np.ones((len(p), family.size))  # f = 1: any reference will do
    for it in range(self.max_iter):
      R, count = rows(family, a, theta, LINEAR if it == 0 else None)
      solver, new = program.solve(R)
      status["solve_ms"] += 1e3 * program.last.solve_time
      status.update(passes=it + 1, solver_status=solver, rows=count)
      if new is None:
        status["qp_ms"] = status["cvi_total_ms"] = 1e3 * (
          time.perf_counter() - t0
        )
        lap(trace, "fit_ms", t0)
        record(status, trace)
        return Fitted(self.name, False, np.array([]), status=status)
      if it > 0:
        change = _relative_weight_change(
          dict(enumerate(theta * sig[:, None] ** 2)),
          dict(enumerate(new * sig[:, None] ** 2)),
        )
        if change < cfg.convergence_tol:
          status["converged"] = True
          theta = new
          break
      theta = new
    # The fit of CVI's program: cvi_total_ms as for the other CVI arms.
    status["qp_ms"] = status["cvi_total_ms"] = 1e3 * (time.perf_counter() - t0)
    lap(trace, "fit_ms", t0)
    trace.update(times=p, fitted=np.c_[a, theta])
    s = self._certified(family, p, a, theta, sl, status, trace)
    q = s
    if s is not None and self.refine:
      r = smileforge.refine(s, self.refine, fixed_level=True, trace=trace)
      q, status["refine_rejected"] = r.surface, len(r.rejected)
      status["refine_checks"] = ",".join(r.checks)
      status["refine_repaired"] = int(sum(n != 0 for n in r.repairs))
    record(status, trace)
    if s is None or q is None:
      return Fitted(self.name, False, np.array([]), status=status)
    status.update(surface=s, published=q)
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

  def metric(self, family, sl, theta):
    """The repair metric at the rows theta of the slices sl (in expiry
    order): the identity in the level, which the repair holds, and the
    Hessian of CVI's objective in theta (cvi_layer.hessian) plus RIDGE
    times its mean diagonal."""
    from .cvi_layer import hessian

    weights = {s.T: t * s.sigma_star**2 for s, t in zip(sl, theta)}
    H = hessian(Basis(family), sl, weights, self.lambda_reg)
    ridge = RIDGE * max(np.mean(np.diagonal(H, axis1=1, axis2=2)), 1e-12)
    m = np.zeros((len(sl), 1 + family.size, 1 + family.size))
    m[:, 0, 0] = 1.0  # unused: the level is held
    m[:, 1:, 1:] = H + ridge * np.eye(family.size)
    return m

  def _certified(self, family, p, a, theta, sl, status, trace):
    """The certified surface of the rows (a, theta), after one repair with
    the level held if they fail; None if the repair fails too. The stages
    (repair, certify) and the repaired rows go to trace."""
    from smileforge import Rejected, Surface
    from smileforge.repair import repair

    from .stages import lap

    t0 = time.perf_counter()
    try:
      s = Surface(p, np.c_[a, theta], family)
    except Rejected as e:
      t0 = lap(trace, "certify_ms", t0)
      status.update(certified=False, check=e.check, check_slice=e.slice)
    else:
      lap(trace, "certify_ms", t0)
      status["certified"] = True
      trace["repaired"] = trace["fitted"]
      return s
    metric = self.metric(family, sl, theta)
    try:
      with np.errstate(over="raise", invalid="raise", divide="raise"):
        x = np.c_[np.log(a), theta]
        y, steps = repair(family, x, metric, fixed_level=True)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
      lap(trace, "repair_ms", t0)
      status["repair_steps"] = type(e).__name__
      return None
    lap(trace, "repair_ms", t0)
    status["repair_steps"] = steps
    trace["repaired"] = np.c_[a, y[:, 1:]]
    t0 = time.perf_counter()
    try:
      s = Surface(p, trace["repaired"], family)
    except Rejected as e:
      lap(trace, "certify_ms", t0)
      status["recheck"] = e.check
      return None
    lap(trace, "certify_ms", t0)
    return s


def cvi_bern_models():
  return [CVIBern()]


def arm(f, name="CVI-bern"):
  """The arm's own record over its fits: failures, certification before
  and after the fallback repair, passes, convergence, rows, gaps without
  inserted slices, and median fit / repair / certify times (ms)."""
  import pandas as pd

  from .report import status

  g = f[f.model == name]
  st = pd.DataFrame(list(status(g)), index=g.index)
  ok = g.ok.astype(bool)
  first = st.certified.eq(True)
  fell = st.certified.eq(False)
  solved = st.solver_status.isin(["Solved", "AlmostSolved"])
  out = dict(
    fits=len(g),
    failed=int((~ok).sum()),
    solver_failed=int((~solved).sum()),
    certified_first=int(first.sum()),
    repaired=int((fell & ok).sum()),
    repair_failed=int((fell & ~ok).sum()),
    passes_median=float(st.passes.median()),
    converged=int(st.converged.eq(True).sum()),
    gaps_without_slices=int(st.refine_rejected.fillna(0).sum()),
  )
  if "check" in st:
    for c, n in st.check.dropna().value_counts().items():
      out[f"first_check_{c}"] = int(n)
  for c in ("f_ms", "r_ms", "c_ms", "qp_ms"):
    out[f"{c}_median"] = float(st[c].median())
  out["fit_ms_median"] = float(g.fit_ms.median())
  return out


def summary(results, datasets, dest, name="CVI-bern"):
  """Paired differences of every model against CVI (report.paired with
  base CVI: same pairing, bootstrap and seed as against smileforge), and
  the arm's own record (arm), per data set: CSVs and CVI_BERN.md in dest."""
  from pathlib import Path

  import pandas as pd

  from . import report

  dest = Path(dest)
  dest.mkdir(parents=True, exist_ok=True)
  md = [f"# {name}: against CVI, and its own record\n", RULE, ""]
  rows = {}
  for ds in datasets:
    t, f = report.load(results, ds)
    if "CVI" in set(t.model.astype(str)):
      pair = report.paired(t, base="CVI")
      pair.to_csv(dest / f"{ds}_paired_vs_cvi.csv", index=False)
      md += [
        f"## {ds}: model minus CVI, on the quotes both price\n",
        report.fmt(pair.set_index(["model", "stratum", "level"]).reset_index()),
        "",
      ]
    rows[ds] = arm(f, name)
  tab = pd.DataFrame.from_dict(rows, orient="index")
  tab.to_csv(dest / "cvi_bern_record.csv")
  md += [f"## {name}: record\n", report.fmt(tab.T), ""]
  (dest / "CVI_BERN.md").write_text("\n".join(md))
  return tab
