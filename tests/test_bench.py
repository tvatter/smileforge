"""Benchmark harness tests. Skipped without the benchmark dependencies."""

import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("cvi", reason="benchmark group not installed")

from experiments.benchmark import audit, black, controls, splits  # noqa: E402
from experiments.benchmark.models import (  # noqa: E402
  CVI,
  KNOT_SLACK,
  Fitted,
  Smileforge,
  cvi_paper_knots,
  cvi_repo,
)
from experiments.benchmark.prep import build_market, prepare  # noqa: E402
from experiments.benchmark.run import pillar_sigma  # noqa: E402
from experiments.benchmark.synthetic import Truth, market, ssvi_w  # noqa: E402


def usd_market(D=0.98, F=102.0, S=100.0, seed=0, n=6):
  """Calls and puts in currency with known discount and forward."""
  rng = np.random.default_rng(seed)
  t0 = pd.Timestamp("2025-03-03T15:00Z")
  rows = []
  for j, T in enumerate(np.geomspace(0.05, 1.0, n)):
    Fj = F * np.exp(0.01 * T)
    for K in Fj * np.exp(np.linspace(-0.3, 0.25, 23)):
      k = np.log(K / Fj)
      w = ssvi_w(T, k, sigma=(0.22, 0.02), rho=-0.7, eta=1.1)
      for typ, price in (("C", black.call(k, w)), ("P", black.put(k, w))):
        mid = D * Fj * price * (1 + 1e-3 * rng.normal())
        half = max(0.05, 0.01 * mid)
        rows.append(
          dict(
            source="test",
            underlying="X",
            snapshot_utc=t0,
            quote_utc=t0,
            expiry_utc=t0 + pd.Timedelta(days=365 * T),
            settlement="PM",
            instrument=f"{j}{typ}{K:.3f}",
            option_type=typ,
            strike=K,
            bid=max(mid - half, 0.05),
            ask=mid + half,
            bid_size=np.nan,
            ask_size=np.nan,
            mark=np.nan,
            venue_iv=np.nan,
            premium_unit="USD",
            spot=S,
            future=np.nan,
            tick_small=0.05,
            tick_large=0.1,
            tick_switch=3.0,
            volume=np.nan,
            open_interest=np.nan,
          )
        )
  return pd.DataFrame(rows)


def test_black_round_trip():
  for w in (1e-4, 0.01, 0.3):
    # Down to about 1e-10 of the ATM value.
    k = np.linspace(-6, 6, 51) * np.sqrt(w)
    np.testing.assert_allclose(
      black.implied_w(k, black.otm(k, w)), w, rtol=1e-9
    )
  k = np.linspace(-1.5, 1.0, 51)
  np.testing.assert_allclose(
    black.call(k, 0.04) - black.put(k, 0.04), -np.expm1(k), atol=1e-15
  )


def test_parity_recovers_forward_and_discount():
  mk = build_market(usd_market())
  p = prepare(mk, np.ones(len(mk.groups), bool))
  Fj = 102.0 * np.exp(0.01 * p.T)
  np.testing.assert_allclose(p.D, 0.98, atol=2e-3)
  np.testing.assert_allclose(p.F, Fj, rtol=1e-3)


def test_no_holdout_leakage():
  for df in (usd_market(), market("event", "base", seed=3)[0]):
    mk = build_market(df)
    for _name, _fold, test in splits.all_splits(mk.groups, mk.expiries):
      a = prepare(mk, ~test)
      bad = build_market(df)
      g = bad.groups
      g.loc[test, ["bid", "ask", "cbid", "cask", "pbid", "pask"]] *= 3.0
      b = prepare(bad, ~test)
      for x, y in ((a.F, b.F), (a.D, b.D), (a.sigma_star, b.sigma_star)):
        np.testing.assert_array_equal(x, y)
      tr = ~test
      pd.testing.assert_frame_equal(a.t[tr], b.t[tr])
      fa, fb = Smileforge().fit(a), Smileforge().fit(b)
      assert fa.status["surface"].parameters == fb.status["surface"].parameters


def test_split_designs():
  mk = build_market(market("smooth", "base", seed=0)[0])
  g = mk.groups
  blocks = splits.strike_blocks(g)
  assert np.all(sum(m.astype(int) for _, _, m in blocks) == 1)
  for _, g_e in g.groupby("e"):
    fold = np.zeros(len(g), int)
    for _, f, m in blocks:
      fold[m] = f
    f_e = fold[g_e.sort_values("strike").index]
    assert np.all(np.diff(f_e)[np.diff(f_e) != 0] != 0)
  held = splits.interior_expiries(g, mk.expiries)
  es = np.unique(g.e)
  inner = es[1:-1]
  assert len(held) == min(5, len(inner))
  count = np.zeros(len(g), int)
  per_fold = []
  for name, _, m in held:
    assert name == "expiry"
    held_e = np.unique(g.e[m])
    assert not np.isin([es[0], es[-1]], held_e).any()
    # Whole expiries: every target of a held expiry is held out.
    assert np.array_equal(m, np.isin(g.e, held_e))
    count += m
    per_fold.append(len(held_e))
  # Each interior expiry held out exactly once, ends never.
  assert np.all(count[np.isin(g.e, inner)] == 1)
  assert np.all(count[~np.isin(g.e, inner)] == 0)
  # Round robin over sorted interior expiries: about a fifth per fold.
  assert max(per_fold) - min(per_fold) <= 1
  assert sum(per_fold) == len(inner)
  # Calls and puts share a (K, T) group, so they fall on the same side.
  assert not g.duplicated(["e", "strike"]).any()
  # Few interior expiries leave no empty fold.
  three = g[g.e.isin(es[:4])]
  assert [f for _, f, _ in splits.interior_expiries(three, mk.expiries)] == [
    0,
    1,
  ]
  put, call = [m for _, _, m in splits.wings(g)]
  assert (g.side[put] == "P").all()
  assert (g.side[call] == "C").all()


def test_audit_flags_known_arbitrage():
  truth = Truth("smooth")
  p = np.array([0.1, 0.2, 0.4])
  good = Fitted("ok", True, p, lambda j, k: truth.iv(p[j], k))
  assert not audit.audit(good, np.full(3, 0.5))["any"]
  # Calendar: the middle pillar carries less total variance than the first.
  bad = Fitted(
    "cal", True, p, lambda j, k: truth.iv(p[j], k) * (0.6 if j == 1 else 1.0)
  )
  assert audit.audit(bad, np.full(3, 0.5))["calendar"]["count"] > 0

  # Butterfly: a narrow dip in IV makes calls locally concave in strike.
  def dip(j, k):
    return truth.iv(p[j], k) * (
      1 - 0.5 * np.exp(-((np.asarray(k) / 0.01) ** 2))
    )

  r = audit.audit(Fitted("bf", True, p, dip), np.full(3, 0.5))
  assert r["convexity"]["count"] > 0


def test_audit_covers_a_model_that_skips_an_expiry():
  mk = build_market(market("skew", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  full = Smileforge().fit(prep)
  finite = prep.sigma_star[np.isfinite(prep.sigma_star)]
  assert np.array_equal(pillar_sigma(prep, full), finite)
  # The comparators fit only the expiries with five training quotes; the
  # audit's grid must follow their pillars.
  p = full.pillars[1:]
  part = Fitted("part", True, p, lambda j, k: full.iv(p[j], k))
  sigma = pillar_sigma(prep, part)
  assert np.array_equal(sigma, finite[1:])
  assert not audit.audit(part, sigma)["any"]


def test_controls_reproduce_reference():
  res = controls.run([Smileforge()])
  np.testing.assert_allclose(
    res["event"]["truth"], [0.40080064, 0.44582122, 0.38303962], atol=5e-9
  )
  np.testing.assert_allclose(
    res["event"]["smileforge"]["errors_bp"], [2.19, 13.07, 2.47], atol=0.01
  )
  # Same rule as unittest's assertAlmostEqual(places=2).
  assert round(res["event"]["convex_bound_bp"] - 269.03, 2) == 0
  assert round(res["smooth"]["smileforge"]["max_bp"] - 0.14, 2) == 0


def test_sloped_forwards_keep_normalized_smiles():
  a = build_market(market("smooth", seed=1, mu=0.0)[0])
  b = build_market(market("smooth", seed=1, mu=1.0)[0])
  pa = prepare(a, np.ones(len(a.groups), bool))
  pb = prepare(b, np.ones(len(b.groups), bool))
  np.testing.assert_allclose(pa.t.k, pb.t.k, atol=1e-12)
  np.testing.assert_allclose(pa.t.mid_iv, pb.t.mid_iv, rtol=1e-9)
  sa, sb = (
    Smileforge().fit(pa).status["surface"],
    Smileforge().fit(pb).status["surface"],
  )
  np.testing.assert_allclose(sa.parameters, sb.parameters, rtol=1e-7)


def test_refinement_is_certified_and_reduces_blend_bias():
  df, tr = market("smooth", seed=2)
  mk = build_market(df, truth=tr)
  g = mk.groups
  prep = prepare(mk, np.ones(len(g), bool))
  plain, fine = Smileforge(refine=0).fit(prep), Smileforge(refine=4).fit(prep)
  s = plain.status["surface"]
  assert fine.status["refine_rejected"] == 0
  k = np.linspace(-0.4, 0.4, 41)
  for j in range(len(s.times)):  # pillars unchanged
    np.testing.assert_array_equal(
      plain.iv(s.times[j], k), fine.iv(s.times[j], k)
    )
  t = 0.5 * (s.times[3] + s.times[4])
  truth = tr.iv(t, k)

  def err(f):
    return np.sqrt(np.mean((f.iv(t, k) - truth) ** 2))

  assert err(fine) < 0.5 * err(plain)


def test_cvi_paper_knots_span_the_quotes_with_zero():
  rng = np.random.default_rng(0)
  z = np.r_[rng.normal(-1.0, 3.0, 300), 4.2]
  for n, spacing in ((20, "even"), (20, "asinh"), (20, "quantile")):
    k = cvi_paper_knots(z, n, spacing)
    assert len(k) == n
    assert np.all(np.diff(k) > 0)
    assert 0.0 in k
    np.testing.assert_allclose([k[0], k[-1]], [z.min(), z.max()], rtol=1e-12)
  k = cvi_paper_knots(np.array([0.5, 2.0, 3.0]), 15, "asinh")
  assert len(k) == 15
  assert k[0] == -1.0
  assert 0.0 in k


def test_cvi_follows_the_paper():
  mk = build_market(market("skew", seed=0, mu=0.5)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  m = CVI()
  knots = m.knots_for(prep)
  sl = m.slices(prep, knots)
  z = np.concatenate([s.z for s in sl])
  # The end knots are the outermost quotes up to rounding, so that no quote
  # is left out of the penalties.
  assert knots[0] <= z.min() + KNOT_SLACK
  assert z.max() <= knots[-1] + KNOT_SLACK
  raw = cvi_repo(knots=knots).slices(prep)
  assert all(np.array_equal(a.has_bid, b.has_bid) for a, b in zip(sl, raw))
  assert 0.0 in knots
  assert all(s.F == 1.0 for s in sl)  # calendar order at fixed K/F
  f = m.fit(prep)
  assert f.ok
  assert f.status["solver_status"] == "Solved"
  assert f.status["passes"] == 2  # the paper's two passes
  j = len(f.pillars) - 1
  scale = sl[j].sigma_star * np.sqrt(sl[j].T)
  zs = knots[-1] + np.array([1.0, 2.0, 3.0])
  v = f.iv(f.pillars[j], zs * scale) ** 2  # linear in z beyond the knots
  assert abs(v[2] - 2 * v[1] + v[0]) < 1e-12
  assert v[2] >= v[0]


def test_cvi_builder_places_points_as_the_solver():
  import cvxpy as cp
  from cvi.basis import CVIBasis
  from cvi.qp_builder import CVIQPBuilder

  from experiments.benchmark.cvi_fast import (
    Basis,
    Builder,
    Config,
    FastBuilder,
    rows,
  )

  mk = build_market(market("skew", seed=0, mu=0.5)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  m = CVI()
  knots = m.knots_for(prep)
  sl = sorted(m.slices(prep, knots), key=lambda s: s.T)
  z = np.linspace(knots[0] - 1, knots[-1] + 1, 301)
  for d in (0, 1, 2):
    assert np.array_equal(
      Basis(knots).design_matrix(z, d), CVIBasis(knots).design_matrix(z, d)
    )

  def data(b):
    d, _, _ = b.problem.get_problem_data(cp.CLARABEL)
    return d["A"], d["b"]

  # With the solver's 100 positivity points, Builder is the solver's
  # program; with 20, it has 80 rows fewer.
  A0, b0 = data(CVIQPBuilder(CVIBasis(knots), sl, Config(knots=knots)))
  A1, b1 = data(Builder(CVIBasis(knots), sl, Config(knots=knots)))
  assert (A0 != A1).nnz == 0
  assert np.array_equal(b0, b1)
  cfg = m.config(knots)
  assert cfg.n_positivity_points == cfg.n_calendar_strikes == 20
  assert cfg.n_butterfly_points == 20
  assert cfg.max_iter == 2
  A2, _ = data(
    Builder(CVIBasis(knots), sl, Config(knots=knots, n_positivity_points=20))
  )
  assert A2.shape[0] == A0.shape[0] - 80
  # C7 and C8 as rows are the solver's Parameters, at their initial values.
  ref = CVIQPBuilder(CVIBasis(knots), sl, cfg)
  R, h = rows(FastBuilder(Basis(knots), sl, cfg))
  w = np.random.default_rng(0).normal(size=R.shape[1])
  W = w.reshape(len(sl), -1)
  lhs, rhs = [], []
  for j, T in enumerate(ref.expiries):
    P = {k: np.asarray(v.value) for k, v in ref._bf_params[T].items()}
    lhs += [P["A_bf"] @ W[j], [P["a_edge_left"] @ W[j]]]
    lhs += [[-P["a_edge_right"] @ W[j]]]
    rhs += [P["b_bf"], [P["b_edge_left"]], [-P["b_edge_right"]]]
  assert len(h) == len(sl) * (20 + 2)
  np.testing.assert_allclose(R @ w, np.concatenate(lhs), rtol=1e-12, atol=1e-12)
  np.testing.assert_array_equal(h, np.concatenate(rhs))


def test_cvi_fit_is_the_pinned_solver_fit():
  import cvi.solver

  from experiments.benchmark.models import _train

  mk = build_market(market("skew", seed=0, mu=0.5)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  a, b = CVI(), CVI(fast=False)
  fa, fb = a.fit(prep), b.fit(prep)
  assert cvi.solver.CVIQPBuilder.__name__ == "CVIQPBuilder"  # restored
  assert fa.ok
  assert fb.ok
  sa, sb = fa.status, fb.status
  assert sa["passes"] == sb["passes"] == sa["iterations"] == 2
  assert sb["iterations"] == 2
  for st in (sa, sb):
    assert 0 < st["build_ms"] < st["compile_ms"] < st["cvi_total_ms"]
    assert 0 < st["solve_ms"] < st["cvi_total_ms"]
  assert sa["objective"] == pytest.approx(sb["objective"], rel=1e-7)
  # The timed pinned fit is the pinned solver's own.
  knots = b.knots_for(prep)
  sl = sorted(b.slices(prep, knots), key=lambda s: s.T)
  with pytest.MonkeyPatch.context() as mp:
    from experiments.benchmark.cvi_fast import Builder

    mp.setattr(cvi.solver, "CVIQPBuilder", Builder)
    r = cvi.solver.CVISolver().calibrate(sl, b.config(knots))
  assert r.objective_value == sb["objective"]
  # The same fit to the solver's tolerance: implied volatilities on the
  # training quotes.
  t = _train(prep)
  for T, (_, g) in zip(fa.pillars, t.groupby("e")):
    k = g.k.to_numpy()
    np.testing.assert_allclose(fa.iv(T, k), fb.iv(T, k), atol=1e-6)


def test_cvi_bern_certifies_cvi_program_with_smileforge_rows():
  import cvxpy as cp
  from cvi.types import CVIConfig

  from experiments.benchmark.cvi_bern import (
    LINEAR,
    Basis,
    CVIBern,
    Program,
    _builder,
    dyadic,
  )
  from smileforge import Clamped, certify

  mk = build_market(market("skew", "outliers", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  m = CVIBern()
  raw = m.knots_for(prep)
  knots = dyadic(raw)
  assert 0.0 in knots
  assert np.array_equal(knots * 64, np.round(knots * 64))
  assert np.abs(knots - raw).max() <= 1 / 128
  # The compiled program, solved directly, is CVI's program (with C1 only
  # among its constraints) as cvxpy solves it.
  sl = m.slices(prep, raw)
  sig = np.array([s.sigma_star for s in sl])
  b = _builder(Basis(Clamped(knots)), sl, CVIConfig(knots=knots))
  status, theta = Program(b, sig).solve()
  assert status == "Solved"
  b.problem.solve(solver=cp.CLARABEL)
  w = np.array([b.w[T].value for T in b.expiries])
  np.testing.assert_allclose(theta * sig[:, None] ** 2, w, atol=1e-9)

  f = m.fit(prep)
  assert f.ok
  st = f.status
  s, q = st["surface"], st["published"]
  assert s.family == Clamped(knots)
  # Two passes, the paper's: here the butterfly needs one repair.
  assert st["passes"] == 2
  assert st["certified"] or st["repair_steps"] > 0
  assert all(st[c] > 0 for c in ("cvi_total_ms", "compile_ms", "solve_ms"))
  assert st["rows"].keys() == {
    "cal",
    "edge",
    "lee",
    "m",
    "pos",
    "q",
    "slope",
    "tail",
  }
  # The level is CVI's a = sigma* sqrt(T), held.
  p = np.array([x.T for x in sl])
  np.testing.assert_array_equal(np.array(s.parameters)[:, 0], sig * np.sqrt(p))
  assert set(s.times) <= set(q.times)
  assert len(q.times) - len(s.times) == 4 * (len(p) - 1 - st["refine_rejected"])
  assert certify(q.family, q.parameters)
  k = np.linspace(-0.3, 0.3, 7)
  np.testing.assert_array_equal(f.iv(p[2], k), s.iv(p[2], k))
  assert np.isfinite(f.iv(0.5 * (p[2] + p[3]), k)).all()
  # The first pass alone leaves the butterfly to one repair, levels held.
  g = CVIBern(max_iter=1).fit(prep)
  assert g.ok
  assert g.status["passes"] == 1
  assert set(LINEAR) == set(g.status["rows"])
  assert not g.status["certified"]
  assert g.status["check"] == "butterfly"
  assert g.status["repair_steps"] > 0
  assert (
    np.array(g.status["surface"].parameters)[:, 0].tobytes()
    == (sig * np.sqrt(p)).tobytes()
  )
  assert all(g.status[c] >= 0 for c in ("f_ms", "r_ms", "c_ms"))


def test_cvi_bern_repair_metric_is_the_cvi_objective_hessian():
  from experiments.benchmark.cvi_bern import Basis, CVIBern, dyadic
  from experiments.benchmark.cvi_layer import metric
  from smileforge import Clamped

  mk = build_market(market("skew", "outliers", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  m = CVIBern()
  raw = m.knots_for(prep)
  family = Clamped(dyadic(raw))
  sl = sorted(m.slices(prep, raw), key=lambda s: s.T)
  rng = np.random.default_rng(0)
  theta = 1 + 0.1 * rng.normal(size=(len(sl), family.size))
  M = m.metric(family, sl, theta)
  assert np.all(np.linalg.eigvalsh(M) > 0)
  assert (M[:, 0] == np.eye(1 + family.size)[0]).all()
  # The Hessian block is cvi_layer's, ridges aside.
  basis = Basis(family)
  w = {s.T: t * s.sigma_star**2 for s, t in zip(sl, theta)}
  L = metric(basis, sl, w, m.lambda_reg)[:, 1:, 1:]
  H, G = M[:, 1:, 1:], L
  for j in range(len(sl)):
    eye = np.eye(family.size)
    h = H[j] - (H[j] - G[j]).trace() / family.size * eye
    np.testing.assert_allclose(
      h, G[j], rtol=1e-9, atol=1e-9 * np.abs(G[j]).max()
    )
  # And it is the second derivative of CVI's objective in theta (the
  # roughness by its quadratic counterpart), along random directions.
  for j, s in enumerate(sl):
    vs = s.sigma_star**2
    B2 = basis.design_matrix(basis.knots, deriv=2)
    D = np.diff(B2, axis=0) / vs

    def f(t, s=s, vs=vs, D=D):
      x = vs * t
      both = s.has_bid & s.has_ask
      p = 1 / np.maximum(s.v_ask[both] - s.v_bid[both], 1e-10) ** 2
      r = basis.design_matrix(s.z[both]) @ x - s.v_mid[both]
      out, q = p @ r**2 / both.sum(), p.sum()
      for only, v, vega, sign in (
        (s.has_ask & ~s.has_bid, s.v_ask, s.vega_ask, 1),
        (s.has_bid & ~s.has_ask, s.v_bid, s.vega_bid, -1),
      ):
        if only.any():
          e = np.maximum(
            sign * (basis.design_matrix(s.z[only]) @ x - v[only]), 0
          )
          wt = q * vega[only] / (vega[only].sum() + 1e-20)
          out += wt @ e**2 / only.sum()
      return out + m.lambda_reg * np.sum((D @ x) ** 2)

    for d in rng.normal(size=(3, family.size)):
      eps = 1e-4
      fd = (
        f(theta[j] + eps * d) - 2 * f(theta[j]) + f(theta[j] - eps * d)
      ) / eps**2
      assert d @ G[j] @ d == pytest.approx(fd, rel=1e-4)


def test_wing_lemma_matches_the_density_on_the_wing():
  from experiments.benchmark.diagnose import wing, wing_fail

  rng = np.random.default_rng(0)
  seen = set()
  for _ in range(300):
    a, v = rng.uniform(0.05, 1.5), rng.uniform(0.05, 3.0)
    ze = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 8.0)
    m = rng.uniform(0.0, 2.0 / a)
    ok, s, g0, g = wing(a, ze, v, m)
    # Durrleman's g in k along the wing, w = a^2 (v + m u), u = |z - ze|.
    u = np.r_[0.0, np.geomspace(1e-6, 1e6, 40001)]
    k = a * (ze + np.sign(ze) * u)
    w, wp = a * a * (v + m * u), np.sign(ze) * a * m
    ref = (1 - k * wp / (2 * w)) ** 2 - wp**2 / 4 * (1 / w + 0.25)
    assert ref[0] == pytest.approx(g0, rel=1e-9, abs=1e-12)
    assert s == pytest.approx(a * m)
    low = min(ref.min(), (4 - (a * m) ** 2) / 16)  # and its limit
    assert g <= low + 1e-12
    assert low - g < 1e-6
    if abs(g) > 1e-9:
      assert ok == (g > 0)
      seen.add(ok)
    # The first failed condition: here only Q_0 or Q_1 can fail.
    fail = wing_fail(a, ze, v, m)
    assert fail == ("" if ok else "Q0" if g0 < 0 else "Q1")
  assert seen == {True, False}
  assert wing_fail(1.0, 2.0, 0.5, -1e-12) == "slope"
  assert wing_fail(1.0, 2.0, 0.5, 2.0) == "lee"


def test_cvi_diagnosis_on_one_market(tmp_path):
  import copy
  import json

  from experiments.benchmark.diagnose import SOLVER_TOL, surface, table

  r = surface("syn/smooth/outliers/0")
  assert r["ok"]
  assert r["converged"]
  # Every convexity violation is at an expiry or at a midpoint.
  assert r["conv_n"] + r["conv_mid_n"] == r["convexity_n"]
  assert r["conv_n"] > 0
  assert r["conv_mid_n"] == r["cal_n"] == 0
  # The worst butterfly, per unit of strike spacing, is the audit's worst
  # negative mass (F = D = 1 here).
  runs = r["conv_runs"]
  assert 0 < len(runs) <= r["conv_n"]
  bf = max(q["bf"] / q["dK"] for q in runs)
  assert bf == pytest.approx(r["convexity_worst"], rel=1e-12)
  assert all(q["half"] > 0 and q["tick"] > 0 for q in runs)
  assert not r["cal_runs"]
  assert all(q["ok"] and q["fail"] == "" for q in r["wings"])
  # The certificate rejects these slices with a witness where floating
  # point confirms a negative density, as does the dense scan of that
  # slice; calendar order holds at CVI's own calendar strikes.
  cert, pts = r["cert"], r["points"]
  assert (cert["check"], cert["kind"]) == ("butterfly", "Violation")
  assert cert["size"] < -SOLVER_TOL
  assert pts["g_dense"][cert["slice"]] < 0
  assert len(pts["cal_points"]) == len(pts["g_points"]) - 1
  assert max(pts["cal_points"]) < 1e-12
  # Two made-up records that the audit does not flag: one rejected at the
  # solver's tolerance, one not.
  quiet = []
  for size in (1e-12, -1e-3):
    q = copy.deepcopy(r)
    q["flagged"] = False
    q["cert"]["size"] = size
    quiet.append(q)
  d = tmp_path / "cvi-diagnosis"
  d.mkdir()
  (d / "synthetic.json").write_text(json.dumps([r, *quiet]))
  (d / "old.json").write_text(json.dumps([dict(key="x", ok=True)]))
  t = table(tmp_path)
  assert list(t.columns) == ["synthetic"]  # the old format is skipped
  c = t["synthetic"]
  assert c.surfaces == 3
  assert c.flagged == 1
  assert c.conv_surfaces == 3
  assert c.conv_runs == 3 * len(runs)
  assert c.conv_bf_worst == max(q["bf"] for q in runs)
  assert c.slices == 3 * len(pts["g_points"])
  assert c.wings == 3 * len(r["wings"])
  assert c.wings_fail == 0
  assert c.cert_rejected == 3
  assert c.cert_rejected_not_flagged == 2
  assert c.cert_not_flagged_tolerance == 1
  assert c.cert_not_flagged_narrow_or_outside == 1


def test_timing_runs_once(tmp_path):
  from experiments.benchmark import timing
  from experiments.benchmark.stages import STAGES

  res = timing.main(tmp_path, reps=1, keys=[("syn/skew/sparse/0", "reps")])
  assert sorted(r["model"] for r in res["fits"]) == sorted(
    timing.ARMS.split(",")
  )
  assert all(r["ok"] for r in res["fits"])
  parts = [f"{s}_ms" for s in STAGES]
  for r in res["fits"]:
    if r["model"].startswith("CVI"):
      assert r["compile_ms"] > 0
      assert 0 < r["solve_ms"] < r["cvi_total_ms"] < r["ms"]
      assert r["passes"] >= 1
    if r["model"] in ("CVI", "SSVI"):
      assert "fit_ms" not in r
      continue
    assert all(r[c] >= 0 for c in parts)
    for c in ("fit_ms", "certify_ms", "insert_ms", "certify_inserted_ms"):
      assert r[c] > 0
    np.testing.assert_allclose(
      sum(r[c] for c in parts) + r["other_ms"], r["ms"]
    )
    assert r["gaps"] == r["expiries"] - 1
  (cert,) = res["certify"]
  # The published surface, with its inserted slices, is certified.
  assert cert["slices"] == cert["expiries"] + 4 * (cert["expiries"] - 1)
  assert (tmp_path / "timing.json").exists()


def test_stages_are_timed_and_scored_for_every_certified_arm():
  from experiments.benchmark.__main__ import load
  from experiments.benchmark.models import build_models
  from experiments.benchmark.run import run_snapshot
  from experiments.benchmark.stages import SCORED, STAGES

  mk = load("syn/skew/sparse/0")
  designs = splits.all_splits(mk.groups, mk.expiries)
  designs = [
    next(d for d in designs if d[0] == x)
    for x in ("strike_block", "wing", "expiry")
  ]
  arms = build_models("smileforge,CVI+layer,CVI-bern")
  t, f, s = run_snapshot(mk, arms, "syn", designs, do_audit=False)
  for arm in ("smileforge", "CVI+layer", "CVI-bern"):
    g = f[f.model == arm]
    assert g.ok.all()
    for _, r in g.iterrows():
      st = json.loads(r.status)
      assert set(st["stages"]) == set(STAGES)
      assert st["stages"]["fit"] > 0
      assert "trace" not in st
      for stage in SCORED:
        assert r[f"certifies_{stage}"] in (True, False)
      assert r.certifies_repair
      assert r.certifies_final
      assert r.certifies_insert == (st["failing"] == 0)
    x = s[s.model == arm]
    assert set(x.stage) == set(SCORED)
    # The final stage is the published surface: the targets themselves.
    final = x[x.stage == "final"].drop(columns="stage").reset_index(drop=True)
    pd.testing.assert_frame_equal(
      final, t[t.model == arm].reset_index(drop=True)
    )
    for stage in SCORED:
      y = x[x.stage == stage]
      assert len(y) == len(final)
      assert np.isfinite(y.pred_iv).mean() > 0.9
  # The certificate of the slices as fitted is the arm's own when it ran
  # one: CVI+layer's cvi_check, CVI-bern's certified.
  g = f[f.model == "CVI+layer"]
  check = g.status.map(lambda x: json.loads(x)["cvi_check"] == "")
  assert (g.certifies_fit == check).all()
  g = f[f.model == "CVI-bern"]
  check = g.status.map(lambda x: json.loads(x)["certified"])
  assert (g.certifies_fit == check).all()


def test_draft_evaluates_as_the_surface():
  from experiments.benchmark.stages import Draft
  from smileforge import fit

  mk = build_market(market("smooth", "outliers", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  tr = {}
  t = prep.t[prep.train]
  q = fit(np.c_[t["T"], t.k, t.mid_iv, t.err], trace=tr).surface
  d = Draft(q.times, q.parameters, q.family)
  k = np.linspace(-0.5, 0.5, 11)
  for T in (q.times[0], 0.5 * (q.times[3] + q.times[4]), q.times[-1]):
    np.testing.assert_array_equal(d.iv(T, k), q.iv(T, k))
  T, P = tr["inserted"]
  assert len(T) == len(P) == len(q.times)


def test_report_tables(tmp_path):
  from experiments.benchmark import report, timing
  from experiments.benchmark.__main__ import load
  from experiments.benchmark.models import build_models
  from experiments.benchmark.run import run_many

  out = tmp_path / "synthetic-test"
  for _, n, err in run_many(
    load, ["syn/skew/sparse/0"], out, "smileforge,SSVI", workers=1
  ):
    assert n
    assert err is None
  models = build_models("smileforge,SSVI")
  timing.main(tmp_path, 2, keys=[("syn/skew/sparse/0", "reps")], models=models)
  report.main(tmp_path, ["synthetic"], tmp_path / "report")
  med = pd.read_csv(tmp_path / "report" / "timing.csv", index_col=[0, 1])
  assert list(med.index) == [("synthetic", "smileforge"), ("synthetic", "SSVI")]
  assert (med.total > 0).all()
  assert np.isnan(med.loc[("synthetic", "SSVI"), "fit"])
  tj = pd.DataFrame(json.loads((tmp_path / "timing.json").read_text())["fits"])
  sf = tj[tj.model == "smileforge"]
  for c in ("fit", "certify", "insert", "total"):
    col = "ms" if c == "total" else f"{c}_ms"
    np.testing.assert_allclose(
      med.loc[("synthetic", "smileforge"), c], sf[col].median()
    )
  sa = pd.read_csv(
    tmp_path / "report" / "synthetic_stage_accuracy.csv", index_col=[0, 1]
  )
  assert list(sa.index) == [
    ("smileforge", s) for s in ("fit", "repair", "insert", "final")
  ]
  st = pd.read_csv(tmp_path / "report" / "stage_time.csv")
  assert set(st.source) == {"run", "single core"}
  acc = pd.read_csv(tmp_path / "report" / "synthetic_accuracy.csv", index_col=0)
  assert list(acc.index) == ["smileforge", "SSVI"]
  # The final stage is the published surface.
  final = sa.xs("final", level="stage").loc["smileforge"]
  np.testing.assert_allclose(final["all"], acc.loc["smileforge", "all"])
  pair = pd.read_csv(tmp_path / "report" / "synthetic_paired.csv")
  t = pd.concat(pd.read_parquet(p) for p in out.glob("*.targets.parquet"))
  t = t[t.split != "full"]
  err = (1e4 * (t.pred_iv - t.true_iv)) ** 2
  r = np.sqrt(err.groupby(t.model).mean())
  np.testing.assert_allclose(acc.loc["SSVI", "all"], r["SSVI"], rtol=1e-12)
  # One market: its paired difference is the difference of the two RMSEs.
  row = pair[(pair.model == "SSVI") & (pair.stratum == "all")].iloc[0]
  np.testing.assert_allclose(row["diff"], r["SSVI"] - r["smileforge"])
  aud = pd.read_csv(tmp_path / "report" / "synthetic_audit.csv", index_col=0)
  assert aud.loc["smileforge", "failed"] == 0
  assert aud.loc["smileforge", "flagged"] == 0
  cert = pd.read_csv(
    tmp_path / "report" / "synthetic_certification.csv", index_col=0
  )
  f = pd.concat(pd.read_parquet(p) for p in out.glob("*.fits.parquet"))
  sf = f[f.model == "smileforge"]
  moved = sf.status.map(lambda s: json.loads(s)["repairs"] > 0).sum()
  assert cert.loc["smileforge", "fits"] == len(sf) == 13
  assert cert.loc["smileforge", "repaired"] == moved
  assert cert.loc["SSVI", "fit_ms"] == f[f.model == "SSVI"].fit_ms.median()
  assert np.isnan(cert.loc["SSVI", "repaired"])


def test_cvi_layer_certifies_cvi_and_refines():
  from experiments.benchmark.cvi_layer import CVILayer, CVIr64, dyadic
  from experiments.benchmark.models import build_models
  from smileforge import Clamped, Surface, certify

  assert [m.name for m in build_models("cvi-layer")] == ["CVI+layer", "CVI-r64"]
  z = np.array([-4.03740016, -0.3050794, 0.0, 0.26401468, 3.02805012])
  k = dyadic(z)
  np.testing.assert_array_equal(k, [-4.046875, -0.3125, 0, 0.265625, 3.03125])
  assert k[0] <= z[0]  # still spans the quotes
  assert k[-1] >= z[-1]
  mk = build_market(market("smooth", "outliers", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  layer, plain = CVILayer().fit(prep), CVIr64().fit(prep)
  assert layer.ok
  assert plain.ok
  st = layer.status
  knots = CVIr64().knots_for(prep)
  assert np.all(knots * 64 == np.round(knots * 64))
  # CVI as fitted fails the butterfly check; the repair makes it certify.
  assert st["cvi_check"] == "butterfly"
  assert st["repairs"] > 0
  s, q = st["surface"], st["published"]
  assert isinstance(s, Surface)
  assert s.family == Clamped(knots)
  assert certify(q.family, q.parameters)
  np.testing.assert_array_equal(s.times, layer.pillars)
  # Levels are data: a = sigma* sqrt T at every expiry.
  sig = pillar_sigma(prep, layer)
  a = np.array(s.parameters)[:, 0]
  assert a.tobytes() == (sig * np.sqrt(layer.pillars)).tobytes()
  # The pillars are CVI's on the same knots up to the repair's moves: the
  # B-splines sum to one, so f moves by at most the largest weight change.
  kk = np.linspace(-0.2, 0.2, 9)
  for j, T in enumerate(layer.pillars):
    v = layer.iv(T, kk) ** 2 - plain.iv(T, kk) ** 2
    assert np.abs(v).max() <= sig[j] ** 2 * st["moved"] * (1 + 1e-9) + 1e-14
  assert len(q.times) > len(s.times)  # inserted slices
  # One gap needs its repaired slices with one tail made linear in time
  # again (refine's per-side option): every gap keeps its slices.
  assert st["refine_rejected"] == 0
  assert st["refine_repaired"] == 1
  T = 0.5 * (s.times[2] + s.times[3])
  assert np.isfinite(layer.iv(T, kk)).all()
  a = audit.audit(layer, pillar_sigma(prep, layer))
  assert not a["any"]
  parts = ("fit", "repair", "certify", "insert", "certify_inserted")
  assert all(st["stages"][c] > 0 for c in parts)
  assert st["failing"] == st["rescued"] == 1
