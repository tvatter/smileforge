"""Benchmark harness tests. Skipped without the benchmark dependencies."""

import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("cvi", reason="benchmark group not installed")

from experiments.benchmark import audit, black, splits  # noqa: E402
from experiments.benchmark.models import (  # noqa: E402
  CVI,
  KNOT_SLACK,
  Fitted,
  Smileforge,
  _train,
  cvi_knots,
  dyadic,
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
  fine = Smileforge().fit(prep)
  s = fine.status["surface"]  # the fitted expiries, without the slices
  assert fine.status["refine_rejected"] == 0
  k = np.linspace(-0.4, 0.4, 41)
  for j in range(len(s.times)):  # pillars unchanged
    np.testing.assert_array_equal(s.iv(s.times[j], k), fine.iv(s.times[j], k))
  t = 0.5 * (s.times[3] + s.times[4])
  truth = tr.iv(t, k)

  def err(f):
    return np.sqrt(np.mean((f.iv(t, k) - truth) ** 2))

  assert err(fine) < 0.5 * err(s)


def test_cvi_knots_span_the_quotes_with_zero():
  rng = np.random.default_rng(0)
  z = np.r_[rng.normal(-1.0, 3.0, 300), 4.2]
  k = cvi_knots(z)
  assert len(k) == 15
  assert np.all(np.diff(k) > 0)
  assert 0.0 in k
  np.testing.assert_allclose([k[0], k[-1]], [z.min(), z.max()], rtol=1e-12)
  # Evenly spaced in asinh(z) on each side of 0.
  for u in (np.arcsinh(k[k <= 0]), np.arcsinh(k[k >= 0])):
    np.testing.assert_allclose(np.diff(u), np.diff(u)[0], rtol=1e-9)
  k = cvi_knots(np.array([0.5, 2.0, 3.0]))
  assert len(k) == 15
  assert k[0] == -1.0
  assert 0.0 in k
  # Rounded to 1/64: the end knots outward, the others to the nearest.
  z = np.array([-4.03740016, -0.3050794, 0.0, 0.26401468, 3.02805012])
  r = dyadic(z)
  np.testing.assert_array_equal(r, [-4.046875, -0.3125, 0, 0.265625, 3.03125])
  assert r[0] <= z[0]  # still spans the quotes
  assert r[-1] >= z[-1]


def test_cvi_follows_the_paper():
  mk = build_market(market("skew", seed=0, mu=0.5)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  m = CVI()
  knots = m.knots_for(prep)
  assert np.array_equal(knots * 64, np.round(knots * 64))
  sl = m.slices(prep, knots)
  z = np.concatenate([s.z for s in sl])
  # The end knots span the quotes, so that no quote is left out of the
  # penalties.
  assert knots[0] <= z.min() + KNOT_SLACK
  assert z.max() <= knots[-1] + KNOT_SLACK
  bids = [
    np.isfinite(g.iv_bid.to_numpy()) for _, g in _train(prep).groupby("e")
  ]
  assert all(np.array_equal(s.has_bid, b) for s, b in zip(sl, bids))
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

  from experiments.benchmark.cvi_fast import Builder

  mk = build_market(market("skew", seed=0, mu=0.5)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  m = CVI()
  fa = m.fit(prep)
  assert fa.ok
  st = fa.status
  assert st["passes"] == st["iterations"] == 2
  assert 0 < st["build_ms"] < st["compile_ms"] < st["cvi_total_ms"]
  assert 0 < st["solve_ms"] < st["cvi_total_ms"]
  # The pinned solver itself, through cvxpy, on the same problem: its
  # builder with C2 at the same points (Builder).
  knots = m.knots_for(prep)
  sl = sorted(m.slices(prep, knots), key=lambda s: s.T)
  with pytest.MonkeyPatch.context() as mp:
    mp.setattr(cvi.solver, "CVIQPBuilder", Builder)
    r = cvi.solver.CVISolver().calibrate(sl, m.config(knots))
  assert r.solver_status == "optimal"
  assert r.iterations == 2
  assert st["objective"] == pytest.approx(r.objective_value, rel=1e-7)
  # The same fit to the solver's tolerance: implied volatilities on the
  # training quotes.
  fb = m.fitted(knots, sl, r.weights, {})
  t = _train(prep)
  for T, (_, g) in zip(fa.pillars, t.groupby("e")):
    k = g.k.to_numpy()
    np.testing.assert_allclose(fa.iv(T, k), fb.iv(T, k), atol=1e-6)


def test_cvi_fine_is_cvi_with_more_points_and_passes():
  from experiments.benchmark.models import build_models

  (m,) = build_models("cvi-fine")
  assert m.name == "CVI-fine"
  assert "CVI-fine" not in [x.name for x in build_models()]
  mk = build_market(market("skew", "sparse", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  knots = m.knots_for(prep)
  assert np.array_equal(knots, CVI().knots_for(prep))
  cfg = m.config(knots)
  assert cfg.n_positivity_points == cfg.n_calendar_strikes == 50
  assert cfg.n_butterfly_points == 50
  assert cfg.max_iter == 5
  f = m.fit(prep)
  assert f.ok
  assert 2 <= f.status["passes"] <= 5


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


def test_butterflies_against_every_triple_of_strikes():
  from itertools import combinations, pairwise

  from experiments.benchmark.diagnose import butterflies, worst_ratio

  rng = np.random.default_rng(0)
  k = np.linspace(-0.4, 0.4, 25)
  x = np.exp(k)
  smooth = np.array([black.call(q, 0.04) for q in k])
  assert butterflies(k, smooth, x, x, 1e-10) == []
  for _ in range(5):
    y = smooth + 2e-3 * rng.random(25)  # calls that are not convex
    half, tick = 1e-3 * (1 + rng.random(25)), 1e-3 * (1 + rng.random(25))
    best = ratio = 0.0
    for l, q, r in combinations(range(25), 3):
      lam = (x[r] - x[q]) / (x[r] - x[l])
      gap = y[q] - lam * y[l] - (1 - lam) * y[r]
      cost = lam * half[l] + half[q] + (1 - lam) * half[r]
      best, ratio = max(best, gap), max(ratio, gap / cost)
    b = butterflies(k, y, half, tick, 1e-10)
    assert max(q["price"] for q in b) == pytest.approx(best, rel=1e-12)
    assert worst_ratio(x, y, half) == pytest.approx(ratio, rel=1e-12)
    # Each one is at its recorded strikes, which no other one straddles.
    ends = [(q["k"][0], q["k"][2]) for q in b]
    assert all(r <= l for (_, r), (l, _) in pairwise(ends))
    for q in b:
      l, m, r = np.searchsorted(k, q["k"])
      assert l < m < r
      lam = (x[r] - x[m]) / (x[r] - x[l])
      gap = y[m] - lam * y[l] - (1 - lam) * y[r]
      cost = lam * half[l] + half[m] + (1 - lam) * half[r]
      assert q["price"] == pytest.approx(gap, rel=1e-12)
      assert q["ticks"] == pytest.approx(gap / tick[m], rel=1e-12)
      assert q["over_cost"] == pytest.approx(gap / cost, rel=1e-12)


def test_cvi_diagnosis_on_one_market(tmp_path):
  import copy

  from experiments.benchmark.diagnose import SOLVER_TOL, surface, table

  r = surface("syn/smooth/outliers/0")
  assert r["ok"]
  assert r["converged"]
  assert r["flagged"]
  assert 0 < r["conv_n"] <= r["convexity_n"]
  assert r["cal_n"] == r["nonpositive"] == 0
  b = r["butterflies"]
  assert 0 < len(b) <= r["conv_n"]
  assert all(q["K"][0] < q["K"][1] < q["K"][2] for q in b)
  # The ratio to the cost is at least the largest butterfly's.
  assert max(q["over_cost"] for q in b) <= r["conv_over_cost"] < 1
  assert r["conv_over_cost_quoted"] <= r["conv_over_cost"]
  assert not r["inversions"]
  assert r["cal_over_cost"] == 0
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
  # Three made-up records that the audit does not flag: a rejection at the
  # solver's tolerance, one beyond it, and one whose witness is at the
  # tolerance but whose dense scan is not.
  quiet = []
  for size, low in ((-1e-12, 0.1), (-1e-3, 0.1), (-1e-12, -1e-3)):
    q = copy.deepcopy(r)
    q["flagged"], q["cert"]["size"] = False, size
    q["points"]["g_dense"] = [low] * len(pts["g_dense"])
    quiet.append(q)
  d = tmp_path / "cvi-diagnosis"
  d.mkdir()
  (d / "synthetic.json").write_text(json.dumps([r, *quiet]))
  (d / "old.json").write_text(json.dumps([dict(key="x", ok=True)]))
  t = table(tmp_path)
  assert list(t.columns) == ["synthetic"]  # the old format is skipped
  c = t["synthetic"]
  assert c.surfaces == 4
  assert c.flagged == 1
  assert c.conv_surfaces == 4
  assert c.conv_butterflies == 4 * len(b)
  top = max(b, key=lambda q: q["price"])
  assert c.conv_price_worst == c.conv_price_median_surface_worst == top["price"]
  assert [c.conv_K_low, c.conv_K_mid, c.conv_K_high] == top["K"]
  assert c.conv_over_cost_max == r["conv_over_cost"]
  assert c.conv_over_cost_quoted_max == r["conv_over_cost_quoted"]
  outside = sum(not q["quoted"] for q in b)
  assert c.conv_butterflies_beyond_quotes == 4 * outside
  assert c.slices == 4 * len(pts["g_points"])
  assert c.wings == 4 * len(r["wings"])
  assert c.wings_fail == c.cal_runs == c.nonpositive == 0
  assert c.wings_g0_min == min(q["g0"] for q in r["wings"])
  assert c.slices_g_points_neg == 0
  assert c.slices_g_dense_neg == 1 + len(pts["g_dense"])
  assert c.cert_rejected == 4
  assert c.cert_rejected_not_flagged == 3
  assert c.cert_not_flagged_tolerance == 1
  assert c.cert_not_flagged_missed == 2


def test_lscw_diagnosis_audits_the_raw_slices(tmp_path):
  from experiments.benchmark import audit
  from experiments.benchmark.__main__ import load
  from experiments.benchmark.diagnose import fitted, surface, table
  from experiments.benchmark.models import Smileforge
  from experiments.benchmark.prep import prepare
  from experiments.benchmark.run import pillar_sigma
  from experiments.benchmark.stages import Draft
  from smileforge import Surface

  # Sound slices, and slices whose variance turns negative far out in a
  # wing: a surface of its own row, flagged without an audit.
  keys = ("syn/smooth/base/0", "syn/event/outliers/2")
  good, bad = (surface(key, "LSCW-fit") for key in keys)
  mk = load(keys[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  f, fam, rows, points = fitted(prep, "LSCW-fit")
  # The rows of the fit before its repair, evaluated without a certificate.
  trace = Smileforge().fit(prep).status["trace"]
  np.testing.assert_array_equal(rows, trace["fitted"])
  raw = Draft(f.pillars, rows, fam)
  assert not isinstance(raw, Surface)
  T, k = f.pillars[2], np.linspace(-0.3, 0.3, 7)
  np.testing.assert_array_equal(f.iv(T, k), raw.iv(T, k))
  assert points is None
  a = audit.audit(f, pillar_sigma(prep, f))
  assert good["flagged"] == a["any"]
  assert good["convexity_n"] == a["convexity"]["count"]
  assert good["nonpositive"] == 0
  assert "g_points" not in good["points"]
  assert bad["flagged"]
  assert bad["nonpositive"] == 4
  assert "convexity_n" not in bad
  assert bad["cert"]["check"]
  d = tmp_path / "cvi-diagnosis"
  d.mkdir()
  (d / "synthetic-LSCW-fit.json").write_text(json.dumps([good, bad]))
  c = table(tmp_path)["synthetic-LSCW-fit"]
  assert c.surfaces == 2
  assert c.nonpositive == 1
  assert c.flagged == 1 + good["flagged"]
  assert "slices_g_points_neg" not in c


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
    if r["model"] == "CVI":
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
  arms = build_models("smileforge,CVI+ops")
  t, f, s = run_snapshot(mk, arms, "syn", designs, do_audit=False)
  for arm in ("smileforge", "CVI+ops"):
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
  # one: CVI+ops's cvi_check.
  g = f[f.model == "CVI+ops"]
  check = g.status.map(lambda x: json.loads(x)["cvi_check"] == "")
  assert (g.certifies_fit == check).all()


def test_stage_drafts_change_where_the_pipeline_changed_something():
  from experiments.benchmark.prep import from_iv
  from experiments.benchmark.stages import drafts
  from experiments.replay import bars, to_iv

  # The replay's bars: the repair moves every fitted slice, and the
  # inserted slices of gaps 1, 4, 6, 8 and 9 fail as built and are
  # repaired; no gap keeps the plain blend.
  f = Smileforge().fit(from_iv(*to_iv(bars()).T))
  st, tr = f.status, f.status["trace"]
  assert st["refine_rejected"] == 0
  d = drafts(f)
  assert {s: ok for s, (_, ok) in d.items()} == dict(
    fit=False, repair=True, insert=False, final=True
  )
  p, k = f.pillars, np.linspace(-1.5, 1.5, 61)

  def iv(stage, T):
    return d[stage][0].iv(T, k)

  moved = ~np.all(np.asarray(tr["fitted"]) == np.asarray(tr["repaired"]), 1)
  assert moved.all()
  for j, T in enumerate(p):
    # At the expiries: the slices as fitted, else the repaired ones.
    for stage in ("repair", "insert"):
      assert np.array_equal(iv(stage, T), iv("final", T))
    assert np.array_equal(iv("fit", T), iv("final", T)) == (not moved[j])
  failed = {1, 4, 6, 8, 9}
  for i in range(len(p) - 1):
    T = 0.5 * (p[i] + p[i + 1])
    # Between them: the plain blend before the insertion, the inserted
    # slices as built, then as repaired where their gap failed.
    assert not np.array_equal(iv("fit", T), iv("repair", T))
    assert not np.array_equal(iv("repair", T), iv("final", T))
    assert np.array_equal(iv("insert", T), iv("final", T)) == (i not in failed)


def test_draft_evaluates_as_the_surface():
  from experiments.benchmark.stages import Draft
  from smileforge import fit_lscw

  mk = build_market(market("smooth", "outliers", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  tr = {}
  t = prep.t[prep.train]
  q = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], trace=tr).surface
  d = Draft(q.times, q.parameters, q.family)
  k = np.linspace(-0.5, 0.5, 11)
  for T in (q.times[0], 0.5 * (q.times[3] + q.times[4]), q.times[-1]):
    np.testing.assert_array_equal(d.iv(T, k), q.iv(T, k))
  T, P = tr["inserted"]
  assert len(T) == len(P) == len(q.times)


def test_certification_fit_time_leaves_out_the_diagnostic():
  from experiments.benchmark import report

  st = [
    dict(cvi_check="", repairs=0, diagnostic_ms=5.0),
    dict(cvi_check="butterfly", repairs=2, diagnostic_ms=7.0),
    dict(cvi_check="", repairs=0),  # no diagnostic recorded
    dict(repairs=1),
  ]
  f = pd.DataFrame(
    dict(
      model=["CVI+ops"] * 3 + ["smileforge"],
      ok=True,
      fit_ms=[20.0, 30.0, 26.0, 40.0],
      status=[json.dumps(s) for s in st],
    )
  )
  cert = report.certification(f)
  assert cert.loc["CVI+ops", "fit_ms"] == 23.0  # median of 15, 23, 26
  assert cert.loc["smileforge", "fit_ms"] == 40.0
  assert cert.loc["CVI+ops", "certified_first"] == 2
  assert cert.loc["CVI+ops", "rejected_butterfly"] == 1


def test_stage_times_groups_are_medians_of_per_fit_sums():
  from experiments.benchmark import report
  from experiments.benchmark.stages import STAGES

  rng = np.random.default_rng(0)
  x = pd.DataFrame({f"{s}_ms": rng.exponential(size=7) for s in STAGES}).assign(
    model=["a"] * 4 + ["b"] * 3
  )
  x["ms"] = x.filter(like="_ms").sum(axis=1) + 1.0
  x["other_ms"] = 1.0
  out = report.stage_times(x, "model")
  for m, g in x.groupby("model"):
    for k, stages in report.GROUPS.items():
      want = g[[f"{s}_ms" for s in stages]].sum(axis=1).median()
      assert out.loc[m, k] == want
    # Not the sum of the medians, which the stage columns give.
    assert out.loc[m, "total"] == g.ms.median()
    assert out.loc[m, "repair"] == g.repair_ms.median()
  assert list(out.columns[-4:]) == ["checks", "other", "total", "fits"]


def test_timing_reduces_cvi_to_its_solver_per_fit(tmp_path):
  from experiments.benchmark import report

  # (total, CVI's fit, its solver) per fit; the medians of the three are
  # of different fits, so the reduction has to be per fit.
  cvi = [(100.0, 90.0, 10.0), (50.0, 20.0, 15.0), (70.0, 69.0, 2.0)]
  fits = [
    dict(input="syn/a", model="CVI+ops", ms=t, cvi_total_ms=c, solve_ms=s)
    for t, c, s in cvi
  ]
  fits += [dict(input="syn/a", model="smileforge", ms=t) for t in (5.0, 7.0)]
  path = tmp_path / "timing.json"
  path.write_text(json.dumps(dict(cpu={}, fits=fits)))
  tab = report.timing(path)[1].loc["synthetic"]
  assert tab.loc["CVI+ops", "total"] == 70
  assert tab.loc["CVI+ops", "total_solver"] == 20  # of 20, 45 and 3
  assert tab.loc["smileforge", "total"] == 6
  assert np.isnan(tab.loc["smileforge", "total_solver"])


def test_report_tables(tmp_path):
  from experiments.benchmark import report, timing
  from experiments.benchmark.__main__ import load
  from experiments.benchmark.models import build_models
  from experiments.benchmark.run import run_many

  out = tmp_path / "synthetic-test"
  for _, n, err in run_many(
    load, ["syn/skew/sparse/0"], out, "smileforge,CVI", workers=1
  ):
    assert n
    assert err is None
  models = build_models("smileforge,CVI")
  timing.main(tmp_path, 2, keys=[("syn/skew/sparse/0", "reps")], models=models)
  report.main(tmp_path, ["synthetic"], tmp_path / "report")
  med = pd.read_csv(tmp_path / "report" / "timing.csv", index_col=[0, 1])
  assert list(med.index) == [("synthetic", "smileforge"), ("synthetic", "CVI")]
  assert (med.total > 0).all()
  assert np.isnan(med.loc[("synthetic", "CVI"), "fit"])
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
  assert list(acc.index) == ["smileforge", "CVI"]
  # The final stage is the published surface.
  final = sa.xs("final", level="stage").loc["smileforge"]
  np.testing.assert_allclose(final["all"], acc.loc["smileforge", "all"])
  pair = pd.read_csv(tmp_path / "report" / "synthetic_paired.csv")
  t = pd.concat(pd.read_parquet(p) for p in out.glob("*.targets.parquet"))
  t = t[t.split != "full"]
  err = (1e4 * (t.pred_iv - t.true_iv)) ** 2
  r = np.sqrt(err.groupby(t.model).mean())
  np.testing.assert_allclose(acc.loc["CVI", "all"], r["CVI"], rtol=1e-12)
  # One market: its paired difference is the difference of the two RMSEs.
  row = pair[(pair.model == "CVI") & (pair.stratum == "all")].iloc[0]
  np.testing.assert_allclose(row["diff"], r["CVI"] - r["smileforge"])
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
  assert cert.loc["CVI", "fit_ms"] == f[f.model == "CVI"].fit_ms.median()
  assert np.isnan(cert.loc["CVI", "repaired"])


def test_library_cvi_is_the_benchmarks():
  # smileforge.fit_cvi, which shares no code with the pinned package's fit
  # in cvi_fast, against the arms CVI (as fitted) and CVI+ops.
  from experiments.benchmark.cvi_ops import CVIOps
  from smileforge import fit_cvi

  mk = build_market(market("smooth", "outliers", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  t = _train(prep)
  trace = {}
  r = fit_cvi(t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], trace=trace)
  plain, ops = CVI().fit(prep), CVIOps().fit(prep)
  st = ops.status
  assert r.surface.family == st["published"].family
  assert r.surface.times == st["published"].times
  assert r.repairs == st["repairs"] > 0
  assert r.refinement.rejected == ()
  assert trace["objective"] == pytest.approx(
    plain.status["objective"], rel=1e-6
  )
  a, weights = np.split(trace["fitted"], [1], axis=1)
  for j, (T, g) in enumerate(t.groupby("T")):
    k = g.k.to_numpy()
    f = r.surface.family.at(k / a[j])[0] @ weights[j]
    fitted = a[j] * np.sqrt(f / T)
    np.testing.assert_allclose(fitted, plain.iv(T, k), atol=2e-6)
    np.testing.assert_allclose(r.fitted.iv(T, k), ops.iv(T, k), atol=2e-6)
    between = 1.1 * T
    if between < plain.pillars[-1]:
      v = r.surface.iv(between, k)
      np.testing.assert_allclose(v, ops.iv(between, k), atol=5e-6)


def test_cvi_ops_certifies_cvi_and_refines():
  from experiments.benchmark.cvi_ops import CVIOps
  from experiments.benchmark.models import build_models
  from smileforge import Clamped, Surface, certify

  assert [m.name for m in build_models("cvi-ops")] == ["CVI+ops"]
  mk = build_market(market("smooth", "outliers", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  ops, plain = CVIOps().fit(prep), CVI().fit(prep)
  assert ops.ok
  assert plain.ok
  st = ops.status
  knots = CVI().knots_for(prep)
  assert np.all(knots * 64 == np.round(knots * 64))
  # CVI as fitted fails the butterfly check; the repair makes it certify.
  assert st["cvi_check"] == "butterfly"
  assert st["repairs"] > 0
  s, q = st["surface"], st["published"]
  assert isinstance(s, Surface)
  assert s.family == Clamped(knots)
  assert certify(q.family, q.parameters)
  np.testing.assert_array_equal(s.times, ops.pillars)
  # Levels are data: a = sigma* sqrt T at every expiry.
  sig = pillar_sigma(prep, ops)
  a = np.array(s.parameters)[:, 0]
  assert a.tobytes() == (sig * np.sqrt(ops.pillars)).tobytes()
  # The pillars are CVI's on the same knots up to the repair's moves: the
  # B-splines sum to one, so f moves by at most the largest weight change.
  kk = np.linspace(-0.2, 0.2, 9)
  for j, T in enumerate(ops.pillars):
    v = ops.iv(T, kk) ** 2 - plain.iv(T, kk) ** 2
    assert np.abs(v).max() <= sig[j] ** 2 * st["moved"] * (1 + 1e-9) + 1e-14
  assert len(q.times) > len(s.times)  # inserted slices
  # One gap needs its repaired slices with one tail made linear in time
  # again (refine's per-side option): every gap keeps its slices.
  assert st["refine_rejected"] == 0
  assert st["refine_repaired"] == 1
  T = 0.5 * (s.times[2] + s.times[3])
  assert np.isfinite(ops.iv(T, kk)).all()
  a = audit.audit(ops, pillar_sigma(prep, ops))
  assert not a["any"]
  parts = ("fit", "repair", "certify", "insert", "certify_inserted")
  assert all(st["stages"][c] > 0 for c in parts)
  assert st["failing"] == st["rescued"] == 1
