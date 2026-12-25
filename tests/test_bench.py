"""Benchmark harness tests. Skipped without the benchmark dependencies."""

import json
from itertools import pairwise

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import audit, black, splits  # noqa: E402
from experiments.benchmark.models import (  # noqa: E402
  CVI,
  Fitted,
  Smileforge,
  build_models,
)
from experiments.benchmark.prep import build_market, prepare  # noqa: E402
from experiments.benchmark.run import pillar_sigma  # noqa: E402
from experiments.benchmark.stages import Draft  # noqa: E402
from experiments.benchmark.synthetic import Truth, market, ssvi_w  # noqa: E402
from smileforge import Rejected, Surface, fit_cvi, fit_lscw  # noqa: E402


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
  # The audit's grid must follow the pillars.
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


def test_insertion_is_certified_and_reduces_blend_bias():
  df, tr = market("smooth", seed=2)
  mk = build_market(df, truth=tr)
  g = mk.groups
  prep = prepare(mk, np.ones(len(g), bool))
  fine = Smileforge().fit(prep)
  s = fine.status["surface"]  # the fitted expiries, without the slices
  assert fine.status["insert_rejected"] == 0
  k = np.linspace(-0.4, 0.4, 41)
  for j in range(len(s.times)):  # pillars unchanged
    np.testing.assert_array_equal(s.iv(s.times[j], k), fine.iv(s.times[j], k))
  t = 0.5 * (s.times[3] + s.times[4])
  truth = tr.iv(t, k)

  def err(f):
    return np.sqrt(np.mean((f.iv(t, k) - truth) ** 2))

  assert err(fine) < 0.5 * err(s)


def test_cvi_is_the_library_fit_before_its_repair():
  mk = build_market(market("smooth", "outliers", seed=0)[0])
  train = np.ones(len(mk.groups), bool)
  train[np.flatnonzero(mk.groups.e == 0)[1:]] = False
  prep = prepare(mk, train)
  f = CVI().fit(prep)
  assert f.ok
  # Every expiry with a training quote is fitted, as in LSCW.
  np.testing.assert_array_equal(f.pillars, prep.T)
  np.testing.assert_array_equal(f.pillars, Smileforge().fit(prep).pillars)
  t = prep.t[train]
  quotes, trace = t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]], {}
  r = fit_cvi(quotes, trace=trace)
  assert r.repairs > 0
  kept = f.status["trace"]
  np.testing.assert_array_equal(kept["fitted"], trace["fitted"])
  assert "repaired" not in kept
  # The slices as fitted, and linear in the variance beyond the end knots.
  draft = Draft(trace["times"], trace["fitted"], trace["family"])
  last = trace["family"].knots[-1]
  for (a, *_), T in zip(trace["fitted"], f.pillars):
    k = a * np.linspace(-1, last, 9)
    np.testing.assert_allclose(f.iv(T, k), draft.iv(T, k), rtol=1e-14)
    assert np.abs(np.diff(f.iv(T, a * (last + k[-3:])) ** 2, 2)) < 1e-12
  # Its time is that of the program.
  st = f.status
  assert 0 < st["solve_ms"] < st["stages"]["fit"] == kept["fit_ms"]
  assert st["stages"]["certify_fitted"] == 0 < st["diagnostic_ms"]


def test_failed_cvi_program_is_a_failed_fit(monkeypatch):
  def fail(*args):
    raise Rejected("No solution", "solver")

  mk = build_market(market("skew", "sparse", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  monkeypatch.setattr("smileforge.cvi._Program.solve", fail)
  for m in build_models("CVI,CVI+ops"):
    f = m.fit(prep)
    assert not f.ok
    assert f.status["check"] == "solver"
    assert "fitted_check" not in f.status


def test_cvi_fine_is_cvi_with_more_strikes_and_passes():
  (m,) = build_models("cvi-fine")
  assert m.name == "CVI-fine"
  assert "CVI-fine" not in [x.name for x in build_models()]
  mk = build_market(market("skew", "sparse", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  t, trace = prep.t, {}
  quotes = t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]]
  fit_cvi(quotes, strikes=50, passes=5, trace=trace)
  rows = m.fit(prep).status["trace"]["fitted"]
  np.testing.assert_array_equal(rows, trace["fitted"])


def test_cvi_ops_publishes_the_library_surface():
  assert [m.name for m in build_models("cvi-ops")] == ["CVI+ops"]
  mk = build_market(market("smooth", "outliers", seed=0)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  (m,) = build_models("CVI+ops")
  ops, plain = m.fit(prep), CVI().fit(prep)
  assert ops.ok
  assert plain.ok
  st = ops.status
  s, q = st["surface"], st["published"]
  assert isinstance(q, Surface)
  t = prep.t[["T", "k", "mid_iv", "iv_bid", "iv_ask"]]
  assert q == fit_cvi(t).surface
  # CVI as fitted fails the butterfly check; the repair makes it certify.
  assert st["fitted_check"] == "butterfly"
  assert st["repairs"] > 0
  # The same program as CVI's; the repair moves its slices a little.
  np.testing.assert_array_equal(
    st["trace"]["fitted"], plain.status["trace"]["fitted"]
  )
  k = np.linspace(-0.2, 0.2, 9)
  for T in ops.pillars:
    assert 0 < np.abs(ops.iv(T, k) - plain.iv(T, k)).max() < 5e-3
  assert len(q.times) > len(s.times)  # inserted slices
  # One gap needs its repaired slices with one tail made linear in time
  # again (insert's per-side option): every gap keeps its slices.
  assert st["insert_rejected"] == 0
  assert st["insert_repaired"] == 1
  assert not audit.audit(ops, pillar_sigma(prep, ops))["any"]
  assert all(ms > 0 for ms in st["stages"].values())
  assert "diagnostic_ms" not in st
  assert st["failing"] == st["rescued"] == 1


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
  from itertools import combinations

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
  from experiments.benchmark.__main__ import load
  from experiments.benchmark.diagnose import fitted, surface, table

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
      assert 0 < r["solve_ms"] < r["fit_ms"]
    np.testing.assert_allclose(
      sum(r[c] for c in parts) + r["other_ms"], r["ms"]
    )
    assert r["other_ms"] >= 0
    if r["model"] == "CVI":  # as fitted
      assert r["fit_ms"] > sum(r[c] for c in parts[1:]) == 0
      continue
    assert all(r[c] >= 0 for c in parts)
    for c in ("fit_ms", "certify_fitted_ms", "insert_ms"):
      assert r[c] > 0
    assert r["gaps"] == r["expiries"] - 1
  (cert,) = res["certify"]
  # The published surface, with its inserted slices, is certified.
  assert cert["slices"] == cert["expiries"] + 4 * (cert["expiries"] - 1)
  assert (tmp_path / "timing.json").exists()


def test_stages_are_timed_and_scored_for_every_certified_arm():
  from experiments.benchmark.__main__ import load
  from experiments.benchmark.run import run_snapshot
  from experiments.benchmark.stages import SCORED, STAGES

  mk = load("syn/smooth/outliers/0")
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
      for stage in set(SCORED) - {"linear"}:
        assert r[f"certifies_{stage}"] in (True, False)
      assert r.certifies_linear is None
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
  # Slices that certify as fitted are published as they are.
  st = f.status.map(json.loads)
  first = st.map(lambda x: x["fitted_check"] == "")
  assert 0 < first.sum() < len(f)
  assert (f.certifies_fit == first).all()
  assert (st.map(lambda x: x["repairs"] == 0) == first).all()
  for x in st[first]:
    assert x["stages"]["repair"] == x["stages"]["certify_repaired"] == 0


def test_stage_drafts_change_where_the_pipeline_changed_something():
  from experiments.benchmark.prep import from_iv
  from experiments.benchmark.stages import drafts
  from experiments.replay import bars, to_iv

  # The replay's bars: the repair moves every fitted slice, and the
  # inserted slices of gaps 1, 4, 6, 8 and 9 fail as built and are
  # repaired; no gap keeps the plain blend.
  f = Smileforge().fit(from_iv(*to_iv(bars()).T))
  st, tr = f.status, f.status["trace"]
  assert st["insert_rejected"] == 0
  d = drafts(f)
  assert {s: ok for s, (_, ok) in d.items()} == dict(
    fit=False, repair=True, linear=None, insert=False, final=True
  )
  p, k = f.pillars, np.linspace(-1.5, 1.5, 61)

  def iv(stage, T):
    return d[stage][0].iv(T, k)

  moved = ~np.all(np.asarray(tr["fitted"]) == np.asarray(tr["repaired"]), 1)
  assert moved.all()
  for j, T in enumerate(p):
    # At the expiries: the slices as fitted, else the repaired ones.
    for stage in ("repair", "linear", "insert"):
      assert np.array_equal(iv(stage, T), iv("final", T))
    assert np.array_equal(iv("fit", T), iv("final", T)) == (not moved[j])
  failed = {1, 4, 6, 8, 9}
  for i in range(len(p) - 1):
    # The baseline: total variance linear in time between the two slices.
    for u in (0.25, 0.5):
      T = p[i] + u * (p[i + 1] - p[i])
      w = [p[j] * iv("final", p[j]) ** 2 for j in (i, i + 1)]
      np.testing.assert_allclose(
        T * iv("linear", T) ** 2, (1 - u) * w[0] + u * w[1], rtol=1e-12
      )
    # Between them: the plain blend before the insertion, the inserted
    # slices as built, then as repaired where their gap failed.
    assert not np.array_equal(iv("fit", T), iv("repair", T))
    assert not np.array_equal(iv("repair", T), iv("final", T))
    assert np.array_equal(iv("insert", T), iv("final", T)) == (i not in failed)


def test_draft_evaluates_as_the_surface():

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
    dict(fitted_check="", repairs=0, diagnostic_ms=5.0),
    dict(fitted_check="butterfly", repairs=2, diagnostic_ms=7.0),
    dict(fitted_check="", repairs=0),  # no diagnostic recorded
    dict(fitted_check="wing", repairs=1),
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
  assert cert.loc["smileforge", "certified_first"] == 0
  assert cert.loc["CVI+ops", "rejected_butterfly"] == 1


def test_stage_times_groups_are_medians_of_per_fit_sums():
  from experiments.benchmark import report
  from experiments.benchmark.stages import STAGES

  rng = np.random.default_rng(0)
  x = pd.DataFrame({f"{s}_ms": rng.exponential(size=7) for s in STAGES}).assign(
    model=["a"] * 4 + ["b"] * 3
  )
  # Two fits certify as fitted, and no gap of b fails.
  x.loc[[0, 5], ["repair_ms", "certify_repaired_ms"]] = 0.0
  x.loc[x.model == "b", "gap_repair_ms"] = 0.0
  x["ms"] = x.filter(like="_ms").sum(axis=1) + 1.0
  x["other_ms"] = 1.0
  out = report.stage_times(x, "model")
  for m, g in x.groupby("model"):
    for k, stages in report.GROUPS.items():
      want = g[[f"{s}_ms" for s in stages]].sum(axis=1).median()
      assert out.loc[m, k] == want
    # Not the sum of the medians, which the stage columns give.
    assert out.loc[m, "total"] == g.ms.median()
    # A stage is timed over the fits that reach it.
    assert out.loc[m, "repair"] == g.repair_ms[g.repair_ms > 0].median()
  assert out.loc["b", "gap_repair"] == 0
  assert list(out.columns[-4:]) == ["checks", "other", "total", "fits"]


def test_timing_reduces_cvi_to_its_solver_per_fit(tmp_path):
  from experiments.benchmark import report

  def row(model, ms, fit_ms, **more):
    other = ms - fit_ms
    more.update(ms=ms, fit_ms=fit_ms, other_ms=other)
    return dict(input="syn/a", model=model, **more)

  # (total, CVI's fit, its solver) per fit; the medians of the three are
  # of different fits, so the reduction has to be per fit.
  cvi = [(100.0, 90.0, 10.0), (50.0, 20.0, 15.0), (70.0, 69.0, 2.0)]
  fits = [row("CVI+ops", t, c, solve_ms=s) for t, c, s in cvi]
  fits += [row("smileforge", t, 1.0) for t in (5.0, 7.0)]
  path = tmp_path / "timing.json"
  path.write_text(json.dumps(dict(cpu={}, fits=fits)))
  tab = report.timing(path)[1].loc["synthetic"]
  assert tab.loc["CVI+ops", "total"] == 70
  assert tab.loc["CVI+ops", "cvi_solve"] == 10
  assert tab.loc["CVI+ops", "total_solver"] == 20  # of 20, 45 and 3
  assert tab.loc["smileforge", "total"] == 6
  assert np.isnan(tab.loc["smileforge", "total_solver"])


def test_report_tables(tmp_path):
  from experiments.benchmark import report, timing
  from experiments.benchmark.__main__ import load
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
  cvi = med.loc[("synthetic", "CVI")]
  assert 0 < cvi.cvi_solve < cvi.fit < cvi.total
  assert cvi.checks == cvi.repairs == cvi["insert"] == 0
  tj = pd.DataFrame(json.loads((tmp_path / "timing.json").read_text())["fits"])
  sf = tj[tj.model == "smileforge"]
  for c in ("fit", "certify_fitted", "insert", "total"):
    col = "ms" if c == "total" else f"{c}_ms"
    np.testing.assert_allclose(
      med.loc[("synthetic", "smileforge"), c], sf[col].median()
    )
  sa = pd.read_csv(
    tmp_path / "report" / "synthetic_stage_accuracy.csv", index_col=[0, 1]
  )
  assert list(sa.index) == [
    ("smileforge", s) for s in ("fit", "repair", "linear", "insert", "final")
  ]
  # Nothing certifies the baseline; the published surface always is.
  assert list(sa.certified.isna()) == [s == "linear" for _, s in sa.index]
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
  cvi = f[f.model == "CVI"]
  rest = cvi.status.map(lambda s: json.loads(s)["diagnostic_ms"])
  assert cert.loc["CVI", "fit_ms"] == (cvi.fit_ms - rest).median()
  assert np.isnan(cert.loc["CVI", "repaired"])


def close_market(day, expiries):
  """A Market at New York's close with the expiries, as UTC times."""
  from experiments.benchmark.prep import Market

  t = pd.DataFrame(dict(expiry_utc=pd.to_datetime(expiries, utc=True)))
  snap = pd.DatetimeIndex([day])[0]
  t["T"] = (t.expiry_utc - snap).dt.total_seconds() / (365 * 86400)
  return Market("test", "SPX", snap, False, t, pd.DataFrame())


def test_trading_time_counts_sessions_and_nights():
  from experiments.benchmark.prep import trading_time

  # Easter 2024: Friday, March 29 is closed, so Monday is the next day. It
  # opens at 13:30 UTC, and a morning settlement has its night only.
  mk = close_market(
    "2024-03-28T20:00Z",
    ["2024-04-01T13:30Z", "2024-04-01T20:00Z", "2024-04-05T20:00Z"],
  )
  np.testing.assert_allclose(252 * trading_time(mk), [0.6, 1, 5], rtol=1e-14)
  # January 9, 2025 was closed, which nobody knew before December 30.
  for day, n in (("2024-12-30", 8), ("2024-12-31", 6)):
    mk = close_market(f"{day}T21:00Z", ["2025-01-10T21:00Z"])
    np.testing.assert_allclose(252 * trading_time(mk), [n], rtol=1e-14)
  with pytest.raises(ValueError, match="close"):
    trading_time(close_market("2024-03-28T12:00Z", ["2024-04-05T20:00Z"]))


def test_weekends_run_slower_on_the_clock_of_the_coins():
  from experiments.benchmark.prep import WEEKEND, weekend_time, weekends

  # From Friday noon: to Saturday 08:00, Sunday noon, Monday 08:00 and a week.
  mk = close_market(
    "2024-03-29T12:00Z",
    [
      "2024-03-30T08:00Z",
      "2024-03-31T12:00Z",
      "2024-04-01T08:00Z",
      "2024-04-05T12:00Z",
    ],
  )
  c, week = WEEKEND, 5 + 2 * WEEKEND
  want = [0.5 + c / 3, 0.5 + 1.5 * c, 0.5 + 2 * c + 1 / 3, week]
  got = weekend_time(mk) * 365 * week / 7
  np.testing.assert_allclose(got, want, rtol=1e-11)  # days since 1970
  # Against the sum over the hours of four years.
  t = pd.date_range("2022-01-01", "2026-01-01", freq="h", tz="UTC")
  slow = np.r_[0, np.cumsum(t[:-1].day_of_week >= 5)] / 24
  got = weekends(t.to_series()).to_numpy()
  np.testing.assert_allclose(got - got[0], slow, atol=1e-9)


def test_exchange_holidays_match_the_published_list():
  from experiments.benchmark.prep import Holidays

  published = """
    2023-01-02 2023-01-16 2023-02-20 2023-04-07 2023-05-29 2023-06-19
    2023-07-04 2023-09-04 2023-11-23 2023-12-25 2024-01-01 2024-01-15
    2024-02-19 2024-03-29 2024-05-27 2024-06-19 2024-07-04 2024-09-02
    2024-11-28 2024-12-25 2025-01-01 2025-01-20 2025-02-17 2025-04-18
    2025-05-26 2025-06-19 2025-07-04 2025-09-01 2025-11-27 2025-12-25
  """
  days = Holidays().holidays("2023-01-01", "2025-12-31")
  assert [f"{d:%Y-%m-%d}" for d in days] == published.split()


def test_designs_between_expiries():
  # Maturities whose log sqrt(T) are 0, 0.1, ..., 1.2.
  T = np.exp(2 * np.arange(13) / 10 + 1e-9 * np.arange(13))
  monthly = np.isin(np.arange(13), [1, 5, 12])
  d = splits.between(T, monthly)
  want = {
    "one-out": ([0, 1, 3, 4, 6, 7, 9, 10, 12], [2, 5, 8, 11]),
    "monthlies": ([1, 5, 12], [2, 4, 7, 9, 11]),
    "thin-0.4": ([0, 4, 8, 12], [1, 3, 6, 9, 11]),
  }
  # Spaced by 0.8, only two expiries are left: no design.
  assert d.keys() == want.keys()
  for name, (kept, held) in want.items():
    np.testing.assert_array_equal(d[name][0], kept)
    np.testing.assert_array_equal(d[name][1], held)
  assert "monthlies" not in splits.between(T)


@pytest.fixture(scope="module")
def gaps():
  """Neighboring smiles of a certified fit, with the fitted surface."""
  from experiments.benchmark.rules import Smile

  mk = build_market(market("skew", "outliers", seed=0)[0])
  t = prepare(mk, np.ones(len(mk.groups), bool)).t.dropna()
  s = fit_lscw(np.c_[t["T"], t.k, t.mid_iv, t.err], slices=0).surface
  q = [Smile(s.family, row) for row in s.parameters]
  return s, list(pairwise(q))


def test_rules_at_the_money_and_at_the_expiries(gaps):
  from experiments.benchmark.rules import RULES

  s, pairs = gaps
  lo, hi = pairs[2]
  k = np.r_[0.0, np.linspace(-3, 2, 11) * hi.atm]
  for name, rule in RULES.items():
    for u in (0.0, 0.3, 1.0):
      level = (1 - u) * lo.atm**2 + u * hi.atm**2
      o = rule(lo, hi, u, level, k)
      # The at-the-money variance is the one asked for.
      np.testing.assert_allclose(o[0], black.call(0.0, level), rtol=1e-12)
      if u in (0, 1):
        end = black.otm(k, (hi if u else lo)(k)[0] ** 2)
        np.testing.assert_allclose(o, end, rtol=1e-9, err_msg=name)
  # The library's own interpolation, without inserted slices, is the blend.
  t0, t1 = s.times[2:4]
  o = RULES["blend"](lo, hi, 0.3, 0.7 * lo.atm**2 + 0.3 * hi.atm**2, k)
  np.testing.assert_allclose(o, s.otm(0.7 * t0 + 0.3 * t1, k), rtol=1e-11)


def test_flat_smiles_stay_flat_under_the_volatility_rules():
  from experiments.benchmark.rules import RULES, Smile
  from smileforge.family import Natural

  fam = Natural((-2.0, -1.0, 0.0, 1.0, 2.0))
  lo, hi = (Smile(fam, [a, *np.zeros(fam.size)]) for a in (0.1, 0.3))
  k = np.linspace(-1, 1, 21)
  for name in RULES.keys() - {"quantiles", "blend"}:
    o = RULES[name](lo, hi, 0.4, 0.04, k)
    np.testing.assert_allclose(o, black.otm(k, 0.04), rtol=1e-11, err_msg=name)


@pytest.mark.parametrize(
  ("name", "lam", "power"),
  [
    ("rays", 0, 1),
    ("rays-variance", 0, 2),
    ("rays-log", 0, 0),
    ("d1", -0.5, 1),
    ("d2", 0.5, 1),
  ],
)
def test_averages_at_a_coordinate_against_a_table(gaps, name, lam, power):
  """Read both smiles at common values x of k / V + lam V off a fine table,
  average them there, and find the rule's price at the average's strike."""
  from experiments.benchmark.rules import RULES

  g = np.log if power == 0 else (lambda v: v**power)
  inv = np.exp if power == 0 else (lambda x: x ** (1 / power))
  x = np.linspace(-3, 2, 21)
  for lo, hi in gaps[1][::2]:
    level = 0.6 * lo.atm**2 + 0.4 * hi.atm**2
    a = np.sqrt(level)
    k = a * np.sinh(np.linspace(-5, 5, 100_001))

    def at(smile, x, k=k):
      v = smile(k)[0]
      h = k / v + lam * v
      assert (np.diff(h) > 0).all()
      return g(np.interp(x, h, v))

    money = [at(q, lam * a) for q in (lo, hi)]
    s = (g(a) - money[0]) / (money[1] - money[0])
    v = inv((1 - s) * at(lo, x) + s * at(hi, x))
    strikes = v * (x - lam * v)
    o = RULES[name](lo, hi, 0.4, level, strikes)
    np.testing.assert_allclose(o, black.otm(strikes, v * v), rtol=1e-6)


def test_quantiles_against_the_least_average_of_calls(gaps):
  from experiments.benchmark.rules import RULES

  lo, hi = gaps[1][1]
  level = 0.6 * lo.atm**2 + 0.4 * hi.atm**2

  def call(smile, K):
    k = np.log(np.maximum(K, 1e-12))
    return black.call(k, smile(k)[0] ** 2)

  def least(s, K):
    K0 = np.linspace(1e-9, 1 - 1e-9, 5001) * K / (1 - s)
    for _ in range(3):  # a finer grid around the least point
      c = (1 - s) * call(lo, K0) + s * call(hi, (K - (1 - s) * K0) / s)
      i = int(np.argmin(c))
      ends = max(i - 1, 0), min(i + 1, len(K0) - 1)
      K0 = np.linspace(K0[ends[0]], K0[ends[1]], 2001)
    return c.min()

  a, b = 0.0, 1.0
  for _ in range(40):  # the weight that gives the at-the-money price
    s = (a + b) / 2
    a, b = (s, b) if least(s, 1.0) < black.call(0.0, level) else (a, s)
  k = np.linspace(-2, 2, 5) * np.sqrt(level)
  want = np.array([least(s, K) for K in np.exp(k)]) - np.maximum(
    -np.expm1(k), 0
  )
  o = RULES["quantiles"](lo, hi, 0.4, level, k)
  np.testing.assert_allclose(o, want, rtol=1e-7, atol=1e-11)


def test_density_on_rays_against_black_prices(gaps):
  from experiments.benchmark.rules import density, on_rays

  lo, hi = gaps[1][0]
  y = np.array([-1.7, -0.6, 0.2, 0.9])
  jet = [0.7 * a + 0.3 * b for a, b in zip(on_rays(lo, y), on_rays(hi, y))]
  g = density(*jet, y)
  # Butterflies of the averaged smile, from its strikes y V(y) nearby.
  h = 1e-3 * np.array([-1, 0, 1])[:, None]
  v = [0.7 * on_rays(lo, y + s)[0] + 0.3 * on_rays(hi, y + s)[0] for s in h]
  k = (y + h) * v
  c, K = black.call(k, np.square(v)), np.exp(k)
  left, right = (c[1] - c[0]) / (K[1] - K[0]), (c[2] - c[1]) / (K[2] - K[1])
  pdf = 2 * (right - left) / (K[2] - K[0])
  d2 = -y - jet[0] / 2
  want = pdf * K[1] * jet[0] * np.sqrt(2 * np.pi) * np.exp(d2**2 / 2)
  np.testing.assert_allclose(g, want, rtol=1e-3)


def test_conditions_and_violations(gaps):
  from experiments.benchmark.rules import Smile, conditions, violations

  for lo, hi in gaps[1]:
    c, v = conditions(lo, hi), violations(lo, hi)
    assert c["ok"]
    assert v["g"] > 0
    assert v["order"] > 0
  assert violations(hi, lo)["order"] < 0
  # A level so high that V^2 - k V V' passes the bound at the money.
  row = [lo.a, *lo.b]
  high = Smile(lo.family, [5.0, *row[1:]])
  c = conditions(high, high)
  assert c["near"] >= 25
  assert not c["ok"]
  # A concave shape at the money has a negative density, its averages too.
  dip = Smile(lo.family, [row[0], row[1], -1.0, *row[3:]])
  assert violations(dip, dip)["g"] < -0.1


def test_rule_intervals_resample_whole_weeks():
  from experiments.benchmark.report import block_ci
  from experiments.benchmark.rules_report import bootstrap

  rng = np.random.default_rng(1)
  weeks = np.repeat(np.arange(30), rng.integers(1, 6, 30))
  b = 1 + rng.random(len(weeks))
  a = b - 0.1 + 0.2 * rng.standard_normal(30)[weeks]
  r = bootstrap(a, b, weeks)
  mean, lo, hi = block_ci(a - b, weeks, n=10_000)
  assert r["diff"] == pytest.approx(mean, rel=1e-12)
  assert r["change"] == pytest.approx(a.mean() / b.mean() - 1, rel=1e-12)
  assert r["lo95"] == pytest.approx(lo, abs=0.03 * (hi - lo))
  assert r["hi95"] == pytest.approx(hi, abs=0.03 * (hi - lo))
  assert r["change_lo95"] < r["change"] < r["change_hi95"]


def test_levels_between_expiries():
  from experiments.benchmark.rules_run import level_between

  t = np.array([0.1, 0.25, 0.6])
  for p in (0.7, 1.0, 1.4):  # a power of time, exact for the second level
    w = 0.04 * t**p
    linear, power = level_between(w[0], w[2], t[[0, 2]], t[1])
    assert power == pytest.approx(w[1], rel=1e-14)
    assert np.sign(linear - w[1]) == np.sign(p - 1) or p == 1.0
    assert w[0] < power < w[2]
  for end in (0, 1):
    got = level_between(0.02, 0.05, (0.1, 0.6), (0.1, 0.6)[end])
    np.testing.assert_allclose(got, (0.02, 0.05)[end], rtol=1e-14)


def test_exponents_of_the_skew():
  from experiments.benchmark.rules_report import MATURITY, exponents

  T = np.geomspace(0.01, 2, 24)
  rows = []
  for day, g in (("20260105", 1.2), ("20260106", 1.8)):
    v = 0.2 * np.sqrt(T)
    rows.append(dict(day=day, T=T, atm=v, slope=-0.3 * v ** (g - 1)))
  s = pd.concat(map(pd.DataFrame, rows)).assign(
    underlying="SPX", clock="trading", fit="lscw"
  )
  s["maturity"] = pd.cut(s["T"] * 365, MATURITY[0], labels=MATURITY[1])
  out = exponents(s).loc["SPX"]
  assert list(out.index) == MATURITY[1]
  np.testing.assert_allclose(out.g, 1.5)
  assert (out.below == 0.5).all()
  # A class where the slope changes its sign has no exponent on that day.
  s.loc[(s.day == "20260106") & (s["T"] > 1.9), "slope"] = 0.1
  out = exponents(s).loc["SPX"]
  assert out.days[">180d"] == 1
  assert out.g[">180d"] == pytest.approx(1.2)
  # Chains with at most three expiries in every class have none at all.
  assert exponents(s[::8]).index.names == ["underlying", "maturity"]
  assert not len(exponents(s[::8]))


def test_skew_between_two_expiries():
  from experiments.benchmark.rules_report import MATURITY, chords, skews

  # The chords, exact where b = V V'(0) is affine in V^2 or in V.
  a, a0, a1 = 0.2, 0.15, 0.3
  for r, b in (("strike", lambda v: 1 + 3 * v**2), ("rays", lambda v: 1 - v)):
    assert chords(a, a0, a1, b(a0), b(a1))[r] == pytest.approx(b(a) / a)

  # b = c V^g: the smooth curve is the power itself, and the error is that of
  # the chord.
  g, T = 1.8, np.geomspace(0.02, 2, 9)
  v = 0.2 * np.sqrt(T)
  day = dict(snapshot="A", clock="trading", fit="lscw")
  s = pd.DataFrame(dict(day, T=T, atm=v, slope=-0.3 * v ** (g - 1)))
  x = pd.DataFrame(
    dict(day, design="thin", e=[3, 5], T=T[[3, 5]], T0=T[[2, 4]], T1=T[[4, 6]])
  ).assign(rule="rays", maturity=MATURITY[1][2])
  out = skews(x, s).iloc[0]
  l = np.log(T[4] / T[2]) / 2
  for r, q in (("rays", 1), ("strike", 2)):
    u = (np.exp(q * l / 2) - 1) / (np.exp(q * l) - 1)
    e = (1 - u + u * np.exp(g * l)) / np.exp(g * l / 2) - 1
    assert out[r] == pytest.approx(100 * e)
    assert out[f"{r}_curve"] == pytest.approx(100 * e)
    assert out[f"{r}_size"] == pytest.approx(100 * abs(e))
  assert out.rays > 0 > out.strike
  assert out.expiries == 2


def main_rows(x, design):
  """The rows of a design scored beyond two weeks, with LSCW."""
  return x[(x.fit == "lscw") & (x.design == design) & x.beyond]


def test_rules_run_and_report(tmp_path):
  from experiments.benchmark import rules_report
  from experiments.benchmark.__main__ import load
  from experiments.benchmark.rules_run import run

  keys = ["syn/skew/base/0", "syn/smooth/base/1"]
  run(load, keys, tmp_path / "rules-synthetic", workers=1)
  with pytest.raises(FileExistsError):  # results are never overwritten
    run(load, keys, tmp_path / "rules-synthetic", workers=1)
  x, g, f, s = rules_report.load(tmp_path, "synthetic")
  assert f.ok.all()
  # The design that hides nothing gives every smile at the money, once a fit.
  assert len(s) == f.kept[f.design == "all"].sum()
  assert not s.duplicated(["snapshot", "fit", "e"]).any()
  assert set(f.design) == {"all", "one-out", "thin-0.4", "thin-0.8"}
  assert len(g) == (f.kept - 1).sum()
  assert set(x.rule) == set(rules_report.ORDER)
  # The same quotes for every rule.
  n = x.groupby(["snapshot", "fit", "design", "e", "region", "rule"]).n.sum()
  assert (n.unstack("rule").nunique(axis=1) == 1).all()
  # Every date shares its own quotes: both markets are of one day.
  main = x[(x.fit == "lscw") & (x.design == "one-out")]
  one = main[main.rule == "rays"]
  tab = rules_report.table(main)
  assert tab.loc["one-out", "rays"] == pytest.approx(
    one.err.sum() / one.n.sum()
  )
  assert tab.loc["one-out", "days"] == 1
  rules_report.main(tmp_path, ["synthetic"])
  c = pd.read_csv(tmp_path / "rules-report" / "claims.csv")
  assert list(c.claim) == ["a", "b", "c"]  # (d) needs both clocks
  assert c.passed[2] == (
    g[g.fit == "lscw"].ok.all() and (g[g.fit == "lscw"].g > -1e-9).all()
  )
  # The second round: the usual rule has the linear level, rays the other.
  c = pd.read_csv(tmp_path / "rules-report" / "second.csv")
  assert list(c.claim) == ["2a", "2b", "2c", "2d"]
  thin = main_rows(x, "thin-0.8")
  for i, col in enumerate(("err", "power")):
    for rule, value in (("rays", "power"), ("strike", col)):
      r = thin[thin.rule == rule]
      assert c[rule][i] == pytest.approx(r[value].sum() / r.n.sum())
  # The level's error in volatility, half of that in total variance.
  level = pd.read_csv(tmp_path / "rules-report" / "level.csv")
  first = level[level.design == "thin-0.8"].iloc[-1]
  r = x[(x.fit == "lscw") & (x.design == "thin-0.8") & (x.rule == "rays")]
  r = r[r.maturity == first.maturity].drop_duplicates(["snapshot", "e"])
  for name, col in (("linear", "level"), ("power", "power_level")):
    ratio = np.sqrt(r[col] / r.own_level)
    want = 100 * np.log(ratio)
    assert first[f"{name}_mean"] == pytest.approx(want.mean())
    assert first[f"{name}_size"] == pytest.approx(want.abs().mean())
  assert (tmp_path / "rules-report" / "RULES.md").exists()
  assert not (tmp_path / "rules-report" / "claims_year.csv").exists()
  # A run over two calendar years is also judged year by year.
  two = tmp_path / "rules-two"
  two.mkdir()
  for name in ("errors", "gaps", "fits", "smiles"):
    d = pd.read_parquet(tmp_path / "rules-synthetic" / f"{name}.parquet")
    d.loc[d.snapshot == keys[0], "day"] = "20240105"
    d.to_parquet(two / f"{name}.parquet")
  rules_report.main(tmp_path, ["two"], tmp_path / "two-report")
  y = pd.read_csv(tmp_path / "two-report" / "claims_year.csv")
  assert list(y.claim) == ["a", "b", "c"] * 2
  assert y.year.nunique() == 2
  assert (y.days.dropna() == 1).all()
  both = pd.read_csv(tmp_path / "two-report" / "claims.csv")
  assert y.rays[y.claim == "b"].mean() == pytest.approx(both.rays[1])


def test_index_closes_before_2024(monkeypatch):
  from datetime import date

  from experiments.collect import theta_spx

  asked = []

  def read_csv(url, na_values):
    asked.append(url.split("?")[1])
    days = ["2023-07-03", "2023-07-04", "2023-12-29"]
    return pd.DataFrame(dict(day=days, SP500=[4455.59, np.nan, 4769.83]))

  def client(method, symbol, start_date, end_date):
    asked.append((method, symbol, start_date, end_date))
    at = pd.Timestamp("2024-01-02 17:15", tz="America/New_York")
    last = at.replace(hour=16, minute=3)
    return pd.DataFrame(dict(created=[at], last_trade=[last], close=[4742.83]))

  monkeypatch.setattr(theta_spx.pd, "read_csv", read_csv)
  got = theta_spx.index_closes(client, date(2023, 7, 3), date(2024, 1, 2))
  assert asked == [
    "id=SP500&cosd=2023-07-03&coed=2023-12-31",
    ("index_history_eod", "SPX", date(2024, 1, 1), date(2024, 1, 2)),
  ]
  assert {d: (t.hour, x) for d, (t, x) in got.items()} == {
    date(2023, 7, 3): (13, 4455.59),  # an early close; the 4th is a holiday
    date(2023, 12, 29): (16, 4769.83),
    date(2024, 1, 2): (16, 4742.83),
  }


def test_root_ends_the_cycles_of_newton():
  from experiments.benchmark.rules import root

  # Newton's steps for this function cycle between -1 and 1 from either end.
  def fun(x):
    y = np.sign(x) * np.sqrt(np.abs(x))
    return y, 0.5 / np.sqrt(np.maximum(np.abs(x), 1e-300))

  x = root(fun, np.array([1.0, -1.0, 0.3]), -7.0, 5.0)
  np.testing.assert_allclose(x, 0, atol=1e-12)


def test_rules_are_scored_on_both_clocks_for_spx():
  from experiments.benchmark.prep import trading_time
  from experiments.benchmark.rules_run import score

  df = usd_market(n=8).assign(underlying="SPX")
  for c in ("snapshot_utc", "quote_utc", "expiry_utc"):
    df[c] += pd.Timedelta(hours=6)  # to the close
  mk = build_market(df)
  e, _, f, _ = map(pd.DataFrame, score(mk, "SPX_test"))
  # A fit that the library rejects, as CVI's here, is a row with its reason.
  assert f[f.fit == "lscw"].ok.all()
  assert f.error[~f.ok].str.startswith("Violation: Butterfly").all()
  second = f[f.clock == "calendar"]
  assert list(zip(second.design, second.fit)) == [("one-out", "lscw")]
  # The clock moves the at-the-money level of a held-out expiry: linear in
  # its own time between the fitted ones or a power of it, for quotes of the
  # same variance.
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  kept, held = splits.between(prep.T)["one-out"]
  q = prep.t[prep.t.e.isin(kept)]
  for clock, time in (("trading", trading_time(mk)), ("calendar", prep.T)):
    r = np.sqrt(q["T"] / time[q.e])
    s = fit_lscw(np.c_[time[q.e], q.k, q.mid_iv * r, q.err * r]).fitted
    atm = [s.atm(i) for i in range(len(s.times))]
    x = e[(e.clock == clock) & (e.design == "one-out") & (e.fit == "lscw")]
    level = x.groupby("e")[["level", "power_level"]].first()
    assert list(level.index) == list(held)
    want = np.interp(time[held], s.times, atm)
    np.testing.assert_allclose(level["level"], want, rtol=1e-12)
    want = np.interp(np.log(time[held]), np.log(s.times), np.log(atm))
    np.testing.assert_allclose(np.log(level.power_level), want, atol=1e-12)


def test_products_on_flat_smiles():
  """Between flat smiles everything is known in closed form."""
  from experiments.benchmark import rules_money as money
  from experiments.benchmark.rules import Smile
  from smileforge.family import Natural

  fam = Natural((-2.0, -1.0, 0.0, 1.0, 2.0))
  lo, hi = (Smile(fam, [a, *np.zeros(fam.size)]) for a in (0.1, 0.2))
  times = np.array([0.5, 1.5])
  k = np.linspace(-0.3, 0.3, 7)
  for rule in ("strike", "rays", "d1"):
    price = money.surface(rule, lo, hi, times, "linear")
    local = money.local_variance(price, 0.9, k, 0.15, times)
    np.testing.assert_allclose(local, 0.03, rtol=1e-3)
    v = money.forward_start(price, (0.9, 1.5), (np.sqrt(0.022), 0.2))
    assert v == pytest.approx(np.sqrt(0.018), rel=1e-9)
  # With the other level the variance is a power of the time.
  price = money.surface("rays", lo, hi, times, "power")
  p = np.log(4) / np.log(3)
  local = money.local_variance(price, 0.9, k, 0.15, times)
  w = 0.01 * (0.9 / 0.5) ** p
  np.testing.assert_allclose(local, p * w / 0.9, rtol=1e-3)
  # A narrow call spread is a digital, and a dense strip the variance.
  k = np.linspace(-2, 2, 4001)
  o = black.otm(k, 0.04)
  assert money.strip(k, o) == pytest.approx(0.04, rel=1e-5)
  d2 = -(k[2100] + k[2099]) / 2 / 0.2 - 0.1
  assert money.digital(k, o, 2100) == pytest.approx(money.ndtr(d2), rel=1e-5)


def test_local_volatility_of_two_smiles(gaps):
  """Dupire's formula in terms of the total variance, and a chain that keeps
  every option price and the forward."""
  from experiments.benchmark import rules_money as money
  from experiments.benchmark.rules import digital

  _, pairs = gaps
  lo, hi = pairs[2]
  times, t = np.array([1.0, 2.0]), 1.4
  k = np.linspace(-2, 1.5, 8) * hi.atm
  price = money.surface("strike", lo, hi, times, "linear")
  (a, a1, a2), (b, b1, b2) = lo(k, True), hi(k, True)
  w = 0.6 * a**2 + 0.4 * b**2
  w1 = 2 * (0.6 * a * a1 + 0.4 * b * b1)
  w2 = 2 * (0.6 * (a1**2 + a * a2) + 0.4 * (b1**2 + b * b2))
  g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 1 / 4) + w2 / 2
  local = money.local_variance(price, t, k, hi.atm, times)
  np.testing.assert_allclose(local, (b**2 - a**2) / g, rtol=2e-3)

  k = hi.atm * np.linspace(-8, 6, 141)
  for rule in money.RULES_FORWARD:
    price = money.surface(rule, lo, hi, times, "power")
    law, P = money.transition(price, np.linspace(t, 2, 9), k)
    assert P.min() > -1e-14
    np.testing.assert_allclose(P.sum(1), 1, rtol=1e-12)
    np.testing.assert_allclose(P @ np.exp(k), np.exp(k), rtol=1e-12)
    end = (law @ P[1:-1])[60:100]  # the law of the later smile
    mid = (k[1:] + k[:-1]) / 2
    np.testing.assert_allclose(
      end, -np.diff(digital(hi, mid))[59:99], rtol=2e-2
    )


def test_products_at_a_hidden_expiry():
  """One market: every rule prices what the market does, next to its price."""
  from experiments.benchmark import rules_money as money
  from experiments.benchmark.__main__ import load

  key = "syn/skew/base/0"
  x = pd.DataFrame(money.money(load(key), key))
  assert np.isfinite(x.value.astype(float)).all()
  for product in ("digital", "variance"):
    y = x[(x["product"] == product) & (x.design == "one-out")]
    y = y.set_index(["e", "z", "rule", "level"])[["value", "half"]]
    y = y.unstack(["rule", "level"])
    value, half = y["value"], y["half"]["market"]
    error = value.sub(value["market"], axis=0).abs()
    assert (half > 0).all()
    assert (error["rays"].lt(half, axis=0)).all().all()
  # The summary keeps what the market has no price for, with the spread at the
  # money, and its distances are those above, over the days.
  tab = money.summary(x)
  assert set(tab.index.get_level_values("product")) == {
    *("digital", "variance", "forward", "local")
  }
  assert (tab.half > 0).all()
  far = value[value.index.get_level_values("e").isin(x[x["T"] > 14 / 365].e)]
  got = tab.loc[("one-out", "variance", 0), "error rays power"]
  want = (far["rays"]["power"] - far["market"]).abs().mean()
  assert got == pytest.approx(want)


def test_products_leave_out_what_the_evaluation_does(monkeypatch):
  """A day with two expiries at one time and a fit that the library rejects
  give no price, and a negative density gives none to its own rule."""
  from experiments.benchmark import rules_money as money
  from experiments.benchmark.__main__ import load

  key = "syn/skew/base/0"
  market = load(key)

  def fails(error):
    def f(*_):
      raise error

    return f

  with monkeypatch.context() as m:
    m.setattr(money, "forward_start", fails(FloatingPointError()))
    x = pd.DataFrame(money.money(market, key))
    assert (x.value.isna() == (x["product"] == "forward")).all()
  with monkeypatch.context() as m:
    m.setattr(money, "fit_lscw", fails(Rejected("refused")))
    assert money.money(market, key) == []
  time = next(iter(money.clocks(market).values())).copy()
  time[1] = time[0]
  monkeypatch.setattr(money, "clocks", lambda _: {"trading": time})
  assert money.money(market, key) == []
