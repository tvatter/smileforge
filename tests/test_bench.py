"""Benchmark tests. Skipped without the benchmark dependencies."""

from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from scipy.interpolate import BSpline  # noqa: E402

from experiments.benchmark import __main__ as cli  # noqa: E402
from experiments.benchmark import (  # noqa: E402
  audit,
  black,
  models,
  report,
  splits,
  stability,
  thin,
)
from experiments.benchmark.prep import (  # noqa: E402
  _fill,
  build_market,
  prepare,
  price_of,
)
from experiments.benchmark.run import (  # noqa: E402
  STEPS,
  predict,
  run_snapshot,
)
from experiments.benchmark.stages import STAGES, drafts  # noqa: E402
from experiments.benchmark.synthetic import market, ssvi_w  # noqa: E402
from experiments.note_figure import events  # noqa: E402
from smileforge import (  # noqa: E402
  Clamped,
  Natural,
  Rejected,
  Surface,
  exact,
)

FITS = {m.name: m for m in models.default()}


def everything(market):
  return prepare(market, np.ones(len(market.groups), bool))


def usd_market(D=0.99, F=102.0, S=100.0, seed=0, n=6):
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
  np.testing.assert_allclose(p.D, 0.99, atol=2e-3)
  np.testing.assert_allclose(p.F, Fj, rtol=1e-3)


def test_an_ask_that_no_option_is_worth_is_no_quote():
  df = usd_market(D=1.0, S=102.0).assign(premium_unit="BTC")
  df[["bid", "ask"]] /= 102.0
  good = everything(build_market(df))
  assert set(good.forward_source) == {"parity"}
  # At the fourth expiry, nobody quotes the calls below 105, nor the puts
  # above it: a bid of a tick, and an ask of one coin, or of 15.
  e = df.expiry_utc == good.market.expiries.expiry_utc[3]
  low, call = df.strike < 105, df.option_type == "C"
  df.loc[e & low & call, ["bid", "ask"]] = 1e-4, 1.0
  df.loc[e & ~low & ~call, ["bid", "ask"]] = 1e-4, 15.0
  bad = everything(build_market(df))
  assert bad.forward_source[3] == "interpolated"
  np.testing.assert_allclose(bad.F, good.F, rtol=2e-3)
  # The targets left out are the calls between the spot and 105.
  K, L = (x.t.K[x.t.e == 3] for x in (good, bad))
  assert set(K) - set(L) == set(K[(K >= 102) & (K < 105)]) != set()


def test_an_implausible_discount_is_replaced():
  df = usd_market(S=102.0)
  want = everything(build_market(df))
  for j in (1, 5):  # between two expiries, and the last one
    # Calls too dear by 15% of the strike: a discount factor of 0.84.
    e = df.expiry_utc == want.market.expiries.expiry_utc[j]
    bad = df.copy()
    for side in ("bid", "ask"):
      bad.loc[e & (df.option_type == "C"), side] += 0.15 * df.strike
    p = everything(build_market(bad))
    assert p.forward_source[j] == "interpolated"
    np.testing.assert_allclose(p.F, want.F, rtol=5e-3)
    np.testing.assert_allclose(p.D, want.D, rtol=1e-2)


def test_wide_pairs_give_no_forward():
  df = usd_market(S=102.0)
  want = everything(build_market(df))
  # At the fourth expiry, all puts have an ask 6 above their bid.
  e = df.expiry_utc == want.market.expiries.expiry_utc[3]
  put = df.option_type == "P"
  df.loc[e & put, "ask"] = df.bid + 6.0
  p = everything(build_market(df))
  assert p.forward_source[3] == "interpolated"
  np.testing.assert_allclose(p.F, want.F, rtol=2e-3)


def test_two_pairs_give_no_forward():
  df = usd_market(D=1.0, S=102.0).assign(premium_unit="BTC")
  df[["bid", "ask"]] /= 102.0
  market = build_market(df)
  e = df.expiry_utc == market.expiries.expiry_utc[3]
  K = market.groups.strike[market.groups.e == 3]
  K = K[abs(K - 102) < 8].iloc[:3]
  for n, source in ((3, "parity"), (2, "interpolated")):
    # At the fourth expiry, n strikes alone have a put.
    lone = df[~e | (df.option_type == "C") | df.strike.isin(K[:n])]
    assert everything(build_market(lone)).forward_source[3] == source


def test_a_short_expiry_does_not_set_the_rate():
  T, one = np.array([0.02, 0.05, 1.0]), np.ones(3)
  F, D = 100 * one, np.array([0.99, np.nan, np.nan])
  F, D = _fill(T, F, D, 100.0)
  np.testing.assert_allclose(F, 100.0)
  np.testing.assert_allclose(D, 0.99 * np.exp(-0.1 * (T - 0.02)))


def test_no_holdout_leakage():
  held = ["bid", "ask", "cbid", "cask", "pbid", "pask"]
  for df in (usd_market(), market("event", "base", seed=3)[0]):
    mk, bad = build_market(df), build_market(df)
    for _, _, test in splits.all_splits(mk.groups, mk.expiries):
      bad.groups = mk.groups.copy()
      bad.groups.loc[test, held] *= 3.0
      a, b = prepare(mk, ~test), prepare(bad, ~test)
      for x, y in ((a.F, b.F), (a.D, b.D), (a.sigma_star, b.sigma_star)):
        np.testing.assert_array_equal(x, y)
      pd.testing.assert_frame_equal(a.t[~test], b.t[~test])
      assert not a.t[test].equals(b.t[test])
    for m in FITS.values():  # on the last split
      x, y = (m.fit(p)["fitted"] for p in (a, b))
      np.testing.assert_array_equal(x, y)


def test_split_designs():
  g = (mk := build_market(market("smooth", "base", seed=0)[0])).groups
  assert not g.duplicated(["e", "strike"]).any()  # calls and puts together
  blocks = [m for _, _, m in splits.strike_blocks(g)]
  assert (sum(m.astype(int) for m in blocks) == 1).all()
  put, call = (m for _, _, m in splits.wings(g))
  assert (g.side[put] == "P").all()
  assert (g.side[call] == "C").all()
  # Whole expiries, each interior one once, and never the first or the last.
  expiries = np.unique(g.e)
  held = [m for _, _, m in splits.interior_expiries(g, mk.expiries)]
  inner = np.isin(g.e, expiries[1:-1])
  np.testing.assert_array_equal(sum(m.astype(int) for m in held), inner)
  for m in held:
    np.testing.assert_array_equal(m, np.isin(g.e, np.unique(g.e[m])))


def test_sloped_forwards_keep_normalized_smiles():
  a, b = (
    everything(build_market(market("smooth", seed=1, mu=mu)[0])).t
    for mu in (0.0, 1.0)
  )
  np.testing.assert_allclose(a.k, b.k, atol=1e-12)
  np.testing.assert_allclose(a.mid_iv, b.mid_iv, rtol=1e-9)


def test_p_splines_minimize_their_penalized_errors():
  prep = everything(build_market(market("skew", "outliers", seed=1)[0]))
  t = prep.t.sample(frac=1, random_state=0)  # in any order
  t, trace = t.drop(t.index[t.e == 3][4:]), {}  # four quotes are left there
  s = models.p_splines(t, trace, penalty=0.2).surface
  assert set(prep.T) - set(s.times) == {prep.T[3]}
  assert s.iv(prep.T[3], 0.0) > 0  # from the expiries around it
  q = t[t.e == 5]
  T, k, iv, err = q[["T", "k", "mid_iv", "err"]].to_numpy().T
  i, z = s.times.index(T[0]), np.array(s.family.knots)
  clamped = np.r_[[z[0]] * 3, z, [z[-1]] * 3]

  def objective(b):
    rows = trace["fitted"].copy()
    rows[i, 1:] = b
    fit = replace(drafts(trace | dict(refused="x"))["fit"], parameters=rows)
    misfit = (T * fit.iv(T[0], k) ** 2 - T * iv**2) / (2 * T * iv * err)
    bend = BSpline(clamped, b, 3).derivative(2)(z)
    return (misfit**2).sum() + 0.2 * (bend**2).sum()

  b = trace["fitted"][i, 1:]
  steps = 1e-3 * np.r_[np.eye(len(b)), -np.eye(len(b))]
  assert min(objective(b + d) for d in steps) > objective(b)


def test_the_penalty_of_the_p_splines_leaves_straight_lines_alone():
  k, T = np.linspace(-0.9, 0.5, 40), 0.5
  iv = np.sqrt((0.04 - 0.05 * k) / T)  # total variance linear in k
  t, trace = pd.DataFrame(dict(T=T, k=k, mid_iv=iv, err=0.01)), {}
  models.p_splines(t, trace, penalty=1e6)
  # Before the repair, which bends the line: a wing falls below zero.
  fit = drafts(trace | dict(refused="x"))["fit"]
  np.testing.assert_allclose(fit.iv(T, k), iv, rtol=1e-9)


def test_drafts_change_where_a_step_changed_something():
  prep = everything(build_market(market("smooth", "outliers", seed=0)[0]))
  d = drafts(FITS["CVI"].fit(prep))
  assert tuple(d) == STAGES
  p, k = prep.T, np.linspace(-0.4, 0.4, 41)
  w = {s: np.array([T * d[s].iv(T, k) ** 2 for T in p]) for s in STAGES}
  assert (w["fit"] != w["repair"]).any(axis=1).all()  # it moves every slice
  np.testing.assert_allclose(w["repair"], w["final"], rtol=1e-14)
  t = 0.75 * p[3] + 0.25 * p[4]
  line = 0.75 * w["repair"][3] + 0.25 * w["repair"][4]
  np.testing.assert_allclose(t * d["repair"].iv(t, k) ** 2, line, rtol=1e-12)


def test_rays_reduce_the_bias_of_linear_variance_on_a_smooth_market():
  df, truth = market("smooth", seed=2)
  prep = everything(build_market(df))
  d, k = drafts(FITS["LSCW"].fit(prep)), np.linspace(-0.4, 0.4, 41)
  t = prep.T[3:5].mean()
  rays, linear = (
    np.square(d[s].iv(t, k) - truth.iv(t, k)).mean()
    for s in ("final", "repair")
  )
  assert rays < 0.6 * linear, (rays, linear)


def calls(s, T, k):
  return black.call(k, T * s.iv(T, k) ** 2)


def test_audit_finds_known_arbitrage():
  prep = everything(build_market(market("smooth", seed=0)[0]))
  f = FITS["LSCW"].fit(prep)
  s, p = f["surface"], prep.T
  # Half a unit of price for every option.
  prep = replace(prep, t=prep.t.assign(bid=0.0, ask=1.0))
  k = np.linspace(-2.5, 2.5, 801)
  span = prep.t.groupby("e").k.agg(["min", "max"]).to_numpy()
  quoted = np.array([(k >= lo) & (k <= hi) for lo, hi in span])

  r = audit.audit(s, prep)
  assert not r["flagged"]
  assert r["local"] == r["butterfly"] == r["inversion"] == 0
  assert r["strikes"] == quoted.sum() + (quoted[1:] & quoted[:-1]).sum()

  # A slice below the one before it, and one whose calls are concave.
  for column, value, check in ((0, None, "calendar"), (3, -0.5, "convexity")):
    rows = np.array(s.parameters)
    rows[4, column] = value or 0.8 * rows[4, column]
    bad = replace(drafts(f)["fit"], parameters=rows)
    r = audit.audit(bad, prep)
    assert r["flagged"]
    assert r[check] > 0
    c = np.array([calls(bad, T, k) for T in p])
    drop = c[:-1] - c[1:]
    assert r["inversion"] == pytest.approx(max(drop.max(), 0))
    assert r["calendar"] == (drop > audit.TOL).sum()  # at the expiries only
    # No local volatility: calls that are concave in the strike, or that
    # fall with time, between the quotes.
    h = 1e-4
    left, right = (
      np.array([(calls(bad, T, k + u) - x) / np.expm1(u) for T, x in zip(p, c)])
      for u in (-h, h)
    )
    concave = quoted & (right < left)
    fall = quoted[1:] & quoted[:-1] & (drop > 0)
    assert r["local"] == concave.sum() + fall.sum() > 0


def test_exact_cells_are_those_that_reach_the_exact_test(monkeypatch):
  prep = everything(build_market(market("smooth", seed=0)[0]))
  s, seen = FITS["LSCW"].fit(prep)["surface"], []
  density = exact._density
  monkeypatch.setattr(
    exact, "_density", lambda *a: seen.append(a) or density(*a)
  )
  monkeypatch.setattr("smileforge.filter.BOUND", 4e-4)  # leaves half the cells
  Surface(s.times, s.parameters, s.family)
  r = audit.audit(s, prep)
  assert r["cells"] == len(s.times) * (len(s.family.knots) - 1)
  assert 0 < r["exact_cells"] == len(seen) < r["cells"]


def test_local_volatility_agrees_with_dupire():
  prep = everything(build_market(market("skew", seed=0)[0]))
  s = FITS["LSCW"].fit(prep)["surface"]
  k, h = np.linspace(-0.2, 0.2, 41), 1e-3
  for i in range(len(prep.T) - 1):
    t, d = prep.T[i : i + 2].mean(), 1e-3 * np.diff(prep.T[i : i + 2])[0]
    low, mid, high = (calls(s, t, k + u) for u in (-h, 0, h))
    time = (calls(s, t + d, k) - calls(s, t - d, k)) / (2 * d)
    # x^2 c'' in x = K / F, from differences in k = log x.
    bend = (high - 2 * mid + low) / h**2 - (high - low) / (2 * h)
    ratio = np.sqrt(2 * time / bend) / s.iv(t, k)
    r = np.sort(ratio)
    times = r[np.diff(r).argmax() :][:2].mean()  # in the widest gap
    seen = audit.above(s, i, k, times)
    np.testing.assert_array_equal(seen, ratio > times)
    assert 0 < seen.sum() < len(k)


def test_audit_finds_where_the_usual_rule_fails():
  # The two certified slices of the note's Figure 2, with a quote near each end.
  x = events()
  s, k = x["surface"], [t[0][[0, -1]] for t in x["truth"]]
  prep = SimpleNamespace(
    T=np.array(s.times),
    sigma_star=np.array([s.iv(t, 0.0) for t in s.times]),
    scale=np.ones(2),
    t=pd.DataFrame(dict(e=[0, 0, 1, 1], k=np.ravel(k), bid=0.01, ask=0.02)),
  )
  r = audit.audit(s, prep)
  assert not r["flagged"]  # along rays
  assert 0 < r["usual_quoted"] <= r["usual"]
  assert 0 < r["bound"] < 1
  negative = x["k"][x["usual"] < 0]
  assert negative.min() > k[0][0]
  assert negative.max() < k[0][1]


def test_worst_ratio_against_every_triple_of_strikes():
  rng = np.random.default_rng(0)
  x = np.exp(np.linspace(-0.4, 0.4, 25))
  calls = black.call(np.log(x), 0.04)
  assert audit.worst_ratio(x, calls, x) == 0
  for _ in range(5):
    y = calls + 2e-3 * rng.random(25)  # not convex
    half = 1e-3 * (1 + rng.random(25))
    best = 0.0
    for l, q, r in combinations(range(25), 3):
      lam = (x[r] - x[q]) / (x[r] - x[l])
      gap = y[q] - lam * y[l] - (1 - lam) * y[r]
      best = max(best, gap / (lam * half[l] + half[q] + (1 - lam) * half[r]))
    assert audit.worst_ratio(x, y, half) == pytest.approx(best, rel=1e-12)


def test_an_expiry_without_a_two_sided_quote_enters_no_fit():
  prep = everything(build_market(market("smooth", seed=1)[0]))
  t = prep.t.copy()
  t.loc[t.e == 3, "iv_bid"] = np.nan
  t.loc[t.index[t.e == 5][1:], "iv_bid"] = np.nan  # one is enough
  for name, model in FITS.items():
    f = model.fit(replace(prep, t=t))
    assert not f["refused"], name
    assert list(f["times"]) == list(np.delete(prep.T, 3))


def test_a_refused_fit_is_counted_and_never_scored(monkeypatch):
  def fail(*args):
    raise Rejected("No solution", "solver")

  # A solver that fails, and a repair that changes nothing.
  monkeypatch.setattr("smileforge.cvi._Program.solve", fail)
  monkeypatch.setattr(
    "smileforge.build._proposal", lambda _, rows, *a: (rows, 0)
  )
  mk = cli.load("syn/smooth/no_call_wing/3")
  r = run_snapshot(mk, [FITS["CVI"], FITS["LSCW"]])
  f = r["fits"].set_index(["model", "split", "fold"])
  assert (f.loc["CVI"].refused == "solver").all()
  f = f.loc["LSCW"]
  assert (f.refused == f.fitted_check).all()
  done = f[f.refused == ""].drop("full", errors="ignore")
  assert 0 < len(done) < 12
  e = r["errors"]
  assert set(e.model) == {"LSCW"}
  for _, x in e.groupby("stage"):
    assert set(zip(x.split, x.fold)) == set(done.index)
  # The audit has the slices as fitted of a fit that was refused.
  assert f.refused["full", 0]
  assert list(zip(r["audits"].model, r["audits"].stage)) == [("LSCW", "fit")]


def test_the_error_at_the_quotes_of_the_fit():
  mk = cli.load("syn/event/outliers/0")
  prep = everything(mk)
  s = FITS["CVI"].fit(prep)["surface"]
  t = prep.t
  iv = [float(s.iv(prep.T[e], k)) for e, k in zip(t.e, t.k)]
  price = price_of(prep, np.arange(len(t)), np.array(iv))
  out = np.maximum(np.maximum(t.bid - price, price - t.ask), 0)
  half = np.maximum(t.ask - t.bid, t.tick) / 2
  r = run_snapshot(mk, [FITS["CVI"]], ("full",))["audits"]
  r = r.set_index("stage").loc["final"]
  assert r.misfit == pytest.approx((out / half).mean(), rel=1e-9)
  assert r.inside == pytest.approx(100 * (out == 0).mean())
  assert r.misfit > 0
  assert 50 < r.inside < 100


def test_a_fit_from_its_slices_alone(monkeypatch):
  prep = everything(cli.load("syn/smooth/base/0"))
  (alone,) = models.build_models("P-splines/slices")
  f, g = FITS["P-splines"].fit(prep), alone.fit(prep)
  np.testing.assert_array_equal(f["fitted"], g["fitted"])
  assert not g["refused"]
  assert np.any(f["repaired"] != g["repaired"])

  # A refusal of the repair with the metric is not one of the repair without.
  def refuse(times, rows, family, metric, fixed_level, trace):
    trace.update(times=times, fitted=rows, family=family)
    raise Rejected("No solution", "repair")

  build = models.build_surface
  monkeypatch.setattr(
    models, "build_surface", lambda *a: (refuse, build)[a[3] is None](*a)
  )
  h = alone.fit(prep)
  assert not h["refused"]
  np.testing.assert_array_equal(h["repaired"], g["repaired"])


def scored(key, values, quotes=10):
  """The errors of a run on one snapshot, from the mean error of each (model,
  stage, split): a number, or one per held-out expiry, NaN for no price."""
  rows = []
  for (m, stage, split), v in values.items():
    for e, x in enumerate(np.atleast_1d(v)):
      row = dict(snapshot=key, model=m, stage=stage, split=split, fold=0, e=e)
      n = quotes if x == x else 0
      row |= dict(T=0.1, quotes=quotes, priced=n, error=n and n * x)
      rows.append(row)
  return pd.DataFrame(rows)


def fitted(key, model, checks, ms=(1.0, 1.0, 1.0, 1.0)):
  """The fits of a model to one snapshot, from the check that rejects each as
  fitted and the one that refuses it."""
  f = pd.DataFrame(checks, columns=["fitted_check", "refused"])
  times = dict(zip(STEPS, ms), ms=np.nansum(ms), solve_ms=np.nan)
  return f.assign(snapshot=key, model=model, split="full", repairs=4, **times)


def test_the_rule_against_a_calculation_by_hand(tmp_path):
  names = ["A/1", "A/2", "A/3", "B/1", "B/2"]

  def run(dataset, day, **errors):
    key = f"{dataset}_{day}T160000Z"
    values = {
      (m, "final", split): v
      for split, row in errors.items()
      for m, v in zip(names, row)
    }
    values["A/1", "fit", "wing"] = 99.0  # as fitted: not for the rule
    checks = {m: [("", ""), ("wing", "")] for m in names}
    checks["A/3"] = [("wing", "wing"), ("wing", "")]
    f = pd.concat(fitted(key, m, checks[m], (9, 1, 2, 3)) for m in names)
    folder = tmp_path / f"{dataset}-2023-tuning"
    folder.mkdir(exist_ok=True)
    tables = dict(errors=scored(key, values), fits=f, audits=f[["model"]])
    for name, x in tables.items():
      x.to_parquet(folder / f"{key}.{name}.parquet")

  run("spx", "20230605", wing=(2, 1, 1, 50, 60))
  # A/3 has no price at the second expiry, because its fit was refused: this
  # one counts with the largest error of A/1 and A/2, 6, and not with B's.
  wing = ([2, 6], [1, 1], [0, np.nan], [50, 99], [60, 60])
  run("spx", "20230606", wing=wing)
  for day in ("20230101", "20230115"):
    run("btc", day, wing=(1, 1.5, 1, 1, 1), strike_block=(1, 3, 1, 1, 1))

  t = report.settings(tmp_path)
  a = t.loc[names[:3]]
  assert list(a.spx_wing) == [3, 1, 2]
  assert list(a.btc_wing) == [1, 1.5, 1]
  assert list(a.btc_strike_block) == [1, 3, 1]
  assert list(a.worst_ratio) == [3, 3, 2]
  assert list(t.index[t.chosen]) == ["A/3", "B/2"]
  assert list(a.spx_before) == [50, 50, 0]
  assert list(a.spx_after) == [100, 100, 50]
  assert (t.spx_steps_ms == 6).all()


def test_note_tables_against_a_calculation_by_hand():
  # Mean errors at strikes, wings and expiries, before the steps; half of
  # them after. A second snapshot has 40 quotes for 10, and errors three
  # times as large: twice these numbers as a mean over the snapshots.
  error = {
    "P-splines": (0.3, 3, 4),
    "CVI": (0.2, 0.5, 5),
    "CVI-optimized": (0.1, 0.2001, 6),
    "LSCW": (0.1, 0.2, 7),
  }

  def errors(key, unit):
    x = {
      (m, stage, split): unit * v / n
      for stage, n in (("fit", 1), ("final", 2))
      for m, row in error.items()
      for split, v in zip(("strike_block", "wing", "expiry"), row)
    }
    more = {i: 3 * v for i, v in x.items()}
    return pd.concat([scored(key % 1, x), scored(key % 15, more, 40)])

  ok, moved, bad = ("", ""), ("wing", ""), ("slope", "slope")
  checks = ([moved] * 4, [ok, bad, ok, bad], [ok] * 4, [ok, ok, ok, moved])
  f = pd.concat(fitted("x", *x) for x in zip(error, checks))
  f.loc[f.refused != "", "split"] = "wing"
  no = np.nan
  ms = (
    [(16, 5, 2000, 7), (18, 6, 2200, 8), (17, 5, 2100, 9)],
    [(99, 3, no, no), (101, 3, 40, 3.04), (103, 3, no, no)],
    [(80, 4, 9.2, 3.3), (81, 4, 9.4, 3.1)],
    [(9.0, 2, no, no), (9.4, 2.2, no, no), (30, 2.4, no, no)],
  )
  time = [fitted("x", m, [ok], t) for m, x in zip(error, ms) for t in x]
  time[3:6] = [t.assign(solve_ms=60.0) for t in time[3:6]]
  shape = dict(strikes=200, gaps=100, above4=1, bound=2.0, usual=3)
  shape |= dict(cells=9, exact_cells=1, misfit=0.5, inside=90.0)
  shape |= dict.fromkeys(("butterfly_quoted", "inversion_quoted"), 0.0)
  shape["usual_quoted"] = 0
  a = pd.DataFrame(
    [
      dict(model=m, stage="fit", flagged=x[0], local=x[1], butterfly=x[2])
      | dict(inversion=x[3], **shape)
      for m, x in zip(
        [*error, *error],
        (
          *((1, 9, 3.91, 0.2), (0, 2, 0, 0), (0, 0, 0, 0), (1, 1, 0, 0.004)),
          *((1, 5, 0.1, 126), (1, 0, 0.126, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
        ),
      )
    ]
  )
  done = a.assign(stage="final", flagged=0, local=0, misfit=[1, 3] * 4)
  a = pd.concat([a, done]).astype(dict(flagged=bool))

  tables = {}
  for dataset, key, unit in (
    ("synthetic", "syn/smooth/base/%d", 1000),
    ("btc-2024-25", "btc_202501%02dT080000Z", 1),
  ):
    x = errors(key, unit)
    acc = report.stage_accuracy(x, f)
    tables[dataset] = acc, report.steps(pd.concat(time)), report.audits(a, f)
  aud = tables["btc-2024-25"][2]
  assert aud.misfit_fit.eq(0.5).all()
  assert list(aud.misfit_final) == [1, 3, 1, 3]
  assert aud.inside_final.eq(90).all()
  assert aud.usual.eq(6).all()
  assert aud.usual_surfaces.eq(2).all()
  assert aud.usual_quoted_surfaces.eq(0).all()
  # Peaks: 0, 0, 1 and 90 of 200 slices with five quotes, none of 800 with ten.
  thin = pd.DataFrame(
    dict(
      error=[90.4, 80, 70, 70.3, 9, 8, 7, 7], peaked=[0, 0, 1, 90] + [0] * 4
    ),
    index=pd.MultiIndex.from_product(
      [report.THIN, error], names=["kept", "model"]
    ),
  ).assign(slices=[200] * 4 + [800] * 4)
  text = report.note_tables(
    tables, {"btc-2024-25": thin, "spx-2024-25": thin * 2}
  )
  # The root of the mean over all quotes, (10 v + 40 3 v) / 50 = 2.6 v.
  for row in (
    r"Synthetic & P-splines & 28 & 20 & 88 & 62 & \textbf{102} & \textbf{72} "
    r"& 0.0 & \textbf{100.0} \\",
    r"BTC & P-splines & 0.600 & 0.300 & 6.000 & 3.000 & \textbf{8.000} "
    r"& \textbf{4.000} & 0.0 & \textbf{100.0} \\",
    r"& CVI & 0.400 & 0.200 & 1.000 & 0.500 & 10.000 & 5.000 & 50.0 & 50.0 \\",
    r"& CVI, optimized & \textbf{0.200} & \textbf{0.100} & \textbf{0.400} "
    r"& \textbf{0.200} & 12.000 & 6.000 & \textbf{100.0} & \textbf{100.0} \\",
    r"& LSCW & \textbf{0.200} & \textbf{0.100} & \textbf{0.400} "
    r"& \textbf{0.200} & 14.000 & 7.000 & 75.0 & \textbf{100.0} \\",
    r"P-splines & 17 & -- & 5.0 & 2100 & 8.0 & 2131 & 2222 \\",
    r"CVI & 101 & 60 & 3.0 & 40 & \textbf{3.0} & 106 & 143 \\",
    r"LSCW & \textbf{9.4} & -- & 2.2 & -- & -- & \textbf{12} & \textbf{30} \\",
    r"P-splines & 90 & 9 & \textbf{0.0} & 181 & 18 & \textbf{0.0} \\",
    r"CVI, optimized & \textbf{70} & \textbf{7} & 0.1 & \textbf{140} "
    r"& \textbf{14} & 0.1 \\",
    r"LSCW & \textbf{70} & \textbf{7} & 9.0 & 141 & \textbf{14} & 9.0 \\",
    r"\multicolumn{5}{@{}l}{\emph{BTC, 2 surfaces}} \\",
    r"P-splines & 2 & 4 & 2 & 130 \\",
    r"CVI & 1 & 0 & 1 & 0.13 \\",
    r"LSCW & 1 & 1 & 1 & $<$0.01 \\",
  ):
    assert row in text.splitlines()

  # No tables with a refused fit to all quotes, and no audit if a certified
  # surface has a violation.
  one = f.assign(refused=["wing"] + [""] * (len(f) - 1))
  tables["btc-2024-25"] = *tables["btc-2024-25"][:2], report.audits(a, one)
  with pytest.raises(SystemExit, match="BTC: a fit to all"):
    report.note_tables(tables)
  a.iloc[-1, a.columns.get_loc("local")] = 1
  with pytest.raises(SystemExit, match="Violations"):
    report.audits(a, f)


def test_bold_is_for_the_best_unless_all_are():
  show = "{:.1f}".format
  assert report.cells([2, 1.01, 1.04, np.nan], show, min) == [
    *("2.0", r"\textbf{1.0}", r"\textbf{1.0}", "--")
  ]
  assert report.cells([1.01, 1.04], show, min) == ["1.0", "1.0"]


def test_two_digits():
  shown = {0: "0", 0.004: "$<$0.01", 0.0996: "0.10", 0.2954: "0.30"}
  shown |= {1.04: "1.0", 9.96: "10", 61.6: "62", 126.4: "130"}
  assert {v: report.two_digits(v) for v in shown} == shown


def test_fits_are_compared_on_the_same_quotes():
  no = np.nan
  x = scored(
    "btc_20250101T080000Z",
    {
      ("CVI", "fit", "wing"): [3, 4, 9],
      ("CVI", "final", "wing"): [2, no, 9],  # one expiry without a price
      ("LSCW", "fit", "wing"): [2, 6, 1],
      ("LSCW", "final", "wing"): [1, 5, 1],
      ("LSCW", "final", "expiry"): [7, 7, 7],  # CVI's fit was refused
    },
  )
  x = report.shared(x)
  assert set(zip(x.split, x.e)) == {("wing", 0), ("wing", 2)}
  error = report.level(x).unstack()
  assert list(error.fit) == [6, 1.5]
  assert list(error.final) == [5.5, 1]
  assert report.paired(x).loc[("CVI", "wing"), "diff"] == 5.5 - 1
  fits = [("CVI", "wing", ""), ("CVI", "expiry", "slope")]
  fits += [("LSCW", "wing", ""), ("LSCW", "expiry", "")]
  f = pd.DataFrame(fits, columns=["model", "split", "refused"])
  t = report.left_out(f.assign(snapshot=x.snapshot[0], fold=0, quotes=30), x)
  assert list(t.index) == ["wing", "expiry", "all"]
  assert list(t.refused) == [0, 30, 30]
  assert list(t.left_out) == [10, 30, 40]
  assert t.left_out_pct["all"] == pytest.approx(200 / 3)


def test_intervals_resample_whole_weeks():
  days = ("20251229", "20251231", "20260102")
  assert set(report.iso_week([f"x_{d}T080000Z" for d in days])) == {"2026-01"}
  diff, weeks = np.tile([1.0, -1.0], 9), np.repeat(np.arange(9), 2)
  assert report.block_ci(diff, weeks) == (0, 0, 0)
  _, lo, hi = report.block_ci(diff, np.arange(18))
  assert lo < -0.2 < 0.2 < hi


def test_a_surface_through_every_mid_moves_by_half_a_half_spread(monkeypatch):
  prep = everything(cli.load(key := "syn/smooth/base/0"))
  t = stability.redraw(prep, np.random.default_rng(0)).t
  assert t.mid_iv.between(t.iv_bid, t.iv_ask).all()
  assert (t.mid_iv != prep.t.mid_iv).all()
  pd.testing.assert_frame_equal(t.assign(mid_iv=prep.t.mid_iv), prep.t)

  def through(prep):
    def iv(T, k):
      q = prep.t[prep.t["T"] == T].sort_values("k")
      return np.interp(k, q.k, q.mid_iv)

    return dict(refused="", surface=SimpleNamespace(times=prep.T, iv=iv))

  arms = [
    SimpleNamespace(name="through", fit=through),
    SimpleNamespace(name="refused", fit=lambda prep: dict(refused="wing")),
  ]
  monkeypatch.setattr(stability, "build_models", lambda _: arms)
  a, b = stability.redrawn(cli.load, "", 4, key)
  assert a["all"] == pytest.approx(0.5, abs=0.03)
  assert a["wing"] == pytest.approx(0.5, abs=0.05)
  assert (a["failed"], b["failed"]) == (0, 5)
  # The mean is over the snapshots where every model moves.
  t = pd.DataFrame(
    [a, b | dict(all=0.2), a | dict(snapshot="x"), b | dict(snapshot="x")]
  )
  m = report.moves(t)
  assert (m.snapshots == 1).all()
  assert list(m.failed) == [0, 10]


def test_a_thin_market_keeps_wide_quotes_around_the_tight_ones():
  prep = everything(cli.load("syn/skew/base/1"))
  thinned, left = thin.thin(prep, 5, np.random.default_rng(0))
  t, kept = thinned.t, np.flatnonzero(thinned.train)
  assert not set(kept) & set(left)
  assert (t.iloc[kept].groupby("e").size() <= 5).all()
  # The original spread is inside, and the new one is WIDE times as wide.
  old = prep.t.iloc[kept]
  new = t.iloc[kept]
  assert (new.iv_bid <= old.mid_iv - old.err + 1e-12).all()
  assert (new.iv_ask >= old.mid_iv + old.err - 1e-12).all()
  assert np.allclose(new.err, thin.WIDE * old.err)
  assert (new.iv_bid > 0).all()
  # Both ends of an expiry are kept, unless they have lost their bid.
  k = prep.t.reset_index(drop=True).groupby("e").k
  ends = np.r_[k.idxmin(), k.idxmax()]
  lost = t.iv_bid.to_numpy()[ends] <= 0
  assert np.array_equal(np.isin(ends, kept), ~lost)
  # The quotes left out are those of the same expiries, untouched in prep.
  assert set(prep.t.e.iloc[left]) >= set(new.e)


def test_the_error_in_a_thin_market(monkeypatch):
  # A surface that is flat at 30%, against the mids that it did not see.
  def flat(t, trace, **options):
    T = np.unique(t["T"])
    rows = np.c_[0.3 * np.sqrt(T), np.zeros((len(T), 4))]
    seen.append((t, options))
    return SimpleNamespace(surface=Surface(T, rows, Natural((-2, -1, 0, 1, 2))))

  seen, key = [], "syn/skew/base/1"
  fits = [models.Model(name, flat) for name in ("flat", "CVI")]
  monkeypatch.setattr(thin, "build_models", lambda _: fits)
  rows = thin.thinning(cli.load, "", key)
  # Only CVI has an anchor from a first fit.
  assert [list(o) for _, o in seen] == [[], ["anchor"]] * 3
  assert [r["kept"] for r in rows] == [0, 0, 5, 5, 10, 10]
  assert all((r["slices"], r["peaked"]) == (12, 0) for r in rows)
  t = everything(cli.load(key)).t
  for row, (own, _) in zip(rows[2:], seen[2:], strict=True):
    x = t.merge(own.groupby("T").k.agg(["min", "max"]), on="T")
    new = ~x.k.isin(own.k)
    x = x[new & (x.k > x["min"]) & (x.k < x["max"])]
    assert row["error"] == pytest.approx(1e4 * (x.mid_iv - 0.3).abs().mean())


def test_cvi_at_the_anchor_of_a_first_fit():
  prep = everything(cli.load("syn/skew/base/1"))
  t = models._train(thin.thin(prep, 5, np.random.default_rng(0))[0])
  first = models.cvi(t, {}).surface
  second = models.anchored(models.cvi, t, {}).surface
  # The levels of CVI are its anchor.
  want = [first.iv(T, 0.0) * T**0.5 for T in first.times]
  assert np.allclose([row[0] for row in second.parameters], want)
  assert not np.allclose([row[0] for row in first.parameters], want)


@pytest.mark.parametrize(("wave", "number"), [(0.0, 1), (0.6, 2)])
def test_peaks_of_the_density(wave, number):
  # A flat smile has a lognormal density, with one peak; raising the middle of
  # f and lowering its sides splits it in two.
  family = Clamped((-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0))
  z = np.linspace(-4, 4, 200)
  f = 1 + wave * np.exp(-2 * z**2)
  c = np.linalg.lstsq(family.at(z)[0], f)[0]
  s = SimpleNamespace(parameters=np.array([[0.2, *c]]), family=family)
  assert thin.peaks(s, 0, -0.6, 0.6) == number


def test_the_thin_table_leaves_out_days_with_a_refused_fit():
  row = dict(kept=5, refused="", error=1.0, slices=10, peaked=1)
  t = pd.DataFrame(
    [
      row | dict(snapshot="x", model="A"),
      row | dict(snapshot="x", model="B", error=3.0, peaked=0),
      row | dict(snapshot="y", model="A", error=9.0),
      dict(snapshot="y", model="B", kept=5, refused="wing"),
    ]
  )
  out = report.thinned(t).loc[5]
  assert list(out.error) == [1, 3]
  assert list(out.peaked_pct) == [10, 0]
  assert list(out.refused) == [0, 1]


def test_a_data_set_is_complete_and_that_of_the_manifest(tmp_path, monkeypatch):
  names = [f"{i}.parquet" for i in range(13)]
  for name in names:
    (tmp_path / name).write_text("no snapshot of the manifest")
  monkeypatch.setattr(cli, "ROOT", tmp_path)
  monkeypatch.setattr(cli, "keys", lambda _: names[1:])
  with pytest.raises(SystemExit, match="12 of 13"):
    cli.snapshots("btc-dev")
  monkeypatch.setattr(cli, "keys", lambda _: names)
  with pytest.raises(SystemExit, match="manifest"):
    cli.snapshots("btc-dev")


def test_from_the_run_to_the_report(tmp_path, monkeypatch, capsys):
  monkeypatch.setattr(cli, "ROOT", tmp_path)
  one = ["synthetic", "--limit", "1"]
  assert cli.main(["run", *one, "--workers", "1"]) == 0
  files = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.parquet")}
  assert cli.main(["run", *one, "--workers", "1"]) == 0  # nothing is left
  assert files == {p: p.stat().st_mtime_ns for p in files}
  cli.main(["timing", *one, "--reps", "2"])
  cli.main(["stability", *one, "--models", "LSCW", "--workers", "1"])
  cli.main(["thin", *one, "--workers", "1"])
  cli.main(["report", "synthetic"])
  assert "0 of 52 fits refused" in capsys.readouterr().out

  out = tmp_path / "results" / "report"
  acc = pd.read_csv(out / "synthetic_stage_accuracy.csv", index_col=[0, 1])
  mk, squares = cli.load("syn/smooth/base/0"), []
  for _, _, test in splits.all_splits(mk.groups, mk.expiries):
    prep, idx = prepare(mk, ~test), np.flatnonzero(test)
    t = prep.t.iloc[idx]
    s = FITS["LSCW"].fit(prep)["surface"]
    true = [mk.truth.iv(T, k) for T, k in zip(t["T"], t.k)]
    squares.append((predict(s, prep, idx) - true) ** 2)
  rmse = 1e4 * np.sqrt(np.concatenate(squares).mean())
  assert acc.loc[("LSCW", "final"), "all"] == pytest.approx(rmse, rel=1e-9)
  assert (acc.unpriced == 0).all()

  raw = pd.read_parquet(tmp_path / "results" / "timing" / "synthetic.parquet")
  assert (raw.groupby("model").size() == 2).all()
  assert (raw[list(STEPS)].sum(axis=1) <= raw.ms).all()
  ms = pd.read_csv(out / "timing.csv", index_col=[0, 1]).loc["synthetic"]
  for m, g in raw.groupby("model"):
    assert ms.total[m] == pytest.approx(g.ms.median())
    assert ms.repair[m] == pytest.approx(g.repair_ms.median(), nan_ok=True)
    assert ms.p95_total[m] >= ms.total[m]
  assert ms.slower_pct["LSCW"] == 0
  few = pd.read_csv(out / "thin.csv", index_col=[0, 1, 2]).loc["synthetic"]
  assert few.index.unique("kept").tolist() == [0, 5, 10]
  assert (few.refused == 0).all()
  move = pd.read_csv(out / "stability.csv", index_col=[0, 1])
  assert 0 < move.loc[("synthetic", "LSCW"), "all"] < 0.5
  assert (out / "note_tables.tex").read_text().count("LSCW") == 4
