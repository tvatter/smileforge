"""Tests of the rules between expiries (experiments/benchmark/rules*.py), of
their clocks and designs, and of the collector's index closes. Skipped without
the benchmark dependencies."""

from itertools import pairwise

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import black, splits  # noqa: E402
from experiments.benchmark.prep import build_market, prepare  # noqa: E402
from experiments.benchmark.synthetic import market  # noqa: E402
from smileforge import Rejected, fit_lscw  # noqa: E402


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


def test_rules_are_scored_on_both_clocks_for_spx(monkeypatch):
  from experiments.benchmark import rules_run
  from experiments.benchmark.prep import trading_time

  def refuse(_):
    raise Rejected("refused")

  # A market at New York's close.
  df = market("skew", "outliers", n=8, when="2025-03-03T21:00Z")[0]
  mk = build_market(df.assign(underlying="SPX"))
  cvi = (refuse, rules_run.FITS["cvi"][1])
  monkeypatch.setitem(rules_run.FITS, "cvi", cvi)
  e, _, f, _ = map(pd.DataFrame, rules_run.score(mk, "SPX_test"))
  assert set(e.fit) == {"lscw"}
  # A fit that the library refuses is a row with its reason.
  assert f[f.fit == "lscw"].ok.all()
  assert list(f.error[~f.ok]) == ["Rejected: refused"] * (f.fit == "cvi").sum()
  assert (f.fit == "cvi").sum() > 0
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
