"""Tests of the tables on the rules between expiries (rules_report.py) and of
the products (rules_money.py). Skipped without the benchmark dependencies."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import black  # noqa: E402
from smileforge import Rejected  # noqa: E402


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


def test_local_volatility_from_total_variance():
  """Dupire's formula in total variance against the one in option prices."""
  from experiments.benchmark import rules_money as money

  def w(t, k):
    return t * (0.04 - 0.05 * k + 0.1 * k * k)

  # Differences are exact for a polynomial of degree two.
  times, k, h = np.array([0.7, 1.0, 1.4]), np.linspace(-0.4, 0.4, 5), 0.01
  both = np.array([[w(t, k + s * h) for s in (-1, 0, 1)] for t in times])
  local = money.local_variance(
    lambda t, k: black.otm(k, w(t, k)), 1.0, k, 0.1, (0.5, 1.5)
  )
  got = money.dupire(both, times, k, h)
  np.testing.assert_allclose(got, 100 * np.sqrt(local), rtol=1e-5)
  # A variance that falls with time has none.
  assert (money.dupire(both[::-1], times, k, h) == 0).all()


def test_local_volatility_of_thinned_chains(gaps, monkeypatch):
  """Between flat smiles in closed form, and on a chain that is itself an
  average along rays."""
  from experiments.benchmark import rules_money as money
  from experiments.benchmark.rules import RULES, Smile
  from smileforge.family import Natural

  def errors(*args):
    x = pd.DataFrame(money.local_expiry(*args)).set_index(["rule", "z"])
    assert set(x.index) == {(r, z) for r in money.RULES_LOCAL for z in money.Z}
    return x

  fam = Natural((-2.0, -1.0, 0.0, 1.0, 2.0))
  tau, w = np.array([1, 1.5, 1.9, 2, 2.1, 2.6, 4]), np.arange(4, 11) / 100
  flat = [Smile(fam, [a, *np.zeros(fam.size)]) for a in np.sqrt(w)]
  ends = np.array([0, 6])
  x = errors(flat, tau, 3, ends, [flat[0], flat[6]])
  # The closest dates that are far enough from 2 are 1.5 and 2.6.
  full = 100 * np.sqrt((w[5] - w[1]) / 1.1)
  np.testing.assert_allclose(x.full, full)
  linear = 100 * np.sqrt((w[6] - w[0]) / 3)
  np.testing.assert_allclose(x.full + x.err, linear, rtol=1e-6)
  p = np.log(w[6] / w[0]) / np.log(4)
  power = 100 * np.sqrt(w[0] * (2.6**p - 1.5**p) / 1.1)
  np.testing.assert_allclose(x.full + x.power, power, rtol=1e-6)
  np.testing.assert_allclose(x.own, 0, atol=1e-5)
  # The own level stays between those of the kept smiles.
  x = errors(flat, tau, 3, ends, [flat[0], flat[4]])
  cut = 100 * np.sqrt((w[4] - w[1]) / 1.1)
  np.testing.assert_allclose(x.full + x.own, cut, rtol=1e-6)
  # Without a date that is far enough on either side there is none.
  assert money.local_expiry(flat, tau, 3, np.array([2, 5]), flat[:2]) == []
  assert money.local_expiry(flat, tau, 3, np.array([1, 4]), flat[:2]) == []

  class Average:
    """The average of lo and hi along rays, with the level v^2."""

    def __init__(self, v):
      self.atm = v

    def __call__(self, k):
      o = RULES["rays"](lo, hi, 0.5, self.atm**2, k)
      return np.sqrt(black.implied_w(k, o)), None

  _, pairs = gaps
  lo, hi = pairs[2]
  tau, s = np.array([1, 1.3, 1.6, 2]), np.array([0.2, 0.7])
  inner = [Average(v) for v in (1 - s) * lo.atm + s * hi.atm]
  x = errors([lo, *inner, hi], tau, 1, np.array([0, 3]), [lo, hi])
  np.testing.assert_allclose(x.own["rays"], 0, atol=1e-6)
  assert (x.own["strike"].abs() > 1e-3).any()
  # The usual rule is linear in time, so that its differences in time are
  # exact: with a small step in the strike, Dupire's formula in prices agrees.
  monkeypatch.setattr(money, "STEP", 0.002)
  x = errors([lo, *inner, hi], tau, 1, np.array([0, 3]), [lo, hi])
  price = money.surface("strike", lo, hi, tau[[0, 3]], "linear")
  k = inner[0].atm * money.Z
  want = money.local_variance(price, 1.3, k, inner[0].atm, tau[[0, 3]])
  got = (x.full + x.err)["strike"]
  np.testing.assert_allclose(got, 100 * np.sqrt(want), rtol=1e-5)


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


def test_local_volatility_at_hidden_expiries(tmp_path):
  """The run on one market has the hidden expiries of the evaluation that are
  beyond two weeks, with the same strikes for all rules."""
  from experiments.benchmark import rules_money as money
  from experiments.benchmark.__main__ import load
  from experiments.benchmark.rules_run import score

  key = "syn/smooth/base/1"
  out = tmp_path / "local.parquet"
  money.run(load, [key], out, 1, money.local)
  x = pd.read_parquet(out)
  assert (x.groupby(["design", "e", "z", "rule"]).size() == 1).all()
  assert np.isfinite(x[["full", "err", "power", "own"]]).all(axis=None)
  # The usual rule has the largest errors on this market.
  size = x[["err", "power", "own"]].abs().groupby([x.design, x.rule]).mean()
  assert (size.power.unstack().idxmax(axis=1) == "strike").all()
  y = pd.DataFrame(score(load(key), key)[0])
  y = y[(y["T"] > money.BEYOND) & y.design.str.startswith("thin")]
  at = ["design", "e", "T", "T0", "T1"]
  a, b = (t[at].drop_duplicates().sort_values(at[:2]) for t in (x, y))
  np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())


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
    assert money.money(market, key) == money.local(market, key) == []
  time = next(iter(money.clocks(market).values())).copy()
  time[1] = time[0]
  monkeypatch.setattr(money, "clocks", lambda _: {"trading": time})
  assert money.money(market, key) == money.local(market, key) == []
