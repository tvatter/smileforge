"""Tests of the tables on the rules between expiries (rules_report.py) and of
the products (rules_money.py). Skipped without the benchmark dependencies."""

import re

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import black  # noqa: E402
from experiments.benchmark.rules_run import MAIN, SECOND  # noqa: E402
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


def mondays(n):
  return pd.date_range("2024-01-01", periods=n, freq="7D").strftime("%Y%m%d")


def paired_errors(weeks=60):
  """Errors of two rules that share a part of each day."""
  rng = np.random.default_rng(0)
  own = rng.normal([2.0, 2.1], 0.3, (weeks, 2))
  return pd.DataFrame(
    rng.gamma(4, 0.25, (weeks, 1)) + own, mondays(weeks), ["a", "b"]
  )


def test_standard_errors():
  from experiments.benchmark.rules_report import standard_error, versus

  a = paired_errors(400).a
  each = a.std() / np.sqrt(len(a))
  assert standard_error(a, block=1) == pytest.approx(each, rel=0.03)
  # Weeks that repeat four times are no more evidence than one of them, and a
  # day without an error counts for nothing.
  again = a.loc[a.index.repeat(4)].set_axis(mondays(4 * len(a)))
  assert standard_error(again) == pytest.approx(standard_error(a, block=1))
  assert standard_error(again, block=1) < 0.6 * each
  days = pd.date_range("2024-01-02", periods=9, freq="7D").strftime("%Y%m%d")
  lost = pd.concat([a, pd.Series(np.nan, days)]).sort_index()
  assert standard_error(lost) == pytest.approx(standard_error(a))
  # An interval of a mean is about four standard errors wide.
  c = versus(a, (0 * a).rename("b"))
  assert c["hi95"] - c["lo95"] == pytest.approx(3.92 * standard_error(a), 0.05)


def test_diebold_mariano():
  from scipy import stats

  from experiments.benchmark.rules_report import diebold_mariano

  x = paired_errors(200)
  c = diebold_mariano(x.a, x.b)
  # The blocks have as many days each, so the resampled standard error is close
  # to that of the mean of 50 independent blocks, which the t test of one sample
  # has with 49 in place of 50 in the variance.
  mean = (x.a - x.b).to_numpy().reshape(50, 4).mean(axis=1)
  t = stats.ttest_1samp(mean, 0)
  assert c["df"] == t.df == 49
  assert c["diff"] == pytest.approx(mean.mean())
  assert c["t"] == pytest.approx(t.statistic * np.sqrt(50 / 49), rel=0.03)
  assert c["p"] == pytest.approx(2 * stats.t.cdf(-abs(c["t"]), 49))
  # The other way round only the sign changes, and a day that one of the rules
  # misses counts for neither.
  again = diebold_mariano(x.b, x.a.where(x.index != x.index[3]))
  one = diebold_mariano(x.b.drop(x.index[3]), x.a.drop(x.index[3]))
  assert again == one
  assert diebold_mariano(x.b, x.a)["t"] == pytest.approx(-c["t"])
  assert np.isnan(diebold_mariano(x.a, x.a)["p"])


def test_pooled_change():
  """One chain gives the change and the interval of `versus`, and two give the
  geometric mean of their ratios."""
  from experiments.benchmark.rules_report import pooled, versus

  x = paired_errors()
  for block in (1, 4):
    one, c = pooled([x], "a", "b", block), versus(x.a, x.b, block)
    assert one == pytest.approx({k: c[k] for k in one}, abs=1e-6)
    two = pooled([x, x.assign(a=1.2 * x.b)], "a", "b", block)
    # A constant ratio adds no noise: the ends are those of half the logarithm.
    for k in one:
      assert 1 + two[k] == pytest.approx(np.sqrt(1.2 * (1 + one[k])))


def test_pooled_chains_of_other_weeks():
  """The weeks are those of the calendar: a chain that is the mirror image of
  another one cancels it if both have the same weeks, and not otherwise."""
  from experiments.benchmark.rules_report import pooled

  x = paired_errors()
  mirror = x.rename(columns={"a": "b", "b": "a"})
  same = pooled([x, mirror], "a", "b")
  assert [*same.values()] == pytest.approx([0, 0, 0], abs=1e-12)
  later = mirror.set_axis(mondays(3 * len(x))[-len(x) :])
  other = pooled([x, later], "a", "b")
  assert other["change"] == pytest.approx(0, abs=1e-12)
  assert other["change_lo95"] < -0.005
  assert other["change_hi95"] > 0.005


def test_exponents_of_the_skew():
  from experiments.benchmark.rules_report import MATURITY, exponents

  T = np.geomspace(0.01, 2, 24)
  rows = []
  for day, g in (("20260105", 1.2), ("20260106", 1.8)):
    v = 0.2 * np.sqrt(T)
    rows.append(dict(day=day, T=T, atm=v, slope=-0.3 * v ** (g - 1)))
  s = pd.concat(map(pd.DataFrame, rows)).assign(
    underlying="SPX", clock="trading", fit=MAIN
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
  # An expiry without a skew does not count.
  s = s[s.slope < 0]
  flat = s.assign(slope=s.slope.where(s["T"] < 1.9, -1e-9))
  want = exponents(s[s["T"] < 1.9]).loc["SPX"]
  pd.testing.assert_frame_equal(exponents(flat).loc["SPX"], want)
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
  day = dict(snapshot="A", clock="trading", fit=MAIN)
  s = pd.DataFrame(dict(day, T=T, atm=v, slope=-0.3 * v ** (g - 1)))
  x = pd.DataFrame(
    dict(day, design="thin", e=[3, 5], T=T[[3, 5]], T0=T[[2, 4]], T1=T[[4, 6]])
  ).assign(rule="rays", maturity=MATURITY[1][2], part="thin")
  out = skews(x, s).iloc[0]
  l = np.log(T[4] / T[2]) / 2
  for r, q in (("rays", 1), ("strike", 2)):
    u = (np.exp(q * l / 2) - 1) / (np.exp(q * l) - 1)
    e = (1 - u + u * np.exp(g * l)) / np.exp(g * l / 2) - 1
    assert out[r] == pytest.approx(100 * e)
    assert out[f"{r}_curve"] == pytest.approx(100 * e)
    assert out[f"{r}_size"] == pytest.approx(100 * abs(e))
  assert out.rays > 0 > out.strike
  assert (out.expiries, out.without) == (2, 0)
  # An expiry without a skew has no relative error, nor has the one next to it.
  got = skews(x, s.assign(slope=-s.slope)).iloc[0]
  assert np.isnan(got.rays)
  assert (got.expiries, got.without) == (0, 2)
  for flat in (-1e-9, 1e-9, 0.1):
    y = s.assign(slope=s.slope.where(s.index != 3, flat))
    got = skews(x, y).iloc[0]
    assert (got.expiries, got.without) == (1, 1)
    assert got.rays == pytest.approx(out.rays, rel=1e-6)


TIMES = np.geomspace(3, 700, 24) / 365  # the expiries of `write_run`


def write_run(results, name, underlying, days):
  """A run in the layout of rules_run.py with random errors: three hidden
  expiries a day and design, the first one within two weeks, and three pairs
  of neighbors, of which `rays` fails in none and the others in some. One
  average at equal d2 is no function of the strike. A coin has no monthlies."""
  from experiments.benchmark import rules_report as report
  from experiments.benchmark.rules import AVERAGES
  from experiments.benchmark.rules_run import REGIONS

  rng, coin = np.random.default_rng([*name.encode()]), underlying == "BTC"
  index = "monthlies", "cycle-1", "cycle-2", "cycle-3"
  levels = dict(
    day=days,
    clock=["trading", "calendar"],
    design=["one-out", "thin-0.4", "thin-0.8"] + [*index] * (not coin),
    fit=[MAIN, SECOND, "none"],
    e=[6, 12, 18],
  )

  def rows(**more):
    at = pd.MultiIndex.from_product([*levels.values(), *more.values()])
    x = at.set_names([*levels, *more]).to_frame(index=False)
    ends = {t: TIMES[x.e + i] for t, i in (("T", 0), ("T0", -1), ("T1", 1))}
    return x.assign(snapshot=f"{name}/" + x.day, underlying=underlying, **ends)

  x = rows(region=REGIONS, rule=report.ORDER)
  same = x.groupby([*levels, "region"]).ngroup().to_numpy()
  n = rng.integers(1, 30, same.max() + 1)[same]
  n_vol = np.maximum(n - 2, 0)
  # Averages along rays with the power of the clock are the best ones.
  scale = np.where(
    x.rule == "rays", 0.4, 0.8 + 0.01 * x.groupby("rule").ngroup()
  )
  for col in report.LEVELS.values():
    u = rng.random(len(x)) * (scale if col != "err" else 1)
    x[col], x[f"vol_{col}"] = n * u, n_vol * u / 10
    x[f"in_{col}"] = np.floor(n * (1 - u))
    x[f"mid_{col}"] = n * (u + 0.5)
  x = x.assign(n=n, n_vol=n_vol, level=1, power_level=1, own_level=1, cut=False)
  x = x[(x.fit != "none") | x.rule.isin(["rays", "strike"])]

  # The design `all` hides nothing, so it has no errors.
  levels = levels | dict(design=[*levels["design"], "all"])
  g = rows()
  g = g[g.fit != "none"].reset_index(drop=True)
  g = g.assign(ok=True, near=rng.random(len(g)), g=1, order=1)
  g = g.assign(reach=2 * g.near, reach_quoted=g.near / 2, ok_quoted=True)
  for rule in AVERAGES:
    g[f"g_{rule}"] = 0.0 if rule == "rays" else rng.random(len(g)) - 0.1
    g[f"z_{rule}"] = 9 * rng.random(len(g)) - 5
    g[f"quoted_{rule}"] = rng.random(len(g)) < 0.5
    g[f"inner_{rule}"] = np.maximum(g[f"g_{rule}"], rng.random(len(g)) - 0.02)
  for rule in ("shape", "white"):
    g[f"growth_{rule}"] = rng.random(len(g)) - 0.05
    g[f"growth_inner_{rule}"] = g[f"growth_{rule}"] + 0.03
  g.loc[g.g_d2.idxmax(), "g_d2"] = -np.inf

  f = g.drop_duplicates(["day", "clock", "design", "fit"])
  f = f.assign(kept=9, held=3, ok=True, error="", ms=1.0)
  e = range(len(TIMES))
  s = pd.MultiIndex.from_product([days, levels["clock"], [MAIN], e])
  s = s.set_names(["day", "clock", "fit", "e"]).to_frame(index=False)
  T = TIMES[s.e]
  atm = 0.2 * np.sqrt(T) * (1 + 0.01 * rng.random(len(s)))
  s = s.assign(**{"T": T}, tau=T, atm=atm, slope=0.02 - 0.02 / atm, curve=1)
  s = s.assign(snapshot=f"{name}/" + s.day, underlying=underlying, design="all")

  out = results / f"rules-{name}"
  out.mkdir()
  for table, t in dict(errors=x, gaps=g, fits=f, smiles=s).items():
    t.to_parquet(out / f"{table}.parquet")
  return report.load(results, name)


DAYS = [
  f"{day:%Y%m%d}" for day in pd.date_range("2025-05-07", periods=36, freq="3D")
]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
  return write_run(tmp_path_factory.mktemp("results"), "ndx", "NDX", DAYS)


def mean(x, rule, col, n="n"):
  """The mean over days of the mean error per quote, first taken for each of
  the three designs of the chain `cycle`."""
  part = "part" if "part" in x else "design"
  days = x[x.rule == rule].groupby("day")
  each = [
    [p[col].sum() / p[n].sum() for _, p in day.groupby(part)] for _, day in days
  ]
  return np.mean([np.mean(parts) for parts in each])


def test_levels_and_robustness(run):
  from datetime import date

  from experiments.benchmark import rules_report as report

  # Single weeks are the ISO weeks, and a block counts them from the first.
  days = pd.date_range("2024-12-23", "2026-01-15").strftime("%Y%m%d")
  week = [date.fromisoformat(d).isocalendar()[:2] for d in days]
  number = {w: i for i, w in enumerate(dict.fromkeys(week))}
  for size in (1, 4, 13):
    want = [number[w] // size for w in week]
    assert report.blocks(days, size).tolist() == want

  x = run[0]
  main = x[(x.clock == "trading") & (x.fit == MAIN)]
  far = main[main["T"] > 14 / 365]
  assert set(far.e) == {12, 18}
  for unit, n in (("", "n"), ("vol_", "n_vol"), ("in_", "n")):
    tab = report.levels(main, unit)
    assert set(tab.index.get_level_values("design")) == set(report.DESIGNS)
    for design in report.DESIGNS:
      y = far[far.design == design]
      for level, a, b in (
        ("linear", "err", "err"),
        ("power", "power", "power"),
        ("own", "own", "own"),
        ("usual", "power", "err"),
      ):
        r, a = tab.loc[(design, level)], mean(y, "rays", unit + a, n)
        b = mean(y, "strike", unit + b, n)
        assert (r.rays, r.strike) == pytest.approx((a, b), rel=1e-12)
        assert r.change == pytest.approx(a / b - 1, rel=1e-9)
        assert r["diff"] == pytest.approx(a - b, rel=1e-9)
        assert r.days == len(DAYS)

  # Against every rule, beyond two weeks and within them.
  for unit in ("", "mid_"):
    tab = report.against(main, unit)
    assert len(tab) == 5 * 2 * len(report.ORDER)
    for span, y in (("beyond 14d", far), ("within 14d", main[main.e == 6])):
      y = y[y.design == "thin-0.4"]
      for name, rule, level in (
        ("usual", "strike", "err"),
        ("strike", "strike", "power"),
        ("white", "white", "power"),
      ):
        r = tab.loc[("thin-0.4", span, name)]
        a, b = mean(y, "rays", unit + "power"), mean(y, rule, unit + level)
        assert (r.rays, r.base) == pytest.approx((a, b), rel=1e-12)
        assert r.change_lo95 < r.change == pytest.approx(a / b - 1, rel=1e-9)

  tab = report.robust(x, "trading")
  assert list(tab.index.unique("design")) == report.DESIGNS
  every = x[(x.design == "thin-0.4") & (x["T"] > 14 / 365)]
  first, main = every.fit == MAIN, every.clock == "trading"
  for case, y in {
    "as scored": every[first & main],
    "single weeks": every[first & main],
    "second fit": every[(every.fit == SECOND) & main],
    "no fit": every[(every.fit == "none") & main],
    "other clock": every[first & ~main],
  }.items():
    r = tab.loc[("thin-0.4", case)]
    usual, strike = mean(y, "strike", "err"), mean(y, "strike", "power")
    rays = mean(y, "rays", "power")
    want = usual, strike, rays, rays / usual - 1, rays / strike - 1
    got = r[["usual", "strike", "rays", "change", "same"]]
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert r.change_lo95 < r.change < r.change_hi95
  # An expiry has one weight: the mean of the means over the expiries.
  y = every[first & main & (every.rule == "rays")]
  each = y.groupby(["day", "e"])[["power", "n"]].sum()
  r = tab.loc[("thin-0.4", "one weight per expiry")]
  assert r.rays == pytest.approx((each.power / each.n).mean(), rel=1e-12)
  blocks = tab.loc["thin-0.4"].blocks
  assert blocks["single weeks"] == 4 * blocks["as scored"] == 16
  # The intervals of the claims draw single weeks, as the protocol says.
  for tab in (report.claims(x, run[1]), report.second(x, run[1])):
    assert set(tab.weeks.dropna()) == {16}


RAYS_D2 = "rays", "d2"


def test_negative_densities(run):
  from experiments.benchmark import rules_report as report

  x, g, *_ = run
  main = x[(x.clock == "trading") & (x.fit == MAIN)]
  tab, far = report.every_rule(main, g), main[main["T"] > 14 / 365]
  assert list(tab.index) == ["usual", *report.ORDER]
  assert tab.negative["rays"] == 0
  assert tab.negative.isna()["blend"]
  for rule in ("strike", "d2"):
    r = tab.loc[rule]
    bad = [q for q in g.to_dict("records") if q[f"g_{rule}"] < 0]
    assert r.pairs == len(g)
    assert r.negative == len(bad) > 0
    assert r.quoted == sum(q[f"quoted_{rule}"] for q in bad) > 0
    assert r.least == min(q[f"g_{rule}"] for q in bad)
    assert r.nearest == min(abs(q[f"z_{rule}"]) for q in bad)
    y = far[far.design == "thin-0.8"]
    assert r["thin-0.8"] == pytest.approx(mean(y, rule, "power"), rel=1e-12)
  assert tab.least["d2"] == -np.inf
  # The usual rule averages the same V^2 with other weights.
  assert tab.negative["usual"] == tab.negative["strike"]
  y = far[far.design == "thin-0.8"]
  assert tab["thin-0.8"]["usual"] == pytest.approx(mean(y, "strike", "err"))


def test_violations_count_two_expiries_once(run):
  from experiments.benchmark import rules_report as report

  g = run[1]
  tab = report.distinct(g)
  for rule, what, where, value in (
    ("d2", "density", "everywhere", g.g_d2),
    ("strike", "density", "quoted", g.g_strike.where(g.quoted_strike)),
    ("strike", "density", "inner", g.inner_strike),
    ("white", "growth", "everywhere", g.growth_white),
    ("shape", "growth", "inner", g.growth_inner_shape),
  ):
    r, least = tab.loc[(rule, what, where)], {}
    for q, x in zip(g.itertuples(), value):
      pair = q.snapshot, q.T0, q.T1
      least[pair] = np.fmin(least.get(pair, np.inf), x)
    assert len(g) > r.of == len(least)
    assert r["rows"] == (value < -1e-9).sum()
    for size in (1e-9, 1e-3, 1e-2):
      n = sum(x < -size for x in least.values())
      assert r[f"below {size:g}"] == n > 0
    assert r["rows"] >= r["below 1e-09"]
    assert r["least"] == min(least.values())
  r = tab.loc[("d2", "density", "everywhere")]
  assert r["rows"] > r["below 1e-09"]
  # The count of the other table, and rules without a check have no row.
  assert tab.loc[("d1", "density", "everywhere"), "rows"] == (g.g_d1 < 0).sum()
  names = tab.index.get_level_values
  assert "blend" not in names("rule")
  assert set(names("rule")[names("what") == "growth"]) == {"shape", "white"}
  # Runs from before have no values at quoted strikes only.
  old = g.drop(columns=[c for c in g if "inner" in c or "growth" in c])
  part = tab[(names("what") == "density") & (names("where") != "inner")]
  pd.testing.assert_frame_equal(report.distinct(old), part)


def test_a_quote_without_a_price_is_no_error_of_zero(run):
  """A rule that does not converge for some quotes of a day has nan there
  (rules_run.py): its means are those of the other days, and it is counted."""
  from experiments.benchmark import rules_report as report

  x, g, *_ = run
  main = x[(x.clock == "trading") & (x.fit == MAIN)]
  assert not len(report.unpriced(main))
  lost, thin = DAYS[3:5], main.design == "thin-0.8"
  gone = main.day.isin(lost) & (main.rule == "d2") & thin
  # In one region of one expiry on each of the two days, at two levels.
  gone &= (main.e == 18) & (main.region == "wing")
  assert gone.sum() == 2
  y = main.assign(**{c: main[c].mask(gone) for c in ("power", "in_power")})
  rest = main[~main.day.isin(lost)]
  for value in ("err", "power", "in_power"):
    for by in (("design",), ("design", "maturity"), ("design", "region")):
      got, full, part = (report.table(q, value, by) for q in (y, main, rest))
      where = got.index.get_level_values("design") == "thin-0.8"
      if len(by) > 1:
        where &= got.index.get_level_values(1).isin(["wing", ">180d"])
      where &= value != "err"
      want = np.where(where, part.d2, full.d2)
      np.testing.assert_allclose(got.d2, want, rtol=1e-12)
      others = (tab.drop(columns="d2") for tab in (got, full))
      np.testing.assert_allclose(*others, rtol=1e-12)
  # Compared with another rule, both are averaged over the days of both.
  pair = report.paired(y, ["d2"], "power", report.overall)
  pair = pair[(pair.design == "thin-0.8") & (pair.level == "all")].iloc[0]
  one = rest[rest.design == "thin-0.8"]
  assert pair.days == len(DAYS) - 2
  got, want = (pair.rays, pair.base), (mean(one, r, "power") for r in RAYS_D2)
  assert got == pytest.approx(tuple(want), rel=1e-12)
  # The tables say how many expiries have no price.
  tab = report.unpriced(y)
  assert list(tab.index) == [("trading", MAIN, "thin-0.8", "d2")]
  assert tab.iloc[0].to_dict() == dict(err=0, power=2, own=0)
  tab = report.every_rule(y, g).unpriced
  assert tab.to_dict() == dict.fromkeys(["usual", *report.ORDER], 0) | {"d2": 2}


def test_straight_line_of_the_skew(run):
  from experiments.benchmark import rules_report as report

  s = run[3]
  tab = report.lines(s).loc["NDX"]
  assert list(tab.index) == [*report.MATURITY[1], "beyond 14d"]
  # The slopes of `write_run` give b = 0.02 V(0) - 0.02, a line in V(0), and
  # the correlation gives the distance from the one in V(0)^2.
  np.testing.assert_allclose(tab.rays, 0, atol=1e-10)
  assert (tab.closer == 1).all()
  far, want = s[(s["T"] > 14 / 365) & (s.clock == "trading")], []
  for _, q in far.groupby("day"):
    b = q.atm * q.slope
    miss = b.var(ddof=0) * (1 - np.corrcoef(q.atm**2, b)[0, 1] ** 2)
    want.append(100 * np.sqrt(miss / (b**2).mean()))
  assert tab.strike["beyond 14d"] == pytest.approx(np.median(want), rel=1e-6)
  assert (tab.days == len(DAYS)).all()


def write_local(results, name, days):
  """Errors of local volatilities, as those of rules_money.local, between -1
  and 1 for the usual rule and closer to zero along rays."""
  from experiments.benchmark import rules_money as money

  rng = np.random.default_rng(5)
  at = pd.MultiIndex.from_product(
    [days, money.SPARSE, [5, 8], money.Z, money.RULES_LOCAL],
    names=["day", "design", "e", "z", "rule"],
  )
  v = at.to_frame(index=False).assign(fit=MAIN, n=1, full=20.0)
  scale = np.where(v.rule == "rays", 0.5, 1)
  for col in money.COLUMNS:
    v[col] = scale * (2 * rng.random(len(v)) - 1)
  v.to_parquet(results / f"rules-local-{name}.parquet")
  return v


def test_claims_of_the_fourth_round(run, tmp_path):
  """Each line compares the columns that the protocol names."""
  from experiments.benchmark import rules_report as report

  x, g, *_ = run
  v = write_local(tmp_path, "ndx", DAYS)
  local = report.sizes(report.load_local(tmp_path, "ndx"))
  main = x[(x.clock == "trading") & (x.fit == MAIN)]
  far, v = main[main["T"] > 14 / 365], v.assign(**v[["err", "power"]].abs())
  tab = report.fourth(x, g, local)
  want = []
  for design in ("thin-0.4", "thin-0.8"):
    want.append(("4a", far[far.design == design], "power", "err"))
  for col in ("power", "own"):
    for design in ("thin-0.4", "thin-0.8"):
      want.append(("4b", far[far.design == design], col, col))
  want.append(("4c", main[main.design == "one-out"], "power", "err"))
  want.append(("4d", None, None, None))
  for design in ("thin-0.4", "thin-0.8"):
    want.append(("4e", v[v.design == design], "power", "err"))
  assert len(tab) == len(want)
  for r, (claim, y, a, b) in zip(tab.itertuples(), want):
    assert r.claim == claim
    assert r.passed
    if y is not None:
      got = mean(y, "rays", a), mean(y, "strike", b)
      assert (r.rays, r.strike) == pytest.approx(got, rel=1e-12)
      assert r.days == len(DAYS)
  assert not tab.duplicated(["claim", "on"]).any()
  # A gain below 10% fails, and so does one average with a negative density.
  y = x.assign(own=x.own.where(x.rule != "rays", x.own * 2.4))
  bad = g.inner_rays.where(g.index != 7, -1)
  tab = report.fourth(y, g.assign(inner_rays=bad), local)
  assert tab.on[~tab.passed].str.contains("own level|gaps").all()
  assert (~tab.passed).sum() == 3
  # Without local volatilities of the second fit its claim on them fails.
  tab = report.fourth(x, g, local, SECOND).set_index("claim")
  assert (tab.days["4e"] == 0).all()
  assert not tab.passed["4e"].any()


def test_a_claim_without_data_does_not_pass(run):
  """Development data of the coins have no hidden expiry within two weeks on
  the full chain, on which the claim (3a) is."""
  from experiments.benchmark import rules_report as report

  x, g, *_ = run
  want = report.third(x, g)
  tab = report.third(x[x.beyond | (x.design != "one-out")], g)
  assert list(tab.claim) == ["3a", "3b", "3b", "3c", "3c", "3d"]
  assert want.days[0] == len(DAYS)
  assert (tab.days[0], tab.passed[0]) == (0, False)
  assert tab.loc[0, ["rays", "strike", "change", "hi95"]].isna().all()
  assert tab.passed[1:].all()
  pd.testing.assert_frame_equal(tab[2::2], want[2::2])


def test_days_with_a_violation(run):
  """A surface fails if one of its pairs does, which a loop counts here."""
  from experiments.benchmark import rules_report as report

  g = run[1]
  tab = report.surfaces(g)
  names = {"g": "density everywhere", "inner": "density inner"}
  names |= {"growth": "growth everywhere", "growth_inner": "growth inner"}
  for rule in ("d1", "white"):
    for (clock, fit, design), part in g.groupby(["clock", "fit", "design"]):
      r = tab.loc[(clock, fit, design, rule)]
      assert r.days == len(DAYS)
      for col, name in names.items():
        for size, text in ((1e-9, "1e-09"), (1e-3, "0.001")):
          if rule == "d1" and "growth" in col:
            assert np.isnan(r[f"{name} below {text}"])
            continue
          bad = {
            row.day
            for row in part.itertuples()
            if getattr(row, f"{col}_{rule}") < -size
          }
          share = len(bad) / len(DAYS)
          assert r[f"{name} below {text}"] == pytest.approx(share)
  assert (
    tab.xs("rays", level="rule")["density everywhere below 1e-09"] == 0
  ).all()


def test_whites_rule_with_a_test(run):
  """The errors of White's rule on the pairs that pass and of rays on the
  others, which a loop puts together here."""
  from experiments.benchmark import fallback

  x, g, *_ = run
  x = x[(x.clock == "trading") & (x.fit == SECOND)]
  bad = {
    (r.day, r.design, r.T0, r.T1)
    for r in g[(g.clock == "trading") & (g.fit == SECOND)].itertuples()
    if min(r.inner_white, r.growth_inner_white) < -1e-9
  }
  tab = fallback.table(x, g)
  for design in ("thin-0.4", "cycle"):
    far = x[(x.design == design) & x.beyond]
    fails = [
      (r.day, r.part, r.T0, r.T1) in bad for r in far.itertuples(index=False)
    ]
    assert 0 < np.mean(fails) < 1
    for name, safe in (("white-or-rays", "rays"), ("white-or-rays-log", None)):
      safe = safe or "rays-log"
      mix = far[far.rule == np.where(fails, safe, "white")].assign(rule="mix")
      r = tab.loc[(design, "beyond 14d", name)]
      assert (r.mix.sub(mean(mix, "mix", "power")).abs() < 1e-12).all()
      for rule in ("white", "rays"):
        want = mean(far, rule, "power")
        assert r.base[rule] == pytest.approx(want)
        assert r.change[rule] == pytest.approx(r.mix[rule] / want - 1)
  # Every pair with an error needs its check, and one only.
  with pytest.raises(ValueError, match="no check"):
    fallback.table(x, g[(g.fit != SECOND) | (g.day != DAYS[0])])
  with pytest.raises(ValueError, match="two checks"):
    fallback.table(x, pd.concat([g, g[:1]]))


def test_the_rule_of_a_pair_from_one_day_to_the_next():
  from experiments.benchmark import fallback

  # Three expiries on four days: a Friday, the Monday after it, Tuesday, and a
  # day more than four days later.
  ends = [pd.Timestamp(f"2025-{x} 21:00") for x in ("04-17", "05-16", "06-20")]
  days = ["20250307", "20250310", "20250311", "20250318"]
  fails = [(1, 0), (0, 0), (0, 1), (1, 1)]
  rows = []
  for day, bad in zip(days, fails, strict=True):
    # The clocks in New York change on 9 March.
    now = pd.Timestamp(f"{day}T{'21' if day < '20250309' else '20'}1500")
    T = [(end.value - now.value) / (365 * 86400e9) for end in ends]
    for i, b in enumerate(bad):
      rows.append(
        dict(
          snapshot=f"snapshots/spx/SPX_thetadata_{now:%Y%m%dT%H%M%S}Z.parquet",
          **dict(day=day, T0=T[i], T1=T[i + 1]),
          **dict(inner_white=1.0, growth_inner_white=-b),
        )
      )
  g = pd.DataFrame(rows).assign(clock="trading", fit=MAIN, design="all")
  want = dict(chains=4, chains_fail=0.75, pairs=8, pairs_fail=0.5)
  want |= dict(followed=4, changed=0.5, nights=2, nights_changed=1.0)
  by = ["fit", "design"]
  r = fallback.days(g, by).loc[(MAIN, "all")]
  assert r.to_dict() == pytest.approx(want)
  # Two designs of one chain count as two days each, and other names apart.
  two = [g.assign(design=f"cycle-{i}") for i in (1, 2)]
  r = fallback.days(pd.concat(two), by).loc[(MAIN, "cycle")]
  assert r.to_dict() == pytest.approx(
    {k: 2 * x if isinstance(x, int) else x for k, x in want.items()}
  )
  # An expiry of a stock is a day, whatever the hour of the close in UTC.
  one = g.drop(columns="snapshot").assign(window="before", announcement="ON 1")
  other = one.assign(announcement="ON 2", growth_inner_white=0.0)
  r = fallback.days(pd.concat([one, other]), by).loc[(MAIN, "all")]
  assert (r.followed, r.changed, r.nights) == (8, 0.25, 4)


def write_money(results, name, days):
  """Prices of products, as those of rules_money.money, at random."""
  from experiments.benchmark import rules_money as money

  quoted = [("digital", z) for z in (-1, 0, 1)] + [("variance", 0)]
  priced = [*quoted, *(("local", z) for z in money.Z)]
  what = [("market", "", *p) for p in [*quoted, ("volatility", 0)]]
  for rule in money.RULES_MONEY:
    more = priced + [("forward", 0)] * (rule in money.RULES_FORWARD)
    what += [(rule, level, *p) for level in money.LEVELS for p in more]
  what = pd.DataFrame(what, columns=["rule", "level", "product", "z"])
  at = pd.MultiIndex.from_product(
    [days, money.DESIGNS, [5, 8]], names=["day", "design", "e"]
  )
  m = at.to_frame(index=False).merge(what, how="cross")
  m["value"], m["half"] = np.random.default_rng(7).random((2, len(m)))
  m = m.assign(snapshot=f"{name}/" + m.day, T=0.5)
  m.to_parquet(results / f"rules-money-{name}.parquet")


@pytest.fixture(scope="module")
def reported(tmp_path_factory):
  """The report on two runs with all columns: its folder, the tables that
  rules_tex.write gets, both runs, and the local volatilities of the first."""
  from experiments.benchmark import rules_report, rules_tex

  out = tmp_path_factory.mktemp("reported")
  days = DAYS[14:24]  # from 18 June to 15 July
  ndx = write_run(out, "ndx", "NDX", days)
  btc = write_run(out, "btc-test", "BTC", days)
  local = write_local(out, "ndx", days)
  write_local(out, "btc-test", days)
  write_money(out, "ndx", days)
  tabs = {}
  data = ["ndx", "btc-test:calendar", "btc-test"]
  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(rules_tex, "write", lambda t, tex: tabs.update(t))
    rules_report.main(out, data, out / "report", out / "tables")
  return out / "report", tabs, ndx, btc, local


def test_report_on_runs_with_all_columns(reported):
  folder, _, (x, g, *_), (_, h, *_), v = reported
  tab = {
    f.stem: pd.read_csv(f, dtype={"since": str}) for f in folder.glob("*.csv")
  }
  # The fourth round is on the new market only, on all days and on late ones.
  t = tab["fourth"]
  assert set(t.data) == {"ndx"}
  late = t[t.since == "20250701"]
  assert len(late) == 10
  assert len(t) == 20
  thin = main_rows(x, "thin-0.4")
  thin = thin[(thin.clock == "trading") & (thin.day >= "20250701")]
  assert late.rays.iloc[0] == pytest.approx(mean(thin, "rays", "power"))
  assert late.days.iloc[0] == thin.day.nunique() == 5

  # One data set is a part of another one: the pairs count once.
  t = tab["densities_all"].set_index("Unnamed: 0")
  assert (t.pairs == len(g) + len(h)).all()
  assert t.negative["strike"] == (g.g_strike < 0).sum() + (h.g_strike < 0).sum()
  t = tab["reach"].set_index(["data", "fit"])
  part = h[(h.clock == "calendar") & (h.fit == SECOND)]
  cols = ["near", "reach", "reach_quoted"]
  got = t.loc[("btc-test:calendar", SECOND)]
  np.testing.assert_allclose(got[cols], part[cols].max())
  assert got.pairs == len(part)

  one = v[(v.design == "thin-0.8") & (v.z == -1)]
  got = tab["local_signed"].set_index(["data", "design", "z"])
  got = got.loc[("ndx", "thin-0.8", -1)]
  assert got.usual == pytest.approx(mean(one, "strike", "err"))
  assert got.rays == pytest.approx(mean(one, "rays", "power"))
  t = tab["local_rules"].set_index(["data", "design"]).loc[("ndx", "cycle")]
  one = v[v.design.str.startswith("cycle")]
  one = one.assign(power=one.power.abs(), err=one.err.abs())
  assert t.rays == pytest.approx(mean(one, "rays", "power"))
  assert t.usual == pytest.approx(mean(one, "strike", "err"))
  assert set(tab["money"].data) == {"ndx"}


def cells(folder, name):
  """The rows of a file as lists of cells. All fill the same columns."""
  lines = (folder / f"{name}.tex").read_text().splitlines()
  rows = [r.partition(r"\\")[0] for r in lines if r != r"\addlinespace"]
  width = {
    r.count("&") + sum(int(n) - 1 for n in re.findall(r"multicolumn{(\d)}", r))
    for r in rows
  }
  assert len(width) == 1
  return [[c.strip() for c in r.split("&")] for r in rows]


# Usual rule, equal strike and rays: their names and levels in a run.
THREE = ("strike", "err"), ("strike", "power"), ("rays", "power")


def test_rows_have_the_numbers_of_the_report(reported, tmp_path):
  from experiments.benchmark import rules_report as report
  from experiments.benchmark import rules_tex as tex

  _, tabs, (x, *_), (y, *_), _ = reported
  tex.write(tabs, tmp_path)
  main = x[(x.clock == "trading") & (x.fit == MAIN)]
  far, thin = main[main.beyond], main[main.design == "thin-0.8"]
  file = tmp_path / "data-ndx.tex"
  assert file.read_text() == f"{main.day.nunique()} & {len(TIMES)}\n"

  part = far[(far.design == "monthlies") & (far.region == "wing")]
  usual, strike, rays = (mean(part, *at) for at in THREE)
  row = cells(tmp_path, "monthly-ndx")[2]
  assert row[1:4] == [f"{e:.3f}" for e in (usual, strike, rays)]
  assert row[4].startswith(f"${100 * (rays / usual - 1):.0f}$ [$-")
  assert row[5].startswith(f"${100 * (rays / strike - 1):.0f}$ [$-")

  # The hidden expiries are in three of the four classes of maturity.
  rows = cells(tmp_path, "prices-ndx")
  first = [c for d in report.DESIGNS for c in (tex.CHAINS[d], "", "")]
  assert [r[0] for r in rows] == first
  for row, at in zip(rows[12:], THREE):
    want = [f"{mean(thin[thin.e == e], *at):.3f}" for e in (6, 12, 18)]
    assert row[2:] == [*want[:2], "--", want[2]]

  y = y[(y.fit == MAIN) & (y.design == "thin-0.8") & ~y.beyond]
  row = cells(tmp_path, "weekends")[2]
  assert row == ["", "factor $5$"] + [
    f"{mean(y[y.clock == clock], *at):.3f}"
    for clock in ("calendar", "trading")
    for at in THREE
  ]

  thin = thin[thin.beyond]
  row = [f"{mean(thin, r, f'vol_{c}', 'n_vol'):.2f}" for r, c in THREE]
  row += [f"{100 * mean(thin, r, f'in_{c}'):.0f}" for r, c in THREE]
  assert cells(tmp_path, "points-ndx")[-1][2:] == row
  # White's rule beyond two weeks and within them, and distances to the mid.
  near = main[(main.design == "thin-0.8") & ~main.beyond]
  row, want = cells(tmp_path, "white-ndx")[-1], []
  for part in (thin, near):
    a, b = (mean(part, r, "power") for r in ("white", "rays"))
    want += [f"{a:.3f}", f"{b:.3f}", f"${100 * (b / a - 1):.0f}$ [$"]
  assert row[:2] == ["", "factor $5$"]
  assert len(row) == 8
  assert all(x.startswith(y) for x, y in zip(row[2:], want))
  # The other rules that exclude arbitrage, on the chain `cycle`.
  row = cells(tmp_path, "free-ndx")[2]
  part = far[far.design == "cycle"]
  assert part.part.nunique() == 3
  rays = mean(part, "rays", "power")
  assert row[:3] == ["", "cycle", f"{rays:.3f}"]
  assert len(row) == 7
  for cell, rule in zip(row[3:], report.FREE):
    change = 100 * (rays / mean(part, rule, "power") - 1)
    assert cell.startswith(f"${change:.0f}$ [$")
  row = cells(tmp_path, "mid-ndx")[-1]
  at = [
    ("strike", "err"),
    *((r, "power") for r in ("strike", "shape", "white")),
  ]
  want = [mean(thin, r, f"mid_{c}") for r, c in (*at, ("rays", "power"))]
  assert row[2:7] == [f"{e:.3f}" for e in want]
  for x, base in zip(row[7:], want):
    assert x.startswith(f"${100 * (want[-1] / base - 1):.0f}$ [$")
  # Pairs with a negative density, and distinct ones by size.
  rows, tab = cells(tmp_path, "violations"), tabs["distinct_all"]
  assert len(rows) == 8
  row = next(r for r in rows if r[0] == "$V$" and r[1] == "$d_1$")
  want = [
    f"{tab.loc[('d1', 'density', where), c]:,}"
    for where in ("everywhere", "quoted")
    for c in ("rows", "below 1e-09", "below 0.001", "below 0.01")
  ]
  assert row[3:] == want
  cases = [r[0] for r in cells(tmp_path, "robust-ndx")]
  assert cases == list(tex.CASES.values())
  assert len(cells(tmp_path, "regions-ndx")) == 3
  assert len(cells(tmp_path, "maturity-ndx")) == 14
  assert cells(tmp_path, "local-ndx")[1][-1].endswith(f" of {len(DAYS[14:24])}")
  every, few = (cells(tmp_path, f"money{x}-ndx") for x in ("", "-short"))
  assert len(every) == 8
  assert [r[1:] for r in few] == [every[i][1:] for i in (1, 3, 4, 5)]


def test_tables_of_the_additions(reported, tmp_path):
  """The Markdown of the protocol's last section has the numbers of the
  reports."""
  from experiments.benchmark import additions
  from experiments.benchmark import rules_report as report

  folder, tabs, *_ = reported
  (tmp_path / "rules-report").symlink_to(folder)
  # The report on single stocks, made up.
  (tmp_path / "stocks").mkdir()
  at = pd.MultiIndex.from_product(
    [["linear", "power", "own", "usual"], [MAIN], ["before"], ["next"]],
    names=["level", "fit", "window", "design"],
  )
  cols = ["base", "rays", "change", "change_lo95", "change_hi95"]
  one = pd.DataFrame(np.arange(20.0).reshape(4, 5) / 100, at, cols)
  one.to_csv(tmp_path / "stocks" / "levels.csv")
  one.to_csv(tmp_path / "stocks" / "levels_mid.csv")
  at = [(MAIN, w, "monthly", "strike") for w in ("before", "ordinary")]
  at = pd.MultiIndex.from_tuples(
    at, names=["fit", "window", "design", "against"]
  )
  # The local volatility: the change from the usual rule, and every rule.
  one.rename(index={"next": "monthly"}).to_csv(
    tmp_path / "stocks" / "local.csv"
  )
  rules = [r for r in additions.LOCAL if r not in ("usual", "rays")]
  local = pd.MultiIndex.from_product(
    [[MAIN], ["before"], ["monthly"], rules],
    names=["fit", "window", "design", "against"],
  )
  pd.DataFrame(dict(base=[1.0, 2.0, 3.0, 4.0]), local).to_csv(
    tmp_path / "stocks" / "local_rules.csv"
  )
  for i, name in enumerate(("rules_linear", "rules_power", "rules")):
    x = np.arange(4.0).reshape(2, 2) / 100 + i / 10
    pd.DataFrame(x, at, ["base", "rays"]).to_csv(
      tmp_path / "stocks" / f"{name}.csv"
    )
  closes = dict(closes=9, few=2, nothing_between=1, scored=6)
  at = pd.MultiIndex.from_tuples(
    [("calls", "ordinary")], names=["options", "window"]
  )
  pd.DataFrame(closes, at).to_csv(tmp_path / "stocks" / "monthly.csv")
  tabs["surfaces"].droplevel("data").to_csv(
    tmp_path / "stocks" / "surfaces.csv",
    index_label=["fit", "window", "design", "rule"],
  )
  pairs = tabs["distinct"].rename_axis(["fit", "rule", "what", "where"])
  pairs.to_csv(tmp_path / "stocks" / "distinct.csv")
  level = tabs["tested"].xs("beyond 14d", level="span").loc["ndx"]
  level.index = level.index.set_names("window", level="fit")
  score = pd.concat({MAIN: level}, names=["fit"])
  score = pd.concat(dict.fromkeys(report.LEVELS, score), names=["level"])
  score.to_csv(tmp_path / "stocks" / "tested.csv")
  often = tabs["tested_days"].loc[("ndx", "trading")]
  often.index = often.index.set_names("window", level="fit")
  often = pd.concat({MAIN: often}, names=["fit"])
  often.to_csv(tmp_path / "stocks" / "tested_days.csv")
  (tmp_path / "rules-log").mkdir()
  at = pd.MultiIndex.from_tuples(
    [("ndx", MAIN, "all")], names=["data", "fit", "design"]
  )
  shares = pd.DataFrame(dict(rays=1.0, log=0.875, pairs=1234), at)
  shares.to_csv(tmp_path / "rules-log" / "condition.csv")
  for name, *index in (
    ("designs", "window", "design"),
    ("theta", "window", "steep"),
    ("dates", "window", "first", "second"),
  ):
    at = pd.MultiIndex.from_tuples(
      [("before", *"xy"[: len(index) - 1])], names=index
    )
    count = dict(pairs=9, fail=3, share=1 / 3, theta=0.25, rise=0.5)
    count |= dict(slide=-0.55, growth=-0.05, z=1)
    pd.DataFrame(count, at).to_csv(
      tmp_path / "rules-log" / f"stocks_{name}.csv"
    )

  size = dict(pairs=9, fail=3, median=0.1, max=0.2, half=np.nan, above=0.25)
  at = pd.MultiIndex.from_tuples([("ndx", "all")], names=["data", "design"])
  pd.DataFrame(size | dict(asked=2, forced=0), at).to_csv(
    tmp_path / "rules-log" / "falls.csv"
  )
  count = pd.DataFrame(
    dict(window="before", side=["above", "below"], fail=[4, 9])
  )
  count.assign(otm=[3, 8], both=[3, 1]).to_csv(
    tmp_path / "rules-log" / "stocks_sides.csv", index=False
  )

  parts = additions.tables(tmp_path).split("**")
  assert len(parts) == 1 + 2 * (15 + 5 + 6)
  rows = {}
  for title, text in zip(parts[1::2], parts[2::2], strict=True):
    lines = [x for x in text.splitlines() if x]
    cells = [[c.strip() for c in x.strip("|").split("|")] for x in lines]
    assert len({len(row) for row in cells}) == 1  # with the head
    rows[title.partition(":")[0].partition(",")[0]] = cells[2:]
  assert rows["Closes with the monthly expiries kept"] == [
    ["calls", "ordinary", "9", "2", "1", "6"]
  ]
  assert rows["Every rule with the monthly expiries kept"] == [
    ["`rays`", *("0.010", "0.110", "0.210", "0.030", "0.130", "0.230")],
    ["`strike`", *("0.000", "0.100", "0.200", "0.020", "0.120", "0.220")],
  ]
  assert rows["Single stocks"] == [
    [
      "before results, *next*",
      *("0.000", "0.010", "+2% [+3%, +4%]"),
      *("0.050", "0.060", "+7% [+8%, +9%]"),
      *("0.100", "0.110", "+12% [+13%, +14%]", "+17% [+18%, +19%]"),
    ]
  ]
  assert rows["Error of the local volatility beyond two weeks"][-1] == [
    *("stocks", "monthly, before results", "0.15"),
    *("1.00", "2.00", "3.00", "4.00", "0.16", "+17% [+18%, +19%]"),
  ]
  here = ("ndx", "thin-0.4", "beyond 14d")
  tabs = {name: tab.sort_index() for name, tab in tabs.items()}
  found = rows["Rays against `white`"]
  row = next(r for r in found if r[:2] == ["`ndx`", here[1]])
  for i, name in ((2, "against"), (8, "against_linear"), (11, "against_own")):
    r = tabs[name].loc[(*here, "white")]
    assert row[i : i + 3] == additions.pair(tabs[name], (*here, "white"))
    assert row[i : i + 2] == [f"{r.base:.3f}", f"{r.rays:.3f}"]
  row = next(
    r for r in rows["Distance to the mid beyond two weeks"] if r[1] == here[1]
  )
  r = tabs["against_mid"].loc[here]
  assert row[2:7] == [
    *(f"{r.base[x]:.3f}" for x in ("usual", "strike", "shape", "white")),
    f"{r.rays['strike']:.3f}",
  ]
  assert row[7].startswith(additions.percent(r.change["usual"]))
  out = tabs["against"].loc[here]
  assert row[8::2] == [
    additions.percent(out.change[x]) for x in ("usual", "strike")
  ]
  found = rows["Rays against the other rules that exclude arbitrage"]
  row = next(r for r in found if r[:2] == ["`ndx`", here[1]])
  assert row[2] == f"{out.rays['strike']:.3f}"
  for i, rule in enumerate(("rays-variance", "normal", "quantiles", "greater")):
    r = out.loc[rule]
    assert row[3 + 2 * i] == f"{r.base:.3f}"
    assert row[4 + 2 * i] == additions.change(r)
  title = "Share of the days on which a surface has a violation"
  row = next(r for r in rows[title] if "`white`" in r)
  data, clock, fit, chain = (x.strip("`") for x in row[:4])
  r = tabs["surfaces"].loc[(data, clock, fit, chain, "white")]
  assert row[5:7] == ["10", f"{100 * r.iloc[1]:.1f}"]
  assert row[-1] == f"{100 * r.iloc[-1]:.1f}"
  row = next(r for r in rows["Violations of each rule"] if r[0] == "`d2`")
  r = tabs["distinct_all"].loc[("d2", "density", "everywhere")]
  assert row[1] == "density"
  assert row[2:4] == [f"{r[x]:,.0f}" for x in ("rows", "below 1e-09")]
  found = parts[
    2 * [p.startswith("White's") for p in parts[1::2]].index(True) + 2
  ]
  row = next(r for r in found.splitlines() if f"| `{MAIN}` | `thin-0.4` |" in r)
  row = [c.strip() for c in row.strip("|").split("|")]
  r = tabs["tested"].loc[("ndx", MAIN, "thin-0.4", "beyond 14d")]
  mix, log = (r.loc[f"white-or-rays{x}"] for x in ("", "-log"))
  assert row[3:7] == [
    f"{x:.3f}"
    for x in (*mix.base[["white", "rays"]], mix.mix.iloc[0], log.mix.iloc[0])
  ]
  assert row[7:9] == [additions.change(mix.loc[x]) for x in ("rays", "white")]
  r = tabs["tested_days"].loc[("ndx", "trading", MAIN, "thin-0.4")]
  assert row[9:11] == [f"{100 * x:.1f}%" for x in (r.chains_fail, r.pairs_fail)]
  title = (
    "Pairs of neighbors that satisfy the condition for averages along rays"
  )
  assert rows[title] == [
    ["`ndx`", f"`{MAIN}`", "`all`", "1,234", "100.0%", "87.5%"]
  ]
  row = [*("9", "3", "33.3%", "0.25", "0.50"), *("\u22120.55", "\u22120.05")]
  title = "How far the total variance of White's rule falls"
  assert rows[title] == [
    [
      "`ndx`",
      "`all`",
      "9",
      "3",
      "0.100",
      "0.200",
      "\u2013",
      "25.0%",
      "2",
      "0",
    ]
  ]
  assert rows["Where it fails"] == [
    ["before", "above", "4", "3", "3"],
    ["before", "below", "9", "8", "1"],
  ]
  assert rows["Where White's rule fails between quotes on single stocks"] == [
    ["before", "x", "y", *row]
  ]


def test_every_table_that_the_paper_reads(reported, tmp_path):
  """The files that the article and its supplement read, from the data sets of
  the command in src/experiments/README.md."""
  from experiments.benchmark import rules_tex as tex
  from experiments.benchmark.rules import RULES

  _, tabs, (x, g, *_), (y, h, *_), _ = reported
  spx = ["spx-dev", "spx-2023-24", "spx-2026", "spx-test"]
  coins = ["btc-test", "eth-test", "btc-2022-24", "eth-2022-24"]
  every = [*spx, "ndx", "rut", *coins]
  # Each has the tables of one of the two runs.
  like = {ds: "btc-test" if ds in coins else "ndx" for ds in every}
  like |= {f"{ds}:calendar": "btc-test:calendar" for ds in coins}

  def copied(tab):
    if "data" in tab:
      parts = [tab[tab.data == one].assign(data=ds) for ds, one in like.items()]
    elif "data" in tab.index.names:
      parts = [
        tab.loc[[one]].rename(index={one: ds}, level="data")
        for ds, one in like.items()
        if one in tab.index
      ]
    else:
      return tab
    return pd.concat(parts)

  tex.write({name: copied(tab) for name, tab in tabs.items()}, tmp_path)
  main = ["spx-2023-24", "spx-2026", "ndx", "rut", "btc-2022-24", "eth-2022-24"]
  names = dict(
    data=every,
    levels=like,
    same=every,
    points=main,
    robust=main,
    regions=main,
    monthly=spx,
    local=main,
    lines=every,
    maturity=["spx-dev", "spx-2023-24", "spx-2026"],
    prices=["btc-2022-24", "eth-2022-24"],
    money=["spx-2023-24", "spx-2026"],
  )
  want = {f"{kind}-{ds}" for kind, sets in names.items() for ds in sets}
  want |= {"claims-1", "claims-2", "claims-3", "claims-4"}
  want |= {"money-short-spx-2026", "weekends", "rules"}
  assert len(want) == 86
  want = {name.replace(":", "-") for name in want}
  assert want <= {f.stem for f in tmp_path.glob("*.tex")}

  # The lines of the rounds: 5 + 3, 6 + 4, 6 + 6 and 10 + 10.
  lines = [len(cells(tmp_path, f"claims-{i}")) for i in (1, 2, 3, 4)]
  assert lines == [8, 10, 12, 20]
  assert len(cells(tmp_path, "weekends")) == 4 * 3
  # Every rule has a row of twelve columns: three with its name, its errors on
  # the chains of two data sets, and the pairs with a negative density, for the
  # averages that have one at each weight.
  got = {" & ".join(r[:-9]): r[-9:] for r in cells(tmp_path, "rules")}
  labels = {r: label for block in tex.RULES for r, label in block.items()}
  assert set(got) == {labels[r] for r in ("usual", *RULES)}
  far = [q[q.beyond & (q.fit == MAIN) & (q.clock == "trading")] for q in (x, y)]
  pairs = pd.concat([g, h])
  for name, rule, col in (("usual", "strike", "err"), ("d1", "d1", "power")):
    bad = pairs[pairs[f"g_{rule}"] < 0]
    want = [
      f"{mean(q[q.design == design], rule, col):.3f}"
      for q in far
      for design in ("one-out", "monthlies", "thin-0.4", "thin-0.8")
      if (q.design == design).any()
    ]
    want += [f"{len(bad)}", f"{bad[f'quoted_{rule}'].sum()}"]
    assert got[labels[name]] == want
  assert got[labels["blend"]][-2:] == ["--", "--"]
  # The chain `cycle` has a table of its own, with the indexes only.
  got = {" & ".join(r[:3]): r[3:] for r in cells(tmp_path, "rules-cycle")}
  error = mean(far[0][far[0].design == "cycle"], "d1", "power")
  assert got[labels["d1"]] == 6 * [f"{error:.3f}"]


def test_rows_of_the_claims():
  from experiments.benchmark import rules_tex as tex

  line = dict(rays=0.3071, strike=0.604, change=-0.4916, better=988, days=1096)
  near = "full chain, within 14 days, trading against calendar time"
  tab = pd.DataFrame(
    [
      dict(line, claim="2a", on="thin-0.4, beyond 14 days", passed=True),
      dict(line, claim="3a", on=near, change=0.004, passed=False),
      dict(line, claim="3c", on="full chain", passed=True),
      dict(claim="3d", on="58246 gaps, 0 failures", passed=True),
      dict(claim="3d", on="3772 gaps, 1 failures", passed=False),
    ]
  ).assign(data="btc-2022-24")
  assert list(tex.claims(tab, ["btc-2022-24"])) == [
    r"(a) & bitcoin & factor $2.2$ & beyond 2 weeks & usual rule & 0.307"
    r" & 0.604 & $-49$ & 988 of 1,096 & yes\\",
    r"(a) & bitcoin & full & within 2 weeks & calendar time & 0.307"
    r" & 0.604 & $0$ & 988 of 1,096 & \textbf{no}\\",
    r"(c) & bitcoin & full & all & equal strike & 0.307"
    r" & 0.604 & $-49$ & 988 of 1,096 & yes\\",
    r"(d) & bitcoin & \multicolumn{7}{l}{58,246 pairs of smiles, no failures}"
    r" & yes\\",
    r"(d) & bitcoin & \multicolumn{7}{l}{3,772 pairs of smiles, 1 failure}"
    r" & \textbf{no}\\",
  ]
  # The fourth round has a second outcome, on the days since July 2025.
  tab = pd.DataFrame(
    [
      dict(line, claim="4b", on="thin-0.8, beyond 14 days, own level"),
      dict(claim="4d", on="640 gaps, 0 failures"),
    ]
  ).assign(data="ndx", since="", passed=True)
  late = tab.assign(since="20250701", passed=False, change=tab.change + 0.4)
  assert list(tex.claims(pd.concat([tab, late]), ["ndx"])) == [
    r"(b) & Nasdaq-100 & factor $5$ & equal strike, hidden level & 0.307"
    r" & 0.604 & $-49$ & 988 of 1,096 & yes & $-9$ & \textbf{no}\\",
    r"(d) & Nasdaq-100 & \multicolumn{6}{l}{640 pairs of smiles, no failures}"
    r" & yes &  & \textbf{no}\\",
  ]


def test_formats_of_the_rows():
  from experiments.benchmark import rules_tex as tex

  assert [tex.pct(x) for x in (-0.004, 0.018, -0.12)] == [
    "$0$",
    "$+2$",
    "$-12$",
  ]
  assert tex.fixed([1.0006, float("nan")]) == ["1.001", "--"]
  r = pd.Series(dict(change=-0.1, change_lo95=-0.253, change_hi95=0.02))
  assert tex.change(r) == "$-10$ [$-25$, $+2$]"
  assert tex.change(r * np.nan) == "--"
  at = pd.MultiIndex.from_product(
    [
      ["one-out", "thin-0.4"],
      ["digital", "variance", "forward", "local"],
      range(-2, 3),
    ]
  )
  tab = pd.DataFrame(
    {
      c: np.arange(len(at)) + i / 4
      for i, c in enumerate(["half", "size", "shape", "blend"])
    },
    at,
  )
  rows = list(tex.money(tab, tex.PRODUCTS))
  assert rows[3] == (
    "Variance swap & 7.00 & 7.25 & 27.00 & 27.25 & 27.50 & 27.75\\\\"
  )
  assert rows[4] == tex.SPACE
  assert len(rows) == 9
  # Blocks of rules are apart, and a row says where its rule has no price.
  at = pd.MultiIndex.from_product([["a"], ["bass", "rays", "usual"]])
  tab = pd.DataFrame({"one-out": [0.5, 1, 2], "unpriced": [3, 0, 0]}, at)
  rows = list(tex.rules(tab, [("a", "one-out")], None))
  assert rows[1] == rows[3] == tex.SPACE
  assert rows[2] == "$V$ & $k/V$ & yes & 1.000\\\\"
  assert rows[4].endswith("0.500\\\\ % 3 hidden expiries without a price")
  assert len(rows) == 5


def main_rows(x, design):
  """The rows of a design scored beyond two weeks, with the main fit."""
  return x[(x.fit == MAIN) & (x.design == design) & x.beyond]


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
  # The straight lines between quotes are no smiles to check.
  assert set(f.fit) - set(g.fit) == {"none"}
  assert len(g) == (f.kept[f.fit != "none"] - 1).sum()
  assert set(x.rule) == set(rules_report.ORDER)
  # The same quotes for every rule.
  n = x.groupby(["snapshot", "fit", "design", "e", "region", "rule"]).n.sum()
  assert (n.unstack("rule").nunique(axis=1) == 1).all()
  # Every date shares its own quotes: both markets are of one day.
  main = x[(x.fit == MAIN) & (x.design == "one-out")]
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
    g[g.fit == MAIN].ok.all() and (g[g.fit == MAIN].g > -1e-9).all()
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
  r = x[(x.fit == MAIN) & (x.design == "thin-0.8") & (x.rule == "rays")]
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
  # Without arbitrage only: here the variance falls in time.
  price = money.surface("rays", hi, lo, times, "linear")
  assert np.isfinite(price(0.9, k)).all()
  with pytest.raises(FloatingPointError, match="falls in time"):
    money.transition(price, np.array([0.9, 1.2, 1.5]), np.linspace(-1, 1, 9))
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
  # A variance that falls with time has none, and neither has a negative
  # density, here from a smile that is too concave at the money.
  assert (money.dupire(both[::-1], times, k, h) == 0).all()

  def bent(t, k):
    return t * (0.04 - 3 * k * k)

  k = np.zeros(1)
  both = np.array([[bent(t, k + s * h) for s in (-1, 0, 1)] for t in times])
  assert money.dupire(both, times, k, h) == money.dupire(
    both[::-1], times, k, h
  )
  assert money.dupire(both, times, k, h) == 0
  local = money.local_variance(
    lambda t, k: black.otm(k, bent(t, k)), 1.0, k, 0.01, (0.5, 1.5)
  )
  assert np.isnan(local).all()


def test_a_rule_that_fails_has_no_local_volatility(gaps, monkeypatch):
  from experiments.benchmark import rules_money as money

  def fail(*_):
    raise ArithmeticError("no date")

  lo, hi = gaps[1][2]
  tau = np.array([1, 1.3, 1.6, 2])
  args = [lo, lo, hi, hi], tau, 1, np.array([0, 3]), [lo, hi]
  want = pd.DataFrame(money.local_expiry(*args)).set_index("rule")
  monkeypatch.setitem(money.RULES, "normal", fail)
  got = pd.DataFrame(money.local_expiry(*args)).set_index("rule")
  assert got.loc["normal", ["err", "power", "own"]].isna().all(axis=None)
  pd.testing.assert_frame_equal(got.drop("normal"), want.drop("normal"))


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
  flat = [
    Smile(fam, [a, *np.zeros(fam.size)], time=t)
    for a, t in zip(np.sqrt(w), tau)
  ]
  ends = np.array([0, 6])
  x = errors(flat, tau, 3, ends, [flat[0], flat[6]])
  # The closest dates that are far enough from 2 are 1.5 and 2.6.
  full = 100 * np.sqrt((w[5] - w[1]) / 1.1)
  np.testing.assert_allclose(x.full, full)
  # The average of the normal volatilities of two flat smiles is not flat.
  x = x[x.index.get_level_values("rule") != "normal"]
  linear = 100 * np.sqrt((w[6] - w[0]) / 3)
  np.testing.assert_allclose(x.full + x.err, linear, rtol=1e-6)
  p = np.log(w[6] / w[0]) / np.log(4)
  power = 100 * np.sqrt(w[0] * (2.6**p - 1.5**p) / 1.1)
  np.testing.assert_allclose(x.full + x.power, power, rtol=1e-6)
  np.testing.assert_allclose(x.own, 0, atol=1e-5)
  # The own level stays between those of the kept smiles.
  x = errors(flat, tau, 3, ends, [flat[0], flat[4]])
  x = x[x.index.get_level_values("rule") != "normal"]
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


def test_products_at_a_hidden_expiry(monkeypatch):
  """One market: every rule prices what the market does, next to its price."""
  from experiments.benchmark import rules_money as money
  from experiments.benchmark.__main__ import load

  # A rule that joins the evaluation later is not priced here.
  monkeypatch.setitem(money.RULES, "later", None)
  key = "syn/skew/base/0"
  x = pd.DataFrame(money.money(load(key), key))
  assert set(x.rule) == {"market", *money.RULES_MONEY}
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
  # Two markets of one date share its mean, as in the evaluation.
  both = pd.concat([x, x.assign(snapshot="B", value=x.value + 1)])
  double = money.summary(both)
  np.testing.assert_allclose(double.rays, tab.rays + 0.5)
  assert (tab.none == 0).all()
  assert (double.n == 2 * tab.n).all()
  # The nearest hidden expiries have no price along rays.
  lost = x.e.isin(x[x["T"] > 14 / 365].groupby("design").e.min())
  lost = money.summary(x.assign(value=x.value.mask(lost & (x.rule == "rays"))))
  assert (lost.none > 0).all()
  assert (lost.n == tab.n).all()
  np.testing.assert_allclose(double["size"], tab["size"])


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
  assert (x.groupby(["fit", "design", "e", "z", "rule"]).size() == 1).all()
  one = pd.DataFrame(money.local(load(key), key, [MAIN]))
  both = x[x.fit == MAIN].reset_index(drop=True)
  pd.testing.assert_frame_equal(one, both, check_dtype=False)
  assert {*x.fit} == {MAIN, SECOND}
  assert np.isfinite(x[["full", "err", "power", "own"]]).all(axis=None)
  # The usual rule and normal volatility have the largest errors on this
  # market.
  x = x[x.rule != "normal"]
  size = x[["err", "power", "own"]].abs()
  size = size.groupby([x.fit, x.design, x.rule]).mean()
  assert (size.power.unstack().idxmax(axis=1) == "strike").all()
  y = pd.DataFrame(score(load(key), key)[0])
  y = y[(y["T"] > money.BEYOND) & y.design.str.startswith("thin")]
  at = ["design", "e", "T", "T0", "T1"]
  a, b = (t[at].drop_duplicates().sort_values(at[:2]) for t in (x, y))
  np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())


def test_products_leave_out_what_the_evaluation_does(monkeypatch):
  """A day with two expiries at one time and a fit without a solution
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
    m.setattr(money, "smiles_of", fails(Rejected("refused")))
    assert money.money(market, key) == money.local(market, key) == []
  time = next(iter(money.clocks(market).values())).copy()
  time[1] = time[0]
  monkeypatch.setattr(money, "clocks", lambda _: {"trading": time})
  assert money.money(market, key) == money.local(market, key) == []
