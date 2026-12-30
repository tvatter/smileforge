"""Tests of the smiles that are fitted again (rules_log.py). Skipped without
the benchmark dependencies."""

import copy

import numpy as np
import pytest
from scipy.optimize import brentq

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import (  # noqa: E402
  rules,
  rules_log,
  rules_report,
  rules_run,
)
from experiments.benchmark.rules_run import MAIN, SECOND  # noqa: E402


def test_the_steepest_weight():
  rng = np.random.default_rng(3)
  v, t = np.exp(rng.normal(size=(2, 200))), rng.random((2, 200))
  v[:, :5], t[:, 5:10], t[0, 10:15] = 0.3, 0.4, 0.0
  s = np.linspace(0, 1, 4001)[:, None]
  x = v[0] ** (1 - s) * v[1] ** s * ((1 - s) * t[0] + s * t[1])
  got = rules_log.steepest(v, t)
  assert (got >= x.max(axis=0) - 1e-12).all()
  np.testing.assert_allclose(got, x.max(axis=0), rtol=1e-6)


def test_the_condition_from_its_definition(gaps):
  """The same with rays found one by one, differences for the derivatives and
  a grid of weights."""

  def on_ray(q, y):
    def at(y):
      k = brentq(lambda k: k - y * q(np.array([k]))[0][0], -400, 400)
      return k, q(np.array([k]))[0][0]

    (k, v), d, h = at(y), 1e-5, 1e-4
    t = (at(y + d)[1] - at(y - d)[1]) / (2 * d * v)
    w = q(k + h * np.array([-1.0, 0, 1]))[0] ** 2
    return v, t, (w[0] - 2 * w[1] + w[2]) / h**2

  s = np.linspace(0, 1, 101)
  for pair in gaps[1][::2]:
    lo, hi = (copy.copy(q) for q in pair)  # the quotes change below
    ends = lo.a * np.array([-1.4, 1.2])  # those of hi are further out
    lo.quoted, hi.quoted = ends, 9 * hi.a / lo.a * ends
    worst = 0.0
    for y in np.linspace(*ends / lo(ends)[0], 800):
      (v0, t0, c0), (v1, t1, c1) = (on_ray(q, y) for q in (lo, hi))
      bell = 0.0
      for v, t in ((v0, t0), (v1, t1)):
        h = 1 / (1 + y * t)
        top = 4 * np.exp(1 - 1 / h) if h < 1 else 8 * h / (h * h - 2 * h + 3)
        bell = max(bell, v * v / top)
      if min(y * t0, y * t1) > -1e-6 and min(c0, c1) > -1e-5:
        x = v0 ** (1 - s) * v1**s * ((1 - s) * t0 + s * t1)
        bell = min(bell, (x**2).max() / 4 + max(t0**2, t1**2))
      worst = max(worst, bell)
    got = rules_log.condition(lo, hi)
    # The rays of the module are many more.
    assert worst <= got * (1 + 3e-3)
    assert got <= worst * 1.02
    if got <= 1:  # what the condition is for
      assert rules.densities(lo, hi, ["rays-log"])["inner_rays-log"] > -1e-9
    hi.quoted = ends[1] * np.array([100.0, 101])  # no ray in common
    assert rules_log.condition(lo, hi) == -np.inf


def test_where_the_variance_grows_least(gaps):
  for lo, hi in gaps[1]:
    r = rules_log.slowest(lo, hi)
    want = rules.densities(lo, hi, ["white"])["growth_inner_white"]
    assert r["growth"] == pytest.approx(want, abs=1e-3)
    assert r["growth"] == pytest.approx(r["rise"] + r["slide"], abs=1e-12)
    # The derivative of the rule itself at this strike and time.
    s = 1e-3 if r["s"] == 0 else 1 - 1e-3
    k = r["z"] * lo.atm / np.sqrt(lo.time)

    def log_w(t, k, lo=lo, hi=hi):
      u = np.log(t / lo.time) / np.log(hi.time / lo.time)
      a, b = (q(np.array([k * np.sqrt(q.time / t)]))[0][0] for q in (lo, hi))
      return 2 * ((1 - u) * np.log(a) + u * np.log(b))

    t = lo.time ** (1 - s) * hi.time**s
    k, h = k * np.sqrt(t), 1e-4
    slope = (log_w(t * np.exp(h), k) - log_w(t * np.exp(-h), k)) / (2 * h)
    assert slope == pytest.approx(r["growth"], abs=5e-3)
    theta = 2 * np.log(hi.atm / lo.atm) / np.log(hi.time / lo.time)
    assert r["theta"] == pytest.approx(theta)


def crossing(lo, c, ratio):
  """A smile at a date later by this ratio that is steeper than lo, with nearly
  the same V(0), so that the two meet between the quotes."""
  b = 1.0001 * c * c * lo.b
  return rules.Smile(lo.family, [lo.a / c, *b], lo.quoted / c, ratio * lo.time)


@pytest.mark.parametrize(
  ("c", "ratio"), [(1.03, 1.1), (1.1, 1.02), (1.2, 1.02)]
)
def test_falls_next_to_a_crossing(gaps, c, ratio):
  """Where two smiles meet, the variance falls only on a sliver of strikes: on
  at most 1058 of the 400001 here, and on three in the last case."""
  lo = gaps[1][1][0]
  hi = crossing(lo, c, ratio)
  root = np.sqrt([lo.time, hi.time])
  ends = np.array([lo.quoted / root[0], hi.quoted / root[1]])
  x = np.linspace(ends[:, 0].max(), ends[:, 1].min(), 400001)

  def falling(x):
    ok = rules_log.clean(lo, hi, [x * r for r in root])
    growth = np.add(*rules_log.growth(x, lo, hi)).min(axis=0)
    return np.where(ok, growth, np.inf), ok

  growth, ok = falling(x)
  assert 0 < ok.sum() < len(x)
  bad = np.flatnonzero(growth < 0)
  assert 0 < len(bad) < 2000
  x = np.linspace(x[bad[0] - 1], x[bad[-1] + 1], 100001)
  growth = falling(x)[0]
  got = rules_log.slowest(lo, hi)["growth"]
  assert growth.min() * 1.001 < got <= growth.min() + 1e-12
  assert got <= rules.densities(lo, hi, ["white"])["growth_inner_white"] + 1e-9
  # The largest fall, from a grid of paths that start on this sliver. The
  # strike is fixed, so x moves towards the money, here up to the crossing. The
  # variance falls just before the later date only.
  T = lo.time, hi.time
  k = np.linspace(*lo.quoted, 81)
  quotes = [pd.DataFrame(dict(k=k, iv_bid=0.2, iv_ask=0.2)) for _ in T]
  found = rules_log.falls(lo, hi, T, quotes)["fall"]
  rule = rules_log.Rule(T, T, *(lambda k, q=q: q.jet(k)[0] for q in (lo, hi)))
  s, worst = 1 - 0.12 * np.linspace(1, 0, 401) ** 2, 0
  t = lo.time * ratio**s
  x = x[growth < 0]
  for y in np.linspace(x[0], x[-1], 41):
    k = y * np.sqrt(t)[:, None]  # a row for each start, a column for each end
    ok = rules_log.clean(lo, hi, rule.strikes(s, k))
    drop = 100 * (rule(s[:, None], k) - rule(s, k)) / np.sqrt(t)
    worst = max(worst, np.triu(np.where(ok, drop, 0)).max())
  assert 0 < worst <= found * (1 + 1e-6)
  assert found == pytest.approx(worst, rel=0.05)


def test_an_interval_between_two_points_of_the_grid(gaps, monkeypatch):
  """One condition starts to hold and another one stops, so near to each other
  that no point of the grid has both."""
  lo, hi = gaps[1][2]
  root = np.sqrt(lo.time)

  def margins(lo, hi, strikes):
    x = strikes[0] / root
    return np.array([x - 0.1234561, 0.1234562 - x, 1 + 0 * x, 1 + 0 * x])

  monkeypatch.setattr(rules_log, "margins", margins)
  x, part = rules_log.places(lo, hi)
  assert len(x) >= 3
  assert (part == part[0]).all()
  np.testing.assert_allclose(x[[0, -1]], [0.1234561, 0.1234562], rtol=1e-12)


def slow_pair(gaps):
  """Two smiles whose expiries are so far apart on the clock that the total
  variance hardly grows, and the quotes that lie on them exactly."""
  lo, hi = gaps[1][2]
  hi = rules.Smile(hi.family, [hi.a, *hi.b], hi.quoted, 40 * lo.time)
  T = 1.5 * lo.time, 50 * lo.time
  quotes = []
  for q, t in zip((lo, hi), T):
    k = np.linspace(*q.quoted, 81)
    iv = q(k)[0] / np.sqrt(t)
    quotes.append(pd.DataFrame(dict(k=k, iv_bid=iv, iv_ask=iv)))
  return lo, hi, T, quotes


def test_the_size_of_a_fall(gaps):
  """The falls of the rule's own prices on a coarse grid."""
  lo, hi, T, quotes = slow_pair(gaps)
  r = rules_log.falls(lo, hi, T, quotes)
  s = np.linspace(0, 1, 33)
  t = lo.time * (hi.time / lo.time) ** s
  u = (t - lo.time) / (hi.time - lo.time)
  years = (1 - u) * T[0] + u * T[1]
  k = np.linspace(-1.5, 1.5, 401)
  level = lo.atm ** (2 * (1 - s)) * hi.atm ** (2 * s)
  at = zip(u, level, strict=True)
  o = np.array([rules.white(lo, hi, x, w, k) for x, w in at])
  v = np.sqrt(rules.black.implied_w(np.broadcast_to(k, o.shape), o))
  inside = [
    (q.quoted[0] <= x) & (x <= q.quoted[1])
    for q in (lo, hi)
    for x in [k * np.sqrt(q.time / t)[:, None]]
  ]
  use = inside[0] & inside[1]
  worst = max(
    100 * np.nanmax(np.where(use[i] & use[j], v[i] - v[j], 0)) / years[j] ** 0.5
    for j in range(1, 33)
    for i in range(j)
  )
  assert 0.1 < worst <= r["fall"] + 1e-6
  assert r["fall"] == pytest.approx(worst, rel=0.03)
  assert r["half"] == pytest.approx(0, abs=1e-9)
  # With a spread, half of it: here a tenth of every volatility.
  wide = [
    q.assign(iv_bid=0.9 * q.iv_bid, iv_ask=1.1 * q.iv_ask) for q in quotes
  ]
  s = rules_log.falls(lo, hi, T, wide)
  assert s["fall"] == r["fall"]
  root = s["half"] / 10  # the volatility there, in units of 1
  assert 0 < root < 5


def test_a_fall_that_the_quotes_force(gaps):
  lo, hi, T, quotes = slow_pair(gaps)
  times, r = (lo.time, hi.time), rules_log.falls(lo, hi, T, quotes)
  # Quotes without a spread are the smiles, up to the lines between them.
  exact = rules_log.forced(times, T, quotes)
  assert 0.5 * r["fall"] < exact < 1.05 * r["fall"]
  best = -np.inf
  for size in (0.001, 0.01, 0.5):
    wide = [
      q.assign(iv_bid=(1 - size) * q.iv_bid, iv_ask=(1 + size) * q.iv_ask)
      for q in quotes
    ]
    found = rules_log.forced(times, T, wide)
    assert found < exact
    exact, best = found, max(best, found)
  assert exact < 0 < best
  # Nothing is forced where the total variance grows like time.
  lo, hi = gaps[1][2]
  T = lo.time, hi.time
  quotes = [
    quotes[0].assign(iv_bid=lambda q: 0.2, iv_ask=lambda q: 0.2) for _ in T
  ]
  assert rules_log.forced(T, T, quotes) < 1e-9


def test_a_run_and_its_smiles_again(tmp_path, monkeypatch, capfd):
  from experiments.benchmark import __main__ as cli

  keys = ["syn/skew/base/0", "syn/smooth/base/1"]
  monkeypatch.setattr(cli, "keys", {"btc-test": keys}.get)
  monkeypatch.setattr(cli, "check_manifest", lambda keys: None)
  rules_run.run(cli.load, keys, tmp_path / "rules-btc-test", 1, rules=["white"])
  rules_log.main(["run", "btc-test", "--out", str(tmp_path), "--workers", "1"])
  with pytest.raises(FileExistsError):  # results are never overwritten
    rules_log.run("btc-test", tmp_path, 1)
  tex = tmp_path / "tex"
  rules_log.main(["report", "--out", str(tmp_path), "--tex", str(tex)])
  path = tmp_path / "rules-btc-test" / "gaps.parquet"
  g, old = pd.read_parquet(tmp_path / "rules-log-btc-test.parquet"), path
  old = pd.read_parquet(old)
  assert f"btc-test: the {len(old)} pairs of the run," in capfd.readouterr().out
  tab = pd.read_csv(tmp_path / "rules-log" / "condition.csv")
  tab = tab.set_index(["data", "fit", "design"])
  assert tab.pairs.sum() == len(g) == len(old)
  part = g[(g.fit == MAIN) & (g.design == "all")]
  r = tab.loc[("btc-test", MAIN, "all")]
  assert r.log == (part.log <= 1).mean()
  same = old[(old.fit == MAIN) & (old.design == "all")]
  assert r.rays == same.ok_quoted.mean()
  row = (tex / "condition.tex").read_text()[:-3].split(" & ")
  assert row[1:4] == [str(len(part)), "100.0", f"{100 * r.log:.1f}"]
  for fit, name in ((MAIN, "falls"), (SECOND, f"falls_{SECOND}")):
    sizes = pd.read_csv(tmp_path / "rules-log" / f"{name}.csv")
    sizes = sizes.set_index("design").loc["all"]
    part = g[(g.fit == fit) & (g.design == "all")]
    assert sizes.pairs == len(part)
    assert sizes.fail == (part.growth < -1e-9).sum()
  # It says by how much the smiles differ, and stops if it has other pairs.
  old.loc[old.fit == "cvi", "reach_quoted"] *= 1.001
  off, new, run = rules_log.agree(g, old)
  assert off == pytest.approx(1 - 1 / 1.001)
  assert 0 <= run <= new == (g.growth < -1e-9).sum()
  # The reports take its falls, and it has to have all of those in the run.
  fine = rules_report.finer(old, tmp_path / "rules-log-btc-test.parquet")
  assert (fine.growth_inner_white < -1e-9).sum() == new
  assert rules_report.finer(old, tmp_path / "none.parquet") is old
  row = old.growth_inner_white.idxmax()
  worse = old.assign(
    growth_inner_white=old.growth_inner_white.where(old.index != row, -1)
  )
  with pytest.raises(ValueError, match="not found"):
    rules_log.agree(g, worse)
  old[1:].to_parquet(path)
  with pytest.raises(ValueError, match="differ"):
    rules_log.report(tmp_path)


def test_the_table_of_the_falls():
  from experiments.benchmark import rules_tex

  g = pd.DataFrame(
    dict(
      design="all",
      growth=[-0.1, -0.2, 0.2, 0.3],
      fall=[0.5, 1.5, 0.0, np.nan],
      half=[1.0, 1.0, 3.0, np.nan],
      forced=[-np.inf, 0.25, -2.0, np.nan],
    )
  )
  tab = rules_log.fall_sizes(g, ["design"])
  assert tab.loc["all"].to_dict() == {
    **dict(pairs=4, fail=2, median=1.0, max=1.5, half=1.0, above=0.5),
    **dict(asked=2, forced=1),
  }
  tab = pd.concat({"ndx": tab}, names=["data"])
  row = ["4", "2", "100.00", "150.0", "100.0", "50", "1"]
  assert [*rules_tex.falls(tab)] == [
    " & ".join(["Nasdaq-100, 2023--2026", "nothing hidden", *row]) + r"\\"
  ]


def test_counts_on_single_stocks():
  from experiments.benchmark import rules_tex

  g = pd.DataFrame(
    dict(
      symbol="ON",
      day=["20240124", "20240124", "20240124", "20240213"],
      window=["before", "before", "before", "ordinary"],
      design=["next", "ends", "next", "next"],
      T0=[0.008, 0.008, 0.02, 0.05],
      T1=[0.1, 0.1, 0.06, 0.1],
      theta=[0.2, 0.2, 0.6, 1.0],
      rise=0.3,
      slide=[-0.2, -0.4, 0.1, 0.0],
      z=-1.0,
    )
  )
  g["growth"] = g.rise + g.slide
  g = rules_log.classes(g)
  tab = rules_log.failures(g, ["window", "design"])
  assert tab.fail.to_dict() == {
    ("before", "ends"): 1,
    ("before", "next"): 0,
    ("ordinary", "next"): 0,
  }
  one = rules_log.one_each(g)
  assert len(one) == 3
  tab = rules_log.failures(one, ["window", "steep"])
  assert tab.pairs.to_dict() == {
    ("before", "0.1-0.25"): 1,
    ("before", "0.5-1"): 1,
    ("ordinary", "0.5-1"): 1,
  }
  r = tab.loc[("before", "0.1-0.25")]
  assert (r.fail, r.share) == (1, 1)
  assert r.growth == pytest.approx(-0.1)
  assert list(rules_tex.growth(tab)) == [
    r"below $0.1$ & 0 & 0 & 0 & 0\\",
    r"$0.1$ to $0.25$ & 1 & 1 & 0 & 0\\",
    r"$0.25$ to $0.5$ & 0 & 0 & 0 & 0\\",
    r"$0.5$ to $1$ & 1 & 0 & 1 & 0\\",
    r"above $1$ & 0 & 0 & 0 & 0\\",
  ]
  # The other fit has one of the two pairs, and fails there with one design.
  old = one[["symbol", "day", "T0", "T1"]][:2].assign(fit=f"{MAIN}-otm")
  old = pd.concat([old.assign(growth_inner_white=x) for x in (0.1, -0.1)])
  tab = rules_log.sides(one, old)
  assert tab.loc[("before", "below")].to_dict() == dict(fail=1, otm=1, both=1)
  tab = rules_log.sides(one, old.assign(fit=MAIN))
  assert tab.loc[("before", "below")].to_dict() == dict(fail=1, otm=0, both=0)
  tab = rules_log.failures(one, ["window", "first", "second"])
  assert tab.fail["before", "<=3d", ">30d"] == 1
