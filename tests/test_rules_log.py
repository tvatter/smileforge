"""Tests of the smiles that are fitted again (rules_log.py). Skipped without
the benchmark dependencies."""

import numpy as np
import pytest
from scipy.optimize import brentq

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import rules, rules_log, rules_run  # noqa: E402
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
  for lo, hi in gaps[1][::2]:
    z = np.asarray(lo.family.knots)
    reach = 1.5 * z[-1] * lo.a / lo(np.array([z[-1] * lo.a]))[0][0]
    worst = 0.0
    for y in np.linspace(-reach, reach, 800):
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
      assert rules.densities(lo, hi, ["rays-log"])["g_rays-log"] > -1e-9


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
  everywhere = np.ones(v.shape, bool)
  for name, use in (("fall_any", everywhere), ("fall", inside[0] & inside[1])):
    worst = max(
      100
      * np.nanmax(np.where(use[i] & use[j], v[i] - v[j], 0))
      / years[j] ** 0.5
      for j in range(1, 33)
      for i in range(j)
    )
    assert 0.1 < worst <= r[name] + 1e-6
    assert r[name] == pytest.approx(worst, rel=0.03)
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
  assert r.rays == old.ok[(old.fit == MAIN) & (old.design == "all")].mean()
  row = (tex / "condition.tex").read_text()[:-3].split(" & ")
  assert row[1:4] == [str(len(part)), "100.0", f"{100 * r.log:.1f}"]
  for fit, name in ((MAIN, "falls"), (SECOND, f"falls_{SECOND}")):
    sizes = pd.read_csv(tmp_path / "rules-log" / f"{name}.csv")
    sizes = sizes.set_index("design").loc["all"]
    part = g[(g.fit == fit) & (g.design == "all")]
    assert sizes.pairs == len(part)
    assert sizes["any"] == (part.growth_any < -1e-9).sum()
  # It stops if the smiles are others, but for the accuracy of a solver.
  old.loc[old.fit == "cvi", "reach"] *= 1.001
  assert rules_log.agree(g, old) == pytest.approx(1 - 1 / 1.001)
  old.loc[(old.fit == "lscw").idxmax(), "reach"] *= 1.001
  old.to_parquet(path)
  with pytest.raises(ValueError, match="1 of"):
    rules_log.report(tmp_path)
  old[1:].to_parquet(path)
  with pytest.raises(ValueError, match="differ"):
    rules_log.report(tmp_path)


def test_the_table_of_the_falls():
  from experiments.benchmark import additions, rules_tex

  nan = np.nan
  g = pd.DataFrame(
    dict(
      design="all",
      growth_any=[-0.1, -0.2, -0.3, 0.1],
      growth=[-0.1, -0.2, 0.2, 0.3],
      fall_any=[1.0, 2.0, 6.0, nan],
      fall=[0.5, 1.5, 0.0, nan],
      half=[1.0, 1.0, 3.0, nan],
      forced=[-np.inf, 0.25, -2.0, nan],
    )
  )
  tab = rules_log.fall_sizes(g, ["design"])
  assert tab.loc["all"].to_dict() == {
    **dict(pairs=4, any=3, any_median=2.0, any_max=6.0, inner=2),
    **dict(
      inner_median=1.0, inner_max=1.5, half=1.0, above=0.5, asked=2, forced=1
    ),
  }
  tab = pd.concat({"ndx": tab}, names=["data"])
  row = ["4", "3", "2.000", "6.000", "2", "1.000", "1.500", "1.000", "50", "1"]
  assert [*rules_tex.falls(tab)] == [
    " & ".join(["Nasdaq-100, 2023--2026", "nothing hidden", *row]) + r"\\"
  ]
  assert [*additions.falls(tab)] == [
    [
      *("`ndx`", "`all`", "4", "3", "2.000", "6.000"),
      *("2", "1.000", "1.500", "1.000", "50.0%", "2", "1"),
    ]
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
