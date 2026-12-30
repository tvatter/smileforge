"""Tests of the round on single stocks: the collector (collect/theta_stock.py)
and the evaluation (benchmark/stocks.py), without network and on made-up
chains. Skipped without the benchmark dependencies."""

import sys
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("pyarrow", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import black, rules_tex, stocks  # noqa: E402
from experiments.benchmark.rules_money import RULES_LOCAL  # noqa: E402
from experiments.benchmark.rules_run import MAIN, SECOND  # noqa: E402
from experiments.collect import theta_stock  # noqa: E402

R = 5.33 / 100 * 365 / 360  # the rate of January 2024


def european(S, K, T, r, w):
  """Black's call and put with the total variances w, without a dividend."""
  D = np.exp(-r * T)
  k = np.log(K * D / S)
  return S * black.call(k, w), S * black.put(k, w)


def test_european_puts_on_the_tree_have_the_price_of_black():
  K, sigma, T, r = np.arange(80, 125, 5.0), np.linspace(0.6, 0.3, 9), 0.15, 0.05
  put, early = stocks.puts(100.0, K, T, r, sigma, n=2000)
  _, want = european(100.0, K, T, r, sigma**2 * T)
  np.testing.assert_allclose(put, want, rtol=4e-4)
  assert (early > 0).all()
  # Without interest nobody exercises a put early.
  assert np.abs(stocks.puts(100.0, K, T, 0.0, sigma)[1]).max() < 1e-12


def test_american_puts_have_their_published_values():
  # Chen and Zhang (2021), arXiv:2104.11870, Table 1, from 10,000 steps, for
  # the contracts of Huang, Subrahmanyam and Yu (1996): a stock at 40.
  K, sigma = np.tile([35.0, 40.0, 45.0], 3), np.repeat([0.2, 0.3, 0.4], 3)
  published = {
    0.0833: """0.0062 0.8522 5.0000 0.0774 1.3099 5.0597
               0.2466 1.7681 5.2868""",
    0.3333: """0.2004 1.5798 5.0883 0.6975 2.4825 5.7056
               1.3460 3.3874 6.5099""",
    0.5833: """0.4328 1.9904 5.2670 1.2198 3.1696 6.2436
               2.1549 4.3526 7.3830""",
  }
  for T, values in published.items():
    _, put = european(40.0, K, T, 0.0488, sigma**2 * T)
    early = stocks.puts(40.0, K, T, 0.0488, sigma)[1]
    want = np.array(values.split(), float)
    np.testing.assert_allclose(put + early, want, atol=0.002)


def test_forward_from_puts_that_are_exercised_at_once():
  # At a volatility of 5% a put 2% in the money or more is worth K - S, so the
  # value of its early exercise is known: K - S less the European put.
  S, T, r, K = 100.0, 30 / 365, 0.05, np.arange(102, 104.1, 0.5)
  call, put = european(S, K, T, r, np.full(5, 0.05**2 * T))
  american = K - S
  g = pd.DataFrame(
    dict(strike=K, cbid=0.9 * call, cask=1.1 * call)
    | dict(pbid=american - 0.01, pask=american + 0.01)
  )
  F, early = stocks.forward(g, S, T, r)
  np.testing.assert_allclose(F, S * np.exp(r * T), atol=5e-4)
  assert early == pytest.approx(np.median(american - put) / 0.01, rel=2e-3)
  # One bad quote does not move it.
  g.loc[1, ["cbid", "cask"]] += 1.0
  assert stocks.forward(g, S, T, r)[0] == pytest.approx(F, abs=5e-4)
  # Four strikes with quotes of both are needed.
  g.loc[[0, 1], "pbid"] = 0.0
  assert np.isnan(stocks.forward(g, S, T, r)).all()


def test_windows_around_an_announcement():
  def days(day, session):
    w = theta_stock.windows(day, session)
    return [
      " ".join(f"{d:%m-%d}" for d in w[x]) for x in ("before", "ordinary")
    ]

  # Ten closes, the last one after the close of a Tuesday, just after Good
  # Friday, 18 April.
  assert days("2025-04-22", "after") == [
    "04-08 04-09 04-10 04-11 04-14 04-15 04-16 04-17 04-21 04-22",
    "05-07 05-08 05-09",
  ]
  # Before the open of a Monday: the last close is that of the Friday.
  assert days("2025-08-04", "before")[0].endswith("07-29 07-30 07-31 08-01")
  # On a Saturday, and the 15th day after it is a Sunday.
  before, ordinary = days("2025-11-01", "before")
  assert before.endswith("10-28 10-29 10-30 10-31")
  assert ordinary == "11-17 11-18 11-19"
  # The early closes of 24 November and 3 July 2023 are left out, and nothing
  # is there before June 2023.
  before = "11-13 11-14 11-15 11-16 11-17 11-20 11-21 11-22 11-27"
  assert days("2023-11-28", "before")[0] == before
  assert days("2023-06-15", "after")[1] == "06-30 07-05"
  assert days("2023-06-01", "after")[0] == "06-01"
  # The exchange was closed on 9 January 2025.
  assert days("2025-01-10", "before")[0].endswith("01-03 01-06 01-07 01-08")


def test_a_window_fits_in_one_request():
  days = [
    d
    for a in theta_stock.announcements().itertuples()
    for d in theta_stock.windows(a.day, a.session).values()
  ]
  assert max((d[-1] - d[0]).days for d in days) + 70 <= theta_stock.DAYS


def test_the_list_of_announcements():
  a = theta_stock.announcements()
  assert len(a) == 282
  assert a.symbol.nunique() == 20
  assert not a.duplicated(["symbol", "day"]).any()
  assert a.day.between("2023-06-01", "2026-12-31").all()
  assert set(a.session) == {"before", "after"}
  gap = (pd.to_datetime(a["next"]) - pd.to_datetime(a.day)).dt.days
  assert gap.between(63, 127).all()
  # None is missing between the first and the last one of a name.
  after = a.groupby("symbol").day.shift(-1)
  assert (after.isna() | (after == a["next"])).all()
  assert a.groupby("symbol").day.min().max() < "2023-09-01"
  assert (a.checked.str.startswith("https://") | (a.checked == "volume")).all()


def test_designs_around_an_announcement():
  def lists(n, first=0):
    d = stocks.designs(n, first)
    return {name: [list(x) for x in pair] for name, pair in d.items()}

  assert lists(5) == {
    "next": [[0, 2, 3, 4], [1]],
    "ends": [[0, 4], [1, 2, 3]],
  }
  # Two expiries before the announcement: they are used by `across` only.
  assert lists(6, 2) == {
    "next": [[2, 4, 5], [3]],
    "ends": [[2, 5], [3, 4]],
    "across": [[1, 5], [2, 3, 4]],
  }
  assert lists(4, 2) == {"across": [[1, 3], [2]]}
  assert lists(2) == lists(3, 2) == {}

  # Of the monthly expiries, three have enough quotes, one of them before the
  # announcement. The other one is not hidden.
  monthly = np.isin(np.arange(9), [0, 3, 5, 7])
  enough = np.arange(9) != 5
  got = stocks.designs(9, 1, monthly, enough)["monthly"]
  assert [list(x) for x in got] == [[3, 7], [4, 6]]
  assert "monthly" not in stocks.designs(9, 4, monthly, enough)  # one is left
  monthly[4:7] = True  # nothing between them
  assert "monthly" not in stocks.designs(9, 1, monthly, enough)


def test_standard_monthly_expiries():
  days = np.arange("2023-06-01", "2026-03-01", dtype="datetime64[D]")
  found = days[stocks.standard(days)]
  assert len(found) == 33  # one a month
  fridays = pd.DatetimeIndex(found).day_of_week == 4
  # The market was closed on Good Friday 2025, the third one of April.
  assert found[~fridays].astype(str).tolist() == ["2025-04-17"]
  assert pd.DatetimeIndex(found[fridays]).day.isin(range(15, 22)).all()
  assert stocks.standard(["2026-06-18", "2026-06-19"]).tolist() == [True, False]


class Known:
  """A smile with the total variance w(k)."""

  def __init__(self, w):
    self.w, self.atm = w, float(np.sqrt(w(0.0)))

  def __call__(self, k):
    return np.sqrt(self.w(k)), None


def test_the_event_is_taken_out():
  def w(k):
    return 0.01 - 0.03 * k + 0.4 * k**2

  k, growth, jump = np.linspace(-0.2, 0.2, 9), 2.5, 0.004
  lo, hi = Known(w), Known(lambda k: growth * w(k) + jump)

  def rule(level, hi=hi):
    return stocks.without_event(lo, hi, growth, level, k)

  # The smile grows linearly, but for the event: the rule finds it again.
  o = rule(1.7 * w(0) + jump)
  np.testing.assert_allclose(o, black.otm(k, 1.7 * w(k) + jump), rtol=1e-12)
  # A level that leaves less room for the event than the later smile does.
  o = rule(w(0) + jump / 2)
  np.testing.assert_allclose(o, black.otm(k, w(k) + jump / 2), rtol=1e-12)
  # Without an event the rule is `strike`.
  hi = Known(lambda k: 2 * w(k) + k**2)
  o = rule(1.7 * w(0), hi)
  want = stocks.RULES["strike"](lo, hi, 0.5, 1.7 * w(0), k)
  np.testing.assert_allclose(o, want, rtol=1e-12)


def made_up(day, atm, spot=200.0, few=()):
  """ThetaData's rows of a day for a stock at `spot`, with the at-the-money
  total volatilities `atm` by expiry and quotes at five strikes only for the
  expiries `few`. Along a ray, V is `atm` and a function of the ray, so the
  average along rays of two expiries is exactly the smile between them."""
  y = np.linspace(-12, 12, 200_001)
  shape = -0.012 * y + 0.04 * (np.sqrt(1 + y**2 / 4) - 1)
  report = pd.Timestamp(f"{day} 17:20", tz="America/New_York")
  parts = []
  for expiration, a in atm.items():
    T = (date.fromisoformat(expiration) - date.fromisoformat(day)).days / 365
    K = 5 * np.unique(np.round(spot / 5 * np.exp(np.linspace(-3, 3, 200) * a)))
    if expiration in few:
      K = K[np.argsort(np.abs(K - spot))[:5]]
    k = np.log(K / spot) - R * T
    V = np.interp(k, y * (a + shape), a + shape)
    call, put = european(spot, K, T, R, V**2)
    put = put + stocks.puts(spot, K, T, R, V / np.sqrt(T))[1]
    half = 0.005 + 0.003 * spot * black.otm(k, V**2)
    for right, p in (("CALL", call), ("PUT", put)):
      quotes = dict(strike=K, bid=p - half, ask=p + half, right=right)
      parts.append(pd.DataFrame(quotes).assign(expiration=expiration))
  return pd.concat(parts, ignore_index=True).assign(
    symbol="BRKB", created=report, close=0.0, volume=0, bid_size=1, ask_size=1
  )


# A company with results after the close of Monday, 29 January 2024. The jump
# on the next day has a volatility of 6%, the rest one of 40% a year.
CASE = dict(symbol="BRK.B", day="2024-01-29", session="after")
CASE["next"] = "2024-03-22"


def chain(day, expiries, few=()):
  days = [
    (date.fromisoformat(e) - date.fromisoformat(day)).days for e in expiries
  ]
  jump = [0.06 * (day <= CASE["day"] < e) for e in expiries]
  atm = np.sqrt(np.square(jump) + 0.16 * np.array(days) / 365)
  raw = made_up(day, dict(zip(expiries, atm)), few=few)
  return theta_stock.snapshot(raw, "BRK.B", date.fromisoformat(day), 200.0)


def test_options_out_of_the_money():
  # Without early exercise, a put has the volatility of the call at its strike.
  df = chain("2024-02-13", ["2024-02-16", "2024-02-23", "2024-04-19"])
  calls, otm = (stocks.prepared(df, x)[0].t for x in ("calls", "otm"))
  t = calls.merge(otm, on=["e", "K"], suffixes=("", "_otm"))
  assert len(t) == len(calls) == len(otm)
  put = t.side_otm == "P"
  assert put.equals(t.K < 200)
  off = (t.mid_iv_otm - t.mid_iv).abs() / t.err_otm
  assert off[~put].max() == 0
  assert off[put].max() < 0.25  # it would be above 3 with it


def test_calls_far_in_the_money_without_a_volatility_at_bid_or_ask():
  after = ["2024-02-02", "2024-02-09", "2024-02-16", "2024-03-15"]
  df = chain("2024-01-24", after)
  # A strike of a dollar: the bid is below the least value of the call and the
  # ask above the price of the stock, as for NFLX in 2026.
  at = (df.option_type == "C") & (df.expiry_utc == df.expiry_utc.unique()[1])
  row = df[at].iloc[[0]].assign(strike=1.0, bid=198.0, ask=200.1)
  more = pd.concat([df, row], ignore_index=True)
  (a, x), (b, y) = stocks.prepared(df), stocks.prepared(more)
  assert x.dropped.tolist() == [0] * 4
  assert y.dropped.tolist() == [0, 1, 0, 0]
  pd.testing.assert_frame_equal(a.t, b.t.reset_index(drop=True))
  assert len(b.train) == len(b.market.groups) == len(b.t)
  # The fits refuse a chain that has it, and without it nothing changes.
  old, new = (
    [pd.DataFrame(t) for t in stocks.score(d, CASE, "ordinary")]
    for d in (df, more)
  )
  assert new[2].ok.all()
  pd.testing.assert_frame_equal(old[0], new[0])


def test_the_rules_on_a_made_up_chain():
  after = ["2024-02-02", "2024-02-09", "2024-02-16", "2024-02-23", "2024-03-15"]
  df = chain("2024-01-24", ["2024-01-26", *after, "2024-03-28"], after[3:4])
  errors, gaps, fits, chains, volatilities = map(
    pd.DataFrame, stocks.score(df, CASE, "before")
  )
  # The first expiry comes before the announcement, the one with five quotes
  # and the one after the next announcement are not used.
  assert chains.options.value_counts().to_dict() == dict(calls=7, otm=7)
  otm = chains[chains.options == "otm"].reset_index(drop=True)
  chains = chains[chains.options == "calls"]
  assert chains.expiry[chains.before].tolist() == ["2024-01-26"]
  assert chains.expiry[~chains.use].tolist() == ["2024-02-23", "2024-03-28"]
  assert chains.quotes[4] == 5
  # Parity gives the price of the stock back, though the early exercise of the
  # puts is worth up to three half-spreads.
  assert chains.carry.abs().max() < 2e-5
  assert 3 < chains.early.max() < 4
  assert fits.ok.all()
  assert len(fits) == 12
  T = dict(zip(chains.expiry, chains["T"]))
  hidden = errors.groupby("design")["T"].unique()
  assert set(hidden["next"]) == {T["2024-02-09"]}
  assert set(hidden["ends"]) == {T["2024-02-09"], T["2024-02-16"]}
  assert set(hidden["across"]) == {T[e] for e in after[:3]}
  assert set(errors.T0[errors.design == "across"]) == {T["2024-01-26"]}
  # Every quoted call counts once, in one region.
  one = errors[(errors.rule == "rays") & (errors.fit == "cvi")]
  n = one.groupby(["design", "T"]).n.sum().reset_index("T")
  assert (n.n.to_numpy() == chains.set_index("T").quotes[n["T"]]).all()
  # The average along rays is exact, the others are not.
  assert (one.in_own == one.n).all()
  assert (one.vol_own == 0).all()
  # With the options out of the money, every quoted strike counts once too.
  one = errors[(errors.rule == "rays") & (errors.fit == "svi-otm")]
  n = one.groupby(["design", "T"]).n.sum().reset_index("T")
  assert (n.n.to_numpy() == otm.set_index("T").quotes[n["T"]]).all()
  e = errors.groupby(["design", "fit", "rule"])[["own", "n"]].sum()
  e = (e.own / e.n).unstack("rule")
  assert (e.rays[["next", "ends"]] < 0.01).all()
  assert (e.strike["ends"] > 0.4).all()
  assert (e.strike["across"] > 4).all()
  # Without the jump the variance is linear in calendar time. After the jump
  # its power of time is below one, so that level is the higher one. In
  # `across` the jump lies between the two smiles, which no clock knows: both
  # levels are too low there, the power more so.
  one = errors[(errors.rule == "rays") & (errors.fit == "svi")]
  level = one.groupby("design")[["level", "power_level", "own_level"]].mean()
  higher = level.power_level > level["level"]
  assert higher.to_dict() == dict(across=False, ends=True, next=True)
  off = np.sqrt(level.div(level.own_level, axis=0)) - 1
  assert (off.loc[["next", "ends"], ["level"]].abs() < 0.01).all(axis=None)
  assert (off.loc["across", ["level", "power_level"]] < -0.1).all()
  sums = one.groupby("design")[["err", "power", "own", "mid_own", "n"]].sum()
  mean = sums.div(sums.n, axis=0)
  assert (mean.power > mean.own + 1).all()
  assert mean.err["next"] < 1e-3 < 1 < mean.err["across"]
  assert (mean.mid_own.between(mean.own, mean.own + 1)).all()
  # Only `across` has an event between the two smiles.
  assert e["strike-event"].isna().groupby("design").all().to_dict() == {
    "across": False,
    "ends": True,
    "next": True,
  }
  assert not errors.cut.any()
  assert gaps.ok.all()
  # No weekly expiry lies between the monthly ones.
  assert volatilities.empty
  assert (gaps[["g", "g_rays"]] > 0).all(axis=None)
  # The fifth close before the announcement, and those before it, are for the
  # design that has the announcement between the two smiles.
  df = chain("2024-01-23", ["2024-01-26", *after])
  assert {x["design"] for x in stocks.score(df, CASE, "before")[2]} == {
    "across"
  }


def test_means_over_snapshots_and_blocks_of_weeks():
  # Two snapshots of one announcement and one of another, in two regions.
  A, B = "A 2024-01-29", "B 2024-02-05"
  rows = [
    (A, "1", "core", 2, 1.0, 2.0),
    (A, "1", "wing", 2, 3.0, 2.0),
    (A, "2", "core", 4, 2.0, 6.0),
    (B, "1", "core", 1, 0.5, 0.25),
  ]
  x = pd.DataFrame(
    [
      dict(announcement=a, day=d, region=r, n=n, rule=rule, own=own)
      for a, d, r, n, *errors in rows
      for rule, own in zip(("rays", "strike"), errors)
    ]
  )
  d = stocks.daily(x)
  np.testing.assert_allclose(d.rays, [1.0, 0.5, 0.5])
  np.testing.assert_allclose(d.strike, [1.0, 1.5, 0.25])
  c = stocks.compare(x, block=1)
  # The same rule with other errors, as between two levels.
  y = x.assign(other=x.own.where(x.rule == "strike", 1e9))
  pd.testing.assert_series_equal(
    pd.Series(stocks.compare(y, against="other", block=1)), pd.Series(c)
  )
  assert (c["snapshots"], c["announcements"], c["better"]) == (3, 2, 1)
  assert c["weeks"] == 2
  assert c["rays"] == pytest.approx(2 / 3)
  assert c["base"] == pytest.approx(2.75 / 3)
  assert c["change"] == pytest.approx(2 / 2.75 - 1)
  # Resamples of two whole blocks have three values of the mean difference.
  assert c["lo95"] == pytest.approx(-0.5)
  assert c["hi95"] == pytest.approx(0.25)

  # Two announcements of one week, or of one block of four weeks, are drawn
  # together: nothing to resample.
  for y, block in ((x.replace(B, "B 2024-02-02"), 1), (x, 4)):
    c = stocks.compare(y, block=block)
    assert (c["announcements"], c["weeks"]) == (2, 1)
    assert c["lo95"] == c["hi95"] == pytest.approx(c["diff"])

  # A rule without a price in one region has no error on that snapshot.
  def lost(rows):
    return x.assign(own=x.own.mask(rows & (x.rule == "strike")))

  assert stocks.compare(lost(x.region == "wing"))["snapshots"] == 2
  # Without any price there is nothing to compare.
  x = x.assign(fit=MAIN, window="before", design="next")
  x = pd.concat([x, lost(x.n > 0).assign(design="ends")])
  c = stocks.by(x, "design")
  assert c.snapshots.to_dict() == {"next": 3, "ends": 0}
  assert np.isnan(c.change["ends"])


def test_run_and_report(monkeypatch, tmp_path, capfd):
  from experiments.benchmark import __main__ as cli
  from experiments.collect.common import save

  cases = [CASE, CASE | dict(symbol="ON")]
  after = ["2024-02-16", "2024-02-23", "2024-03-15"]
  for case in cases:
    for day, before in (("2024-01-24", ["2024-01-26"]), ("2024-02-13", [])):
      df = chain(day, before + after).assign(underlying=case["symbol"])
      save(df, "thetadata", case["symbol"], df.snapshot_utc[0], tmp_path)
  # A day without a bid.
  df = chain("2024-02-14", after).assign(bid=np.nan)
  save(df, "thetadata", "ON", df.snapshot_utc[0], tmp_path)
  checked = []
  monkeypatch.setattr(cli, "check_manifest", checked.extend)
  monkeypatch.setattr(stocks, "DATA", tmp_path)
  monkeypatch.setattr(stocks, "announcements", lambda: pd.DataFrame(cases))
  out = tmp_path / "results"
  stocks.run(out, workers=1)
  days = "20240124", "20240213", "20240214"
  assert checked == [
    f"snapshots/{name.lower()}/{name}_thetadata_{day}T210000Z.parquet"
    for name, days in (("BRK.B", days[:2]), ("ON", days))
    for day in days
  ]
  assert f"{checked[-1]}: No expiry with a forward" in capfd.readouterr().out
  with pytest.raises(FileExistsError):  # results are never overwritten
    stocks.run(out, workers=1)
  stocks.main(["report", "--out", str(out), "--tex", str(tmp_path / "tex")])
  c = pd.read_csv(out / "levels.csv").set_index("level").loc["own"]
  c = c.set_index(["fit", "window", "design"]).sort_index()
  assert {*c.index.unique("fit")} == {"cvi", "svi", "cvi-otm", "svi-otm"}
  assert (c[["snapshots", "announcements"]] == 2).all(axis=None)
  # With three expiries both designs hide the same one.
  one, other = (c.xs(d, level="design") for d in ("next", "ends"))
  pd.testing.assert_frame_equal(one, other)
  cvi = c.loc["cvi", "ordinary", "ends"]
  assert cvi.rays == 0 < 1 < cvi.base
  assert cvi.change == cvi.change_hi95 == -1
  # There is an expiry between the monthly ones of 16 February and 15 March.
  # On 13 February the first of these has eight quotes only.
  n = pd.read_csv(out / "monthly.csv", index_col=["options", "window"])
  want = dict(closes=2, few=0, nothing_between=0, scored=2)
  assert n.loc[("calls", "before")].to_dict() == want
  want = dict(closes=2, few=2, nothing_between=0, scored=0)
  assert n.loc[("otm", "ordinary")].to_dict() == want
  n = pd.read_csv(out / "coverage.csv", index_col=["fit", "window", "design"])
  assert (n[["names", "announcements", "snapshots"]] == 2).all(axis=None)
  hidden = dict(across=4, ends=2, monthly=2, next=2)  # over both names
  assert n.expiries["cvi", "before"].to_dict() == hidden
  assert (n.failed == 0).all()
  files = {p.stem for p in out.glob("*.csv")}
  assert files >= {"rules", "points", "inside", "regions", "names", "gaps"}
  assert files >= {"distinct", "levels", "levels_mid", "rules_power"}
  errors = pd.read_parquet(out / "errors.parquet")
  errors = errors[(errors.window == "ordinary") & (errors.design == "ends")]
  tab = pd.read_csv(out / "levels.csv")
  tab = tab.set_index(["level", "fit", "window", "design"])
  for level, a, b in (("power", "power", "power"), ("usual", "power", "err")):
    r = tab.loc[(level, "cvi", "ordinary", "ends")]
    for got, rule, col in ((r.rays, "rays", a), (r.base, "strike", b)):
      y = errors[(errors.fit == "cvi") & (errors.rule == rule)]
      each = y.groupby("announcement")[[col, "n"]].sum()
      assert got == pytest.approx((each[col] / each.n).mean(), rel=1e-12)
  c = pd.read_csv(out / "rules.csv").set_index(["against", "design"])
  assert set(c.loc["strike-event"].index) == {"across"}
  assert "strike-event" in (out / "STOCKS.md").read_text()

  # The rows of the paper's tables. The closes have 4 and 3 expiries.
  assert (tmp_path / "tex" / "data-stocks.tex").read_text() == "4 & 4\n"

  def cells(name):
    lines = (tmp_path / "tex" / f"{name}.tex").read_text().splitlines()
    rows = [r for r in lines if r != rules_tex.SPACE]
    assert all(r.endswith(r"\\") for r in rows)
    return [[c.strip() for c in r[:-2].split("&")] for r in rows]

  c = c.set_index(["fit", "window"], append=True).sort_index()
  at = [
    (design, fit, window)
    for fit in (MAIN, SECOND)
    for window, design in rules_tex.STOCKS
  ]
  got = dict(zip(rules_tex.STOCKS, cells("stocks"), strict=True))
  for window, design in (("ordinary", "ends"), ("before", "across")):
    row = got[window, design]
    assert row[2] == "2"
    for i, fit in ((3, MAIN), (6, f"{MAIN}-otm")):
      r = c.loc[("strike", design, fit, window)]
      assert row[i : i + 2] == [f"{r.base:.3f}", f"{r.rays:.3f}"]
      assert row[i + 2].startswith(f"${100 * r.change:+.0f}$ [$")
  row = cells("stocks-levels")[3]
  want = [
    tab.loc[(level, MAIN, "ordinary", "ends")]
    for level in ("linear", "power", "own", "usual")
  ]
  assert len(row) == 12
  for i, r in enumerate(want[:3]):
    assert row[2 + 3 * i : 4 + 3 * i] == [f"{r.base:.3f}", f"{r.rays:.3f}"]
  assert row[-1] == rules_tex.change(want[3])
  # The complete rules, before results and on ordinary days.
  rows = cells("stocks-usual")
  assert [r[1] for r in rows[:4]] == [r[1] for r in cells("stocks-levels")[:4]]
  r = want[3]
  assert rows[3][2:] == [
    "2",
    f"{r.base:.3f}",
    f"{r.rays:.3f}",
    rules_tex.change(r),
  ]
  # The local volatility at the hidden expiries of `monthly`.
  v = pd.read_parquet(out / "local.parquet")
  assert set(v.design) == {"monthly"}
  assert set(v.rule) == {*RULES_LOCAL}
  assert np.isfinite(v[["full", "err", "power", "own"]]).all(axis=None)
  r = pd.read_csv(out / "local.csv")
  r = r[(r.level == "power") & (r.window == "before") & (r.fit == MAIN)]
  r = r.iloc[0]
  y = v[(v.window == "before") & (v.rule == "rays") & (v.fit == MAIN)]
  each = y.power.abs().groupby(y.announcement).mean()
  assert r.rays == pytest.approx(each.mean())
  got = {" & ".join(r[:-10]): r[-10:] for r in cells("stocks-rules")}
  labels = {r: x for block in rules_tex.RULES for r, x in block.items()}
  assert set(got) == {labels[r] for r in (*stocks.RULES, stocks.EVENT)}
  for rule, against, col in (
    ("rays", "strike", "rays"),
    ("blend", "blend", "base"),
    (stocks.EVENT, stocks.EVENT, "base"),
  ):
    errors = c[col][against].reindex(at)
    want = ["--" if np.isnan(e) else f"{e:.3f}" for e in errors]
    assert got[labels[rule]] == want
  assert want.count("--") == 8


def test_the_collector_resumes(monkeypatch, tmp_path):
  asked = []

  class Client:
    calls = 0

    def __init__(self, pause):
      pass

    def __call__(self, method, **request):
      asked.append((method, request))
      days = pd.bdate_range(request["start_date"], request["end_date"])
      atm = {"2024-03-01": 0.1, "2024-11-29": 0.3}
      return pd.concat(made_up(f"{day:%Y-%m-%d}", atm) for day in days)

    def close(self):
      pass

  monkeypatch.setattr(theta_stock, "Client", Client)
  monkeypatch.setattr(theta_stock, "closes", lambda _: dict.fromkeys(days, 199))
  monkeypatch.setattr(
    theta_stock, "announcements", lambda: pd.DataFrame([CASE])
  )
  days = [date(2024, 1, d) for d in (16, 17, 18, 19, 22, 23, 24, 25, 26, 29)]
  days += [date(2024, 2, d) for d in (13, 14, 15)]
  request = dict(symbol="BRKB", expiration="*", max_dte=theta_stock.DAYS)
  theta_stock.collect(tmp_path)
  assert asked == [
    ("option_history_eod", request | dict(start_date=a, end_date=b))
    for a, b in (days[:10:9], days[10::2])
  ]
  paths = [theta_stock.path(tmp_path, "BRK.B", day) for day in days]
  assert sorted((tmp_path / "snapshots" / "brk.b").iterdir()) == paths
  df = pd.read_parquet(paths[0])
  assert (df.spot == 199).all()
  assert df.instrument[0].startswith("BRKB240301C")
  # The options of an early-close day stop at 13:00 New York time.
  assert [f"{t:%m-%d %H}" for t in df.expiry_utc.unique()] == [
    "03-01 21",
    "11-29 18",
  ]
  # Only what is missing is asked for again.
  asked.clear()
  paths[5].unlink()
  theta_stock.collect(tmp_path)
  assert [(q["start_date"], q["end_date"]) for _, q in asked] == [
    (days[5],) * 2
  ]
  assert paths[5].exists()


def test_closes_per_share_of_their_day(monkeypatch):
  # Two splits, 50 for 1 and 2 for 1. Yahoo's prices are per share of today.
  h = pd.DataFrame(
    {"Close": [32.0, 33.0, 34.0, 35.0], "Stock Splits": [0, 50.0, 0, 2.0]},
    index=pd.date_range("2024-06-24", periods=4, tz="America/New_York"),
  )
  ticker = SimpleNamespace(history=lambda start, auto_adjust: h)
  yf = SimpleNamespace(Ticker=lambda symbol: ticker)
  monkeypatch.setitem(sys.modules, "yfinance", yf)
  got = {f"{day:%d}": x for day, x in theta_stock.closes("CMG").items()}
  assert got == {"24": 3200, "25": 66, "26": 68, "27": 35}


def test_the_smiles_of_a_close_again():
  """rules_log.py has the pairs of the run, with the same checks."""
  from experiments.benchmark import rules_log

  after = ["2024-02-02", "2024-02-09", "2024-02-16", "2024-02-23", "2024-03-15"]
  df = chain("2024-01-24", ["2024-01-26", *after, "2024-03-28"], after[3:4])
  g = pd.DataFrame(rules_log.score_stock(df, CASE, "before"))
  old = pd.DataFrame(stocks.score_options(df, CASE, "before", "calls")[1])
  rules_log.agree(g, old)
  assert set(g.design) == set(old.design)
  assert g.fit.tolist() == old.fit.tolist()
  np.testing.assert_allclose(g.growth, old.growth_inner_white, atol=1e-3)
  with pytest.raises(ValueError, match="differ"):
    rules_log.agree(g, old[1:])
