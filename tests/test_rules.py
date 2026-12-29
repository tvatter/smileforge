"""Tests of the rules between expiries (experiments/benchmark/rules.py and
rules_run.py), and of their clocks and designs. Skipped without the benchmark
dependencies."""

import contextlib
from itertools import combinations, pairwise, product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import black, splits  # noqa: E402
from experiments.benchmark.prep import build_market, prepare  # noqa: E402
from experiments.benchmark.synthetic import market  # noqa: E402
from smileforge import Rejected  # noqa: E402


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
  month = np.where(
    np.isin(np.arange(13), [1, 5, 12]), 24300 + np.arange(13), -1
  )
  d = splits.between(T, month)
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


# The months listed in each of the three cycles by the first of them, from
# https://www.cboe.com/us/options/trading/codes/ (25 December 2026).
CBOE = """
  Jan Feb Apr Jul | Jan Feb May Aug | Jan Feb Mar Jun
  Feb Mar Apr Jul | Feb Mar May Aug | Feb Mar Jun Sep
  Mar Apr Jul Oct | Mar Apr May Aug | Mar Apr Jun Sep
  Apr May Jul Oct | Apr May Aug Nov | Apr May Jun Sep
  May Jun Jul Oct | May Jun Aug Nov | May Jun Sep Dec
  Jun Jul Oct Jan | Jun Jul Aug Nov | Jun Jul Sep Dec
  Jul Aug Oct Jan | Jul Aug Nov Feb | Jul Aug Sep Dec
  Aug Sep Oct Jan | Aug Sep Nov Feb | Aug Sep Dec Mar
  Sep Oct Jan Apr | Sep Oct Nov Feb | Sep Oct Dec Mar
  Oct Nov Jan Apr | Oct Nov Feb May | Oct Nov Dec Mar
  Nov Dec Jan Apr | Nov Dec Feb May | Nov Dec Mar Jun
  Dec Jan Apr Jul | Dec Jan Feb May | Dec Jan Mar Jun
"""


def test_the_standard_cycles_of_cboe():
  """On an index with weekly expiries and twelve monthly ones, the four that
  are kept for a cycle are those in Cboe's table."""
  lines = CBOE.strip().splitlines()
  names = [line.split()[0] for line in lines]
  for start, line in enumerate(lines):
    first = 12 * 2025 + 1 + start
    T = np.arange(1, 53) / 52
    month = np.full(52, -1)
    month[3::4] = first + np.arange(13)  # every fourth one is monthly
    d = splits.between(T, month)
    for c, listed in enumerate(line.split("|"), 1):
      kept, held = d[f"cycle-{c}"]
      assert [names[(m - 1) % 12] for m in month[kept]] == listed.split()
      others = [i for i in range(kept[0], kept[-1]) if i not in kept]
      assert held.tolist() == others[::2]
    # The count starts with the next one if the first is less than two days
    # away, and without one of the four there is no such chain.
    near = np.r_[1.9 / 365, T]
    assert (
      splits.cycle(near, np.r_[first - 1, month], 1).tolist()
      == (1 + d["cycle-1"][0]).tolist()
    )
    near[0] = 2 / 365
    assert splits.cycle(near, np.r_[first - 1, month], 1)[0] == 0
    month[d["cycle-2"][0][3]] = -1
    assert "cycle-2" not in splits.between(T, month)
  assert splits.cycle(T, np.full(52, -1), 1) is None


def test_the_monthly_expiries_of_an_index():
  """Those that settle at the open, with their month in New York."""
  from types import SimpleNamespace

  from experiments.benchmark.rules_run import monthlies

  days = ["2025-01-17 09:30", "2025-01-17 16:00", "2025-06-20 09:30"]
  days = pd.Series(pd.to_datetime(days)).dt.tz_localize("America/New_York")
  x = pd.DataFrame(dict(expiry_utc=days.dt.tz_convert("UTC")))
  market = SimpleNamespace(underlying="RUT", expiries=x)
  assert monthlies(market).tolist() == [12 * 2025 + 1, -1, 12 * 2025 + 6]
  market.underlying = "BTC"
  assert monthlies(market) is None


def natural(*rows, knots=(-2.0, -1.0, 0.0, 1.0, 2.0)):
  """Smiles of rows of parameters: level, skew, curvature, wing slopes, at the
  times 1, 2 and so on."""
  from experiments.benchmark.rules import Smile
  from smileforge.family import Natural

  return [Smile(Natural(knots), row, time=t) for t, row in enumerate(rows, 1)]


def one_level():
  """Two smiles with one V(0): it says nothing about the weight, which is
  then the u that the rules get."""
  lo, hi = natural([0.2, 0.5, 0.1, 0.7, 0.2], [0.2, -0.3, 0.6, 0.3, 0.9])
  assert lo.atm == pytest.approx(hi.atm, rel=1e-14)
  return lo, hi


def test_rules_at_the_money_and_at_the_expiries(gaps):
  from experiments.benchmark.rules import RULES
  from experiments.benchmark.rules_run import level_between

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
        if (name, u) == ("greater", 0):  # the second smile can lie above
          end = np.maximum(end, black.otm(k, (hi(k)[0] * lo.atm / hi.atm) ** 2))
          assert (end > black.otm(k, lo(k)[0] ** 2)).any()
        np.testing.assert_allclose(o, end, rtol=1e-9, err_msg=name)
  # The library's own interpolation is the rule `rays`, and its variance at
  # the money is a power of time.
  for i, (lo, hi) in enumerate(pairs):
    k = np.r_[0.0, np.linspace(-3, 2, 11) * hi.atm]
    times = np.array(s.times[i : i + 2])
    for u in (0.02, 0.3, 0.9):
      t = (1 - u) * times[0] + u * times[1]
      level = level_between(lo.atm**2, hi.atm**2, times, t)[1]
      o = RULES["rays"](lo, hi, u, level, k)
      np.testing.assert_allclose(o, s.otm(t, k), rtol=1e-10)


def test_flat_smiles_stay_flat_under_the_volatility_rules():
  from experiments.benchmark.rules import RULES, Smile
  from smileforge.family import Natural

  fam = Natural((-2.0, -1.0, 0.0, 1.0, 2.0))
  lo, hi = (
    Smile(fam, [a, *np.zeros(fam.size)], time=t)
    for a, t in ((0.1, 1), (0.3, 5))
  )
  k = np.linspace(-1, 1, 21)
  others = {"quantiles", "blend", "normal", "implicit", "diffusion", "bass"}
  for name in RULES.keys() - others:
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
  for lo, hi in (*gaps[1][::2], one_level()):
    level = 0.6 * lo.atm**2 + 0.4 * hi.atm**2
    a = np.sqrt(level)
    k = a * np.sinh(np.linspace(-5, 5, 100_001))

    def at(smile, x, k=k):
      v = smile(k)[0]
      h = k / v + lam * v
      assert (np.diff(h) > 0).all()
      return g(np.interp(x, h, v))

    s, money = 0.4, [at(q, lam * a) for q in (lo, hi)]
    if hi.atm - lo.atm > 1e-9:
      s = (g(a) - money[0]) / (money[1] - money[0])
    v = inv((1 - s) * at(lo, x) + s * at(hi, x))
    strikes = v * (x - lam * v)
    o = RULES[name](lo, hi, 0.4, level, strikes)
    np.testing.assert_allclose(o, black.otm(strikes, v * v), rtol=1e-6)


class Section:
  """The smile at `time` of a surface with the total variance w(t, k)."""

  def __init__(self, w, time):
    self.w, self.time, self.atm = w, time, float(np.sqrt(w(time, 0.0)))

  def __call__(self, k):
    return np.sqrt(self.w(self.time, k)), None


def test_white_finds_the_surfaces_on_which_it_is_exact():
  from scipy.optimize import brentq

  from experiments.benchmark.rules import RULES
  from experiments.benchmark.rules_run import level_between

  def w(t, k):
    """log w is linear in log t at equal x = k / sqrt(t)."""
    x = k / np.sqrt(t)
    start, power = 0.04 - 0.1 * x + 0.3 * x * x, 1.1 + 0.2 * np.tanh(3 * x)
    return start * t**power

  t0, t1 = 0.1, 0.45
  lo, hi = Section(w, t0), Section(w, t1)
  k = np.linspace(-0.6, 0.5, 23)
  # Another level moves the weight to where the average has it at the money,
  # and leaves the strikes of the two smiles where they are.
  ends = w(t0, 0.0), w(t1, 0.0)
  other = 0.7 * ends[0] + 0.3 * ends[1]
  s = brentq(lambda s: ends[0] ** (1 - s) * ends[1] ** s - other, 0, 1)
  for u in (0.0, 0.05, 0.4, 0.8, 1.0):
    t = (1 - u) * t0 + u * t1
    level = level_between(lo.atm**2, hi.atm**2, (t0, t1), t)[1]
    assert level == pytest.approx(w(t, 0.0), rel=1e-13)
    o = RULES["white"](lo, hi, u, level, k)
    np.testing.assert_allclose(o, black.otm(k, w(t, k)), rtol=1e-11)
    both = [w(x, k * np.sqrt(x / t)) for x in (t0, t1)]
    want = black.otm(k, both[0] ** (1 - s) * both[1] ** s)
    o = RULES["white"](lo, hi, u, other, k)
    np.testing.assert_allclose(o, want, rtol=1e-9)


class Lognormals:
  """The total volatility of a mixture of lognormal laws with the mean 1."""

  def __init__(self, weights, means, volatilities):
    assert np.dot(weights, means) == pytest.approx(1)
    self.parts = list(zip(weights, means, np.square(volatilities)))
    self.atm = float(self(np.zeros(1))[0][0])

  def __call__(self, k):
    calls = sum(p * m * black.call(k - np.log(m), w) for p, m, w in self.parts)
    puts = calls - 1 + np.exp(k)
    return np.sqrt(black.implied_w(k, np.where(k < 0, puts, calls))), None


def test_the_greater_smile_has_convex_prices():
  from experiments.benchmark.rules import RULES

  lo = Lognormals([0.3, 0.7], [0.8, 0.76 / 0.7], [0.25, 0.08])
  hi = Lognormals([0.5, 0.5], [0.9, 1.1], [0.1, 0.3])
  K = np.linspace(0.45, 2.0, 1241)
  k = np.log(K)
  assert lo.atm < hi.atm
  assert (lo(k)[0] > hi(k)[0]).any()  # the rule needs no order
  crossed = 0
  for u in (0.0, 0.25, 0.5, 0.75, 1.0):
    level = (1 - u) * lo.atm**2 + u * hi.atm**2
    o = RULES["greater"](lo, hi, u, level, k)
    c = np.sqrt(level) / hi.atm
    first, second = lo(k)[0] ** 2, (c * hi(k)[0]) ** 2
    both = black.otm(k, first), black.otm(k, second)
    np.testing.assert_allclose(o, np.maximum(*both), rtol=1e-13)
    crossed += np.ptp(np.sign(second - first)) > 0
    # Calls decrease in the strike and are convex.
    slope = np.diff(o + np.maximum(1 - K, 0)) / np.diff(K)
    assert -1 < slope[0] < slope[-1] < 0
    assert np.diff(slope).min() > -1e-11
  assert crossed >= 3


def test_quantiles_against_the_least_average_of_calls(gaps):
  from experiments.benchmark.rules import RULES

  def call(smile, K):
    k = np.log(np.maximum(K, 1e-12))
    return black.call(k, smile(k)[0] ** 2)

  for lo, hi in (gaps[1][1], one_level()):

    def least(s, K, lo=lo, hi=hi):
      K0 = np.linspace(1e-9, 1 - 1e-9, 5001) * K / (1 - s)
      for _ in range(3):  # a finer grid around the least point
        c = (1 - s) * call(lo, K0) + s * call(hi, (K - (1 - s) * K0) / s)
        i = int(np.argmin(c))
        ends = max(i - 1, 0), min(i + 1, len(K0) - 1)
        K0 = np.linspace(K0[ends[0]], K0[ends[1]], 2001)
      return c.min()

    level = 0.6 * lo.atm**2 + 0.4 * hi.atm**2
    s, a, b = 0.4, 0.0, 1.0
    if hi.atm - lo.atm > 1e-9:
      for _ in range(40):  # the weight that gives the at-the-money price
        s = (a + b) / 2
        a, b = (s, b) if least(s, 1.0) < black.call(0.0, level) else (a, s)
    k = np.linspace(-2, 2, 5) * np.sqrt(level)
    want = np.array([least(s, K) for K in np.exp(k)])
    o = RULES["quantiles"](lo, hi, 0.4, level, k)
    want = want - np.maximum(-np.expm1(k), 0)
    np.testing.assert_allclose(o, want, rtol=1e-7, atol=1e-11)


def test_normal_volatility_averaged_along_its_rays(gaps):
  from scipy.optimize import brentq
  from scipy.stats import norm

  from experiments.benchmark.rules import RULES

  def price(x, b):
    """Out of the money, x = K / F - 1, for normal moves with deviation b."""
    return b * norm.pdf(x / b) - abs(x) * norm.sf(abs(x) / b)

  def on_ray(smile, y):
    """The normal volatility at the strike with x = y b."""

    def miss(b):
      k = np.log1p([y * b])
      return price(y * b, b) - black.otm(k, smile(k)[0] ** 2)[0]

    return brentq(miss, 1e-4, 0.9, xtol=1e-15, rtol=1e-14)

  y = np.array([-1.0, -0.3, 0.0, 0.4, 1.7])
  for lo, hi in (*gaps[1][::4], one_level()):
    b = np.array([[on_ray(q, x) for x in y] for q in (lo, hi)])
    b = 0.7 * b[0] + 0.3 * b[1]
    o = np.array([price(*x) for x in zip(y * b, b)])
    level = black.implied_w(0.0, o[2])
    got = RULES["normal"](lo, hi, 0.3, level, np.log1p(y * b))
    np.testing.assert_allclose(got, o, rtol=1e-6)


class Mixture:
  """The smile of S = c + (1 - c) e^X / E e^X, where X is normal with the
  variance s^2 around -m or m, both as likely."""

  def __init__(self, c, s, m):
    self.c, self.s, self.end = c, s, 12 * s + m
    self.forwards = np.exp([[-m], [m]]) / np.cosh(m)
    self.atm = self(np.zeros(1))[0][0]

  def __call__(self, k):
    # Constant beyond the end, where there is no probability left.
    k, inside = np.clip(k, -self.end, self.end), np.abs(k) < self.end
    x = np.log((np.exp(k) - self.c) / (1 - self.c) / self.forwards)
    w, side = self.s**2, np.where(k < 0, -1, 1)
    o = np.where(k < 0, black.put(x, w), black.call(x, w))
    o = (1 - self.c) * (self.forwards * o).mean(axis=0)
    v = np.sqrt(black.implied_w(k, o))
    # The probability beyond the strike, from Black's formula and exactly.
    a, b = -k / v - v / 2, -x / self.s - self.s / 2
    slope = side * (ndtr(side * a) - ndtr(side * b).mean(axis=0))
    slope = slope * np.exp(a * a / 2) * black.SQRT2PI
    return v, np.where(inside, slope, 0)


@pytest.mark.parametrize(
  ("c", "m"), [(0.0, 0.0), (0.0, 0.15), (-0.3, 0.1), (0.2, 0.1)]
)
def test_dynamic_rules_between_two_dates_of_one_process(c, m):
  """dS = v (S - c) dW with v constant and S_0 a mixture. Its local volatility
  depends on the strike only, and it is a martingale of Bass."""
  from experiments.benchmark.rules import RULES

  lo, hi = Mixture(c, 0.1, m), Mixture(c, 0.12, m)
  for u in (0.2, 0.7):
    q = Mixture(c, np.sqrt((1 - u) * 0.1**2 + u * 0.12**2), m)
    k = np.linspace(-4, 4, 33) * q.atm
    k = k[black.otm(k, q(k)[0] ** 2) > 1e-6]
    for name, error in (("diffusion", 1e-4), ("bass", 5e-5)):
      o = RULES[name](lo, hi, 0.5, q.atm**2, k)
      v = np.sqrt(black.implied_w(k, o))
      np.testing.assert_allclose(v, q(k)[0], rtol=error, err_msg=name)


class Touching:
  """The smile q times 1 + 0.2 x^2 / (1 + x^2) with x = k / V(0) - at. The two
  are equal at one strike, or also beyond it, on the `wing`."""

  def __init__(self, q, at, wing):
    self.q, self.at, self.wing = q, at, wing
    self.atm = self(np.zeros(1))[0][0]

  def __call__(self, k):
    v, p = self.q(k)
    x = k / self.q.atm - self.at
    if self.wing:
      x = np.where(x * self.at > 0, 0, x)
    r, slope = 1 + 0.2 * x * x / (1 + x * x), 0.4 * x / (1 + x * x) ** 2
    return v * r, p * r + v * slope / self.q.atm


@pytest.mark.parametrize("wing", [False, True])
@pytest.mark.parametrize("at", [-1.0, 1.0])
def test_dynamic_rules_between_smiles_that_touch(at, wing):
  """No price leaves the range of the two smiles, which is a point where they
  touch. Bass takes a second smile that is up to 0.1% higher."""
  from experiments.benchmark.rules import RULES

  lo = natural([0.2, -0.3, 0.2, 0.3, 0.3])[0]
  hi = Touching(lo, at, wing)
  k = np.linspace(-3, 2.5, 56) * lo.atm
  a, b = (q(k)[0] for q in (lo, hi))
  assert (b / a - 1).min() < 1e-12
  for u in (0.1, 0.5, 0.9):
    level = (1 - u) * lo.atm**2 + u * hi.atm**2
    for name in ("implicit", "diffusion", "bass"):
      above = 1e-3 if name == "bass" else 1e-7
      v = np.sqrt(black.implied_w(k, RULES[name](lo, hi, u, level, k)))
      assert (v > a * (1 - 2e-4)).all(), name
      assert (v < b * (1 + above)).all(), name


def test_a_rule_that_fails_says_so(gaps):
  from experiments.benchmark.rules import RULES

  class Jump:
    """A smile whose calls rise with the strike at k = 0.3, so that a ray
    meets it more than once."""

    atm = 0.1

    def __call__(self, k):
      return np.where(k > 0.3, 0.4, 0.1), np.zeros(np.shape(k))

  k = np.linspace(-0.2, 0.2, 5)
  with pytest.raises(ArithmeticError):
    RULES["normal"](*natural([0.05, 0, 0, 0, 0]), Jump(), 0.5, 0.005, k)
  # No martingale leads from the later smile to the earlier one.
  lo, hi = gaps[1][0]
  for name in ("implicit", "diffusion", "bass"):
    with pytest.raises(ArithmeticError):
      RULES[name](hi, lo, 0.5, (lo.atm**2 + hi.atm**2) / 2, k)
  # And none has a law with a negative density.
  shape = -0.2, 1.5, 1.8, 1.8
  with pytest.raises(ArithmeticError):
    RULES["bass"](*natural([1.0, *shape], [1.3, *shape]), 0.5, 1.3, k)


def test_a_local_volatility_that_diverges_says_so(gaps):
  """An equation with undefined numbers is no ValueError, which would end the
  evaluation of the whole snapshot."""
  from experiments.benchmark.rules import Diffusion

  m = Diffusion(*gaps[1][0], step=True)
  with pytest.raises(ArithmeticError):
    m.solve(np.full_like(m.b, np.nan), m.bend1)


def test_the_implicit_step_solves_its_equation(gaps):
  from experiments.benchmark.rules import RULES

  def bend(x, K):
    """The second derivative in K, for x at the strikes K."""
    left, right = np.diff(x, axis=0) / np.diff(K, axis=0)
    return 2 * (right - left) / (K[2] - K[0])

  for lo, hi in gaps[1][::4]:
    level = 0.6 * lo.atm**2 + 0.4 * hi.atm**2
    k = np.array([-1.5, -0.8, -0.3, 0.3, 0.7, 1.2]) * hi.atm
    k = k + 0.05 * hi.atm * np.array([[-1], [0], [1]])
    a, b = (black.otm(k, q(k)[0] ** 2) for q in (lo, hi))
    c = RULES["implicit"](lo, hi, 0.4, level, k.ravel()).reshape(k.shape)
    # (C - C0) / C'' is the same share of (C1 - C0) / C1'' at all strikes.
    K = np.exp(k)
    t = (c - a)[1] / bend(c, K) * bend(b, K) / (b - a)[1]
    np.testing.assert_allclose(t, t[0], rtol=3e-3)
    assert 0 < t[0] < 1


def test_the_rules_with_a_price_process_are_free_of_arbitrage(gaps):
  from experiments.benchmark.rules import RULES

  # The last pair has the total volatilities of a coin over some years.
  shape = -0.35, 0.82, 0.6, 0.66
  high = natural([0.86, *shape], [1.32, *shape])
  for lo, hi in (*gaps[1][::3], high):
    k = np.linspace(-3, 2, 101) * hi.atm
    levels = lo.atm**2 + np.linspace(0, 1, 5) * (hi.atm**2 - lo.atm**2)
    for name in ("normal", "implicit", "diffusion", "bass"):
      c = np.array([RULES[name](lo, hi, 0.5, w, k) for w in levels])
      # Calls increase in time, and decrease in the strike and are convex.
      assert (np.diff(c, axis=0) > 0).all(), name
      slope = np.diff(c + np.maximum(-np.expm1(k), 0)) / np.diff(np.exp(k))
      assert (slope > -1).all(), name
      assert (slope < 0).all(), name
      assert (np.diff(slope) > 0).all(), name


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
  from experiments.benchmark.rules import (
    Smile,
    conditions,
    density,
    on_rays,
    violations,
  )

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
  # A concave shape at the money has a negative density. Its averages have one
  # on the same rays, which does not count.
  dip = Smile(lo.family, [row[0], row[1], -1.0, *row[3:]])
  y = np.linspace(-1, 1, 201)
  assert density(*on_rays(dip, y), y).min() < -0.1
  assert violations(dip, dip)["g"] >= 0


def test_jets_of_a_smile(gaps):
  for smile in gaps[1][0]:
    knots = smile.a * np.asarray(smile.family.knots)
    k = np.r_[np.linspace(-30, 20, 1001) * smile.a, knots]
    for x, y in zip(smile.jet(k), smile(k, True)):
      np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-13)


def test_reach_is_a_largest_value_over_rays(gaps):
  from experiments.benchmark.rules import conditions

  for lo, hi in gaps[1]:
    lo.quoted = lo.a * np.array([-0.8, 0.3])
    hi.quoted = hi.a * np.array([-0.5, 0.6])
    # Both smiles on a fine grid: the rays, and w - k w' / 2.
    rays, size, ends, quotes = [], [], [], []
    for q in (lo, hi):
      knots = q.a * np.asarray(q.family.knots)
      k = q.a * np.linspace(-60, 40, 200_001)
      v, p = q(k)
      rays.append(k / v)
      size.append(v * v - k * v * p)
      ends.append(np.interp(knots[[0, -1]], k, k / v))
      quotes.append(np.interp(q.quoted, k, k / v))
    (a, b), (c, d) = np.transpose(ends), np.transpose(quotes)
    got = conditions(lo, hi)
    for name, first, last in (
      ("reach", min(a), max(b)),
      ("reach_quoted", max(c), min(d)),
    ):
      want = max(
        x[(y >= first) & (y <= last)].max() for x, y in zip(size, rays)
      )
      assert got[name] == pytest.approx(want, rel=1e-3)
    assert got["reach"] >= got["near"] >= got["reach_quoted"]
  # No ray lies between the quotes of both.
  lo.quoted, hi.quoted = np.array([-1, -0.5]), np.array([0.5, 1])
  got = conditions(lo, hi)
  assert np.isnan(got["reach_quoted"])
  assert got["ok_quoted"]


class Bowl:
  """w = V^2 with the slope +-be beyond +-c and a parabola between them; the
  slopes on both sides are given."""

  def __init__(self, al, slopes, c):
    self.al, self.slopes, self.c = al, slopes, c
    self.a, self.atm, self.quoted = 1.0, np.sqrt(al), np.array([-c, c])
    self.family = SimpleNamespace(knots=(-c, 0.0, c))
    self.domain = -np.inf, np.inf

  def __call__(self, k):
    x, be = np.abs(k), np.where(k < 0, *self.slopes)
    out = x > self.c
    w = self.al + be * np.where(out, x - self.c / 2, x * x / (2 * self.c))
    v = np.sqrt(w)
    return v, be * np.sign(k) * np.where(out, 1, x / self.c) / (2 * v)


def test_the_bound_holds_until_both_smiles_are_straight():
  from experiments.benchmark.rules import BOUND, conditions

  for slopes in ((1.9, 0.02), (0.02, 1.9)):  # one steep wing
    steep = Bowl(0.04, slopes, 0.01)
    # On its wing w = al + be |k|, V^2 - k V V' is al + be |k| / 2, which
    # passes 24 near the ray 3.6. The other is straight from the ray y on.
    al, be = 0.04 - 1.9 * 0.01 / 2, 1.9
    for c, y, ok in (
      (1.0, 1 / np.sqrt(0.05), False),
      (0.5, 0.5 / 0.045**0.5, True),
    ):
      flat = Bowl(0.04, (0.02, 0.02), c)
      k = (be * y * y + np.sqrt((be * y * y) ** 2 + 4 * al * y * y)) / 2
      for pair in ((steep, flat), (flat, steep)):
        got = conditions(*pair)
        assert got["near"] < 0.1
        assert got["reach"] == pytest.approx(al + be * k / 2, rel=1e-12)
        assert got["ok"] == ok
        assert ok == (al + be * k / 2 < BOUND)


@pytest.mark.parametrize("other", [0.15, 0.3])
@pytest.mark.parametrize("rule", ["rays", "rays-variance", "quantiles"])
def test_prices_where_a_smile_has_a_negative_variance(rule, other):
  """The smile has no volatility at the strikes from `zero` to 0.26, and V
  falls to zero before them. The references for the rays have the averages on a
  fine grid of them. That for equal probability is the least average of calls,
  which are worth their intrinsic value from `zero` on."""
  from experiments.benchmark.rules import RULES

  dips, flat = natural([0.2, -1.4, 0.1, 0.3, 2.0], [other, 0.0, 0.1, 0.1, 0.1])
  zero = dips.domain[1]
  with np.errstate(invalid="ignore"):
    assert np.isnan(dips(np.linspace(zero + 1e-6, 0.26, 9))[0]).all()
  lo, hi = sorted([dips, flat], key=lambda q: q.atm)
  level = 0.6 * lo.atm**2 + 0.4 * hi.atm**2
  k = np.array([-0.25, -0.1, 0.0, 0.05, 0.9 * zero, zero + 0.01, 0.25, 0.4])
  with np.errstate(invalid="ignore", divide="ignore"):
    got = RULES[rule](lo, hi, 0.4, level, k)

  def total(q, k):
    end = zero if q is dips else np.inf
    inside = np.minimum(k, end * (1 - 1e-12))
    return np.where(k < end, q(inside)[0], 0.0)

  if rule != "quantiles":
    power = 1 if rule == "rays" else 2
    y = np.linspace(-1.5, 12, 200_001)
    rays = []
    for q in (lo, hi):
      ends = -1, zero if q is dips else 5
      x = ends[0] + (ends[1] - ends[0]) * np.linspace(0, 1, 400_001)[:-1]
      # Closer together where V falls to zero.
      x = x if q is flat else ends[1] - (ends[1] - x) ** 2 / (ends[1] + 1)
      rays.append(np.interp(y, x / total(q, x), total(q, x)))
    at = [q.atm**power for q in (lo, hi)]
    s = (level ** (power / 2) - at[0]) / (at[1] - at[0])
    v = ((1 - s) * rays[0] ** power + s * rays[1] ** power) ** (1 / power)
    want = black.otm(k, np.interp(k, y * v, v) ** 2)
    assert k[-1] < y[-1] * v[-1]
    np.testing.assert_allclose(got, want, rtol=1e-6)
    return

  def least(s, K):
    K0 = np.linspace(1e-9, 1 - 1e-9, 20_001) * K / (1 - s)
    for _ in range(3):
      K1 = (K - (1 - s) * K0) / s
      c = sum(
        w * black.call(np.log(x), total(q, np.log(x)) ** 2)
        for w, q, x in ((1 - s, lo, K0), (s, hi, K1))
      )
      i = int(np.argmin(c))
      ends = max(i - 1, 0), min(i + 1, len(K0) - 1)
      K0 = np.linspace(K0[ends[0]], K0[ends[1]], 2001)
    return c.min()

  a, b = 0.0, 1.0
  for _ in range(40):  # the weight that gives the at-the-money price
    s = (a + b) / 2
    a, b = (s, b) if least(s, 1.0) < black.call(0.0, level) else (a, s)
  want = np.array([least(s, K) for K in np.exp(k)])
  want -= np.maximum(-np.expm1(k), 0)
  np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-11)


@pytest.mark.parametrize("last", [0.08, 0.2, 0.35])
@pytest.mark.parametrize("swap", [False, True])
def test_counts_where_a_smile_has_a_negative_variance(last, swap):
  """The last quote is before, at and beyond the strikes without a volatility.
  V falls to zero before them, so in the last two cases the quotes meet every
  ray on this side. The reference has the rays, the slopes in y and the
  averages from a fine grid and its spline."""
  from scipy.interpolate import CubicSpline

  from experiments.benchmark.rules import conditions, densities, quoted_rays

  dips, flat = natural([0.2, -1.4, 0.1, 0.3, 2.0], [0.3, 0.0, 0.1, 0.1, 0.1])
  dips.quoted, flat.quoted = np.array([-0.3, last]), np.array([-0.2, 0.25])
  pair = (flat, dips) if swap else (dips, flat)
  k = np.linspace(0, 0.4, 400_001)
  with np.errstate(invalid="ignore"):
    zero = k[np.isnan(dips(k)[0]).argmax() - 1]  # the last one with a V
    got, inner = conditions(*pair), densities(*pair, ["rays"])["inner_rays"]
  assert dips.domain == pytest.approx((-np.inf, zero), abs=2e-6)
  assert 0.08 < zero < 0.2  # as the three cases need it
  # No volatility at some strike, so it cannot hold on every ray.
  assert not got["ok"]

  curves, rays, most = [], [], []
  for q in (dips, flat):
    end = min(q.quoted[1], zero) if q is dips else q.quoted[1]
    k = end - (end - q.quoted[0]) * np.linspace(1, 0, 40_001) ** 2
    v, p = q(k)
    curves.append(CubicSpline(k / v, v))
    rays.append(k / v)
    most.append(v * v - k * v * p)
  first, end = max(y[0] for y in rays), min(y[-1] for y in rays)
  assert quoted_rays(dips)[1] == (np.inf if last > zero else rays[0][-1])
  want = max(
    x[(y >= first) & (y <= end)].max() for x, y in zip(most, rays, strict=True)
  )
  assert got["reach_quoted"] == pytest.approx(want, rel=1e-3)
  assert got["ok_quoted"]

  y = np.linspace(first, end, 20_001)
  jets = [np.array([c(y, i) for i in range(3)]) for c in curves]

  def g(v, v1, v2):
    k, k1, k2 = y * v, v + y * v1, 2 * v1 + y * v2
    p, c = v1 / k1, (v2 * k1 - v1 * k2) / k1**3
    return (1 - k * p / v) ** 2 - (v * p) ** 2 / 4 + v * c

  free = np.minimum(*(g(*x) for x in jets)) >= 0
  each = (g(*((1 - u) * jets[0] + u * jets[1])) for u in np.linspace(0, 1, 65))
  assert inner == pytest.approx(min(x[free].min() for x in each), abs=2e-3)


@pytest.mark.parametrize(
  ("lo", "hi", "ok"),
  [
    # Up to 21.0.
    ((1.8, 0.04, 0.26, 0.09, 0.52), (4.57, -0.01, 0.03, 0.1, 0.3), True),
    # 23.7 between the end knots and 24.6 beyond them, then 24.1 inside.
    ((2.19, 0.05, 0.03, 0.14, 0.23), (4.87, -0.01, 0.08, 0.28, 0.16), False),
    ((2.01, -0.07, 0.15, 0.22, 0.33), (4.91, 0.01, 0.06, 0.13, 0.27), False),
  ],
)
def test_the_certificate_asks_for_the_same_condition(lo, hi, ok):
  from experiments.benchmark.rules import conditions
  from smileforge import Natural, Surface

  assert conditions(*natural(lo, hi))["ok"] == ok
  family = Natural((-2.0, -1.0, 0.0, 1.0, 2.0))
  for row in (lo, hi):
    Surface([1.0], [row], family)
  if ok:
    Surface([1.0, 2.0], [lo, hi], family)
    return
  with pytest.raises(Rejected) as error:
    Surface([1.0, 2.0], [lo, hi], family)
  assert error.value.check == "interpolation"


def test_averages_of_two_smiles_with_one_level():
  from experiments.benchmark.rules import RULES

  lo, hi = one_level()
  k, level = np.linspace(-0.8, 0.8, 9), lo.atm**2
  w = [q(k)[0] ** 2 for q in (lo, hi)]
  want = black.otm(k, 0.7 * w[0] + 0.3 * w[1])
  for name in ("strike", "shape"):
    o = RULES[name](lo, hi, 0.3, level, k)
    np.testing.assert_allclose(o, want, rtol=1e-12, err_msg=name)
  o = RULES["blend"](lo, hi, 0.3, level, k)
  want = 0.7 * black.otm(k, w[0]) + 0.3 * black.otm(k, w[1])
  np.testing.assert_allclose(o, want, rtol=1e-12)
  # The other averages have this pair in tests of their own.
  for name, rule in RULES.items():
    for u in (0, 1):
      o = rule(lo, hi, u, level, k)
      end = np.maximum(*w) if name == "greater" else w[u]
      np.testing.assert_allclose(o, black.otm(k, end), rtol=1e-9, err_msg=name)


@pytest.mark.parametrize(
  "rows",
  [
    # Smiles without arbitrage, but averages at equal d1 and d2 have some.
    ([0.38, -0.55, 0.9, 1.27, 0.79], [1.87, 0.75, 0.57, 0.35, 0.87]),
    ([0.7, -0.02, 0.72, 0.83, 1.09], [2.47, -0.05, 1.17, 0.71, 0.75]),
    # Smiles with negative densities, which are left out.
    ([0.14, 0.8, 2.3, 1.5, 2.7], [0.84, -0.1, 1.6, 1.2, 0.4]),
    ([0.2, 0.5, 0.1, 0.7, 0.2], [0.4, 0.5, -0.3, 0.2, 1.0]),
  ],
)
def test_least_densities_against_butterflies_of_prices(rows):
  """The least g over the levels and strikes, from the prices of the rules,
  where neither smile has a negative density at the strikes averaged."""
  from scipy.optimize import minimize

  from experiments.benchmark.rules import AVERAGES, RULES, densities
  from experiments.benchmark.rules_log import g_of

  lo, hi = natural(*rows)
  w0, w1 = lo.atm**2, hi.atm**2
  got = densities(lo, hi)
  far = np.linspace(-30, 30, 100_001)
  V = [q(far)[0] for q in (lo, hi)]

  def between(rule, u):
    """The level: `white` has its own, a power of time."""
    power = w0 * (w1 / w0) ** np.log2(1 + u)  # from the time 1 to 2
    return power if rule == "white" else (1 - u) * w0 + u * w1

  def averaged(rule, u, k, v):
    """The strikes of both smiles behind the strike k, where V is v."""
    lam = AVERAGES[rule][0]
    for q, c in zip((lo, hi), V):
      if rule == "white":
        yield k * np.sqrt(q.time / (1 + u))
      elif lam is None:
        yield k if rule == "strike" else k / np.sqrt(between(rule, u)) * q.atm
      else:
        yield np.interp(k / v + lam * v, far / c + lam * c, far)

  def g(rule, u, z, h=3e-5):
    level = between(rule, u)
    k = np.atleast_1d(z) * np.sqrt(level) + h * np.array([[-1], [0], [1]])
    o = RULES[rule](lo, hi, u, level, k.ravel()).reshape(k.shape)
    # Three puts or three calls, whichever are out of the money.
    side, K = np.where(k[1] < 0, 1, -1), np.exp(k)
    c = np.where(side * k > 0, o + side * np.expm1(k), o)
    left, right = (c[1] - c[0]) / (K[1] - K[0]), (c[2] - c[1]) / (K[2] - K[1])
    v = np.sqrt(black.implied_w(k[1], o[1]))
    d2 = -k[1] / v - v / 2
    bend = 2 * (right - left) / (K[2] - K[0]) * K[1]
    out = bend * v * black.SQRT2PI * np.exp(d2**2 / 2)
    ends = zip((lo, hi), averaged(rule, u, k[1], v))
    return np.where(np.min([g_of(*x) for x in ends], axis=0) < 0, np.inf, out)

  z, us = np.linspace(-3.5, 2, 221), np.linspace(0, 1, 17)
  for rule in AVERAGES:
    table = np.array([g(rule, u, z) for u in us])
    i, j = np.unravel_index(table.argmin(), table.shape)
    r = minimize(
      lambda x, rule=rule: float(g(rule, *x)[0]),
      (us[i], z[j]),
      bounds=((0, 1), (-4.5, 3.5)),
      method="Nelder-Mead",
      options=dict(xatol=1e-4, fatol=1e-6),
    )
    assert got[f"g_{rule}"] == pytest.approx(r.fun, abs=2e-3), rule
    if r.fun > -0.01:  # of one of the smiles
      continue
    assert got[f"z_{rule}"] == pytest.approx(r.x[1], abs=0.01), rule
    # Quotes on both sides or on one side of the strikes averaged there.
    a = np.sqrt(between(rule, r.x[0]))
    k = r.x[1] * a
    o = RULES[rule](lo, hi, r.x[0], a * a, np.array([k]))
    v = np.sqrt(black.implied_w(k, o[0]))
    for q, at in zip((lo, hi), averaged(rule, r.x[0], k, v)):
      lo.quoted = hi.quoted = np.array([-99, 99])
      for ends, inside in (((-0.02, 9), True), ((0.02, 9), False)):
        q.quoted = at + np.array(ends)
        assert densities(lo, hi)[f"quoted_{rule}"] == inside, rule


def test_densities_at_quoted_strikes(gaps):
  """The least g and growth where both smiles have quotes, on a fine grid."""
  from experiments.benchmark.rules import AVERAGES, densities

  lo, hi = gaps[1][1]
  every = densities(lo, hi)
  assert set(every) == {
    f"{part}_{rule}"
    for rule in AVERAGES
    for part in ("g", "z", "quoted", "inner")
  } | {
    f"{part}_{rule}"
    for rule in ("shape", "white")
    for part in ("growth", "growth_inner")
  }
  # A run with some rules only finds the same.
  some = densities(lo, hi, ("white", "rays", "other"))
  assert {name.rpartition("_")[2] for name in some} == {"white", "rays"}
  assert some.items() <= every.items()
  for rule in AVERAGES:
    # Quotes everywhere, on some strikes, and on no common ones.
    everywhere = -np.inf, np.inf
    for ends, order in ((everywhere, "=="), ((-0.7, 0.4), ">="), ((8, 9), "")):
      lo.quoted, hi.quoted = lo.atm * np.array(ends), hi.atm * np.array(ends)
      if not order:
        hi.quoted = -hi.quoted[::-1]
      got = densities(lo, hi, (rule,))
      assert got[f"g_{rule}"] == every[f"g_{rule}"]
      least, inner = got[f"g_{rule}"], got[f"inner_{rule}"]
      if order == "==":
        assert inner == least
      elif order == ">=":
        assert inner > least
        assert not got[f"quoted_{rule}"]
      else:
        assert inner == np.inf


@pytest.mark.parametrize(
  ("rows", "falls"),
  [
    (([0.2, -0.36, 0.92, 0.88, 0.2], [0.27, -0.5, 0.34, 0.74, 0.4]), True),
    (([0.2, 0.06, 1.21, 1.05, 0.72], [0.35, -0.17, 1.43, 1.67, 0.87]), False),
  ],
)
def test_the_total_variance_can_fall_under_two_rules(rows, falls):
  """Between two smiles that the library accepts, against differences in time
  of the rules' prices."""
  from experiments.benchmark.rules import AVERAGES, RULES, densities
  from smileforge import Natural, Surface

  Surface([1.0, 2.0], rows, Natural((-2.0, -1.0, 0.0, 1.0, 2.0)))
  lo, hi = natural(*rows)
  k = hi.atm * np.linspace(-6, 6, 961)
  s = np.linspace(0, 1, 65)
  levels = lo.atm ** (2 - 2 * s) * hi.atm ** (2 * s)
  ends = -0.55, 0.3
  lo.quoted = hi.quoted = np.array(ends)
  got = densities(lo, hi)
  for rule in AVERAGES:
    # At the time 2^s of `white` the clock has gone the part 2^s - 1.
    w = [
      black.implied_w(k, RULES[rule](lo, hi, 2**x - 1, level, k))
      for x, level in zip(s, levels)
    ]
    # Along `white` time doubles, along `shape` the level goes from lo to hi.
    unit = np.log(2 if rule == "white" else (hi.atm / lo.atm) ** 2)
    growth = np.diff(np.log(w), axis=0) * (len(s) - 1) / unit
    if rule not in ("shape", "white"):
      assert growth.min() > 0, rule
      continue
    assert (growth.min() < 0) == falls
    assert got[f"growth_{rule}"] == pytest.approx(growth.min(), abs=0.01)
    # Where the strikes read in both smiles lie between the quotes.
    a, b = (1, 2**0.5) if rule == "white" else (lo.atm, hi.atm)
    middle = (s[1:] + s[:-1])[:, None] / 2
    x = k / (a ** (1 - middle) * b**middle)
    seen = [(ends[0] <= c * x) & (c * x <= ends[1]) for c in (a, b)]
    inner = np.where(seen[0] & seen[1], growth, np.inf).min()
    assert got[f"growth_inner_{rule}"] == pytest.approx(inner, abs=0.02)


def test_an_average_at_equal_d2_can_turn_back():
  from experiments.benchmark.rules import Smile, densities
  from smileforge.family import Natural

  # Total volatility falls steeply on the call side of the second smile.
  z = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
  f = np.array([2.7, 1.8, 1.0, 2.0, 1.9, 1.2, 1.2])
  for side, rule in ((1, "d2"), (-1, "d1")):
    family = Natural(np.sort(side * z))
    b = np.linalg.solve(np.delete(family.at(z * side)[0], 2, 0), f[z != 0] - 1)
    flat = Smile(family, [0.1, *(0 * b)], time=1.0)
    steep = Smile(family, [1.1, *b], time=2.0)
    got = densities(flat, steep)
    assert got[f"g_{rule}"] == -np.inf
    # Along the rays it can't.
    assert np.isfinite(got["g_rays"])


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


def test_root_ends_the_cycles_of_newton():
  from experiments.benchmark.rules import root

  # Newton's steps for this function cycle between -1 and 1 from either end.
  def fun(x):
    y = np.sign(x) * np.sqrt(np.abs(x))
    return y, 0.5 / np.sqrt(np.maximum(np.abs(x), 1e-300))

  x = root(fun, np.array([1.0, -1.0, 0.3]), -7.0, 5.0)
  np.testing.assert_allclose(x, 0, atol=1e-12)


def test_rules_are_scored_on_both_clocks_for_spx(monkeypatch):
  from dataclasses import replace

  from experiments.benchmark import rules_run
  from experiments.benchmark.prep import trading_time

  def refuse(_):
    raise Rejected("refused")

  # A market at New York's close.
  df = market("skew", "outliers", n=8, when="2025-03-03T21:00Z")[0]
  # Its strikes are no contracts of the index, which would leave them out.
  mk = replace(build_market(df), underlying="SPX")
  cvi = (refuse, rules_run.FITS["cvi"][1])
  monkeypatch.setitem(rules_run.FITS, "cvi", cvi)
  e, _, f, _ = map(pd.DataFrame, rules_run.score(mk, "SPX_test"))
  assert set(e.fit) == {"svi", "none"}
  # A fit without a solution is a row with its reason.
  assert f[f.fit != "cvi"].ok.all()
  assert list(f.error[~f.ok]) == ["Rejected: refused"] * (f.fit == "cvi").sum()
  assert (f.fit == "cvi").sum() > 0
  second = f[f.clock == "calendar"]
  both = [("one-out", fit) for fit in ("cvi", "svi")]
  assert list(zip(second.design, second.fit)) == both
  # A part of the run has the same rows.
  only = dict(rules=["strike"], fits=["svi"], designs=["one-out"])
  part = pd.DataFrame(rules_run.score(mk, "SPX_test", **only)[0])
  assert [*part.clock.unique()] == ["trading", "calendar"]
  same = (e.design == "one-out") & (e.fit == "svi") & (e.rule == "strike")
  pd.testing.assert_frame_equal(part, e[same].reset_index(drop=True))
  # The clock moves the at-the-money level of a held-out expiry: linear in
  # its own time between the fitted ones or a power of it, for quotes of the
  # same variance.
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  kept, held = splits.between(prep.T)["one-out"]
  q = prep.t[prep.t.e.isin(kept)]
  for clock, time in (("trading", trading_time(mk)), ("calendar", prep.T)):
    s = rules_run.smiles_of("svi", q, time[q.e])
    times, atm = [x.time for x in s], [x.atm**2 for x in s]
    np.testing.assert_array_equal(times, time[kept])
    x = e[(e.clock == clock) & (e.design == "one-out") & (e.fit == "svi")]
    level = x.groupby("e")[["level", "power_level"]].first()
    assert list(level.index) == list(held)
    want = np.interp(time[held], times, atm)
    np.testing.assert_allclose(level["level"], want, rtol=1e-12)
    want = np.interp(np.log(time[held]), np.log(times), np.log(atm))
    np.testing.assert_allclose(np.log(level.power_level), want, atol=1e-12)


def test_the_smiles_are_those_of_the_fits():
  """Nothing changes the solution of either fit, whatever its arbitrage."""
  import smileforge
  from experiments.benchmark import rules_run, svi
  from experiments.benchmark.models import _train

  mk = build_market(market("smooth", "sparse", n=5, seed=3)[0])
  t = _train(prepare(mk, np.ones(len(mk.groups), bool)))
  # Quotes with errors, so that the best smiles have arbitrage.
  errors = np.random.default_rng(0).normal(1, 0.05, len(t))
  for name in ("mid_iv", "iv_bid", "iv_ask"):
    t[name] *= errors
  times = 1.3 * t["T"].to_numpy()
  cols = t[["mid_iv", "iv_bid", "iv_ask"]].to_numpy()
  quotes = np.c_[times, t.k, cols * np.sqrt(t["T"] / times).to_numpy()[:, None]]
  trace = {}
  with contextlib.suppress(Rejected):
    smileforge.fit_cvi(quotes, trace=trace)
  smiles = rules_run.smiles_of("cvi", t, times)
  assert [x.time for x in smiles] == list(np.unique(times))
  np.testing.assert_array_equal([[x.a, *x.b] for x in smiles], trace["fitted"])
  np.testing.assert_array_equal(smiles[0].family.knots, trace["family"].knots)
  # The library would have changed these.
  assert trace["fitted_check"]
  got = rules_run.smiles_of("svi", t, times)
  assert [x.raw for x in got] == [x.raw for x in svi.fit_svi(quotes)]
  # Each expiry has its own fit, so another one does not matter to it.
  last = quotes[times == times.max()]
  assert svi.fit_svi(last)[0].raw == pytest.approx(got[-1].raw, rel=1e-6)
  ends = t.groupby("e").k.agg(["min", "max"]).to_numpy()
  for some in (smiles, got):
    np.testing.assert_array_equal([x.quoted for x in some], ends)


def test_arbitrage_of_the_fitted_smiles_is_not_that_of_a_rule():
  """Along rays a negative density comes from one of the smiles only, and the
  total variance is not counted as falling where the later smile is lower."""
  from experiments.benchmark.rules import densities, violations
  from experiments.benchmark.rules_log import slowest
  from experiments.benchmark.svi import SVI

  # Axel Vogt's example in Gatheral and Jacquier (2014).
  bad = SVI(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153, time=1.0)
  high = SVI(0.08, 0.1, 0.3, 0.3, 0.5, time=2.0)
  k = np.linspace(-3, 3, 2001)
  assert bad.g(k).min() < -1e-3 < 0 < high.g(k).min()
  got = densities(bad, high)
  assert got["g_rays"] >= -1e-9
  assert violations(bad, high)["g"] >= -1e-9
  # Between two smiles without arbitrage nothing is left out.
  flat, other = SVI(0.04, 0, 0, 0, 0.1, time=1.0), SVI(0.05, *high.raw[1:])
  other.time = 2.0
  assert densities(flat, other)["g_rays"] > 0
  # The later smile is below the first one at all strikes: everywhere the
  # variance falls, and nowhere because of the rule.
  low = SVI(0.03, 0, 0, 0, 0.1, time=2.0)
  assert violations(flat, low)["order"] < 0
  got = densities(flat, low)
  assert got["growth_white"] == got["growth_shape"] == np.inf
  flat.quoted = low.quoted = np.array([-1.0, 1])
  assert slowest(flat, low)["growth"] == np.inf
  got = densities(flat, SVI(0.05, 0, 0, 0, 0.1, time=2.0))
  assert got["growth_white"] == pytest.approx(np.log(1.25) / np.log(2))


def test_the_longest_increasing_part_of_a_sequence():
  from experiments.benchmark.rules import _increasing

  def increases(x):
    return all(a < b for a, b in pairwise(x))

  rng = np.random.default_rng(0)
  for n in (1, 4, 8):
    for _ in range(30):
      y = rng.integers(0, 9, n)
      kept = _increasing(y)
      assert increases(kept)
      assert increases(y[kept])
      parts = (x for r in range(n) for x in combinations(y, r + 1))
      assert len(kept) == max(len(x) for x in parts if increases(x))


def test_lines_between_quotes():
  from experiments.benchmark.rules import Lines

  k = np.linspace(-1.2, 1, 12)
  v = 0.2 + 0.1 * k * k
  q = Lines(k[::-1], v[::-1])  # in any order
  middle = (k[1:] + k[:-1]) / 2
  got, slope = q(np.r_[-2, middle, 3])
  want = np.r_[v[0], (v[1:] + v[:-1]) / 2, v[-1]]
  np.testing.assert_allclose(got, want, rtol=1e-14)
  want = np.r_[0, np.diff(v) / np.diff(k), 0]
  np.testing.assert_allclose(slope, want, rtol=1e-12)
  assert q.atm == pytest.approx(0.2, rel=1e-14)
  # Between the quotes, by the strike and by the ray.
  x, y = np.array([-1.3, -1.1, -1.1, 0.5]), np.array([0.5, 0.33, 0.3, 0.2])
  assert list(q.covers(x, y)) == [False, True, False, True]
  # One quote so high that its ray lies below the one before it goes.
  high = np.where(np.arange(12) == 9, 2, v)
  np.testing.assert_allclose(Lines(k, high).k, np.delete(k, 9))
  # Many quotes are smoothed by the median of five.
  k = np.linspace(-1, 1, 25)
  noisy = 0.3 + 0.01 * (np.arange(25) % 7 == 4)
  np.testing.assert_allclose(Lines(k, noisy).v, 0.3)


def test_errors_are_sums_over_the_quotes_of_a_region():
  from experiments.benchmark.rules import Lines
  from experiments.benchmark.rules_run import LEVELS, REGIONS, score_expiry

  mk = build_market(market("smooth", n=4, strikes=200)[0])
  prep = prepare(mk, np.ones(len(mk.groups), bool))
  T, t = prep.T, prep.t[(prep.t.e == 2) & prep.t.mid_iv.notna()]
  # A bid without a volatility: this quote has no error in volatility.
  prep.t.loc[t.index[4], "iv_bid"] = np.nan
  t = prep.t.loc[t.index]
  # Two flat smiles, whose averages are flat under both rules.
  ivs = 0.3, 0.7
  lo, hi = (Lines([-9, 9], [s * a**0.5] * 2) for s, a in zip(ivs, T[[1, 3]]))
  rows = score_expiry(prep, 2, lo, hi, T[[1, 3]], T[2])
  got = pd.DataFrame(rows).set_index(["rule", "region"])
  w, own = np.square(ivs) * T[[1, 3]], prep.sigma_star[2] ** 2 * T[2]
  power = np.interp(np.log(T[2]), np.log(T[[1, 3]]), np.log(w))
  levels = np.interp(T[2], T[[1, 3]], w), np.exp(power), own
  assert w[0] < own < w[1]
  region = np.digitize(np.abs(t.k) / np.sqrt(own), [1, 2.5], right=True)
  region = np.take(REGIONS, region)
  half = np.maximum(t.ask - t.bid, t.tick) / 2
  for name, level in zip(LEVELS, levels):
    p = np.where(t.side == "C", black.call(t.k, level), black.put(t.k, level))
    iv = np.sqrt(level / T[2])
    out = np.maximum(np.maximum(t.bid - p, p - t.ask), 0)
    vol = np.maximum(np.maximum(t.iv_bid - iv, iv - t.iv_ask), 0)
    want = pd.DataFrame(
      {
        "n": 1,
        "n_vol": t.iv_bid.notna(),
        name: out / half,
        f"mid_{name}": (p - (t.bid + t.ask) / 2).abs() / half,
        f"vol_{name}": 100 * vol.where(t.iv_bid.notna()),
        f"in_{name}": out == 0,
      }
    )
    want = want.groupby(region).sum()
    assert want["n_vol"].sum() == len(t) - 1
    assert 0 < want[f"in_{name}"].sum() < len(t)
    for rule in ("rays", "strike"):
      x = got.loc[rule].loc[want.index, want.columns]
      np.testing.assert_allclose(x, want.astype(float), rtol=1e-8, atol=1e-12)


@pytest.fixture
def few(monkeypatch):
  """rules_run with CVI and `none` only, under rays, strike and what else a
  test adds to the dictionary RULES."""
  from experiments.benchmark import rules_run

  rules = {name: rules_run.RULES[name] for name in ("rays", "strike")}
  monkeypatch.setattr(rules_run, "RULES", rules)
  monkeypatch.delitem(rules_run.FITS, "svi")
  return rules_run


def test_coins_run_on_both_clocks_with_every_design_and_fit(few):
  df = market("smooth", n=7, strikes=16)[0].assign(underlying="BTC")
  e, g, f, s = map(pd.DataFrame, few.score(build_market(df), "BTC_test"))
  assert f.ok.all()
  designs = {"one-out", "thin-0.4", "thin-0.8"}
  runs = {("all", "cvi"), *product(designs, ("cvi", "none"))}
  for clock in ("trading", "calendar"):
    x = f[f.clock == clock]
    assert sorted(zip(x.design, x.fit)) == sorted(runs)
    assert set(e.design[e.clock == clock]) == designs
  assert set(s.clock) == {"trading", "calendar"}
  # Without a model there are two rules, at the quotes that both can read,
  # and no gaps to check.
  assert set(g.fit) == {"cvi"}
  n = e.groupby(["fit", "rule"]).n.sum()
  assert list(n["none"].index) == ["rays", "strike"]
  assert 0 < n["none", "rays"] == n["none", "strike"] < n["cvi", "rays"]


def test_a_run_with_some_rules_has_the_numbers_of_the_whole_one():
  from experiments.benchmark import rules_run

  mk = build_market(market("smooth", n=5, strikes=16)[0])
  e, g, f, _ = map(pd.DataFrame, rules_run.score(mk, "A"))
  some = ["white", "rays"]
  x, h, d, _ = map(pd.DataFrame, rules_run.score(mk, "A", some))
  assert f.ok.all()
  assert list(d.fit) == list(f.fit)
  # Without a fit the two rules are always the same.
  both = e.rule.isin(some) | (e.fit == "none")
  at = ["design", "fit", "e", "region", "rule"]
  a, b = (t.set_index(at).sort_index() for t in (e[both], x))
  pd.testing.assert_frame_equal(a, b)
  names = {f"{part}_{r}" for r in some for part in ("g", "z", "quoted")}
  assert names <= set(h) < set(g)
  pd.testing.assert_frame_equal(g[h.columns], h)


def test_other_indexes_have_a_trading_clock_and_monthlies(few):
  # In hours; three of the expiries are at ten in the morning in New York.
  hours = 24 * np.array([4, 18, 25, 53, 67, 109, 200]) - [0, 7, 0, 7, 0, 7, 0]
  times = hours / (24 * 365)
  df = market("skew", when="2025-03-03T21:00Z", times=times, strikes=16)[0]
  df["strike"] = 5 * np.round(4000 * df.strike)
  df[["spot", "future"]] *= 20_000
  for name in ("NDX", "RUT"):
    mk = build_market(df.assign(underlying=name))
    assert list(few.clocks(mk)) == ["trading", "calendar"]
  _, _, f, _ = map(pd.DataFrame, few.score(mk, "RUT_test"))
  row = f[(f.design == "monthlies") & (f.fit == "cvi")]
  assert list(row.clock) == ["trading"]
  assert (row.kept.item(), row.held.item()) == (3, 1)
  x = f[f.clock == "calendar"]
  assert list(zip(x.design, x.fit)) == [("one-out", "cvi")]


def test_a_run_counts_failed_rules_and_stops_at_a_bug(
  few, monkeypatch, tmp_path, capsys
):
  from concurrent.futures import ThreadPoolExecutor

  def fail(*_):
    raise ArithmeticError("no date")

  def bug(*_):
    raise ValueError("a bug")

  def load(_):
    return build_market(market("smooth", n=4, strikes=16)[0])

  monkeypatch.setattr(few, "ProcessPoolExecutor", ThreadPoolExecutor)
  few.RULES["bass"] = fail
  few.run(load, ["a", "b"], tmp_path / "run", 1)
  e = pd.read_parquet(tmp_path / "run" / "errors.parquet")
  parts, levels = ("", "mid_", "vol_", "in_"), ("err", "power", "own")
  sums = [p + x for p in parts for x in levels]
  bad = e.rule == "bass"
  assert bad.any()
  assert e.loc[bad, sums].isna().all(axis=None)
  assert e.loc[~bad, sums].notna().all(axis=None)
  assert set(e.snapshot) == {"a", "b"}
  assert f"  {bad.sum()} bass" in capsys.readouterr().out.splitlines()
  few.RULES["bass"] = bug
  with pytest.raises(ValueError, match="a bug"):
    few.run(load, ["a"], tmp_path / "bug", 1)
