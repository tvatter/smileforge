"""From a frozen snapshot to model inputs, estimated from training rows only.

Targets. One target per (expiry, strike) group: the option that is out of the
money against the contemporaneous spot (put if K < S, else call). Spot is an
independent observation, so the target set does not depend on the split. A
target is eligible when that option has a bid > 0 and an ask > bid. An ask at or
above the most that the option can be worth is no quote (`build_market`). Calls
and puts at the same strike stay in one group and are always held out together.

Forward and discount, from training groups only (`prepare`):
- premium in currency (SPX, USD): robust weighted regression of the parity
  C - P = D F - D K on near-the-money training pairs; D = -slope,
  F = intercept/D. Not used where D implies a rate far from 0 to 10%.
- premium in forward units (Deribit coin premiums, synthetic): D = 1 by the
  venue convention (premium = Black price with the venue forward / forward).
  F is the quoted future when one exists (an independent contemporaneous
  observation, shared by all splits), otherwise parity C - P = 1 - K/F on
  training pairs.
- expiries without usable training pairs (held-out expiries) interpolate
  log F and log D linearly in T between estimated neighbors (D(0) = 1). Beyond
  the last estimate, the carry and the rate from today to it continue.

Mid IV inverts the out-of-the-money normalized mid. The IV error scale is the
half-spread over vega, with the half-spread floored at half a tick. The anchor
sigma_star interpolates training mid IV at k = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
  AbstractHolidayCalendar,
  GoodFriday,
  Holiday,
  USLaborDay,
  USMartinLutherKingJr,
  USMemorialDay,
  USPresidentsDay,
  USThanksgivingDay,
  nearest_workday,
  sunday_to_monday,
)

from . import black

YEAR = 365 * 86400.0


class Holidays(AbstractHolidayCalendar):
  """Scheduled full-day closings of the New York Stock Exchange from 2022
  on. A New Year's Day on a Saturday is not observed."""

  rules = [  # noqa: RUF012  (pandas reads this class attribute)
    Holiday("New Year", month=1, day=1, observance=sunday_to_monday),
    USMartinLutherKingJr,
    USPresidentsDay,
    GoodFriday,
    USMemorialDay,
    Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
    Holiday("Independence", month=7, day=4, observance=nearest_workday),
    USLaborDay,
    USThanksgivingDay,
    Holiday("Christmas", month=12, day=25, observance=nearest_workday),
  ]


# The one unscheduled closing since 2023, announced on 2024-12-30: a trading
# day for the snapshots up to that date.
CLOSED = pd.Timestamp("2025-01-09")
CLOSED_KNOWN = pd.Timestamp("2024-12-31")
# A trading day is a night and a session; its night counts for this much.
NIGHT = 0.6
TRADING_DAYS = 252
# The coins trade around the clock but move less at weekends: a Saturday or a
# Sunday, UTC, counts for this much of a weekday.
INDEXES = ("SPX", "NDX", "RUT")
COINS = ("BTC", "ETH")
WEEKEND = 0.4


@dataclass
class Market:
  """Eligible target groups of one snapshot, before any estimation."""

  source: str
  underlying: str
  snapshot: pd.Timestamp
  forward_units: bool
  expiries: pd.DataFrame  # index e: T, expiry_utc, future, spot
  groups: pd.DataFrame  # one row per eligible (e, strike) target
  excluded: dict = field(default_factory=dict)
  truth: object = None  # synthetic only: callable iv(T, k) at the true forward


def _tick(price, row):
  return np.where(price <= row.tick_switch, row.tick_small, row.tick_large)


def build_market(df, min_days=2.0, max_years=3.0, truth=None):
  df = df.copy()
  # Synchronous venues share one snapshot time. Yahoo fetches each expiry
  # separately, so its per-expiry quote time (fetch minus delay) is used.
  when = df.quote_utc if df.source.iloc[0] == "yfinance" else df.snapshot_utc
  df["T"] = (df.expiry_utc - when).dt.total_seconds() / YEAR
  forward_units = df.premium_unit.iloc[0] != "USD"
  excluded = {"rows": len(df)}
  keep = (df["T"] >= min_days / 365) & (df["T"] <= max_years)
  excluded["maturity_range"] = int((~keep).sum())
  df = df[keep]
  if df.underlying.iloc[0] in INDEXES:
    # Their strikes are multiples of 5 points. On rare days the source has
    # records on other strikes, which belong to no contract: for SPX on
    # 2023-08-16 and 2024-07-09.
    listed = df.strike % 5 == 0
    excluded["no_contract"] = int((~listed).sum())
    df = df[listed]
  # Expiry key: the exercise time. T per expiry is the median over its rows
  # (yfinance quote times differ by seconds within an expiry).
  exp = (
    df.groupby("expiry_utc")
    .agg(
      T=("T", "median"), future=("future", "median"), spot=("spot", "median")
    )
    .sort_values("T")
    .reset_index()
  )
  exp.index.name = "e"
  eidx = pd.Series(exp.index, index=exp.expiry_utc)
  df["e"] = eidx.loc[df.expiry_utc].to_numpy()
  wide = df.pivot_table(
    index=["e", "strike"],
    columns="option_type",
    values=["bid", "ask"],
    aggfunc="first",
  )
  wide.columns = [f"{s.lower()}{p}" for p, s in wide.columns]
  for col in ("cbid", "cask", "pbid", "pask"):
    if col not in wide:
      wide[col] = np.nan
  g = wide.reset_index()
  g["T"] = exp["T"].to_numpy()[g.e]
  g["spot"] = exp["spot"].to_numpy()[g.e]
  meta = df.groupby("e")[["tick_small", "tick_large", "tick_switch"]].first()
  g = g.join(meta, on="e")
  # Where nobody quotes, venues show a bid of one tick and an ask at or above
  # the most that the option can be worth: the spot for a call, the strike for
  # a put.
  unit = g.spot if forward_units else 1.0
  g.loc[g.cask * unit >= g.spot, ["cbid", "cask"]] = np.nan
  g.loc[g.pask * unit >= g.strike, ["pbid", "pask"]] = np.nan
  g["side"] = np.where(g.strike < g.spot, "P", "C")
  g["bid"] = np.where(g.side == "C", g.cbid, g.pbid)
  g["ask"] = np.where(g.side == "C", g.cask, g.pask)
  ok = (g.bid > 0) & (g.ask > g.bid)
  excluded["groups"] = len(g)
  excluded["not_two_sided"] = int((~ok).sum())
  g = g[ok].reset_index(drop=True)
  g["tick"] = _tick(g.ask.to_numpy(), g)
  g = g.drop(columns=["tick_small", "tick_large", "tick_switch"])
  return Market(
    df.source.iloc[0],
    df.underlying.iloc[0],
    df.snapshot_utc.iloc[0],
    forward_units,
    exp,
    g,
    excluded,
    truth,
  )


def trading_time(market):
  """Trading time to each expiry, in years of TRADING_DAYS, from a snapshot
  at New York's close.

  Every trading day after the snapshot's counts 1, its night NIGHT and its
  session the rest; weekends and holidays count 0. An expiry that settles on
  the opening print has the night of its day but not the session."""
  ny = "America/New_York"
  snap = market.snapshot.tz_convert(ny)
  if snap.hour < 13:
    raise ValueError("The trading clock starts at a close")
  day = snap.tz_localize(None).normalize()
  expiry = market.expiries.expiry_utc.dt.tz_convert(ny).dt.tz_localize(None)
  closed = Holidays().holidays(day, expiry.max())
  if day >= CLOSED_KNOWN:
    closed = closed.append(pd.DatetimeIndex([CLOSED]))
  days = np.busday_count(
    np.datetime64(day, "D"),
    expiry.to_numpy().astype("datetime64[D]"),
    holidays=closed.to_numpy().astype("datetime64[D]"),
  )
  morning = (expiry.dt.hour < 12).to_numpy()
  return (days - (1 - NIGHT) * morning) / TRADING_DAYS


def weekends(t):
  """Days of weekend, UTC, from Monday, 5 January 1970 to the times t."""
  d = (t - pd.Timestamp("1970-01-05", tz="UTC")) / pd.Timedelta(days=1)
  return 2 * (d // 7) + np.maximum(d % 7 - 5, 0)


def weekend_time(market):
  """Time to each expiry of a coin, in years, on a clock that runs at the
  speed WEEKEND at weekends. A whole week counts as much as on the calendar."""
  t = market.expiries.expiry_utc
  days = (t - market.snapshot) / pd.Timedelta(days=1)
  days -= (1 - WEEKEND) * (weekends(t) - weekends(market.snapshot))
  return days.to_numpy() / (365 * (5 + 2 * WEEKEND) / 7)


def _huber_line(x, y, w, iters=6):
  """Weighted Huber regression y = a + b x. Returns (a, b)."""
  X = np.c_[np.ones_like(x), x]
  wt = w.copy()
  for _ in range(iters):
    sw = np.sqrt(wt)
    a, b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    r = (y - a - b * x) * np.sqrt(w)
    s = 1.4826 * np.median(np.abs(r)) + 1e-300
    wt = w * np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-300))
  return a, b


def _parity(g, forward_units, spot):
  """Forward and discount of one expiry from its training groups g, NaN where
  they do not say: a robust line through call less put at the strikes within
  12% of the spot, weighted by the spreads. A narrower band would leave the
  slope, the discount, to a few wide quotes at the long expiries. Pairs whose
  two spreads add up to more than 5% of the spot are left out, and two pairs
  are not enough: a wide one would decide where a fold hides the others."""
  spread = g.cask - g.cbid + g.pask - g.pbid
  near = g[
    (g.cbid > 0)
    & (g.cask > g.cbid)
    & (g.pbid > 0)
    & (g.pask > g.pbid)
    & (spread * (spot if forward_units else 1.0) <= 0.05 * spot)
    & (np.abs(np.log(g.strike / spot)) <= 0.12)
  ]
  if len(near) < 3:
    return np.nan, np.nan
  y = (near.cbid + near.cask - near.pbid - near.pask).to_numpy() / 2
  var = (
    (near.cask - near.cbid) ** 2 + (near.pask - near.pbid) ** 2
  ).to_numpy() / 4
  w = 1 / np.maximum(var, 1e-300)
  K = near.strike.to_numpy()
  if forward_units:
    # c - p = 1 - K/F, so 1/F = (1 - y)/K; weighted median is robust here.
    inv = (1 - y) / K
    o = np.argsort(inv)
    cw = np.cumsum(w[o] * K[o] ** 2)
    F = 1 / inv[o][np.searchsorted(cw, cw[-1] / 2)]
    return F, 1.0
  a, b = _huber_line(K, y, w)
  D = -b
  if not np.exp(-0.1 * g["T"].iat[0]) - 0.01 < D < 1.005:
    return np.nan, np.nan
  return a / D, D


def _fill(T, F, D, spot):
  """Interpolate log F and log D linearly in T across missing expiries, and
  continue the carry and the rate from today beyond the last one, the rate
  kept between 0 and 10%: a short expiry says little of it."""
  ok = np.isfinite(F) & np.isfinite(D)
  if not ok.any():
    raise ValueError("No expiry with a training forward")
  end, lf, ld = T[ok][-1], np.log(F[ok]), np.log(D[ok])
  carry = (lf[-1] - np.log(spot)) / end
  rate = np.clip(-ld[-1] / end, 0.0, 0.1)
  late = np.maximum(T - end, 0.0)
  f = np.interp(T, T[ok], lf) + carry * late
  d = np.interp(T, np.r_[0.0, T[ok]], np.r_[0.0, ld]) - rate * late
  return np.where(ok, F, np.exp(f)), np.where(ok, D, np.exp(d))


@dataclass
class Prepared:
  market: Market | None  # None for quotes given directly as IVs (from_iv)
  train: np.ndarray  # boolean over market.groups
  T: np.ndarray  # per expiry
  F: np.ndarray
  D: np.ndarray
  scale: np.ndarray  # premium per normalized unit: D F, or 1 in forward units
  sigma_star: np.ndarray  # NaN where an expiry has no training mid IV
  forward_source: np.ndarray  # 'future', 'parity' or 'interpolated'
  t: (
    pd.DataFrame
  )  # per target: e, T, k, side, bid, ask, mid_iv, err, iv_bid, iv_ask


def prepare(market, train, iv_floor=1e-4):
  """Estimate forwards, discounts, IVs and scales. Uses training groups only
  for every quantity that enters a fit or a model input."""
  g = market.groups
  train = np.asarray(train, bool)
  exp = market.expiries
  n = len(exp)
  F, D = np.full(n, np.nan), np.full(n, np.nan)
  src = np.array(["interpolated"] * n, dtype=object)
  for e in range(n):
    if market.forward_units and np.isfinite(exp.future.iat[e]):
      F[e], D[e], src[e] = exp.future.iat[e], 1.0, "future"
      continue
    tg = g[train & (g.e.to_numpy() == e)]
    F[e], D[e] = _parity(tg, market.forward_units, exp.spot.iat[e])
    if np.isfinite(F[e]):
      src[e] = "parity"
  T = exp["T"].to_numpy()
  F, D = _fill(T, F, D, exp.spot.iat[0])
  if market.forward_units:
    D = np.ones(n)
  scale = np.ones(n) if market.forward_units else D * F

  e = g.e.to_numpy()
  k = np.log(g.strike.to_numpy() / F[e])
  Tt = T[e]
  s = scale[e]
  call_side = (g.side == "C").to_numpy()
  intrinsic_of_side = np.where(
    call_side, np.maximum(-np.expm1(k), 0), np.maximum(np.expm1(k), 0)
  )

  def to_otm(p):
    return p / s - intrinsic_of_side

  mid = (g.bid + g.ask).to_numpy() / 2
  half = np.maximum((g.ask - g.bid).to_numpy() / 2, g.tick.to_numpy() / 2)
  w_mid = black.implied_w(k, to_otm(mid))
  iv = np.sqrt(w_mid / Tt)
  vg = black.vega(k, w_mid, Tt)
  err = np.maximum(half / s / vg, iv_floor)
  iv_bid = np.sqrt(black.implied_w(k, to_otm(g.bid.to_numpy())) / Tt)
  iv_ask = np.sqrt(black.implied_w(k, to_otm(g.ask.to_numpy())) / Tt)
  t = pd.DataFrame(
    dict(
      e=e,
      T=Tt,
      K=g.strike.to_numpy(),
      k=k,
      side=g.side.to_numpy(),
      bid=g.bid.to_numpy(),
      ask=g.ask.to_numpy(),
      tick=g.tick.to_numpy(),
      mid_iv=iv,
      err=err,
      iv_bid=iv_bid,
      iv_ask=iv_ask,
    )
  )
  # Anchor: training mid IV interpolated at k = 0 (nearest point for one-sided
  # data).
  sig = np.full(n, np.nan)
  for j in range(n):
    m = train & (e == j) & np.isfinite(iv)
    if m.sum():
      o = np.argsort(k[m])
      sig[j] = np.interp(0.0, k[m][o], iv[m][o])
  return Prepared(market, train, T, F, D, scale, sig, src, t)


def premium(prep, idx, o):
  """Premium of target rows idx, in premium units, from normalized prices o
  of the option out of the money against the forward."""
  t = prep.t.iloc[idx]
  k = t.k.to_numpy()
  call_side = (t.side == "C").to_numpy()
  intrinsic = np.where(
    call_side, np.maximum(-np.expm1(k), 0), np.maximum(np.expm1(k), 0)
  )
  return prep.scale[t.e.to_numpy()] * (o + intrinsic)


def price_of(prep, idx, iv):
  """Model premium of target rows idx for model IVs, in premium units."""
  t = prep.t.iloc[idx]
  w = t["T"].to_numpy() * np.asarray(iv) ** 2
  return premium(prep, idx, black.otm(t.k.to_numpy(), w))


def from_iv(T, k, iv, err, F=None):
  """A Prepared for IV quotes given directly (unit tests).

  T, k, iv and err are per quote; bid and ask IVs are iv -/+ err. F defaults
  to 1 for every expiry; sigma_star interpolates the quotes at k = 0."""
  T, k, iv, err = (np.asarray(a, float) for a in (T, k, iv, err))
  times, e = np.unique(T, return_inverse=True)
  F = np.ones(len(times)) if F is None else np.asarray(F, float)
  sig = np.array(
    [
      # ty cannot match interp's overloads through the star-unpacked zip.
      np.interp(0.0, *zip(*sorted(zip(k[e == j], iv[e == j]))))  # ty: ignore[no-matching-overload]
      for j in range(len(times))
    ]
  )
  t = pd.DataFrame(
    dict(
      e=e,
      T=T,
      K=F[e] * np.exp(k),
      k=k,
      side=np.where(k < 0, "P", "C"),
      bid=np.nan,
      ask=np.nan,
      tick=np.nan,
      mid_iv=iv,
      err=err,
      iv_bid=iv - err,
      iv_ask=iv + err,
    )
  )
  return Prepared(
    None,
    np.ones(len(t), bool),
    times,
    F,
    np.ones(len(times)),
    np.ones(len(times)),
    sig,
    np.array(["given"] * len(times)),
    t,
  )
