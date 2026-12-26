"""Daily end-of-day chains of SPX, NDX and RUT options from ThetaData.

Each trading day gives one snapshot. The options are European and cash settled.
The root with the name of the index holds the monthly contracts, which settle
on the opening print (AM, taken as 09:30 New York time on the expiry date).
SPXW, NDXP and RUTW hold the weeklies and dailies, which settle at the close
(PM, 16:00 New York time, 13:00 on early-close days).

The snapshot time is the index close (16:00, or 13:00 on early-close days,
detected from the time of the last print of the SPX). ThetaData builds its
end-of-day report after 17:15 New York time, and its quote is the last national
best bid and offer before the report. quote_utc is the end of the regular
option session, 15 minutes after the index close. Cboe trades SPX options, and
since 9 February 2026 RUT options, again until 17:00, so their last quotes are
later than that.

The spot of SPX is its closing level from ThetaData's index end-of-day report.
The free tier has option chains from June 2023 but the index from January 2024
only. The closing levels before that come from FRED's series SP500, which
equals ThetaData's on every trading day of 2024 and 2025. ThetaData does not
have the levels of NDX and RUT for the whole period, so their spot is the one
that the options imply (`implied_level`).

Requests are serial (the free tier allows one at a time), spaced by --pause
seconds, and retried with backoff when the server is busy. Each request covers
one root and at most one calendar month. Days whose snapshot already exists
are skipped, so an interrupted run resumes where it stopped.

Authentication: THETADATA_API_KEY from the environment or from the
repository's .env file (never tracked).

Usage: python -m experiments.collect.theta_spx --start 2025-01-01 \
  --end 2025-12-31 [--index NDX] [--pause 3] [--out DIR]
"""

from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .. import REPO
from .common import DATA_ROOT, frame, save

NY = ZoneInfo("America/New_York")
SOURCE = "thetadata"
# The root of each index's contracts that settle at the close. Those that
# settle on the opening print have the name of the index.
PM_ROOTS = {"SPX": "SPXW", "NDX": "NDXP", "RUT": "RUTW"}
# Tick sizes of all six roots: 0.05 below 3.00, 0.10 otherwise (USD per index
# point).
TICKS = (0.05, 0.10, 3.0)
# Last index prints come a few minutes after the close (16:03 on a normal
# day); an early-close day ends at 13:00.
EARLY_CLOSE_BEFORE = 15
# ThetaData's free index history starts here. Before: FRED, and the published
# early closes.
INDEX_FROM = date(2024, 1, 1)
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"
# Published early closes, June 2023 to December 2026.
EARLY = {
  *(date(2023, 7, 3), date(2023, 11, 24)),
  *(date(2024, 7, 3), date(2024, 11, 29), date(2024, 12, 24)),
  *(date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)),
  *(date(2026, 11, 27), date(2026, 12, 24)),
}
OPTION_SESSION_LAG = timedelta(minutes=15)
# gRPC status names worth retrying: overload, queue full, transient failures.
RETRY = {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL"}


class Client:
  """ThetaData client with serial, spaced and retried requests."""

  def __init__(self, pause=3.0, retries=6, backoff=30.0):
    from thetadata import ThetaClient

    env = REPO / ".env"
    self.client = ThetaClient(
      dataframe_type="pandas", dotenv_path=env if env.exists() else None
    )
    self.pause, self.retries, self.backoff = pause, retries, backoff
    self.last = 0.0
    self.calls = 0

  def __call__(self, method, **kwargs):
    for attempt in range(self.retries + 1):
      time.sleep(max(0.0, self.last + self.pause - time.monotonic()))
      self.last = time.monotonic()
      self.calls += 1
      try:
        return getattr(self.client, method)(**kwargs)
      except Exception as e:
        code = getattr(e, "code", None)
        name = getattr(code(), "name", "") if callable(code) else ""
        if name not in RETRY or attempt == self.retries:
          raise
        wait = self.backoff * 2**attempt
        print(f"{method}: {name}, retry in {wait:.0f} s", flush=True)
        time.sleep(wait)
    raise AssertionError("unreachable")

  def close(self):
    self.client.close()


def ny_time(day, hour, minute=0):
  return pd.Timestamp(
    datetime(day.year, day.month, day.day, hour, minute, tzinfo=NY)
  )


def fred_closes(start, end):
  """index_closes for the days before INDEX_FROM, from FRED."""
  df = pd.read_csv(f"{FRED}&cosd={start}&coed={end}", na_values=".").dropna()
  days = pd.to_datetime(df.iloc[:, 0]).dt.date
  return {
    d: (ny_time(d, 13 if d in EARLY else 16), float(x))
    for d, x in zip(days, df.iloc[:, 1])
  }


def index_closes(client, start, end):
  """Trading days in [start, end] with the SPX close and the close time."""
  out = {}
  if start < INDEX_FROM:
    out = fred_closes(start, min(end, INDEX_FROM - timedelta(days=1)))
    start = INDEX_FROM
  # The source refuses more than 365 days at once.
  for a, b in periods(start, end, pd.offsets.YearEnd(0)):
    df = client("index_history_eod", symbol="SPX", start_date=a, end_date=b)
    for r in df.itertuples(index=False):
      day = pd.Timestamp(r.created).tz_convert(NY).date()
      last = pd.Timestamp(r.last_trade).tz_convert(NY)
      early = last.date() == day and last.hour < EARLY_CLOSE_BEFORE
      out[day] = (ny_time(day, 13 if early else 16), float(r.close))
  return out


def expiry_utc(expiration, root, early):
  if root in PM_ROOTS:
    times = [ny_time(d, 9, 30) for d in expiration]
  else:
    times = [ny_time(d, 13 if d in early else 16) for d in expiration]
  return pd.DatetimeIndex(times).tz_convert("UTC")


def positive(x):
  x = x.astype("float64").to_numpy()
  return np.where(x > 0, x, np.nan)


def implied_level(df):
  """The index level that the options of a snapshot imply.

  By put-call parity a call and a put cost the same at the strike that equals
  the forward. This strike is read off the first expiry that is at least two
  days away and has ten strikes with two-sided quotes of both. It exceeds the
  index by the carry over these few days. NaN without such an expiry.
  """
  q = df[df.ask > df.bid]
  mid = (
    q.assign(mid=(q.bid + q.ask) / 2)
    .pivot_table("mid", ["expiry_utc", "strike"], "option_type")
    .reindex(columns=["C", "P"])
    .dropna()
  )
  gap = mid.C - mid.P
  after = df.snapshot_utc.iloc[0] + timedelta(days=2)
  for _, g in gap.loc[after:].groupby(level="expiry_utc"):
    if len(g) >= 10:
      g = g.droplevel("expiry_utc")
      near = g.abs().nsmallest(5).index  # the median outvotes a bad quote
      return float((near + g[near]).median())
  return np.nan


def snapshot(raw, index, close, spot, early):
  """One day's ThetaData end-of-day rows (both roots) in the frozen schema.
  Without a spot, the options imply it."""
  stamp = close.tz_convert("UTC")
  expiration = pd.to_datetime(raw.expiration.astype(str)).dt.date
  root = raw.symbol.astype(str).to_numpy()
  kind = np.where(raw.right.astype(str).str.upper() == "CALL", "C", "P")
  strike = raw.strike.astype("float64").to_numpy()
  expiry = np.empty(len(raw), dtype=object)
  for r in (index, PM_ROOTS[index]):
    m = root == r
    expiry[m] = list(expiry_utc(expiration[m], r, early))
  instrument = [
    f"{r}{e:%y%m%d}{k}{round(s * 1000):08d}"
    for r, e, k, s in zip(root, expiration, kind, strike, strict=True)
  ]
  volume = raw.volume.astype("float64").to_numpy()
  last = raw.close.astype("float64").to_numpy()
  df = pd.DataFrame(
    dict(
      source=SOURCE,
      underlying=index,
      snapshot_utc=stamp,
      quote_utc=stamp + OPTION_SESSION_LAG,
      expiry_utc=pd.to_datetime(list(expiry), utc=True),
      settlement=np.where(root == index, "AM", "PM"),
      instrument=instrument,
      option_type=kind,
      strike=strike,
      bid=positive(raw.bid),
      ask=positive(raw.ask),
      bid_size=raw.bid_size.astype("float64").to_numpy(),
      ask_size=raw.ask_size.astype("float64").to_numpy(),
      mark=np.where(volume > 0, last, np.nan),
      venue_iv=np.nan,
      premium_unit="USD",
      spot=spot,
      future=np.nan,
      tick_small=TICKS[0],
      tick_large=TICKS[1],
      tick_switch=TICKS[2],
      volume=volume,
      open_interest=np.nan,
    )
  )
  if spot is None:
    df["spot"] = implied_level(df)
  df = df.sort_values(["expiry_utc", "strike", "option_type", "instrument"])
  return frame(df.reset_index(drop=True))


def target(root, index, close):
  stamp = close.tz_convert("UTC")
  name = f"{index}_{SOURCE}_{stamp:%Y%m%dT%H%M%SZ}.parquet"
  return Path(root) / "snapshots" / index.lower() / name


def periods(start, end, last):
  """The calendar months or years of [start, end]; `last` is the offset to the
  last day of one."""
  a = start
  while a <= end:
    b = (pd.Timestamp(a) + last).date()
    yield a, min(b, end)
    a = b + timedelta(days=1)


def collect(index, start, end, out=DATA_ROOT, pause=3.0):
  client = Client(pause=pause)
  try:
    closes = index_closes(client, start, end)  # of SPX, for the days and hours
    early = {d for d, (c, _) in closes.items() if c.hour == 13}
    if index != "SPX":  # the stored SPX files know those up to `end` only
      early |= EARLY
    for a, b in periods(start, end, pd.offsets.MonthEnd(0)):
      days = [d for d in sorted(closes) if a <= d <= b]
      todo = [d for d in days if not target(out, index, closes[d][0]).exists()]
      if not todo:
        continue
      a, b = todo[0], todo[-1]
      parts = [
        client(
          "option_history_eod",
          symbol=r,
          expiration="*",
          start_date=a,
          end_date=b,
        )
        for r in (index, PM_ROOTS[index])
      ]
      raw = pd.concat(parts, ignore_index=True)
      day = pd.to_datetime(raw.created).dt.tz_convert(NY).dt.date
      for d in todo:
        rows = raw[day == d]
        if rows.symbol.nunique() < 2:
          print(f"{d}: no rows of a root, skipped", flush=True)
          continue
        close, spot = closes[d]
        spot = spot if index == "SPX" else None
        df = snapshot(rows, index, close, spot, early)
        path = save(df, SOURCE, index, close.tz_convert("UTC"), out)
        two = df.bid.notna() & df.ask.notna()
        print(
          f"{path.name}: {len(df)} rows, {two.sum()} two-sided, "
          f"{df.expiry_utc.nunique()} expiries, spot {df.spot[0]:.2f}",
          flush=True,
        )
      missing = sorted(set(day) - set(days))
      if missing:
        skipped = ", ".join(map(str, missing))
        print(f"no index close, skipped: {skipped}", flush=True)
    print(f"{client.calls} requests", flush=True)
  finally:
    client.close()


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--index", default="SPX", choices=PM_ROOTS)
  ap.add_argument("--start", type=date.fromisoformat, required=True)
  ap.add_argument("--end", type=date.fromisoformat, required=True)
  ap.add_argument(
    "--pause", type=float, default=3.0, help="seconds between requests"
  )
  ap.add_argument("--out", default=str(DATA_ROOT))
  args = ap.parse_args()
  collect(args.index, args.start, args.end, args.out, args.pause)


if __name__ == "__main__":
  main()
