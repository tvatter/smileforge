"""Snapshot the full SPX option chain from Yahoo Finance (delayed quotes).

SPX options are European and cash settled. Monthly SPX contracts settle on the
opening print (AM, taken as 09:30 New York time on the expiry date); SPXW
weeklies and dailies settle at the close (PM, 16:00 New York time).

Yahoo quotes are delayed (15 minutes for CBOE) and each expiry is a separate
request, so quotes across expiries are only approximately synchronized. The
fetch time of every expiry is kept in quote_utc, minus the reported delay.

Usage: python -m experiments.collect.yf_spx [--ticker ^SPX] [--out DIR]
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import yfinance as yf

from .common import DATA_ROOT, frame, save, utcnow

NY = ZoneInfo("America/New_York")
# CBOE SPX tick sizes: 0.05 below 3.00, 0.10 otherwise (series quoted in USD
# per index point).
TICKS = (0.05, 0.10, 3.0)


def expiry_utc(date, root):
  day = datetime.strptime(date, "%Y-%m-%d")
  hour, minute = (9, 30) if root == "SPX" else (16, 0)
  return day.replace(hour=hour, minute=minute, tzinfo=NY).astimezone(
    ZoneInfo("UTC")
  )


def snapshot(ticker="^SPX", pause=0.25):
  tk = yf.Ticker(ticker)
  start = utcnow()
  expiries = tk.options
  rows = []
  for date in expiries:
    fetched = utcnow()
    chain = tk.option_chain(date)
    info = chain.underlying or {}
    delay = float(info.get("exchangeDataDelayedBy") or 15)
    quote_time = fetched - timedelta(minutes=delay)
    spot = info.get("regularMarketPrice", np.nan)
    for kind, df in (("C", chain.calls), ("P", chain.puts)):
      for r in df.itertuples(index=False):
        root = r.contractSymbol[:-15]
        rows.append(
          dict(
            source="yfinance",
            underlying="SPX",
            snapshot_utc=start,
            quote_utc=quote_time,
            expiry_utc=expiry_utc(date, root),
            settlement="AM" if root == "SPX" else "PM",
            instrument=r.contractSymbol,
            option_type=kind,
            strike=float(r.strike),
            bid=float(r.bid) if r.bid > 0 else np.nan,
            ask=float(r.ask) if r.ask > 0 else np.nan,
            bid_size=np.nan,
            ask_size=np.nan,
            mark=float(r.lastPrice),
            venue_iv=float(r.impliedVolatility),
            premium_unit="USD",
            spot=float(spot),
            future=np.nan,
            tick_small=TICKS[0],
            tick_large=TICKS[1],
            tick_switch=TICKS[2],
            volume=float(r.volume) if r.volume == r.volume else np.nan,
            open_interest=float(r.openInterest)
            if r.openInterest == r.openInterest
            else np.nan,
          )
        )
    time.sleep(pause)
  return frame(rows), start


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--ticker", default="^SPX")
  ap.add_argument("--out", default=str(DATA_ROOT))
  args = ap.parse_args()
  df, start = snapshot(args.ticker)
  path = save(df, "yfinance", "SPX", start, args.out)
  two = df.bid.notna() & df.ask.notna()
  print(
    f"{path}: {len(df)} rows, {two.sum()} two-sided, "
    f"{df.expiry_utc.nunique()} expiries"
  )


if __name__ == "__main__":
  main()
