"""End-of-day option chains of single stocks around their quarterly results.

data/announcements.csv lists the announcements. `windows` gives the two
windows of each: its last four closes before the announcement, and three
closes from the 15th calendar day after it. One request to ThetaData covers a
window, with all strikes and the expiries of the next DAYS days, and every day
of the window becomes a snapshot.

The options are American and deliver shares. They stop trading with the stock
at 16:00 New York time, the time of the snapshot, so their last quotes before
ThetaData's report of 17:15 are from then. Days with an early close are left
out, as for the indexes. The spot is Yahoo's closing price. The ticks are the
finest that the exchanges have, 0.01 up to 3.00 and 0.05 above: a class with
coarser ones cannot have a spread below them.

Requests are serial and spaced, and a day whose snapshot exists is not asked
for again (theta_spx.py), so an interrupted run resumes where it stopped.

Usage: python -m experiments.collect.theta_stock [--pause 3] [--out DIR]
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .. import REPO
from ..benchmark.__main__ import EARLY_CLOSE
from ..benchmark.prep import CLOSED, Holidays
from .common import DATA_ROOT, frame, save
from .theta_spx import NY, SOURCE, Client, expiry_utc, ny_time, positive

FROM = date(2023, 6, 1)  # ThetaData's free option history starts here
EARLY = {pd.Timestamp(day).date() for day in EARLY_CLOSE}
HOLIDAYS = np.append(
  Holidays().holidays("2023", "2027").to_numpy(), CLOSED.to_datetime64()
).astype("datetime64[D]")
# The evaluation uses expiries of up to 70 days. The report does not say from
# which day of a window it counts them, and a window has at most a week.
DAYS = 77
TICKS = (0.01, 0.05, 3.0)


def announcements():
  return pd.read_csv(REPO / "data" / "announcements.csv")


def eve(day, session):
  """The last day whose close comes before the announcement."""
  return np.datetime64(day, "D") - (session == "before")


def windows(day, session):
  """The closes before an announcement and those of ordinary days after it."""
  before = np.busday_offset(
    eve(day, session), np.arange(-3, 1), "backward", holidays=HOLIDAYS
  )
  ordinary = np.busday_offset(
    np.datetime64(day, "D") + 15, np.arange(3), "forward", holidays=HOLIDAYS
  )
  return {
    name: [d for d in days.tolist() if d >= FROM and d not in EARLY]
    for name, days in (("before", before), ("ordinary", ordinary))
  }


def target(root, symbol, day):
  stamp = ny_time(day, 16).tz_convert("UTC")
  name = f"{symbol}_{SOURCE}_{stamp:%Y%m%dT%H%M%SZ}.parquet"
  return Path(root) / "snapshots" / symbol.lower() / name


def closes(symbol):
  """The closing prices of a stock, per share of that day. Yahoo gives them
  per share of today, so the splits since then are undone."""
  import yfinance as yf

  h = yf.Ticker(symbol.replace(".", "-")).history(start=FROM, auto_adjust=False)
  split = h["Stock Splits"].replace(0, 1).to_numpy()
  since = split[::-1].cumprod()[::-1] / split
  return dict(zip(h.index.date, h.Close * since))


def snapshot(raw, symbol, day, spot):
  """One day's rows of ThetaData's end-of-day report in the frozen schema."""
  stamp = ny_time(day, 16).tz_convert("UTC")
  root = raw.symbol.astype(str)
  expiration = pd.to_datetime(raw.expiration.astype(str)).dt.date
  kind = raw.right.astype(str).str.upper().map({"CALL": "C", "PUT": "P"})
  strike = raw.strike.astype("float64")
  volume = raw.volume.astype("float64")
  df = pd.DataFrame(
    dict(
      source=SOURCE,
      underlying=symbol,
      snapshot_utc=stamp,
      quote_utc=stamp,
      expiry_utc=expiry_utc(expiration, symbol, EARLY),
      settlement="PM",
      instrument=[
        f"{r}{e:%y%m%d}{k}{round(1000 * s):08d}"
        for r, e, k, s in zip(root, expiration, kind, strike)
      ],
      option_type=kind,
      strike=strike,
      bid=positive(raw.bid),
      ask=positive(raw.ask),
      bid_size=raw.bid_size.astype("float64"),
      ask_size=raw.ask_size.astype("float64"),
      mark=raw.close.astype("float64").where(volume > 0),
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
  df = df.sort_values(["expiry_utc", "strike", "option_type", "instrument"])
  return frame(df.reset_index(drop=True))


def collect(out=DATA_ROOT, pause=3.0):
  client = Client(pause=pause)
  try:
    for symbol, group in announcements().groupby("symbol", sort=False):
      spots = {}
      for a in group.itertuples():
        for days in windows(a.day, a.session).values():
          days = [d for d in days if not target(out, symbol, d).exists()]
          if not days:
            continue
          spots = spots or closes(symbol)
          raw = client(
            "option_history_eod",
            symbol=symbol.replace(".", ""),
            expiration="*",
            start_date=days[0],
            end_date=days[-1],
            max_dte=DAYS,
          )
          created = pd.to_datetime(raw.created).dt.tz_convert(NY).dt.date
          for d in days:
            rows = raw[created == d]
            if rows.empty:
              print(f"{symbol} {d}: no option rows, skipped", flush=True)
              continue
            df = snapshot(rows, symbol, d, spots[d])
            path = save(df, SOURCE, symbol, df.snapshot_utc[0], out)
            two = df.bid.notna() & df.ask.notna()
            print(
              f"{path.name}: {len(df)} rows, {two.sum()} two-sided, "
              f"{df.expiry_utc.nunique()} expiries, spot {spots[d]:.2f}",
              flush=True,
            )
    print(f"{client.calls} requests", flush=True)
  finally:
    client.close()


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument(
    "--pause", type=float, default=3.0, help="seconds between requests"
  )
  ap.add_argument("--out", default=str(DATA_ROOT))
  args = ap.parse_args()
  collect(args.out, args.pause)


if __name__ == "__main__":
  main()
