"""Snapshot Deribit BTC or ETH options from the public REST API (no
authentication).

Deribit options are European, cash settled at 08:00 UTC and quoted in coin
(inverse). One book-summary request returns the whole currency at once, so the
quotes are close to synchronized; each row keeps Deribit's creation timestamp.
`underlying_price` is Deribit's forward for the expiry (the matched future or
its synthetic), recorded in `future`, and `estimated_delivery_price` the index.

Usage: python -m experiments.collect.deribit_public --currency BTC [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from .common import DATA_ROOT, frame, save, utcnow

API = "https://www.deribit.com/api/v2/public"
# Deribit tick sizes for BTC and ETH options: 0.0001 coin up to 0.005, 0.0005
# above.
TICKS = (0.0001, 0.0005, 0.005)


def get(method, **params):
  with urlopen(f"{API}/{method}?{urlencode(params)}", timeout=20) as r:
    out = json.load(r)
  if "result" not in out:
    raise RuntimeError(out)
  return out["result"]


def ts(ms):
  return datetime.fromtimestamp(ms / 1000, tz=UTC)


def snapshot(currency="BTC"):
  start = utcnow()
  instruments = {
    i["instrument_name"]: i
    for i in get(
      "get_instruments", currency=currency, kind="option", expired="false"
    )
  }
  book = get("get_book_summary_by_currency", currency=currency, kind="option")
  rows = []
  for b in book:
    inst = instruments.get(b["instrument_name"])
    if inst is None:
      continue

    def num(key, b=b):
      return float(b[key]) if b.get(key) is not None else np.nan

    bid, ask = num("bid_price"), num("ask_price")
    rows.append(
      dict(
        source="deribit-public",
        underlying=currency,
        snapshot_utc=start,
        quote_utc=ts(b["creation_timestamp"]),
        expiry_utc=ts(inst["expiration_timestamp"]),
        settlement="08UTC",
        instrument=b["instrument_name"],
        option_type="C" if inst["option_type"] == "call" else "P",
        strike=float(inst["strike"]),
        bid=bid if bid > 0 else np.nan,
        ask=ask if ask > 0 else np.nan,
        bid_size=np.nan,
        ask_size=np.nan,
        mark=num("mark_price"),
        venue_iv=num("mark_iv") / 100,
        premium_unit=currency,
        spot=num("estimated_delivery_price"),
        future=num("underlying_price"),
        tick_small=TICKS[0],
        tick_large=TICKS[1],
        tick_switch=TICKS[2],
        volume=num("volume"),
        open_interest=num("open_interest"),
      )
    )
  return frame(rows), start


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("--currency", default="BTC", choices=["BTC", "ETH"])
  ap.add_argument("--out", default=str(DATA_ROOT))
  args = ap.parse_args()
  df, start = snapshot(args.currency)
  path = save(df, "deribit-public", args.currency, start, args.out)
  two = df.bid.notna() & df.ask.notna()
  print(
    f"{path}: {len(df)} rows, {two.sum()} two-sided, "
    f"{df.expiry_utc.nunique()} expiries"
  )


if __name__ == "__main__":
  main()
