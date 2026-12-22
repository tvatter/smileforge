"""Freeze daily Deribit BTC or ETH option snapshots from an OME 5-minute quote cache.

Reads the grid quote caches of the sibling options-market-exploration (OME)
repository (5-minute last-observation-carried-forward grids of Deribit's
best bid / offer, 2022-2025) and writes one frozen snapshot per calendar day
at a fixed UTC time, in the schema of `experiments.collect.common`. Run with OME's
interpreter, which has the `ome` package:

    OME=../options-market-exploration
    PYTHONPATH=src $OME/.venv/bin/python -m experiments.collect.ome_export --asset BTC \
        --start 2025-01-01 --end 2025-12-31 --time 12:00

Conventions (same as `experiments.collect.deribit_public`):

- Rows: every inverse {asset} option on the cache's symbol axis that expires
  after the snapshot and has had a tick by the grid point (OME's caches start
  each symbol at its first tick, so an option not yet listed has none). A
  listed option with no price on either side for the cache's whole 30-day
  time bucket is absent from the cache and so from the snapshot.
- bid, ask: the cache's raw best bid / ask, in coin per unit of underlying
  (Deribit's inverse option quotes). A side the book does not show, or a zero
  price, is NaN. Nothing is filled beyond the cache's own carry-forward.
- Staleness: a quote whose last tick is `--max-age` (default 1 hour) or more
  before the grid point is dropped (bid, ask and sizes NaN; the row stays,
  with `quote_utc` its last tick time). The same rule blanks a stale forward
  or spot.
- bid_size, ask_size: the quoted amounts at the best bid / ask, in contracts
  (one coin of underlying each).
- quote_utc: the time of the quote's last tick, at or before the grid point.
- spot: OME's reference spot S, the mid of the {asset}-PERPETUAL inverse
  perpetual (USD), not Deribit's index.
- future: the mid (USD) of the option's matched dated future (same expiry),
  from OME's strict `forward_quote`: NaN when no future is listed for that
  expiry (most dailies, some weeklies and monthlies) or its book is not
  executable (one-sided, crossed or wider than 0.5 %).
- mark, venue_iv, volume, open_interest: not in the cache, NaN.

Never imported by volfit. Existing snapshot files are skipped, never
overwritten.
"""
from __future__ import annotations

import argparse
import os
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
from ome.data import GridQuoteStore, Option, QuoteNotAvailableError, ts_to_us

from .common import DATA_ROOT, frame, save

SOURCE = "ome-cache"
OME_ROOT = Path(os.environ.get(
    "OME_ROOT", Path(__file__).resolve().parents[4]/"options-market-exploration"))
CACHES = {"BTC": "5m_20261118T133211_795585Z", "ETH": "5m_20261118T190019_078280Z"}
TICKS = (0.0001, 0.0005, 0.005)  # Deribit BTC/ETH options: 0.0001 coin up to 0.005, then 0.0005
BID, ASK, LAST_TS, BID_AMOUNT, ASK_AMOUNT = range(5)  # cache channels


def open_store(asset, cache_dir=None):
    path = Path(cache_dir) if cache_dir else OME_ROOT/"data"/"quote_cache"/CACHES[asset]
    store = GridQuoteStore(cache_dir=path, chunk_cache_size=8)
    if store.asset != asset:
        raise ValueError(f"{path} holds {store.asset}, not {asset}")
    return store


def grid_cells(store, ts):
    """(symbols, cells) of every symbol priced in the time bucket holding ts:
    cells is (n, 5), the cache's channels at the grid point at or before ts.
    Reads the documented bucket layout through the store's own chunk loader,
    since its public quotes drop one-sided books."""
    idx = (ts - store.grid_start_ts_us)//store.interval_us
    if not 0 <= idx < store.grid_size:
        raise ValueError(f"{ts} outside the cache grid")
    bucket, step = divmod(int(idx), store.bucket_steps)
    chunk, offset = divmod(step, store.chunk_steps)
    rows, _ = store._bucket(bucket)
    cells = store._load_chunk_cached(bucket, chunk)[:, offset, :]
    names = store.symbols
    symbols = [None]*len(rows)
    for glob, loc in rows.items():
        symbols[loc] = names[glob]
    return symbols, cells


def utc(us):
    return datetime.fromtimestamp(us/1e6, tz=UTC)


def fresh_mid(get, max_age_us):
    """Mid of a quote store lookup, NaN when missing or stale."""
    try:
        q = get()
    except QuoteNotAvailableError:
        return np.nan
    return q.mid_usd if 0 <= q.age_us < max_age_us else np.nan


def snapshot(store, asset, stamp, max_age=timedelta(hours=1)):
    ts = ts_to_us(stamp)
    grid_ts = ts - ts % store.interval_us
    max_age_us = int(max_age/timedelta(microseconds=1))
    # OME's S (QuoteStore.fx_rate): the inverse perpetual's mid.
    spot = fresh_mid(lambda: store.executable_quote(ts=ts, symbol=f"{asset}-PERPETUAL"),
                     max_age_us)
    symbols, cells = grid_cells(store, ts)
    forwards, rows = {}, []
    for sym, cell in zip(symbols, cells):
        if not sym.startswith(f"{asset}-") or sym.count("-") != 3:
            continue
        try:
            opt = Option.from_symbol(sym)
        except ValueError:
            continue
        last = int(cell[LAST_TS])
        if not opt.inverse or ts_to_us(opt.expiry) <= ts or last < 0:
            continue
        expiry = opt.expiry
        if expiry not in forwards:
            forwards[expiry] = fresh_mid(lambda: store.forward_quote(ts=ts, symbol=sym), max_age_us)
        fresh = grid_ts - last < max_age_us
        side = lambda ch: float(cell[ch]) if fresh and cell[ch] > 0 else np.nan
        size = lambda ch, px: float(cell[ch]) if np.isfinite(px) else np.nan
        bid, ask = side(BID), side(ASK)
        rows.append(dict(
            source=SOURCE, underlying=asset, snapshot_utc=stamp, quote_utc=utc(last),
            expiry_utc=expiry, settlement="08UTC", instrument=sym,
            option_type=str(opt.option_type.value), strike=float(opt.strike_price),
            bid=bid, ask=ask, bid_size=size(BID_AMOUNT, bid), ask_size=size(ASK_AMOUNT, ask),
            mark=np.nan, venue_iv=np.nan, premium_unit=asset, spot=spot,
            future=forwards[expiry], tick_small=TICKS[0], tick_large=TICKS[1],
            tick_switch=TICKS[2], volume=np.nan, open_interest=np.nan))
    df = frame(rows)
    return df.sort_values(["expiry_utc", "strike", "option_type"], ignore_index=True)


def days(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--asset", default="BTC", choices=sorted(CACHES))
    ap.add_argument("--start", type=date.fromisoformat, required=True)
    ap.add_argument("--end", type=date.fromisoformat, required=True)
    ap.add_argument("--time", type=time.fromisoformat, default=time(12, 0))
    ap.add_argument("--max-age-hours", type=float, default=1.0)
    ap.add_argument("--cache-dir", help="override the OME cache directory")
    ap.add_argument("--out", default=str(DATA_ROOT))
    ap.add_argument("--dry-run", action="store_true", help="print, do not write")
    args = ap.parse_args()
    store = open_store(args.asset, args.cache_dir)
    max_age = timedelta(hours=args.max_age_hours)
    for d in days(args.start, args.end):
        stamp = datetime.combine(d, args.time, tzinfo=UTC)
        try:
            df = snapshot(store, args.asset, stamp, max_age)
        except (ValueError, QuoteNotAvailableError) as e:
            print(f"{stamp:%Y-%m-%dT%H:%MZ} skipped: {e}", flush=True)
            continue
        if df.empty:
            print(f"{stamp:%Y-%m-%dT%H:%MZ} skipped: no listed options", flush=True)
            continue
        two = df.bid.notna() & df.ask.notna()
        line = (f"{len(df)} rows, {two.sum()} two-sided, {df.expiry_utc.nunique()} expiries, "
                f"{df.groupby('expiry_utc').future.first().notna().sum()} with a future, "
                f"spot {df.spot.iloc[0]:.2f}")
        if args.dry_run:
            print(f"{stamp:%Y-%m-%dT%H:%MZ} {line}", flush=True)
            continue
        try:
            path = save(df, SOURCE, args.asset, stamp, args.out)
        except FileExistsError as e:
            print(f"{stamp:%Y-%m-%dT%H:%MZ} skipped: exists {e}", flush=True)
            continue
        print(f"{path}: {line}", flush=True)


if __name__ == "__main__":
    main()
