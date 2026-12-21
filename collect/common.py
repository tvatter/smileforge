"""Frozen snapshot schema shared by all collectors. Never imported by volfit.

One parquet file per snapshot. One row per listed option. Prices are left in
the venue's premium units; conversion to normalized calls happens in bench.prep
from training rows only. Collectors never fit, filter or fill quotes.
"""
from __future__ import annotations

import csv
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(os.environ.get("VOLFIT_DATA", Path.home()/"Dropbox/thibault/paper_data/volfit"))

# Column, dtype and meaning. Times are UTC. NaN means not quoted.
SCHEMA = {
    "source": "string",            # e.g. yfinance, deribit-public, ome-cache
    "underlying": "string",        # SPX, BTC, ETH
    "snapshot_utc": "datetime64[ns, UTC]",  # nominal snapshot time
    "quote_utc": "datetime64[ns, UTC]",     # best estimate of the quote time
    "expiry_utc": "datetime64[ns, UTC]",    # exercise/settlement time
    "settlement": "string",        # AM (opening print), PM (close), 08UTC (Deribit)
    "instrument": "string",        # venue symbol
    "option_type": "string",       # C or P
    "strike": "float64",
    "bid": "float64",              # premium units, per unit of underlying
    "ask": "float64",
    "bid_size": "float64",
    "ask_size": "float64",
    "mark": "float64",             # venue mark or last price, informational only
    "venue_iv": "float64",         # venue IV in decimals, informational only
    "premium_unit": "string",      # USD, BTC, ETH
    "spot": "float64",             # index level in USD at quote time
    "future": "float64",           # contemporaneous quoted forward/future for this expiry, if any
    "tick_small": "float64",       # tick size for premiums up to tick_switch
    "tick_large": "float64",       # tick size above tick_switch
    "tick_switch": "float64",
    "volume": "float64",
    "open_interest": "float64",
}


def utcnow():
    return datetime.now(timezone.utc)


def frame(rows):
    df = pd.DataFrame(rows, columns=list(SCHEMA))
    for col, dtype in SCHEMA.items():
        if dtype.startswith("datetime"):
            df[col] = pd.to_datetime(df[col], utc=True)
        else:
            df[col] = df[col].astype(dtype)
    return df


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(df, source, underlying, stamp, root=DATA_ROOT):
    """Write one snapshot and append it to the data manifest. Never overwrite."""
    folder = Path(root)/"snapshots"/underlying.lower()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"{underlying}_{source}_{stamp:%Y%m%dT%H%M%SZ}.parquet"
    if path.exists():
        raise FileExistsError(path)
    df.to_parquet(path, index=False)
    manifest = Path(root)/"manifest.csv"
    new = not manifest.exists()
    with open(manifest, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "source", "underlying", "snapshot_utc", "rows", "sha256"])
        w.writerow([path.relative_to(root).as_posix(), source, underlying,
                    stamp.strftime("%Y-%m-%dT%H:%M:%SZ"), len(df), sha256(path)])
    return path
