"""Tests of the collectors (experiments/collect), without network. Skipped
without the dependencies of the collectors."""

from datetime import date

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="collect group not installed")
pytest.importorskip("pyarrow", reason="collect group not installed")

from experiments.collect import theta_spx  # noqa: E402
from experiments.collect.common import SCHEMA, save, sha256  # noqa: E402


def test_index_closes_before_2024(monkeypatch):
  asked = []

  def read_csv(url, na_values):
    asked.append(url.split("?")[1])
    days = ["2023-07-03", "2023-07-04", "2023-12-29"]
    return pd.DataFrame(dict(day=days, SP500=[4455.59, np.nan, 4769.83]))

  def client(method, symbol, start_date, end_date):
    asked.append((method, symbol, start_date, end_date))
    at = pd.Timestamp("2024-01-02 17:15", tz="America/New_York")
    last = at.replace(hour=16, minute=3)
    return pd.DataFrame(dict(created=[at], last_trade=[last], close=[4742.83]))

  monkeypatch.setattr(theta_spx.pd, "read_csv", read_csv)
  got = theta_spx.index_closes(client, date(2023, 7, 3), date(2024, 1, 2))
  assert asked == [
    "id=SP500&cosd=2023-07-03&coed=2023-12-31",
    ("index_history_eod", "SPX", date(2024, 1, 1), date(2024, 1, 2)),
  ]
  assert {d: (t.hour, x) for d, (t, x) in got.items()} == {
    date(2023, 7, 3): (13, 4455.59),  # an early close; the 4th is a holiday
    date(2023, 12, 29): (16, 4769.83),
    date(2024, 1, 2): (16, 4742.83),
  }


def test_the_index_report_is_asked_year_by_year():
  asked = []

  def client(method, symbol, start_date, end_date):
    asked.append((start_date, end_date))
    return pd.DataFrame(columns=["created", "last_trade", "close"])

  assert not theta_spx.index_closes(client, date(2024, 2, 1), date(2026, 3, 4))
  assert asked == [
    (date(2024, 2, 1), date(2024, 12, 31)),
    (date(2025, 1, 1), date(2025, 12, 31)),
    (date(2026, 1, 1), date(2026, 3, 4)),
  ]


def rows(root, day, forwards, strikes):
  """ThetaData's end-of-day rows of a day: for each expiry the forward, at which
  the mids of call and put agree."""
  at = pd.Timestamp(f"{day} 17:30", tz="America/New_York")
  out = []
  for expiration, F in forwards.items():
    for K in strikes:
      for right, payoff in (("CALL", max(F - K, 0)), ("PUT", max(K - F, 0))):
        mid = payoff + 40 * np.exp(-abs(K - F) / 100)
        out.append(
          dict(symbol=root, expiration=expiration, strike=K, right=right)
          | dict(created=at, close=0.0, volume=0, bid=mid - 0.5, ask=mid + 0.5)
          | dict(bid_size=1, ask_size=1)
        )
  return pd.DataFrame(out)


def test_a_snapshot_of_the_nasdaq_100():
  day, K = "2024-12-16", 21000.0 + 25 * np.arange(-20, 21)
  weekly = {"2024-12-17": 21001.0, "2024-12-18": 21002.0, "2024-12-24": 21008.0}
  raw = pd.concat(
    [
      rows("NDXP", day, weekly, K),
      rows("NDX", day, {"2024-12-20": 21004.3}, K),
    ],
    ignore_index=True,
  )
  # The 17th is too close, and the 18th has quotes of both at nine strikes
  # only. On the 20th the put nearest the money has a wrong quote.
  few = (raw.expiration == "2024-12-18") & (raw.strike > K[8])
  raw.loc[few & (raw.right == "PUT"), "bid"] = 0.0
  bad = (raw.expiration == "2024-12-20") & (raw.strike == 21000)
  raw.loc[bad & (raw.right == "PUT"), ["bid", "ask"]] += 4.0
  close = theta_spx.ny_time(date(2024, 12, 16), 16)
  df = theta_spx.snapshot(raw, "NDX", close, None, theta_spx.EARLY)
  assert list(df.columns) == list(SCHEMA)
  assert len(df) == len(raw)
  np.testing.assert_allclose(df.spot, 21004.3, rtol=1e-14)
  assert set(df.underlying) == {"NDX"}
  one = df.drop_duplicates("expiry_utc")
  assert [
    (f"{e:%m-%d %H:%M}", s) for e, s in zip(one.expiry_utc, one.settlement)
  ] == [
    ("12-17 21:00", "PM"),
    ("12-18 21:00", "PM"),
    ("12-20 14:30", "AM"),
    ("12-24 18:00", "PM"),  # an early close
  ]
  assert df.instrument[0] == "NDXP241217C20500000"
  assert df.bid.isna().sum() == (raw.bid <= 0).sum()
  # With a spot given, as for SPX, that one is kept.
  df = theta_spx.snapshot(raw, "NDX", close, 21000.0, set())
  assert set(df.spot) == {21000.0}
  # Without any two-sided pair there is no level.
  raw["bid"] = 0.0
  assert theta_spx.snapshot(raw, "NDX", close, None, set()).spot.isna().all()


def download(monkeypatch, out, gaps=()):
  """A function that collects three days of RUT options from a stand-in for
  ThetaData, and returns what it asked for. The stand-in lacks the rows of
  `gaps`, pairs of a root and a day."""
  hours = {date(2023, 6, 29): 16, date(2023, 6, 30): 16, date(2023, 7, 3): 13}
  forwards = {
    "RUT": {"2023-07-21": 1888.0},
    "RUTW": {"2023-07-07": 1885.0, "2023-11-24": 1900.0},
  }
  asked = []

  class Client:
    calls = 0

    def __init__(self, pause):
      pass

    def __call__(self, method, symbol, expiration, start_date, end_date):
      asked.append((symbol, start_date, end_date))
      K = 1900.0 + 5 * np.arange(-10, 11)
      return pd.concat(
        rows(symbol, d, forwards[symbol], K)
        for d in hours
        if start_date <= d <= end_date and (symbol, d) not in gaps
      )

    def close(self):
      pass

  def closes(client, start, end):
    return {d: (theta_spx.ny_time(d, h), 4450.0) for d, h in hours.items()}

  monkeypatch.setattr(theta_spx, "Client", Client)
  monkeypatch.setattr(theta_spx, "index_closes", closes)

  def run():
    asked.clear()
    theta_spx.collect("RUT", min(hours), max(hours), out)
    return list(asked)

  return run


def test_a_download_resumes_and_never_overwrites(monkeypatch, tmp_path):
  run = download(monkeypatch, tmp_path)
  june = date(2023, 6, 29), date(2023, 6, 30)
  july = date(2023, 7, 3), date(2023, 7, 3)
  assert run() == [(r, *m) for m in (june, july) for r in ("RUT", "RUTW")]
  files = sorted((tmp_path / "snapshots" / "rut").iterdir())
  assert [p.name for p in files] == [
    "RUT_thetadata_20230629T200000Z.parquet",
    "RUT_thetadata_20230630T200000Z.parquet",
    "RUT_thetadata_20230703T170000Z.parquet",  # an early close
  ]
  df = pd.read_parquet(files[0])
  assert set(df.spot) == {1885.0}
  # An early close after the last day of the download.
  assert df.expiry_utc.max() == pd.Timestamp("2023-11-24 18:00", tz="UTC")
  # Nothing is asked again, and a missing day is asked alone.
  assert run() == []
  first = [sha256(p) for p in files]
  files[1].unlink()
  assert run() == [(r, june[1], june[1]) for r in ("RUT", "RUTW")]
  assert [sha256(p) for p in files] == first
  manifest = pd.read_csv(tmp_path / "manifest.csv")
  assert list(manifest.sha256) == [*first, first[1]]
  with pytest.raises(FileExistsError):
    save(df, "thetadata", "RUT", df.snapshot_utc[0], tmp_path)


def test_a_day_without_a_root_is_asked_again(monkeypatch, tmp_path):
  gap = date(2023, 6, 30)
  run = download(monkeypatch, tmp_path, gaps=[("RUT", gap)])
  assert len(run()) == 4
  names = [p.name for p in (tmp_path / "snapshots" / "rut").iterdir()]
  assert sorted(names) == [
    "RUT_thetadata_20230629T200000Z.parquet",
    "RUT_thetadata_20230703T170000Z.parquet",
  ]
  # The source has it now.
  run = download(monkeypatch, tmp_path)
  assert run() == [(r, gap, gap) for r in ("RUT", "RUTW")]
  assert run() == []


def test_a_stopped_write_leaves_no_snapshot(monkeypatch, tmp_path):
  run = download(monkeypatch, tmp_path)
  write = pd.DataFrame.to_parquet

  def stopped(self, path, **kwargs):
    write(self, path, **kwargs)
    path.write_bytes(path.read_bytes()[:100])
    raise KeyboardInterrupt

  monkeypatch.setattr(pd.DataFrame, "to_parquet", stopped)
  with pytest.raises(KeyboardInterrupt):
    run()
  assert not list(tmp_path.rglob("*.parquet"))
  assert not (tmp_path / "manifest.csv").exists()
  monkeypatch.setattr(pd.DataFrame, "to_parquet", write)
  assert len(run()) == 4
  files = list((tmp_path / "snapshots" / "rut").iterdir())
  assert sorted(p.suffix for p in files) == [".parquet"] * 3
  assert [len(pd.read_parquet(p)) for p in files] == [3 * 2 * 21] * 3


@pytest.mark.parametrize("name", ["SPX", "NDX", "RUT"])
def test_records_of_no_contract_are_left_out(name):
  """Records at strikes that no contract has change nothing in what the fits
  get, neither within an expiry nor as one of their own."""
  prep = pytest.importorskip("experiments.benchmark.prep")
  models = pytest.importorskip("experiments.benchmark.models")
  weekly = {"NDX": "NDXP"}.get(name, f"{name}W")
  day, K = "2023-06-29", 1900.0 + 5 * np.arange(-10, 11)
  close = theta_spx.ny_time(date(2023, 6, 29), 16)

  def market(strikes, more=None):
    expiries = {"2023-07-07": 1885.0} | (more or {})
    parts = [
      rows(name, day, {"2023-07-21": 1888.0}, K),
      rows(weekly, day, expiries, strikes),
    ]
    raw = pd.concat(parts)
    if more:  # the expiry has no other strikes
      off = raw.expiration.astype(str).str.startswith("2023-07-14")
      raw = raw[~off | (raw.strike % 5 != 0)]
    raw = theta_spx.snapshot(raw, name, close, 1885.0, set())
    return prep.build_market(raw)

  def quotes(mk):
    return models._train(prep.prepare(mk, np.ones(len(mk.groups), bool)))

  want = market(K)
  assert want.excluded["no_contract"] == 0
  for more, n in ((None, 4), ({"2023-07-14": 1886.0}, 8)):
    got = market([*K, 1866.3, 1882.5], more)
    assert got.excluded["no_contract"] == n
    pd.testing.assert_frame_equal(got.expiries, want.expiries)
    pd.testing.assert_frame_equal(quotes(got), quotes(want))


def test_the_days_of_an_index(monkeypatch, tmp_path):
  main = pytest.importorskip("experiments.benchmark.__main__")
  monkeypatch.setattr(main, "ROOT", tmp_path)
  first, last = main.PERIOD
  before, after = (
    f"{pd.Timestamp(d) + pd.Timedelta(days=n):%Y%m%d}"
    for d, n in ((first, -1), (last, 1))
  )
  # Between two ordinary days an early close, and one without a forward on NDX.
  every = before, first, "20231124", "20240425", last, after
  for name in ("spx", "ndx"):
    folder = tmp_path / "snapshots" / name
    folder.mkdir(parents=True)
    for d in every:
      (folder / f"{name.upper()}_thetadata_{d}T210000Z.parquet").touch()
  (folder.parent / "spx" / "SPX_yfinance_20240426T200000Z.parquet").touch()

  def days(dataset):
    return [key[-24:-16] for key in main.keys(dataset)]

  assert days("spx") == [first, "20240425", last]
  assert days("ndx") == [first, last]
  assert days("rut") == []
  monkeypatch.setattr(main, "PERIOD", ("20240101", "20241231"))
  assert days("spx") == ["20240425"]
  with pytest.raises(SystemExit, match="Unknown"):
    main.keys("spx-2023-24")
