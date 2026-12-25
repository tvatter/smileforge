"""Tests of the collectors (experiments/collect), without network. Skipped
without the dependencies of the collectors."""

from datetime import date

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="collect group not installed")
pytest.importorskip("pyarrow", reason="collect group not installed")

from experiments.collect import theta_spx  # noqa: E402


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
