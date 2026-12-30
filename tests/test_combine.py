"""Tests of benchmark/combine.py on made-up runs. Skipped without the benchmark
dependencies."""

import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("pyarrow", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import __main__ as cli  # noqa: E402
from experiments.benchmark import combine, stocks  # noqa: E402


def key(name, day):
  return f"snapshots/{name}/{name.upper()}_thetadata_{day}T210000Z.parquet"


def write(path, column, snapshots, value, **more):
  """Two rows for each of the snapshots."""
  x = pd.DataFrame({column: snapshots * 2} | more).assign(value=value)
  path.parent.mkdir(parents=True, exist_ok=True)
  x.to_parquet(path, index=False)


def rules(run, name, days, value, fits=("cvi", "svi")):
  """A run of `rules`, with the file of the smiles that goes with it."""
  snapshots = [key(name[:3], day) for day in days]
  folder = run / f"rules-{name}"
  for t in ("errors", "gaps", "smiles"):
    write(folder / f"{t}.parquet", "snapshot", snapshots, value)
  x = pd.DataFrame(dict(snapshot=snapshots, clock="trading", ok=True, error=""))
  x = pd.concat([x.assign(fit=fit) for fit in fits])
  x.to_parquet(folder / "fits.parquet", index=False)
  x = pd.DataFrame(dict(fit=fits, fits=len(days), failed=0))
  x.to_csv(run / f"smiles-{name}.csv", index=False)


def test_two_runs_together(tmp_path, monkeypatch, capsys):
  days = ["20250102", "20250103", "20260105", "20260106"]
  wanted = {"spx": [*days, "20260107"], "ndx": days[2:]}
  monkeypatch.setattr(
    cli, "keys", lambda name: [key(name, d) for d in wanted.get(name, [])]
  )
  closes = [("before", "20250102"), ("ordinary", "20250203")]
  a = dict(symbol="CMG", day="2025-01-05")
  jobs = [(key("cmg", day), a, window) for window, day in closes]
  monkeypatch.setattr(stocks, "jobs", lambda: jobs)
  old, new, out = (tmp_path / name for name in ("old", "new", "out"))
  # The old run has the days in parts, one of them before the period.
  rules(old, "spx-2026", days[2:3], 1)
  rules(old, "spx-dev", ["20220103", *days[:2]], 1.5)
  rules(old, "ndx", days[2:], 1)
  rules(new, "spx", days[2:], 2)
  names = ["CMG 2025-01-05", "CMG 2023-01-05"]
  write(
    old / "stocks" / "errors.parquet",
    "announcement",
    names,
    1,
    window="before",
    day="20250102",
  )
  write(
    new / "stocks" / "errors.parquet",
    "announcement",
    names[:1],
    2,
    window=["before", "ordinary"],
    day=["20250102", "20250203"],
  )
  before = {p: p.read_bytes() for p in tmp_path.rglob("*.*")}
  combine.main([str(out), str(old), str(new)])
  assert before == {p: p.read_bytes() for p in before}  # runs do not change
  with pytest.raises(FileExistsError):
    combine.combine(out, [old])

  # In the order of the days, each from the first run that has it.
  x = pd.read_parquet(out / "rules-spx" / "errors.parquet")
  want = {key("spx", d): v for d, v in zip(days, (1.5, 1.5, 1, 2))}
  assert x.groupby("snapshot", sort=False).value.first().to_dict() == want
  assert (x.groupby("snapshot").size() == 2).all()
  x = pd.read_parquet(out / "stocks" / "errors.parquet")
  assert dict(zip(x.window, x.value)) == {"before": 1, "ordinary": 2}
  assert set(x.announcement) == {"CMG 2025-01-05"}
  # The file on the smiles of all days, and none for some of them.
  assert (out / "smiles-ndx.csv").exists()
  assert not (out / "smiles-spx.csv").exists()
  said = capsys.readouterr().out
  assert "rules-spx/errors.parquet: 4 of 5 snapshots" in said
  assert "not SPX_thetadata_20260107T210000Z" in said
  source = pd.read_csv(out / "sources.csv").set_index("table").snapshots
  assert list(source["rules-spx/gaps.parquet"]) == [2, 1, 1]
