"""Tests of the paired tests between several rules (rules_sets.py)."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")


def mondays(n):
  return pd.date_range("2024-01-01", periods=n, freq="7D").strftime("%Y%m%d")


def errors(seed, shift, weeks=60):
  """Errors of len(shift) rules that share a part of each day."""
  rng = np.random.default_rng(seed)
  common = rng.gamma(4, 0.25, (weeks, 1))
  own = rng.normal(0, 0.3, (weeks, len(shift)))
  names = [*"abcdefgh"[: len(shift)]]
  return pd.DataFrame(common + own + shift, mondays(weeks), names)


# The p-values of arch 9.0.0 (arch.bootstrap.MCS, method="max", 100,000
# resamples of single rows), whose draws are not ours.
ARCH = {
  1: [1.0, 0.996, 0.186, 0.186, 0.0],
  2: [0.641, 1.0, 0.354, 0.047, 0.0],
  3: [0.301, 1.0, 0.050, 0.025, 0.0],
}


@pytest.mark.parametrize("seed", ARCH)
def test_p_values_of_another_program(seed):
  from experiments.benchmark.rules_sets import confidence_set

  x = errors(seed, [0, 0.02, 0.08, 0.15, 0.4])
  p = confidence_set(x, n=50_000)
  assert [*p.index] == [*x.columns]
  assert p.to_numpy() == pytest.approx(ARCH[seed], abs=0.01)


def test_rules_with_equal_means_stay():
  """With equal means, the 95% set has to hold a given rule in at least 95% of
  the samples, and all of them together in about 95%."""
  from experiments.benchmark.rules_sets import confidence_set

  x = [errors(seed, [0.0] * 4) for seed in range(300)]
  p = pd.DataFrame([confidence_set(e, n=400) for e in x])
  assert (p >= 0.05).mean().min() > 0.95
  assert 0.90 < (p.min(axis=1) >= 0.05).mean() < 0.98


def test_a_worse_rule_leaves_and_a_noisy_one_can_stay():
  from experiments.benchmark.rules_sets import members

  x = errors(0, [0.0, 0.0, 0.5])
  assert members(x) == ["a", "b"]
  # The same mean excess, on a few days only, is no evidence.
  x["c"] = x.a + np.where(np.arange(len(x)) == 7, 30.0, 0.0)
  assert members(x) == ["a", "b", "c"]


def test_sets_of_one_rule_and_of_twins():
  from experiments.benchmark.rules_sets import confidence_set, members

  x = errors(0, [0.0, 0.3])
  assert members(x[["b"]]) == ["b"]
  assert (confidence_set(x.assign(b=x.a)) == 1).all()


def test_only_days_with_all_rules_count():
  from experiments.benchmark.rules_sets import confidence_set

  x = errors(0, [0.0, 0.1, 0.2])
  y = x.copy()
  y.iloc[3:9, 1] = np.nan
  y.iloc[3:9, 0] = 100.0  # lost with the day
  pd.testing.assert_series_equal(
    confidence_set(y), confidence_set(x.drop(x.index[3:9]))
  )


def test_days_of_a_block_are_drawn_together():
  """Five copies of each week's error are no more evidence than one, and
  neither are weeks that repeat in pairs, if two are drawn together."""
  from experiments.benchmark.rules_sets import confidence_set

  x = errors(1, [0.0, 0.05, 0.1])
  days = pd.to_datetime(x.index).repeat(5) + pd.to_timedelta(
    np.tile(np.arange(5), len(x)), "D"
  )
  week = x.loc[x.index.repeat(5)].set_axis(days.strftime("%Y%m%d"))
  pd.testing.assert_series_equal(confidence_set(week), confidence_set(x))
  twice = x.loc[x.index.repeat(2)].set_axis(mondays(2 * len(x)))
  pd.testing.assert_series_equal(
    confidence_set(twice, block=2), confidence_set(x)
  )


def test_pooled_change():
  """One chain gives the change and the interval of `versus`, and two give the
  geometric mean of their ratios."""
  from experiments.benchmark.rules_report import versus
  from experiments.benchmark.rules_sets import pooled

  x = errors(0, [2.0, 2.1])
  one, c = pooled([x], "a", "b"), versus(x.a, x.b)
  assert one == pytest.approx({k: c[k] for k in one}, abs=1e-6)
  y = x.assign(a=1.2 * x.b)
  two = pooled([x, y], "a", "b")
  assert 1 + two["change"] == pytest.approx(np.sqrt(1.2 * (1 + c["change"])))
  # A constant ratio adds no noise: the interval is that of half the logarithm.
  for end in ("change_lo95", "change_hi95"):
    assert 1 + two[end] == pytest.approx(np.sqrt(1.2 * (1 + one[end])))


def test_pooled_chains_of_other_weeks():
  """The weeks are those of the calendar: a chain that is the mirror image of
  another one cancels it if both have the same weeks, and not otherwise."""
  from experiments.benchmark.rules_sets import pooled

  x = errors(0, [2.0, 2.1])
  mirror = x.rename(columns={"a": "b", "b": "a"})
  same = pooled([x, mirror], "a", "b")
  assert [*same.values()] == pytest.approx([0, 0, 0], abs=1e-12)
  later = mirror.set_axis(mondays(3 * len(x))[-len(x) :])
  other = pooled([x, later], "a", "b")
  assert other["change"] == pytest.approx(0, abs=1e-12)
  assert other["change_lo95"] < -0.005
  assert other["change_hi95"] > 0.005
