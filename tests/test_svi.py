"""Raw SVI (experiments/benchmark/svi.py): the exact checks against smiles with
a known arbitrage, the derivatives against finite differences, the fit against
known parameters, and the interface of rules.Smile. Skipped without the
benchmark dependencies."""

from itertools import pairwise

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import black, rules, rules_run, svi  # noqa: E402
from experiments.benchmark.prep import build_market  # noqa: E402
from experiments.benchmark.svi import (  # noqa: E402
  SVI,
  certify,
  conditions,
  crossings,
  everywhere,
  fit_svi,
)
from experiments.benchmark.synthetic import market  # noqa: E402
from smileforge import Rejected  # noqa: E402

# (a, b, rho, m, sigma). The example of Axel Vogt in Gatheral and Jacquier
# (2014, Example 3.1), whose density is negative near k = 0.8.
VOGT = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
EQUITY = (0.004, 0.06, -0.6, 0.02, 0.08)
TIMES = (0.1, 0.3, 0.8)


def quotes(smiles, times, k, half=0.002):
  """Quotes of a volatility `half` around each smile at the strikes k."""
  rows = []
  for smile, T in zip(smiles, times):
    iv = smile(k)[0] / np.sqrt(T)
    rows += zip(np.full(len(k), T), k, iv, iv - half, iv + half)
  return np.array(rows)


def equity(times=TIMES):
  """Smiles in order, each EQUITY with more variance."""
  a, b, *rest = EQUITY
  return [SVI(a * T / 0.1, b * (T / 0.1) ** 0.4, *rest) for T in times]


def test_everywhere_decides_polynomials_on_the_positive_axis():
  assert everywhere([1, -2, 1]) == (True, None)  # (t - 1)^2, 0 at t = 1
  assert everywhere([0, 0, 0]) == (True, None)
  holds, t = everywhere([2, -3, 1])  # (t - 1) (t - 2)
  assert holds is False
  assert 1 < t < 2
  assert everywhere([1, -1]) == (False, np.inf)
  assert everywhere([-1, 1]) == (False, 0)
  # At every t one of 1 - t and t - 1 is, and one of 1 - t and t - 2 is not.
  assert everywhere([1, -1], [-1, 1])[0]
  assert everywhere([1, -1], [-2, 1])[0] is False
  # The double root is at s = 1/3, where no bisection ends.
  assert everywhere([1, -4, 4])[0] is None


def test_the_terms_are_those_of_the_smile():
  smile = SVI(*EQUITY)
  T, (_, _, _, m, sigma) = svi._Terms(smile), EQUITY
  for t in (0.03, 0.4, 1.7, 60.0):
    k = m + sigma * (t - 1 / t) / 2
    w, w1, w2 = smile.variance(k)
    q = 1 + t * t

    def value(p, t=t):
      return float(sum(c * svi.Q(t) ** i for i, c in enumerate(p)))

    unit = 16 * t**2 * q**2 * w * w
    assert value(T.density) == pytest.approx(unit * q * smile.g(k), rel=1e-9)
    want = unit * (smile.g(k) - w2 / 2)
    assert value(T.wing) == pytest.approx(want, rel=1e-9)
    assert value(T.KD) == pytest.approx(t * q * k * w1, rel=1e-9)
    want = 2 * t * q * (w - k * w1 / 2)
    assert value(T.tangent) == pytest.approx(want, rel=1e-9)


def test_derivatives_against_finite_differences():
  smile, k, h = SVI(*EQUITY), np.linspace(-1.5, 1.0, 26), 1e-5
  v, p, q = smile.jet(k)
  up, down = smile(k + h), smile(k - h)
  np.testing.assert_allclose(p, (up[0] - down[0]) / (2 * h), rtol=1e-7)
  np.testing.assert_allclose(q, (up[1] - down[1]) / (2 * h), rtol=1e-7)
  np.testing.assert_allclose(v * v, smile.variance(k)[0], rtol=1e-15)
  # The density of the paper, from V and its derivatives in k / V.
  y = k / v
  g = rules.density(*rules.on_rays(smile, y), y)
  np.testing.assert_allclose(smile.g(k), g, rtol=1e-9)


def test_the_check_finds_a_butterfly():
  with pytest.raises(Rejected) as error:
    certify([SVI(*VOGT)])
  k = error.value.k
  assert error.value.check == "density"
  assert SVI(*VOGT).g(np.array([k]))[0] < 0
  a, b, rho, m, sigma = EQUITY
  certify([SVI(*EQUITY)])
  for bad, check in (
    ((a, 2.0, 0.0, m, sigma), "wing"),
    ((-b * sigma, b, rho, m, sigma), "positive"),
    ((a, b, 1.01, m, sigma), "input"),
  ):
    smile = SVI(*EQUITY)
    smile.raw = bad
    with pytest.raises(Rejected) as error:
      certify([smile])
    assert error.value.check == check


def test_the_check_finds_a_crossing_wherever_it_is():
  a, b, rho, m, sigma = EQUITY
  low = SVI(*EQUITY)
  certify([low, low])  # equal is in order
  certify(equity())
  # Above near the money, below only beyond k = -200 or so.
  far = SVI(a + 0.012, b * 0.999, rho, m, sigma)
  near = SVI(a - 1e-9, b, rho, m, sigma)
  k = np.linspace(-20, 20, 4001)
  assert (far.variance(k)[0] > low.variance(k)[0]).all()
  for high in (far, near):
    certify([low, high], ordered=False)
    assert crossings([low, high, high]) == [0]
    with pytest.raises(Rejected) as error:
      certify([low, high])
    assert error.value.check == "order"


def test_conditions_against_a_grid():
  k = np.sinh(np.linspace(-6, 6, 4001))
  for raw in (EQUITY, VOGT, (0.04, 0, 0, 0, 0.1), (20, 1.5, -0.3, 0, 1)):
    smile = SVI(*raw)
    w, w1, w2 = smile.variance(k)
    near = w - k * w1 / 2 <= 24
    wing = (k * w1 >= 0) & (2 * smile.g(k) >= w2)
    bound = 48 - 4 * w + 4 * np.sqrt(w * w - 12 * w + 144)
    assert conditions(smile) == dict(
      volatility=bool((near | wing).all()),
      variance=bool((-k * w1 <= bound).all()),
      simple=bool((-k * w1 <= 24).all()),
    )


def test_the_fit_recovers_known_parameters():
  smiles, k = equity(), np.linspace(-0.6, 0.35, 40)
  result = fit_svi(quotes(smiles, TIMES, k))
  assert result.repairs == 0
  assert result.surface.times == TIMES
  for got, want in zip(result.surface.slices, smiles):
    np.testing.assert_allclose(got.raw, want.raw, rtol=0.02, atol=1e-3)
    np.testing.assert_allclose(got(k)[0], want(k)[0], rtol=1e-4)


def test_flat_smiles_stay_flat():
  k = np.linspace(-0.4, 0.4, 12)
  flat = [SVI(0.04 * T, 0, 0, 0, 0.1) for T in TIMES]
  out = fit_svi(quotes(flat, TIMES, k)).surface.slices
  for smile, T in zip(out, TIMES):
    np.testing.assert_allclose(smile(k)[0] / np.sqrt(T), 0.2, rtol=1e-4)


def test_only_smiles_that_cross_change():
  """The third of five smiles has less variance than the second one."""
  times, k = (0.1, 0.2, 0.21, 0.8, 1.5), np.linspace(-0.6, 0.35, 40)
  smiles = equity(times)
  a, b, *rest = smiles[1].raw
  smiles[2] = SVI(0.97 * a, 1.01 * b, *rest)
  q = quotes(smiles, times, k)
  result = fit_svi(q)
  alone, out = result.alone, result.surface.slices
  assert crossings(alone) == [1]
  assert not crossings(out)
  assert result.repairs == 2
  assert [x is y for x, y in zip(alone, out)] == [
    True,
    False,
    False,
    True,
    True,
  ]
  for x, y in pairwise(out):
    assert (x.variance(k)[0] <= y.variance(k)[0]).all()
  # Both move, each less than the smiles overlap.
  gap = np.abs(alone[1](k)[0] - alone[2](k)[0]).max()
  for i in (1, 2):
    assert 0 < np.abs(alone[i](k)[0] - out[i](k)[0]).max() < gap
  free = fit_svi(q, ordered=False).surface.slices
  assert [x.raw for x in free] == [x.raw for x in alone]
  certify(svi.fit_jointly(q).surface.slices)


def test_a_smile_with_butterflies_is_fitted_without():
  k = np.linspace(-1.5, 1.5, 60)
  out = fit_svi(quotes([SVI(*VOGT)], [1.0], k)).surface.slices
  certify(out)
  assert np.abs(out[0](k)[0] - SVI(*VOGT)(k)[0]).max() > 1e-3


def test_the_interface_of_the_rules():
  k = np.linspace(-0.6, 0.35, 40)
  q = quotes(equity(), TIMES, k)
  t = pd.DataFrame(q, columns=["T", "k", "mid_iv", "iv_bid", "iv_ask"])
  s, surface, repairs = rules_run.smiles_of("svi", t.assign(e=t["T"]), q[:, 0])
  assert repairs == 0
  assert len(s) == len(TIMES)
  lo, hi = s[:2]
  np.testing.assert_allclose(lo.quoted, k[[0, -1]])
  y = k / lo(k)[0]
  assert lo.covers(k, k / y).all()
  assert not lo.covers(2 * k[:1], 1.0).any()
  assert rules.conditions(lo, hi)["ok"]
  seen = rules.violations(lo, hi)
  assert min(seen["g"], seen["order"]) >= -1e-9
  # The average along rays at the ends is the smile itself.
  for u, smile in ((0.0, lo), (1.0, hi)):
    got = rules.RULES["rays"](lo, hi, u, smile.atm**2, k)
    np.testing.assert_allclose(got, black.otm(k, smile(k)[0] ** 2), rtol=1e-9)
  low, mid, high = (surface.otm(t, k) for t in (0.1, 0.2, 0.3))
  assert ((low < mid) & (mid < high)).all()


def test_only_a_run_that_names_svi_has_it():
  mk = build_market(market("smooth", n=5, strikes=16)[0])
  only = dict(designs=["one-out"])
  some = pd.DataFrame(rules_run.score(mk, "A", ["rays"], **only)[2])
  assert set(some.fit) == {"lscw", "cvi", "none"}
  e, g, f, _ = map(pd.DataFrame, rules_run.score(mk, "A", fits=["svi"], **only))
  assert f.ok.all()
  assert set(f.fit) == set(e.fit) == set(g.fit) == {"svi"}
  # Every rule has a price at every quote.
  assert set(e.rule) == {*rules.RULES, "library"}
  assert np.isfinite(e[[*rules_run.LEVELS]]).all(axis=None)
