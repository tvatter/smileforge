"""Raw SVI (experiments/benchmark/svi.py): the exact conditions against a grid,
the derivatives against finite differences, the fit against known parameters,
and the interface of rules.Smile. Skipped without the benchmark dependencies."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas", reason="benchmark group not installed")
pytest.importorskip("clarabel", reason="benchmark group not installed")

from experiments.benchmark import black, rules, rules_run, svi  # noqa: E402
from experiments.benchmark.svi import (  # noqa: E402
  SVI,
  conditions,
  everywhere,
  fit_svi,
)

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


def test_conditions_against_a_grid():
  k = np.sinh(np.linspace(-6, 6, 4001))
  for raw in (EQUITY, VOGT, (0.04, 0, 0, 0, 0.1), (20, 1.5, -0.3, 0, 1)):
    smile = SVI(*raw)
    w, w1, w2 = smile.variance(k)
    near = w - k * w1 / 2 <= 24
    wing = (k * w1 >= 0) & (2 * smile.g(k) >= w2)
    bound = 48 - 4 * w + 4 * np.sqrt(w * w - 12 * w + 144)
    assert conditions(smile) == dict(
      density=bool((smile.g(k) >= 0).all()),
      volatility=bool((near | wing).all()),
      variance=bool((-k * w1 <= bound).all()),
      simple=bool((-k * w1 <= 24).all()),
    )


def test_the_fit_recovers_known_parameters():
  smiles, k = equity(), np.linspace(-0.6, 0.35, 40)
  out = fit_svi(quotes(smiles, TIMES, k))
  assert tuple(smile.time for smile in out) == TIMES
  for got, want in zip(out, smiles, strict=True):
    np.testing.assert_allclose(got.raw, want.raw, rtol=0.02, atol=1e-3)
    np.testing.assert_allclose(got(k)[0], want(k)[0], rtol=1e-4)


def test_flat_smiles_stay_flat():
  k = np.linspace(-0.4, 0.4, 12)
  flat = [SVI(0.04 * T, 0, 0, 0, 0.1) for T in TIMES]
  out = fit_svi(quotes(flat, TIMES, k))
  for smile, T in zip(out, TIMES):
    np.testing.assert_allclose(smile(k)[0] / np.sqrt(T), 0.2, rtol=1e-4)


def test_no_expiry_knows_of_the_others():
  """The third of five smiles has less variance than the second one, and the
  fit leaves it there."""
  times, k = (0.1, 0.2, 0.21, 0.8, 1.5), np.linspace(-0.6, 0.35, 40)
  smiles = equity(times)
  a, b, *rest = smiles[1].raw
  smiles[2] = SVI(0.97 * a, 1.01 * b, *rest)
  q = quotes(smiles, times, k)
  out = fit_svi(q)
  for got, want in zip(out, smiles, strict=True):
    np.testing.assert_allclose(got(k)[0], want(k)[0], rtol=1e-4)
  assert out[2].variance(0.0)[0] < out[1].variance(0.0)[0]
  alone = [fit_svi(q[q[:, 0] == T])[0] for T in times]
  for got, want in zip(out, alone, strict=True):
    np.testing.assert_allclose(got(k)[0], want(k)[0], rtol=1e-4)


def test_a_smile_with_butterflies_is_fitted_without():
  k = np.linspace(-1.5, 1.5, 60)
  assert not conditions(SVI(*VOGT))["density"]
  (out,) = fit_svi(quotes([SVI(*VOGT)], [1.0], k))
  assert conditions(out)["density"]
  assert np.abs(out(k)[0] - SVI(*VOGT)(k)[0]).max() > 1e-3


def test_the_interface_of_the_rules():
  k = np.linspace(-0.6, 0.35, 40)
  q = quotes(equity(), TIMES, k)
  t = pd.DataFrame(q, columns=["T", "k", "mid_iv", "iv_bid", "iv_ask"])
  s = rules_run.smiles_of("svi", t.assign(e=t["T"]), q[:, 0])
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
