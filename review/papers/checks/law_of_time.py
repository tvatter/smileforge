"""The two laws of time at the money: the lemma for a separate note.

With x = log(T1 / T0) and T = T0^(1 - mu) T1^mu, an interpolation of w^q that
is linear in T^p has the relative error

  mu (1 - mu) / 2 x^2 (q a^2 - p a + a')

up to terms of order x^3. Here a is the elasticity of the total variance w in T,
and a' its derivative in log T.

Usage: python law_of_time.py (needs mpmath)
"""

import mpmath as mp

mp.mp.dps = 40


def chord_error(p, q, a, a1, a2, mu, x):
  """Relative error for log w = a s + a1 s^2 / 2 + a2 s^3 / 6, at s = 0."""
  log_w = lambda s: a * s + a1 * s**2 / 2 + a2 * s**3 / 6  # noqa: E731
  time = (lambda s: mp.exp(p * s)) if p else (lambda s: s)
  value = (lambda s: mp.exp(q * log_w(s))) if q else log_w
  left, right = -mu * x, (1 - mu) * x
  weight = time(mp.mpf(0)) - time(left)
  weight /= time(right) - time(left)
  chord = (1 - weight) * value(left) + weight * value(right)
  return mp.log(chord) / q if q else chord


def check_formula():
  a, a1, a2 = mp.mpf("1.13"), mp.mpf("-0.21"), mp.mpf("0.4")
  mu = mp.mpf("0.37")
  half = mp.mpf("0.5")
  for name, p, q in (
    ("variance linear in time", 1, 1),
    ("power of time", 0, 0),
    ("volatility linear in sqrt(T)", half, half),
    ("variance linear in log T", 0, 1),
  ):
    x = mp.mpf("1e-5")
    found = chord_error(p, q, a, a1, a2, mu, x) / (mu * (1 - mu) / 2 * x**2)
    claim = a1 + q * a**2 - p * a
    print(f"{name:30s} found {float(found):+.6f}, lemma {float(claim):+.6f}")


def mean_reversion():
  """Exact errors halfway between two expiries a factor of two apart."""
  for now, long_run, speed in ((0.02, 0.04, 2.0), (0.06, 0.04, 2.0)):

    def w(t, now=now, long_run=long_run, speed=speed):
      return long_run * t + (now - long_run) * (1 - mp.exp(-speed * t)) / speed

    print(f"variance now {now}, in the long run {long_run}, speed {speed}")
    for t in (1 / 12, 0.25, 0.5, 1.0, 1.5, 2.0, 5.0):
      t0, t1 = t / mp.sqrt(2), t * mp.sqrt(2)
      weight = (t - t0) / (t1 - t0)
      linear = ((1 - weight) * w(t0) + weight * w(t1)) / w(t) - 1
      power = mp.sqrt(w(t0) * w(t1)) / w(t) - 1
      closer = "power" if abs(power) < abs(linear) else "linear"
      print(
        f"  {t:5.2f} years: linear {float(100 * linear):+.2f}%,"
        f" power {float(100 * power):+.2f}%, closer: {closer}"
      )


if __name__ == "__main__":
  check_formula()
  mean_reversion()
