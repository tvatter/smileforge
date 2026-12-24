"""Proposition 3 of proposal.tex in high precision: w1 - w_blend in a wing."""

import mpmath as mp

mp.mp.dps = 60


def call(k, w):
  s = mp.sqrt(w)
  d = -k / s + s / 2
  return mp.ncdf(d) - mp.e**k * mp.ncdf(d - s)


def variance(k, c, lo, hi):
  for _ in range(220):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if call(k, mid) < c else (lo, mid)
  return lo


for s0, s1, alpha in ((0.2, 0.5, 0.1), (0.2, 0.5, 0.5), (0.6, 1.4, 0.01)):
  gaps = []
  for k in (20, 80, 320, 1280):
    w0 = mp.mpf("0.04") + mp.mpf(s0) * k
    w1 = mp.mpf("0.05") + mp.mpf(s1) * k
    c = (1 - mp.mpf(alpha)) * call(k, w0) + mp.mpf(alpha) * call(k, w1)
    gaps.append(float(w1 - variance(k, c, w0, w1)))
  limit = 8 * s1**2 / (4 - s1**2) * abs(float(mp.log(alpha)))
  print(
    f"s0={s0} s1={s1} alpha={alpha}:",
    " ".join(f"{g:.4f}" for g in gaps),
    f"limit {limit:.4f}",
  )
