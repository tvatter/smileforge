"""Section-3 reproducibility controls: one 30-day slice, three withheld strikes.

T = 30/365, k = j/40 for -12 <= j <= 12; withhold j = -4, 0, 4 and train on the
other 22 noiseless IVs with error scale 0.001. smileforge is the default fit
(one expiry, so no term smoothing and no inserted slice). Comparators get the
same quotes (bid/ask IV = IV -/+ 0.001 for CVI).

- event: X_T = J exp(-b^2 T/2 + b sqrt(T) Z), b = 0.2, J in {0.9, 1.1}: average
  the Black calls with forwards 0.9 and 1.1 at strike e^k, invert at forward 1.
- smooth: SSVI slice, theta = 0.16 T, rho = -0.4, phi = 5.

For the event slice, convexity of SVI/SSVI total variance in k bounds the
maximum absolute IV error at the three withheld points from below by
(s0^2 - (s-^2 + s+^2)/2) / (2 s0 + s- + s+).
"""

import numpy as np

from . import black
from .prep import from_iv
from .synthetic import mixture_call

T = 30 / 365
J = np.arange(-12, 13)
HELD = np.isin(J, [-4, 0, 4])
K = J / 40


def event_iv(k=K):
  c = mixture_call(T, k, b=0.2)
  return np.sqrt(black.implied_w(k, c - np.maximum(-np.expm1(k), 0)) / T)


def smooth_iv(k=K, rho=-0.4, phi=5.0):
  theta = 0.16 * T
  return np.sqrt(
    theta
    / 2
    * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho**2))
    / T
  )


def convex_bound(s):
  lo, mid, hi = s
  return (mid**2 - (lo**2 + hi**2) / 2) / (2 * mid + lo + hi)


def run(models):
  out = {}
  for name, f in (("event", event_iv), ("smooth", smooth_iv)):
    iv = f()
    prep = from_iv(
      np.full((~HELD).sum(), T),
      K[~HELD],
      iv[~HELD],
      np.full((~HELD).sum(), 0.001),
    )
    res = {"truth": iv[HELD].tolist()}
    if name == "event":
      res["convex_bound_bp"] = 1e4 * convex_bound(iv[HELD])
    for m in models:
      try:
        fitted = m.fit(prep)
        if not fitted.ok:
          raise RuntimeError(f"not ok: {fitted.status}")
        err = 1e4 * (fitted.iv(T, K[HELD]) - iv[HELD])
        st = {k: v for k, v in fitted.status.items() if k != "surface"}
        res[m.name] = dict(
          errors_bp=np.round(err, 2).tolist(),
          max_bp=float(np.max(np.abs(err))),
          status=st,
        )
      except Exception as exc:
        res[m.name] = dict(error=f"{type(exc).__name__}: {exc}"[:200])
    out[name] = res
  return out
