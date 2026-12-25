"""The surfaces that the benchmark scores for every fit, one per stage:

- fit: the slices as fitted, joined by a blend of normalized calls;
- repair: the slices after the repair, joined in the same way;
- linear: these slices, joined by total variance linear in time;
- final: the published surface, averages along rays of these slices.

Averages along rays need slices that certify. The blend takes any, and its
violations are fractions of theirs. Only the last surface is certified, and
only the last is ever published.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from smileforge import Family

from . import black

STAGES = ("fit", "repair", "linear", "final")


def variance(s, k, rows=slice(None)):
  """The total variance of the slices of a surface at the log-strikes k and
  its first two derivatives in k: three arrays (slices, strikes)."""
  p = np.asarray(s.parameters)[rows]
  a, b = p[:, :1], p[:, 1:]
  basis = s.family.at(np.asarray(k) / a, second=True)
  f, d1, d2 = (np.einsum("ijr,ir->ij", x, b) for x in basis)
  return a * a * (s.family.constant + f), a * d1, d2


def linear(u, k, w):
  return (1 - u) * w[0] + u * w[1]


def blend(u, k, w):
  """Normalized calls blended at fixed K/F, with the weight that makes the
  total variance at the money, k[0] = 0, linear in time."""
  c0, c1, c = black.call(0.0, np.r_[w[:, 0], linear(u, k, w)[0]])
  a = (c - c0) / (c1 - c0) if c1 > c0 else u
  return black.implied_w(k, linear(a, k, black.otm(k, w)))


@dataclass(frozen=True)
class Slices:
  """Slices with the attributes of a smileforge.Surface but no certificate,
  and the rule that joins them between their expiries."""

  times: np.ndarray
  parameters: np.ndarray
  family: Family
  join: Callable

  def iv(self, T, k):
    """Implied volatility, NaN where a slice that it takes has a total
    variance that is not positive."""
    i, k = int(np.searchsorted(self.times, T)), np.r_[0.0, k]
    if self.times[i] == T:
      w = joined = variance(self, k, [i])[0]
    else:
      t0, t1 = self.times[i - 1 : i + 1]
      w = variance(self, k, [i - 1, i])[0]
      with np.errstate(invalid="ignore"):
        joined = self.join((T - t0) / (t1 - t0), k, w)
    w = np.where((w > 0).all(axis=0), joined, np.nan)
    return np.sqrt(w / T).ravel()[1:]


def drafts(f):
  """{stage: surface} of a fit (models.Model.fit): only the slices as fitted
  if it was refused after its repair, nothing if it has no slices."""
  if "fitted" not in f:
    return {}
  out = {"fit": Slices(f["times"], f["fitted"], f["family"], blend)}
  if not f["refused"]:
    done = f["times"], f["repaired"], f["family"]
    out.update(repair=Slices(*done, blend), linear=Slices(*done, linear))
    out["final"] = f["surface"]
  return out
