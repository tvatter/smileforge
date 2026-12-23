"""Calendar-convention check for CVI's repository implementation.

The pinned CVI builds its calendar constraint (qp_builder.py:338-363) by
mapping k_{i+1} = k_i + log(F_i/F_{i+1}) and clipping the next normalized
coordinate to the knot interval: before clipping, that compares the two
expiries at the same absolute strike K. Static arbitrage requires order at
fixed k = log(K/F_T) (fixed K/F_T) under proportional carry.

Two markets share the same normalized smiles (IV against k) and quotes: a
flat-forward control (F = 1) and a sloped-forward case (F = exp(mu T)).
The benchmark's CVI (models.CVI, which gives every slice F = 1: calendar
order at fixed K/F) and FixedStrike, the same CVI with the repository's
convention alone (each slice keeps its forward, which CVI uses only in
this mapping), are fitted to both and scored at common k, with
smileforge.
"""

import dataclasses

import numpy as np
import pandas as pd

from .audit import audit
from .models import CVI, Smileforge, _train, plain
from .prep import build_market, prepare
from .synthetic import market

WEEKLY = np.arange(4, 12) * 7 / 365  # after the synthetic event date (20 days)


class FixedStrike(CVI):
  """models.CVI with the repository's calendar convention: each slice
  keeps its forward, so the solver orders the expiries at a fixed
  strike."""

  def slices(self, prep, knots):
    es = sorted(_train(prep).e.unique())  # the order of CVI's groupby
    out = super().slices(prep, knots)
    return [dataclasses.replace(s, F=prep.F[e]) for s, e in zip(out, es)]


def pillar_gaps(fitted, prep, nk=801):
  """Worst fixed-k total-variance crossing between adjacent pillars."""
  p = fitted.pillars
  kmax = 4 * np.nanmax(prep.sigma_star * np.sqrt(prep.T))
  k = np.linspace(-kmax, kmax, nk)
  w = np.array([T * fitted.iv(T, k) ** 2 for T in p])
  gap = np.diff(w, axis=0)
  return int((gap < -1e-12).sum()), float(max(0.0, -gap.min()))


def run(seeds=range(10), mu=0.3, kind="event", b=0.15):
  rows = []
  for seed in seeds:
    for case, m in (("flat F", 0.0), ("sloped F", mu)):
      df, truth = market(kind, seed=seed, times=WEEKLY, mu=m, strikes=31, b=b)
      mk = build_market(df, truth=truth)
      prep = prepare(mk, np.ones(len(mk.groups), bool))
      for model in (FixedStrike("CVI (fixed strike)"), CVI(), Smileforge()):
        try:
          f = model.fit(prep)
          if not f.ok:
            raise RuntimeError(str(f.status))
        except Exception as exc:  # a failed fit is recorded, never replaced
          rows.append(
            dict(
              seed=seed,
              case=case,
              model=model.name,
              failed=1,
              status=f"{type(exc).__name__}: {exc}"[:80],
            )
          )
          continue
        t = prep.t
        err = np.concatenate(
          [
            f.iv(prep.T[e], g.k.to_numpy())
            - truth.iv(prep.T[e], g.k.to_numpy())
            for e, g in t.groupby("e")
          ]
        )
        n_cross, worst = pillar_gaps(f, prep)
        a = audit(f, prep.sigma_star)
        rows.append(
          dict(
            seed=seed,
            case=case,
            model=model.name,
            failed=0,
            rmse_bp=1e4 * np.sqrt(np.nanmean(err**2)),
            pillar_crossings=n_cross,
            worst_crossing=worst,
            audit_calendar=a["calendar"]["count"],
            audit_calendar_worst=a["calendar"]["worst"],
            status=str(plain(f.status))[:80],
          )
        )
  return pd.DataFrame(rows)
