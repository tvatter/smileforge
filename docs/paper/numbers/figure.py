"""The figure of Section 5: b = V(0) V'(0) against V(0) on the day of Figure 1.

  python -B docs/paper/numbers/figure.py [OUT]

It needs the evaluation code (experiments.paper_figure, which draws the skews of
Figure 1) and the quotes. OUT defaults to docs/figures/paper-skew.pdf. Left: -b
against V(0) for every expiry of the full chain, and between the four expiries
that are kept the chord that averages of V along rays follow, and the curve that
is a chord in V(0)^2, for averages of V^2 at equal strike as in the usual rule.
Right: the hidden expiry in the middle of the last gap, as in paper_figure, with
the middle of the bid-ask spread subtracted.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np

from experiments.paper_figure import (
  BASE,
  DESIGN,
  FIT,
  QUOTE,
  RULE,
  TEXT,
  TRUTH,
  average,
  between,
  black,
  chain,
  chords,
  fit,
  level_between,
  money,
  strike,
  style,
)

FIGURES = Path(__file__).resolve().parents[2] / "figures"
matplotlib.rcParams["pdf.fonttype"] = 42  # no Type 3 fonts
out = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGURES / "paper-skew.pdf"
market, prep, t, e, tau = chain()
kept, held = between(prep.T[e])[DESIGN]
every, few = fit(t, e, tau), fit(t, e[kept], tau[kept])
style()
fig, (a, b) = plt.subplots(
  1, 2, figsize=(6.2, 2.4), gridspec_kw=dict(wspace=0.28)
)
for ax in (a, b):
  ax.spines[["top", "right"]].set_visible(False)
  ax.tick_params(length=2.5, pad=2)
usual = dict(color=TRUTH, lw=1.2, ls=(0, (4, 1.5)))
rays = dict(color=FIT, lw=1.2)
ends = np.array([money(q) for q in few])
for (a0, m0), (a1, m1) in itertools.pairwise(ends):
  x = np.linspace(a0, a1, 200)
  y = chords(x, a0, a1, a0 * m0, a1 * m1)
  a.plot(x, -x * y[BASE], **usual, zorder=2)
  a.plot(x, -x * y[RULE], **rays, zorder=2)
inside = slice(kept[0], kept[-1] + 1)
all_ = np.array([money(q) for q in every])[inside]
a.plot(all_[:, 0], -all_.prod(axis=1), ".", color=QUOTE, ms=3.5, zorder=3)
a.plot(ends[:, 0], -ends.prod(axis=1), "o", color=TEXT, ms=3.5, zorder=4)
a.set_xlabel("$V(0)$")
a.set_ylabel("$-V(0)V'(0)$")
a.set_title("One day, all expiries", fontsize=8.5, color=TEXT, pad=4)
lo, hi = kept[-2:]
held = held[(held > lo) & (held < hi)]
middle = np.sqrt(tau[lo] * tau[hi])
j = held[np.argmin(np.abs(np.log(tau[held] / middle)))]
q = t[t.e == e[j]].sort_values("k")
times, T = tau[[lo, hi]], prep.T[e[j]]
q = q[q.k > -4 * few[-2].atm]
levels = level_between(few[-2].atm ** 2, few[-1].atm ** 2, times, tau[j])
u = (tau[j] - times[0]) / (times[1] - times[0])
k = q.k.to_numpy()
mid = (q.iv_bid + q.iv_ask).to_numpy() / 2
b.vlines(
  k,
  100 * (q.iv_bid - mid),
  100 * (q.iv_ask - mid),
  color=QUOTE,
  lw=0.7,
  zorder=1,
  label="bid-ask",
)
away = {}
for name, rule, level, look in (
  ("usual rule", strike, 0, usual),
  ("$V$ along rays", average, 1, rays),
):
  w = black.implied_w(k, rule(few[-2], few[-1], u, levels[level], k))
  y = away[name] = 100 * (np.sqrt(w / T) - mid)
  b.plot(k, y, **look, label=name, zorder=2)
b.set_xlabel("$k$")
b.set_ylabel("volatility minus mid (points)")
b.set_title(
  f"A hidden expiry, {365 * T:.0f} days away", fontsize=8.5, color=TEXT, pad=4
)
a.plot([], [], "o", color=TEXT, ms=3.5, label="kept expiry")
a.plot([], [], ".", color=QUOTE, ms=3.5, label="hidden expiry")
a.plot([], [], **usual, label="usual rule")
a.plot([], [], **rays, label="$V$ along rays")
a.legend(frameon=False, fontsize=7, loc="upper left", handlelength=2.2)
b.legend(frameon=False, fontsize=7, loc="upper left", handlelength=2.2)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
print(market.snapshot, np.round(365 * prep.T[e[kept]]), out)
# typed in the text
for name, y in away.items():
  print(
    f"{name}: {np.interp(0, k, y):+.2f} points from the mid at the money, "
    f"{y.min():+.2f} to {y.max():+.2f} at all strikes"
  )
print(f"hidden expiry: {365 * T:.0f} days")
