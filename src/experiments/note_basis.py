"""Figure of the method note: the basis functions of an illustrative grid.

    uv run python -m experiments.note_basis [OUT]

OUT defaults to docs/figures/note-basis.pdf. The grid has h = 0.5 and
doubles outward to +/-4. Each curve is the shape for one shape parameter
set to 1, f(z) - 1 = phi_r(z), continued along its tangent lines beyond
the edge knots; dots mark its values at the knots.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

from smileforge import parameter_names
from smileforge.surface import basis

from . import REPO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .note_figure import AXIS, FIT, TEXT, TRUTH

GRID = (-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0)


def draw(out):
  plt.rcParams.update(
    {
      # Computer Modern, as in the note (cmr10 ships with matplotlib).
      "font.family": "serif",
      "font.serif": ["cmr10"],
      "mathtext.fontset": "cm",
      "axes.formatter.use_mathtext": True,
      "font.size": 8,
      "axes.edgecolor": AXIS,
      "axes.linewidth": 0.6,
      "axes.labelcolor": TEXT,
      "xtick.color": AXIS,
      "ytick.color": AXIS,
      "xtick.major.width": 0.6,
      "ytick.major.width": 0.6,
    }
  )
  z = np.linspace(-6, 6, 1201)
  phi = basis(GRID).at(z)[0]
  at = basis(GRID).at(np.array(GRID))[0]  # basis-function values at the knots
  names = parameter_names(GRID)[1:]
  knots = np.array(GRID)

  def polyline(j):
    # The straight line through the knot values, continued beyond the end
    # knots with the slope of the outermost cells.
    v = np.interp(z, knots, at[:, j])
    lo, hi = z < knots[0], z > knots[-1]
    v[lo] += (z[lo] - knots[0]) * (at[1, j] - at[0, j]) / (knots[1] - knots[0])
    v[hi] += (
      (z[hi] - knots[-1]) * (at[-1, j] - at[-2, j]) / (knots[-1] - knots[-2])
    )
    return v

  fig, ax = plt.subplots(
    1, 2, figsize=(3.4, 1.75), gridspec_kw=dict(wspace=0.32)
  )
  for a in ax:
    for knot in GRID:
      a.axvline(knot, color="#dddddd", lw=0.5, zorder=0)
    a.axhline(0, color="#cccccc", lw=0.5, zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(length=2.5, pad=2)
    a.set_xlim(z[0], z[-1])
    a.set_xticks([-4, -2, 0, 2, 4])
    a.set_xlabel("$z=k/a$")
  ax[0].set_ylabel("$\\varphi_r(z)$")
  for name, color, tex in (("skew", FIT, "s"), ("curv", TRUTH, "c")):
    j = names.index(name)
    ax[0].plot(z, phi[:, j], color=color, lw=1.0, label=f"$\\varphi_{{{tex}}}$")
    ax[0].plot(z, polyline(j), color=color, lw=0.6, ls=(0, (2.5, 1.5)))
    ax[0].plot(GRID, at[:, j], "o", color=color, ms=2.2)
  ax[0].set_title("at the money", fontsize=8, color=TEXT, pad=3)
  ax[0].legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.5)
  wings = [n for n in names if n not in ("skew", "curv")]
  depth = max(int(n[-1]) for n in wings)
  ramp = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, depth))
  for name in wings:
    j, r = names.index(name), int(name[-1])
    ax[1].plot(z, phi[:, j], color=ramp[r - 1], lw=1.0)
    ax[1].plot(z, polyline(j), color=ramp[r - 1], lw=0.6, ls=(0, (2.5, 1.5)))
    ax[1].plot(GRID, at[:, j], "o", color=ramp[r - 1], ms=2.2)
  for r in range(1, depth + 1):
    ax[1].plot([], [], color=ramp[r - 1], lw=1.0, label=f"$r={r}$")
  ax[1].set_title(
    "wings, $\\varphi^-_r$ and $\\varphi^+_r$",
    fontsize=8,
    color=TEXT,
    pad=3,
  )
  ax[1].legend(frameon=False, fontsize=7, loc="upper center", handlelength=1.5)
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, bbox_inches="tight", pad_inches=0.02)


def main(argv=None):
  argv = sys.argv[1:] if argv is None else argv
  out = Path(argv[0]) if argv else REPO / "docs/figures/note-basis.pdf"
  draw(out)
  print(out)


if __name__ == "__main__":
  main()
