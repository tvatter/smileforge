"""Two smiles from genuine laws, and the smile halfway between them. First date: up 2% with probability 94%, down
31% otherwise. Second date: up 12% with probability 40%, down 8% otherwise. Diffusion 2% before the first expiry
and 2.5% before the second."""

import sys
import warnings

import matplotlib
import numpy as np
from events import gap, otm, smile

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
p, a, q, c = 0.94, 1.02, 0.4, 1.12
b, d = (1 - p * a) / (1 - p), (1 - q * c) / (1 - q)
one = (a, b), (p, 1 - p)
two = (
  (a * c, a * d, b * c, b * d),
  (p * q, p * (1 - q), (1 - p) * q, (1 - p) * (1 - q)),
)
k = np.linspace(-0.6, 0.3, 9001) + 1e-9
x, y = smile(k, 0.02, *one), smile(k, 0.025, *two)
ok = np.isfinite(x[2] + y[2] + x[1] + y[1]) & (otm(k, x[0]) > 1e-12)
ok &= y[0] > x[0]
i = np.argmin(abs(k))
l = r = i
while l > 0 and ok[l - 1]:
  l -= 1
while r < len(k) - 1 and ok[r + 1]:
  r += 1
k, x, y = k[l : r + 1], [z[l : r + 1] for z in x], [z[l : r + 1] for z in y]
print("jumps", np.round(one[0], 3), np.round((c, d), 3), "strikes", k[[0, -1]])
print("ratio %.2f, min g %.4f at u=%.2f k=%.3f" % gap(k, x, y))
(w0, p0, g0), (w1, p1, g1) = x, y
u = 0.5
w = (1 - u) * w0 + u * w1
h0, h1 = 1 - k * p0 / (2 * w0), 1 - k * p1 / (2 * w1)
B = (w1 - w0) / w * (h1**2 - h0**2) + (p1 - p0) ** 2 / 16
B += (p0 * w1 - p1 * w0) ** 2 / (4 * w0 * w1 * w) * (1 - k**2 / w)
g = (1 - u) * g0 + u * g1 + u * (1 - u) * B
neg = g < 0
print(
  "halfway: min g %.4f, negative on k in [%.3f, %.3f]"
  % (g.min(), k[neg].min(), k[neg].max()),
  "strikes / forward",
  np.round(np.exp([k[neg].min(), k[neg].max()]), 3),
)


def density(w, g):
  d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
  return g * np.exp(-(d2**2) / 2) / np.sqrt(2 * np.pi * w)


f = density(w, g)
print("negative mass %.5f" % -np.trapezoid(np.minimum(f, 0), k))
plt.rcParams.update(
  {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#999",
    "axes.labelcolor": "#333",
    "xtick.color": "#555",
    "ytick.color": "#555",
  }
)
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.1))
m = (k > -0.48) & (k < 0.14)
for v, col, lab in (
  (w0, BLUE, "first expiry"),
  (w1, GREEN, "second expiry"),
  (w, ORANGE, "halfway, linear in time"),
):
  ax[0].plot(k[m], 100 * np.sqrt(v[m]), color=col, lw=2, label=lab)
ax[0].set_title("total volatility, %", fontsize=9, color="#333", loc="left")
z = (k > -0.44) & (k < -0.24)
for v, col in (
  (density(w0, g0), BLUE),
  (density(w1, g1), GREEN),
  (f, ORANGE),
):
  ax[1].plot(k[z], v[z], color=col, lw=2)
ax[1].fill_between(k[z], np.minimum(f[z], 0), 0, color=ORANGE, alpha=0.35, lw=0)
ax[1].axhline(0, color="#999", lw=0.8)
ax[1].set_title(
  "density of log(K/F), left tail", fontsize=9, color="#333", loc="left"
)
ax[1].set_xticks([-0.42, -0.38, -0.34, -0.3, -0.26])
for s in ax:
  s.set_xlabel("log-forward strike k")
  s.grid(axis="y", color="#e6e6e6", lw=0.6)
  s.set_axisbelow(True)
fig.legend(
  *ax[0].get_legend_handles_labels(),
  loc="lower center",
  ncol=3,
  frameon=False,
  fontsize=8.5,
)
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = sys.argv[1] if len(sys.argv) > 1 else "."
fig.savefig(f"{out}/events.pdf")
fig.savefig(f"{out}/events.png", dpi=170)
