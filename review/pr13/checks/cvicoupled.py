"""Diagnostic only: CVI's program plus LSCW's random-walk coupling of consecutive shapes (a convex quadratic term)."""

import numpy as np
import scipy.sparse as sp

import smileforge.cvi as c

Base = c._Program


class Coupled(Base):
  tau = 0.35
  times = None

  def __init__(self, family, a, e, z, quotes, strikes, smoothing):
    super().__init__(family, a, e, z, quotes, strikes, smoothing)
    n, p = len(a), family.size
    if n < 2:
      return
    kn = np.array(family.knots)
    V = family.at(kn)[0]
    S = (
      np.diff(V, axis=0) / np.diff(kn)[:, None]
    )  # secant slopes, LSCW's shape coordinates
    _mid, bid, ask = quotes
    N = np.bincount(e[np.isfinite(ask - bid)], minlength=n)
    dT = np.diff(Coupled.times)
    w = (
      1 / (Coupled.tau**2 * dT) / (N[:-1] + N[1:])
    )  # 0.5*|d|^2/Lambda / (2N): LSCW's objective is 2N times CVI's
    G = S.T @ S
    M = sp.lil_array((len(self.q),) * 2)
    M = np.zeros((n * p, n * p))
    for i in range(n - 1):
      I, J = slice(i * p, (i + 1) * p), slice((i + 1) * p, (i + 2) * p)
      M[I, I] += w[i] * G
      M[J, J] += w[i] * G
      M[I, J] -= w[i] * G
      M[J, I] -= w[i] * G
    # objective term 0.5 x'Mx on the weights
    s = self.scale[: n * p]
    x0 = self.x0[: n * p]
    self.q = self.q.copy()
    self.q[: n * p] += s * (M @ x0)
    self.constant += 0.5 * x0 @ M @ x0
    X = sp.csc_array(np.triu(M * s[:, None] * s[None, :]))
    X.resize((len(self.q), len(self.q)))
    self.P = sp.csc_array(self.P + X)
    for i in range(n):
      self.hessian[i] += M[i * p : (i + 1) * p, i * p : (i + 1) * p]


def fit_cvi_coupled(C, **o):
  Coupled.times = np.unique(np.asarray(C, float)[:, 0])
  c._Program = Coupled
  try:
    return c.fit_cvi(C, **o)
  finally:
    c._Program = Base
