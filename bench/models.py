"""Thin adapters with one interface: fit(prepared) -> Fitted.

Every adapter receives only training targets of a Prepared snapshot and keeps
the native objective, constraints and diagnostics of its implementation. A
Fitted evaluates IV at any training expiry (native) and between them: natively
where the library interpolates in time, else by the benchmark interpolation of
normalized calls at fixed K/F with a strike-independent weight (labelled
`time_interp="bench"`). Failures raise or return Fitted(ok=False); the runner
never substitutes another surface.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import black

GUARANTEE = {
    "continuous certificate": "exact proof for all strikes and times through the last expiry",
    "analytic sufficient": "parameter restrictions sufficient for some conditions",
    "finite grid": "constraints imposed on a finite set of points",
    "none": "no arbitrage constraint",
}


@dataclass
class Fitted:
    model: str
    ok: bool
    pillars: np.ndarray                  # expiry times with a native smile
    iv_pillar: object = None             # (j, k) -> IV on pillar j
    iv_native: object = None             # (T, k) -> IV, native time interpolation, or None
    status: dict = field(default_factory=dict)

    def iv(self, T, k):
        k = np.asarray(k, float)
        p = self.pillars
        j = np.flatnonzero(np.isclose(p, T, rtol=0, atol=1e-12))
        if len(j):
            return self.iv_pillar(int(j[0]), k)
        if self.iv_native is not None:
            return self.iv_native(T, k)
        if not p[0] < T < p[-1]:
            return np.full(k.shape, np.nan)
        # Benchmark interpolation in normalized calls at fixed K/F, with the
        # strike-independent weight that makes ATM total variance linear in T
        # (Gatheral-Jacquier Section 5), the same rule volfit uses.
        i = int(np.searchsorted(p, T))
        u = (T-p[i-1])/(p[i]-p[i-1])
        th = [p[j]*float(self.iv_pillar(j, np.zeros(1))[0])**2 for j in (i-1, i)]
        atm = lambda th: black.call(0., th)
        a = u if not th[1] > th[0] else (atm(th[0]+u*(th[1]-th[0]))-atm(th[0]))/(atm(th[1])-atm(th[0]))
        lo = black.otm(k, p[i-1]*self.iv_pillar(i-1, k)**2)
        hi = black.otm(k, p[i]*self.iv_pillar(i, k)**2)
        return np.sqrt(black.implied_w(k, (1-a)*lo+a*hi)/T)


def _train(prep, min_per_expiry=5):
    t = prep.t[prep.train & np.isfinite(prep.t.mid_iv.to_numpy())]
    counts = t.groupby("e").size()
    return t[t.e.isin(counts[counts >= min_per_expiry].index)]


class Volfit:
    family, guarantee, time_interp = "volfit", "continuous certificate", "native"

    def __init__(self, name="volfit-G8", grid=None, term_sd=None, prior_sd=None, max_steps=6, refine=0):
        from volfit import G8
        self.name, self.grid = name, G8 if grid is None else tuple(grid)
        self.term_sd, self.prior_sd, self.max_steps = term_sd, prior_sd, max_steps
        self.refine = refine

    def fit(self, prep, start=None, prior_center=None, previous=None):
        from volfit import fit
        t = _train(prep, 1)
        rows = np.c_[t["T"], t.k, t.mid_iv, t.err]
        r = fit(rows, grid=self.grid, term_sd=self.term_sd, prior_sd=self.prior_sd,
                max_steps=self.max_steps, start=start, prior_center=prior_center,
                previous=previous)
        s = r.surface
        p = np.array(s.times)
        status = dict(steps=r.steps, repairs=r.repairs, surface=s)
        q = s
        if self.refine:
            q, status["refine_rejected"] = refine(s, self.refine)
        return Fitted(self.name, True, p, lambda j, k: s.iv(p[j], k),
                      lambda T, k: q.iv(T, k) if p[0] < T < p[-1] else np.full(np.shape(k), np.nan),
                      status)


def refine(surface, m):
    """Certified refinement in time (benchmark variant, labelled separately).

    Inserts m slices in each gap between fitted expiries, with ATM total
    variance a^2 linear in time and shape coefficients linear in time, and
    certifies the refined surface as a whole. The shape is then corrected,
    with the least weighted change of f on the knot range, so that the outward
    wing slopes in k move linearly between the fitted ones: with a = sqrt(a^2) concave in time, plain
    linear shapes bulge past tied neighbouring slopes and fail tail order. Normalized calls are then blended
    only across the short sub-gaps, which reduces the fat-tail bias of blending
    two distant expiries. If the refined surface is rejected, each gap is checked
    on its own (its slices and adjacent pairs), the gaps that fail keep the
    plain blend, and the result is certified again; the
    number of rejected gaps is returned."""
    from volfit import Surface
    from volfit.exact import Rejected
    from volfit.surface import basis
    t, P = np.array(surface.times), np.array(surface.parameters)
    g = surface.grid
    B = lambda z: basis(g).at(np.array([float(z)]))[0][0]
    # Outward wing slopes in z are linear in the shape coefficients; in k they
    # are a times those. Tail order needs them nondecreasing in time.
    G = np.array([B(g[0]-1)-B(g[0]), B(g[-1]+1)-B(g[-1])])
    # Slope correction that disturbs the smile least where it matters: minimum
    # change of f on the knot range, weighted towards the centre, subject to
    # the two slope targets (coefficients are template weights, not knot values).
    z = np.linspace(g[0], g[-1], 81)
    H = basis(g).at(z)[0]*np.sqrt(np.exp(-.5*(z/1.5)**2)+1e-3)[:, None]
    Mi = np.linalg.inv(H.T@H+1e-10*np.eye(H.shape[1]))
    K = Mi@G.T@np.linalg.inv(G@Mi@G.T)

    def inserted(i):
        u = np.arange(1, m+1)/(m+1)
        a = np.sqrt((1-u)*P[i, 0]**2+u*P[i+1, 0]**2)
        shape = (1-u)[:, None]*P[i, 1:]+u[:, None]*P[i+1, 1:]
        # Make the outward slopes in k linear in u, as the endpoints are ordered.
        target = ((1-u)[:, None]*P[i, 0]*(G@P[i, 1:])+u[:, None]*P[i+1, 0]*(G@P[i+1, 1:]))/a[:, None]
        shape += (target-shape@G.T)@K.T
        return t[i]+u*(t[i+1]-t[i]), np.c_[a, shape]

    def build(gaps):
        T, Q = [t[:1]], [P[:1]]
        for i in range(len(t)-1):
            if i in gaps:
                ti, qi = inserted(i)
                T.append(ti), Q.append(qi)
            T.append(t[i+1:i+2]), Q.append(P[i+1:i+2])
        return Surface(tuple(np.concatenate(T)), tuple(map(tuple, np.concatenate(Q))), surface.grid)

    gaps = set(range(len(t)-1))
    try:
        return build(gaps), 0
    except Rejected:
        pass
    ok = set()
    for i in sorted(gaps):         # local check: slices and pairs inside gap i only
        ti, qi = inserted(i)
        try:
            Surface((t[i], *ti, t[i+1]), tuple(map(tuple, np.r_[P[i:i+1], qi, P[i+1:i+2]])), surface.grid)
            ok.add(i)
        except Rejected:
            pass
    return build(ok), len(gaps)-len(ok)


def cvi_knots(n=20, lo=-6., hi=6.):
    """Knot rule of the pinned CVI tests and scripts: linspace with 0 inserted."""
    z = np.linspace(lo, hi, n)
    z[np.argmin(np.abs(z))] = 0.
    return z


class CVI:
    family, guarantee, time_interp = "CVI", "finite grid", "bench"

    def __init__(self, name="CVI", knots=None, lambda_reg=.05, max_iter=5, fixed_k=False):
        self.name = name
        self.knots = cvi_knots() if knots is None else np.asarray(knots, float)
        self.lambda_reg, self.max_iter, self.fixed_k = lambda_reg, max_iter, fixed_k

    def slices(self, prep):
        from cvi.types import MarketSlice
        t = _train(prep)
        out = []
        for e, g in t.groupby("e"):
            T, F, sig = prep.T[e], prep.F[e], prep.sigma_star[e]
            k = g.k.to_numpy()
            vb, va = g.iv_bid.to_numpy()**2, g.iv_ask.to_numpy()**2
            hb, ha = np.isfinite(vb), np.isfinite(va)
            vega = lambda v: F*black.vega(k, T*np.where(np.isfinite(v), v, g.mid_iv**2), T)
            # The fixed-k variant gives every slice the same forward. CVI uses F
            # only in its calendar mapping, so this removes the strike shift.
            out.append(MarketSlice(T=T, F=1. if self.fixed_k else F, sigma_star=sig,
                                   z=k/(sig*np.sqrt(T)), k=k, v_mid=g.mid_iv.to_numpy()**2,
                                   v_bid=np.where(hb, vb, np.nan), v_ask=np.where(ha, va, np.nan),
                                   vega_bid=vega(vb), vega_ask=vega(va), has_bid=hb, has_ask=ha))
        return out

    def fit(self, prep):
        from cvi.basis import CVIBasis
        from cvi.solver import CVISolver
        from cvi.types import CVIConfig
        sl = self.slices(prep)
        cfg = CVIConfig(knots=self.knots, lambda_reg=self.lambda_reg, max_iter=self.max_iter)
        r = CVISolver().calibrate(sl, cfg)
        status = dict(solver_status=r.solver_status, converged=r.converged,
                      iterations=r.iterations, objective=r.objective_value,
                      butterfly_violations=int(sum(r.butterfly_violations.values())))
        if not r.weights or len(r.weights) != len(sl):
            return Fitted(self.name, False, np.array([]), status=status)
        basis = CVIBasis(self.knots)
        p = np.array([s.T for s in sl])
        sig = np.array([s.sigma_star for s in sl])

        def iv(j, k):
            z = np.asarray(k)/(sig[j]*np.sqrt(p[j]))
            v = basis.eval(z, r.weights[sl[j].T], deriv=0)
            return np.sqrt(np.where(v > 0, v, np.nan))
        return Fitted(self.name, True, p, iv, None, status)


def _observations(prep, weighted=True):
    from fast_vollib.surface import SurfaceObservations
    t = _train(prep)
    T, k, iv = t["T"].to_numpy(), t.k.to_numpy(), t.mid_iv.to_numpy()
    # Same scaling as volfit: residual in total variance over 2 T sigma dsigma.
    wt = 1/(2*T*iv*t.err.to_numpy())**2
    return SurfaceObservations(k=k, T=T, iv=iv, weight=wt/wt.mean() if weighted else None)


class _FVL:
    time_interp = "native"

    def fit(self, prep):
        from fast_vollib.surface import SurfacePoints
        obs = _observations(prep)
        s = self.calibrator().fit(obs)
        p = np.unique(np.asarray(obs.T))
        # SVI/SSVI key pillars by T rounded to 9 decimals and only evaluate a
        # lone pillar at its stored key, so evaluate pillars at those keys.
        keys = np.asarray(getattr(s, "maturities", p), float)
        keys = keys if len(keys) == len(p) else p

        def native(T, k):
            k = np.atleast_1d(np.asarray(k, float))
            pred = s.evaluate(SurfacePoints(k=k, T=np.full(k.shape, T)))
            return np.where(pred.valid, pred.iv, np.nan)
        return Fitted(self.name, True, p, lambda j, k: native(keys[j], k), native,
                      self.diagnostics(s))


class SVI(_FVL):
    family, guarantee = "SVI", "none"

    def __init__(self, name="SVI", butterfly_penalty=0., n_starts=3):
        self.name, self.kw = name, dict(butterfly_penalty=butterfly_penalty, n_starts=n_starts)
        if butterfly_penalty > 0:
            self.guarantee = "finite grid"

    def calibrator(self):
        from fast_vollib.surface.fitting import SVICalibrator
        return SVICalibrator(**self.kw)

    def diagnostics(self, s):
        d = [x.to_dict() for x in s.diagnostics]
        return dict(cost=float(sum(x["cost"] for x in d)),
                    status=[int(x["status"]) for x in d],
                    min_g=float(min(x["min_durrleman_g"] for x in d)), starts=self.kw["n_starts"],
                    butterfly_penalty=self.kw["butterfly_penalty"])


class SSVI(_FVL):
    family, guarantee = "SSVI", "analytic sufficient"

    def __init__(self, name="SSVI", phi_family="power_law", enforce_no_butterfly=True, n_starts=3):
        self.name, self.kw = name, dict(phi_family=phi_family, n_starts=n_starts,
                                        enforce_no_butterfly=enforce_no_butterfly)

    def calibrator(self):
        from fast_vollib.surface.fitting import SSVICalibrator
        return SSVICalibrator(**self.kw)

    def diagnostics(self, s):
        d = dict(s.diagnostics)
        out = dict(cost=float(d.get("cost", np.nan)), status=int(d.get("status", -99)),
                   min_g=float(d.get("min_durrleman_g", np.nan)), phi=self.kw["phi_family"])
        try:
            out["sufficient"] = [bool(np.all(np.asarray(list(s.sufficient_butterfly_condition(T)
                                                             .values()))))
                                 for T in s.maturities]
        except Exception as exc:          # diagnostics only
            out["sufficient"] = repr(exc)
        return out


class Spline(_FVL):
    family, guarantee = "spline", "none"

    def __init__(self, name="Spline", **kw):
        self.name, self.kw = name, kw

    def calibrator(self):
        from fast_vollib.surface.fitting import SplineSurfaceCalibrator
        return SplineSurfaceCalibrator(**self.kw)

    def diagnostics(self, s):
        return dict(n_basis=(int(s.n_basis_k), int(s.n_basis_t)),
                    smoothing=(self.kw.get("smoothing_k", 1e-6), self.kw.get("smoothing_t", 1e-6)))


def default_models():
    from volfit import G5, G8
    G7 = (-3., -2., -1., 0., 1., 2., 3.)
    return [Volfit("volfit-G8", G8), Volfit("volfit-G8-smooth", G8, term_sd=.15),
            Volfit("volfit-G7", G7), Volfit("volfit-G7-smooth", G7, term_sd=.15),
            Volfit("volfit-G5", G5), CVI(), SVI(), SSVI(), Spline()]


def refined_models():
    """Volfit with certified time refinement (separately labelled variant)."""
    return [Volfit("volfit-G8-r4", refine=4), Volfit("volfit-G8-smooth-r4", term_sd=.15, refine=4)]


def wide_models():
    """Wider knot range (diagnostic for far equity put wings)."""
    return [Volfit("volfit-W10", WIDE), Volfit("volfit-W10-smooth-r4", WIDE, term_sd=.15, refine=4)]


WIDE = (-6., -3.5, -2.25, -1.25, -.5, 0., .5, 1.25, 2.25, 3.5)


def tuning_models():
    """Equal budget: four configurations per family (defaults first)."""
    from volfit import G8
    loose = [.15]+[1.]*(len(G8)-1)
    return [Volfit("volfit-G8", G8), Volfit("volfit-G8-smooth", G8, term_sd=.15),
            Volfit("volfit-W10", WIDE), Volfit("volfit-G8-loose", G8, prior_sd=loose),
            CVI(), CVI("CVI-l0.01", lambda_reg=.01), CVI("CVI-l0.2", lambda_reg=.2),
            CVI("CVI-n12", knots=cvi_knots(12)),
            SVI(), SVI("SVI-pen1", butterfly_penalty=1.), SVI("SVI-s6", n_starts=6),
            SVI("SVI-pen1-s6", butterfly_penalty=1., n_starts=6),
            SSVI(), SSVI("SSVI-free", enforce_no_butterfly=False),
            SSVI("SSVI-heston", phi_family="heston_like"),
            SSVI("SSVI-s6", n_starts=6),
            Spline(), Spline("Spline-s1e-3", smoothing_k=1e-3, smoothing_t=1e-3),
            Spline("Spline-s1e-1", smoothing_k=1e-1, smoothing_t=1e-1),
            Spline("Spline-k10", n_interior_knots_k=10)]


def build_models(spec="default"):
    """default, fast (no SVI), tuning, or a comma list of names from tuning/default."""
    if spec == "default":
        return default_models()
    if spec == "fast":
        return [m for m in default_models() if m.family != "SVI"]
    if spec == "tuning":
        return tuning_models()
    if spec == "refined":
        return refined_models()
    if spec == "wide":
        return wide_models()
    pool = {m.name: m for m in default_models()+tuning_models()+refined_models()+wide_models()}
    return [pool[n] for n in spec.split(",")]
