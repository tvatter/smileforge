"""Multi-expiry synthetic markets with known, arbitrage-free truth.

Truth families (all static-arbitrage free):
- flat: SSVI with flat 50% ATM vol (calendar constraints nearly bind).
- smooth: SSVI with power-law phi (eta = 1, gamma = 1/2, rho = -0.35), which
  meets the Gatheral-Jacquier sufficient conditions.
- skew: SSVI with rho = -0.7, eta = 1.1, an index-like steep put skew.
- event: lognormal diffusion (b = 0.45) with a jump J in {0.9, 1.1} at
  tau = 20 days, E[J] = 1. Total variance is not convex in k after the event,
  so SVI/SSVI cannot represent it.

Quotes. For each expiry, strikes on a normalized grid; bid and ask are prices
at mid IV -/+ a half-spread delta(z) = 0.004 (1 + 0.25 z^2), the mid IV is the
truth plus N(0, (0.3 delta)^2) noise, rounded outward to a 1e-6 tick. Modes:
base, sparse (|z| > 1.5 dropped on every third expiry), outliers (three
quotes per expiry shifted by 10 delta), no_call_wing (z > 0.5 dropped on
every other expiry). Premiums are in forward units with a quoted future,
like Deribit, so forwards are exact and prep does not estimate them.
"""
import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import black
from .prep import YEAR

TAU = 20/365


def ssvi_w(T, k, sigma=(.5, -.05), rho=-.35, eta=1., gamma=.5):
    theta = T*(sigma[0]+sigma[1]*np.sqrt(T))**2
    phi = eta/(theta**gamma*(1+theta)**(1-gamma))
    return theta/2*(1+rho*phi*k+np.sqrt((phi*k+rho)**2+1-rho**2))


def mixture_call(T, k, b=.45, jumps=(.9, 1.1)):
    v = b*np.sqrt(T)
    out = 0.
    for j in jumps:
        # E[(j Y - x)^+] for lognormal Y with mean 1: j * Black call at forward j.
        kk = k-np.log(j)
        d1 = -kk/v+v/2
        out = out+j*(ndtr(d1)-np.exp(kk)*ndtr(d1-v))
    return out/len(jumps)


class Truth:
    def __init__(self, kind, b=.45):
        self.kind, self.b = kind, b

    def iv(self, T, k):
        k = np.asarray(k, float)
        if self.kind == "smooth":
            return np.sqrt(ssvi_w(T, k)/T)
        if self.kind == "flat":
            return np.sqrt(ssvi_w(T, k, sigma=(.5, 0.))/T)
        if self.kind == "skew":
            return np.sqrt(ssvi_w(T, k, sigma=(.22, .02), rho=-.7, eta=1.1)/T)
        if self.kind == "event":
            if T <= TAU:
                return np.full(k.shape, self.b)
            c = mixture_call(T, k, b=self.b)
            o = c-np.maximum(-np.expm1(k), 0)
            return np.sqrt(black.implied_w(k, o)/T)
        raise ValueError(self.kind)


def market(kind="smooth", mode="base", seed=0, n=12, strikes=36, when="2025-01-01T12:00Z",
           times=None, mu=0., noise=.3, b=.45):
    """A frozen-schema snapshot and its Truth. Forwards are exp(mu T); the
    normalized smiles (IV against k = log(K/F)) do not depend on mu."""
    rng = np.random.default_rng(seed)
    truth = Truth(kind, b)
    t0 = pd.Timestamp(when)
    times = np.geomspace(7/365, 1.5, n) if times is None else np.asarray(times)
    rows = []
    for j, T in enumerate(times):
        atm = float(truth.iv(T, np.array([0.]))[0])
        z = np.linspace(-4., 3., strikes)
        keep = np.ones(len(z), bool)
        if mode == "sparse" and j % 3 == 1:
            keep = np.abs(z) <= 1.5
        if mode == "no_call_wing" and j % 2 == 1:
            keep = z <= .5
        z = z[keep]
        k = z*atm*np.sqrt(T)
        delta = .004*(1+.25*z*z)
        iv = truth.iv(T, k)+noise*delta*rng.normal(size=len(k))
        F = float(np.exp(mu*T))
        if mode == "outliers":
            ids = rng.choice(len(k), 3, replace=False)
            iv[ids] += 10*delta[ids]*rng.choice([-1., 1.], 3)
        lo = black.otm(k, T*np.maximum(iv-delta, 1e-3)**2)
        hi = black.otm(k, T*(iv+delta)**2)
        tick = 1e-6
        bid, ask = np.floor(lo/tick)*tick, np.ceil(hi/tick)*tick
        expiry = t0+pd.Timedelta(seconds=T*YEAR)
        for kk, b, a in zip(k, bid, ask):
            side = "P" if kk < 0 else "C"
            rows.append(dict(source="synthetic", underlying=f"{kind}-{mode}", snapshot_utc=t0,
                             quote_utc=t0, expiry_utc=expiry, settlement="sim",
                             instrument=f"S{j}{side}{kk:.6f}", option_type=side,
                             strike=F*float(np.exp(kk)), bid=b if b > 0 else np.nan, ask=a,
                             bid_size=np.nan, ask_size=np.nan, mark=np.nan, venue_iv=np.nan,
                             premium_unit="N", spot=F, future=F, tick_small=tick,
                             tick_large=tick, tick_switch=1., volume=np.nan,
                             open_interest=np.nan))
    return pd.DataFrame(rows), truth
