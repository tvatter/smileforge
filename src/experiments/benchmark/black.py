"""Normalized Black pricing, independent of volfit.

Prices are in units of discounted forward: c = C/(D F), x = K/F, k = log x.
The out-of-the-money price uses put-call symmetry p(k) = e^k c(-k) and is
computed in log space so wings keep their relative precision.
"""
import numpy as np
from scipy.special import log_ndtr, ndtr

SQRT2PI = np.sqrt(2*np.pi)


def log_otm(k, w):
    """log of the normalized OTM price: put for k < 0, call for k >= 0."""
    k, w = np.broadcast_arrays(np.asarray(k, float), np.asarray(w, float))
    x, v = np.abs(k), np.sqrt(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = log_ndtr(-x/v+v/2)
        b = x+log_ndtr(-x/v-v/2)
        out = np.minimum(k, 0)+a+np.log(-np.expm1(b-a))
    return np.where(w > 0, out, -np.inf)


def otm(k, w):
    return np.exp(log_otm(k, w))


def call(k, w):
    """Normalized call; equals intrinsic plus the OTM-side time value."""
    k = np.asarray(k, float)
    return np.maximum(-np.expm1(k), 0)+otm(k, w)


def put(k, w):
    k = np.asarray(k, float)
    return np.maximum(np.expm1(k), 0)+otm(k, w)


def vega(k, w, T):
    """d(normalized price)/d(sigma), identical for calls and puts."""
    v = np.sqrt(w)
    d1 = -np.asarray(k)/v+v/2
    return np.sqrt(T)*np.exp(-d1*d1/2)/SQRT2PI


def implied_w(k, price, iterations=200):
    """Total variance of an OTM normalized price by bisection in log w.

    Returns NaN where the price is not strictly inside the arbitrage bounds
    (0, e^min(k,0))."""
    k, price = np.broadcast_arrays(np.asarray(k, float), np.asarray(price, float))
    upper = np.exp(np.minimum(k, 0))
    ok = np.isfinite(price) & (price > 0) & (price < upper)
    target = np.log(np.where(ok, price, 1.))
    lo = np.full(k.shape, np.log(1e-12))
    hi = np.full(k.shape, np.log(50.))
    for _ in range(iterations):
        mid = .5*(lo+hi)
        under = log_otm(k, np.exp(mid)) < target
        lo, hi = np.where(under, mid, lo), np.where(under, hi, mid)
        if np.all(hi-lo < 1e-15):
            break
    w = np.exp(.5*(lo+hi))
    # Reject prices that hit the search bounds (unrepresentable).
    ok &= (lo > np.log(1e-12)+1e-9) & (hi < np.log(50.)-1e-9)
    return np.where(ok, w, np.nan)


def implied_vol(k, price, T):
    return np.sqrt(implied_w(k, price)/T)
