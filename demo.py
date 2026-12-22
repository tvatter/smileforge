"""Small synthetic market. Run from the extracted folder with python demo.py."""
import numpy as np
from volfit import fit, Surface, G8, controls


def synthetic(kind="smooth", n=12, seed=17):
    """For testing only. Truth has strictly ordered tails. Noise in IV units."""
    rnd = np.random.default_rng(seed)
    times = np.geomspace(7/365, 1., n)
    atf = .47-.04*np.sqrt(times)
    beta = np.tile([-.16,.28,.29,.052,.38,.18,.46], (n,1))
    if kind=="event":
        # Common scale everywhere, a genuinely nonconvex variance smile.
        beta[:] = [-.055,-.65,-.115,-.145,.13,.12,.35]
    truth = Surface(times,np.c_[atf*np.sqrt(times),beta])
    train, test = [], []
    for j,t in enumerate(times):
        a = truth.parameters[j][0]
        z = np.linspace(-4.,3.,61)
        keep = np.ones(len(z),bool)
        if kind=="sparse":
            keep = ((z>=-1.6)&(z<=1.5)) if j%3 else keep
        k = a*z[keep]
        error = .0012*(1+.40*z[keep]**2)
        iv = truth.iv(t,k)+error*rnd.normal(size=len(k))
        if kind=="outliers":
            ids = rnd.choice(len(k),3,replace=False)
            iv[ids] += error[ids]*rnd.choice([12.,-12.],3)
        train.extend((t,kk,v,e) for kk,v,e in zip(k,iv,error))
        test.append((t,a*(z[1:]+z[:-1])/2))
    return truth,np.asarray(train),test


if __name__ == "__main__":
    _,quotes,_ = synthetic()
    result = fit(quotes,grid=G8,term_sd=.15)
    s = result.surface
    print("Per-expiry controls",controls(s.grid))
    print("Input IV RMSE in basis points",round(10000*result.iv_rmse,2))
    print("One-month IV at k = -0.10, 0 and 0.10",s.iv(1/12,[-.1,0.,.1]))
    print("One-month normalized ATM call",s.call(1/12,0.))
