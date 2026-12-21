"""Independent all-strike proof for the real spline specified by binary64 inputs.

Integers in the inner loops are Python arbitrary-precision integers. The
small linear system for a new knot grid is solved once over the rationals.
A failed sufficient test rejects a candidate. It does not prove arbitrage.
"""
from bisect import bisect_right
from fractions import Fraction as F
from functools import lru_cache
from math import comb, isfinite, lcm

G8 = (-3.5, -2.25, -1.25, -.5, 0., .5, 1.25, 2.25)
G5 = (-1.25, -.5, 0., .5, 1.25)


class Rejected(ValueError):
    """A proof obligation failed."""


def validate_grid(grid):
    z = tuple(map(float, grid))
    if (not all(map(isfinite, z)) or 0 not in z or
            any(a >= b for a,b in zip(z,z[1:]))):
        raise ValueError("Grid must increase strictly and contain zero")
    i = z.index(0)
    if i < 2 or len(z)-i < 3 or z[i+1] != -z[i-1]:
        raise ValueError("Need two knots per wing and symmetric nearest knots")
    return z


def controls(grid):
    i = grid.index(0)
    return ("level", "skew", "curv") + tuple(
        side+str(j) for j in range(1,len(grid)) for side, count in
        (("put", i), ("call", len(grid)-1-i)) if j < count)


def _pieces(z, col):
    # Coefficients in t=(z-z_i)/h_i, for one unit shape control.
    n = len(z)
    i = z.index(0)
    h = [r-l for l,r in zip(z,z[1:])]
    slope = [F(0)]*(n-1)
    if col == "skew":
        slope[i-1] = slope[i] = F(1)
    elif col == "curv":
        slope[i-1], slope[i] = -h[i]/2, h[i]/2
    elif col.startswith("put"):
        slope[i-1-int(col[3:])] = F(-1)
    else:
        slope[i+int(col[4:])] = F(1)
    y = [F(0)]
    for width, s in zip(h, slope):
        y.append(y[-1]+width*s)
    y = [v-y[i] for v in y]
    # Thomas algorithm for natural second derivatives, with zero endpoints.
    r, u = [F(0)]*n, [F(0)]*n
    for j in range(1,n-1):
        d = 2*(h[j-1]+h[j])-h[j-1]*u[j-1]
        u[j] = h[j]/d
        r[j] = (6*(slope[j]-slope[j-1])-h[j-1]*r[j-1])/d
    for j in range(n-2,0,-1):
        r[j] -= u[j]*r[j+1]
    out = []
    for j, width in enumerate(h):
        c = width**2*r[j]/2
        d = width**2*(r[j+1]-r[j])/6
        out.extend([y[j],y[j+1]-y[j]-c-d,c,d])
    return out


@lru_cache(maxsize=32)
def templates(grid):
    z = tuple(map(F, validate_grid(grid)))
    cols = [_pieces(z,c) for c in controls(z)[1:]]
    div = lcm(*(x.denominator for col in cols for x in col))
    g = max(x.denominator for x in z)
    rows = tuple(tuple(int(x*div) for x in row) for row in zip(*cols))
    return g, tuple(int(x*g) for x in z), div, rows


def _common(values):
    data = [float(x).as_integer_ratio() for x in values]
    den = max(d for _,d in data)
    return den, [n*(den//d) for n,d in data]


@lru_cache(None)
def _weights(n):
    scale = lcm(*(comb(n,j) for j in range(n+1)))
    return tuple(tuple(comb(i,j)*scale//comb(n,j) for j in range(i+1))
                 for i in range(n+1))


def _positive(b, strict=False, depth=9):
    # At most 2^depth leaves. No rounding or acceptance on timeout.
    bound = 1 if strict else 0
    if min(b) >= bound:
        return True
    if not depth or b[0] < bound or b[-1] < bound:
        return False
    # De Casteljau subdivision at 1/2. Multiply all child ordinates by 2^n.
    left, right = [], []
    while b:
        left.append(b[0] << (len(b)-1))
        right.append(b[-1] << (len(b)-1))
        b = [x+y for x,y in zip(b,b[1:])]
    return (_positive(left,strict,depth-1) and
            _positive(right[::-1],strict,depth-1))


def _bern3(c, strict=False):
    a,b,d,e = c
    return _positive((3*a,3*a+b,3*a+2*b+d,3*(a+b+d+e)),strict)


def _mul(a,b):
    out = [0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            out[i+j] += x*y
    return out


def _density(p, left, d, g, den, a, ad):
    # z=(left+d*t)/g, f=p(t)/den, level=a/ad.
    # Return coefficients of Q times d^2 den^4 ad^2 > 0.
    b,c,e = p[1], 2*p[2], 3*p[3]
    u = [2*d*p[0]-left*b, d*b-left*c, -left*e, -d*p[3]]
    dp2 = [b*b,2*b*c,c*c+2*b*e,2*c*e,e*e]
    pp = _mul(p,p)
    neg = [a*a*x for x in pp]
    for j in range(4):
        neg[j] += 4*den*ad*ad*p[j]
    q = [-g*g*x for x in _mul(neg,dp2)]
    for j,v in enumerate(_mul(u,u)):
        q[j] += 4*den*den*ad*ad*v
    for j,v in enumerate(pp):
        m = 8*g*g*den*ad*ad*v
        q[j] += m*c
        q[j+1] += m*(2*e)
    return q


def _tail(v,dp,h,tick,g,den,a,ad):
    # f_edge=v/den, m=g*dp/(h*den), edge=tick/g, level=a/ad.
    # For y=m*u >= 0 write Q=A*y^2+B*y+C. Clear denominators using
    # positive factors h^2 * ad^2 * den^p, p=2,3,4 respectively.
    m = g*dp
    A = 4*(h*ad*den)**2-(a*m)**2
    if dp<0 or A<=0:
        return False
    if dp==0:
        return True
    u = 2*v*h-tick*dp
    B = 8*u*h*(den*ad)**2-(4*den*ad**2+2*a*a*v)*m*m
    if B>=0:  # Q(0) already covered by the interior certificate.
        return True
    C = 4*(u*den*ad)**2-(4*v*den*ad**2+(a*v)**2)*m*m
    return B*B <= 4*A*C


def _segment(ks, coeff, a, l, r):
    # Coefficients for w on [l,r] scaled by ad^2 den, in local coordinates.
    # Return numerator and denominator separately to avoid repeated gcds.
    j = bisect_right(ks,l)-1
    if j < 0:
        lo,hi = ks[:2]
        p = (coeff[0][0],coeff[0][1],0,0)
    elif j >= len(coeff):
        lo,hi = ks[-1],2*ks[-1]-ks[-2]
        v = coeff[-1]
        p = (sum(v),v[1]+2*v[2]+3*v[3],0,0)
    else:
        lo,hi = ks[j],ks[j+1]
        p = coeff[j]
    h, x, d = hi-lo, l-lo, r-l
    y0 = ((p[3]*x+p[2]*h)*x+p[1]*h*h)*x+p[0]*h**3
    y1 = ((3*p[3]*x+2*p[2]*h)*x+p[1]*h*h)*d
    y2 = (3*p[3]*x+p[2]*h)*d*d
    return (y0,y1,y2,p[3]*d**3),h**3, a*a


def certify(grid, parameters):
    """Validate the exact natural spline for the specified binary64 numbers.

    Each row is [level, skew, curv, put1, call1, ...]. The left and right wings may
    have different lengths. The same grid applies to all maturities.
    Raises Rejected on a failed certificate. Caller supplies expiry order.
    """
    grid = validate_grid(grid)
    rows = tuple(tuple(map(float,r)) for r in parameters)
    if not rows or any(len(r)!=len(grid) or r[0]<=0 or
                       not all(map(isfinite,r)) for r in rows):
        raise Rejected("Invalid parameters or nonpositive level")
    g, ticks, div, mat = templates(grid)
    ad, levels = _common(r[0] for r in rows)
    bd, packed = _common(x for r in rows for x in r[1:])
    den = bd*div
    n = len(grid)-1
    prev = None
    for i,a in enumerate(levels):
        b = packed[n*i:n*(i+1)]
        values = [sum(x*y for x,y in zip(t,b)) for t in mat]
        pieces = []
        for j in range(n):
            p = values[4*j:4*j+4]
            p[0] += den
            pieces.append(p)
            if not _bern3(p,strict=True):
                raise Rejected(f"Nonpositive or unresolved variance on slice {i}, interval {j}")
            q = _density(p,ticks[j],ticks[j+1]-ticks[j],g,den,a,ad)
            bern = [sum(x*y for x,y in zip(q,t)) for t in _weights(10)]
            if not _positive(bern):
                raise Rejected(f"Butterfly condition unresolved on slice {i}, interval {j}")
        left, right = pieces[0],pieces[-1]
        slopes = []
        for v,dp,h,tick in [(left[0],-left[1],ticks[1]-ticks[0],-ticks[0]),
                (sum(right),right[1]+2*right[2]+3*right[3],ticks[-1]-ticks[-2],ticks[-1])]:
            if not _tail(v,dp,h,tick,g,den,a,ad):
                raise Rejected(f"Invalid affine wing on slice {i}")
            slopes.append(a*dp)  # common positive grid and denominator factors cancel
        knots = [a*z for z in ticks]
        if prev is not None:
            old,pp,aa,oldslopes = prev
            if any(v<u for u,v in zip(oldslopes,slopes)):
                raise Rejected(f"Unordered tail slopes at pair {i-1}, {i}")
            union = sorted(set(old+knots))
            for l,r in zip(union,union[1:]):
                u,du,au = _segment(old,pp,aa,l,r)
                v,dv,av = _segment(knots,pieces,a,l,r)
                diff = [av*du*y-au*dv*x for x,y in zip(u,v)]
                if not _bern3(diff):
                    raise Rejected(f"Calendar condition unresolved at pair {i-1}, {i}")
        prev = knots,pieces,a,slopes
    return True
