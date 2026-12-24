# What the certificate proves

This note lists the proof obligations of `smileforge.exact.certify` against the static-arbitrage conditions in Gatheral and Jacquier, [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646) (GJ), Sections 2–5. The obligations are the same for every spline family (`smileforge.family`): LSCW's natural spline, the default, or a clamped cubic B-spline such as CVI's. It also lists what the certificate does not cover.

## Setting

The surface prices European options under these assumptions:

- deterministic discounting $D_T$;
- proportional carry;
- positive forwards $F_T$.

With $x=K/F_T$, define the normalized call $c(T,x)=C(K,T)/(D_TF_T)$. Two families of conditions make the surface free of static arbitrage:

1. **Strike direction:** for every $T$,
    - $c(T,\cdot)$ is convex;
    - its slope lies in $[-1,0]$;
    - $(1-x)^+\le c\le 1$;
    - $c\to0$ as $x\to\infty$.
2. **Maturity direction:** $c(T,x)$ is nondecreasing in $T$ at fixed $x$.

Write $w(k)=T\sigma(k)^2$ with $k=\log x$, and $d_{1,2}(k)=-k/\sqrt{w}\pm\sqrt{w}/2$. Then (GJ Lemma 2.2 and Section 2; for the mass at zero, Fukasawa, [Normalization for implied volatility](https://arxiv.org/abs/1008.5055), Proposition 2.5):

- A slice with $w>0$ of class $C^2$ satisfies the strike conditions, with no mass at zero, if and only if
    - $g(k)\ge0$,
    - $d_1(k)\to-\infty$ as $k\to\infty$ (calls vanish), and
    - $d_2(k)\to+\infty$ as $k\to-\infty$ (no mass at zero), where
      $$g(k)=\Bigl(1-\frac{kw'}{2w}\Bigr)^2-\frac{w'^2}{4}\Bigl(\frac1w+\frac14\Bigr)+\frac{w''}{2}.$$
- Black prices increase with $w$ at fixed $k$. So the maturity condition is equivalent to $w(k,T)$ being nondecreasing in $T$ at each fixed $k$ (GJ Lemma 2.1).

The slices below are of class $C^1$, and of class $C^2$ only between their knots. The characterization still holds, with $g\ge0$ read on each side of a knot: the call is $C^1$ in the strike and $C^2$ between the knots, so it is convex if and only if $g\ge0$ on each piece. A jump of $w''$ at a knot is a jump of the density, not an atom.

## Spline families and exact arithmetic

Each slice is $w_i(k)=a_i^2f_i(k/a_i)$, with a level $a_i>0$ and a shape

$$f_i(z)=\varphi_0+\sum_r\beta_{i,r}\,\varphi_r(z)$$

from a *spline family* shared by all expiries. A family fixes:

- normalized knots $z_{-n_-}<\dots<z_{n_+}$;
- basis functions $\varphi_r$ that are cubic on each knot cell, of class $C^1$ at the knots, and continued along their tangent lines beyond the end knots, on the two *wings*;
- the constant $\varphi_0$, which is 0 or 1.

So $f_i$ is of class $C^1$, cubic on each cell and affine on each wing, and its second derivative may jump at a knot. Two families come with the package:

| Family | Basis functions | $\varphi_0$ | $f''$ at the end knots |
|---|---|---|---|
| `Natural(grid)`, which a bare grid means | natural cubic splines on a grid with a knot at zero, one per shape parameter of an LSCW slice (skew, curvature, wing parameters) | 1, so $f(0)=1$ and $a$ is the ATM total standard deviation | zero: $f$ is of class $C^2$ |
| `Clamped(knots)` | the cubic B-splines of the knots, each end knot repeated four times (CVI's basis) | 0, so $f(0)$ is free | free: $f$ is only $C^1$ there |

A CVI slice fits the implied variance $\sigma^2$ as such a B-spline in $z=k/(\sigma^\ast\sqrt{T})$: it is the row with level $a=\sigma^\ast\sqrt{T}$ and shape $f=\sigma^2/\sigma^{\ast2}$, that is, CVI's weights divided by $\sigma^{\ast2}$.

Every binary64 parameter is read as an exact dyadic rational. A family gives the certificate the exact cubic coefficients of each basis function on each cell (`family.exact()`), computed once over the rationals: by solving the spline system for `Natural`, by the Cox–de Boor recursion for `Clamped`. All later tests use Python integers. The certificate therefore concerns the mathematical spline that the stored floats define exactly.

**The family check.** The certificate first checks what the family gives it: integers with positive scales, strictly increasing knots, one coefficient per cell, power and parameter, $\varphi_0\in\{0,1\}$, and the value and the slope of every basis function continuous at every interior knot, in exact arithmetic. A family that fails raises plain `Rejected`. The $C^1$ check is part of the proof: at a kink of $f$ the density has an atom, negative if the slope drops, and no test on a cell or a wing would see it. Continuity of $f''$ is not required.

## Obligations

| # | Obligation | Condition | Method | Outcome when it fails |
|---|---|---|---|---|
| 1 | Positive variance on each knot cell | $f_i>0$, hence $w_i>0$ | Strict Bernstein positivity of the cubic, de Casteljau subdivision to depth 9 | `Violation` if an end ordinate is $\le0$ (the polynomial's value at a point); otherwise `Inconclusive` |
| 2 | Density on each cell | $Q=16f^2g\ge0$ with $z=k/a$; $Q=4(2f-zf')^2-(4f+a^2f^2)f'^2+8f^2f''$ is a polynomial of degree 10 in the cell coordinate, with the cell's own $f''$ at its two knots | Nonnegative Bernstein form, depth 9 | `Violation` with witness $k$, or `Inconclusive` |
| 3 | Both affine wings | Outward slope $m\ge0$ (otherwise $w$ reaches 0); Lee bound $a\,m<2$, i.e. $\lvert dw/dk\rvert<2$; along the wing $f=v+y$ with $y\ge0$, and $Q$ is exactly the quadratic $Q_2y^2+Q_1y+Q_0$ | Exact sign test of the quadratic ($Q_2>0$ and $Q_0\ge0$, then $Q_1\ge0$ or $Q_1^2\le4Q_2Q_0$). No bisection | Always `Violation` |
| 4 | Calendar at fixed $k$ between adjacent expiries | $w_{i+1}(k)-w_i(k)\ge0$ for all $k$ | The difference is a cubic on each cell of the merged partition $\{a_iz_j\}\cup\{a_{i+1}z_j\}$, affine continuations included. Nonnegative Bernstein form, depth 9. Beyond the merged partition, both slices are affine. Gap $\ge0$ at the last breakpoint and ordered outward slopes then give gap $\ge0$ to infinity | `Violation` (negative end ordinate or reversed tail slopes, witness $k=\pm\infty$) or `Inconclusive` |

Obligation 3 covers the conditions as $k\to\pm\infty$:
- In the right wing, a slope below 2 gives $d_1\to-\infty$, so calls vanish.
- In the left wing, it gives $d_2\to+\infty$, so there is no mass at zero.
- A slope of exactly 2 is rejected as a violation of the strict bound.

**The wing quadratic and $Q_0$.** Let $\hat z$ be the end knot of a wing, $v=f(\hat z)$, $m$ the outward slope of $f$ there and $U=2v-\hat z\,f'(\hat z)$, which is $2v-\lvert\hat z\rvert\,m$ when the end knots lie on either side of zero. On the wing $f''=0$, and

$$Q_2=4-a^2m^2,\qquad Q_1=8U-(4+2a^2v)\,m^2,\qquad Q_0=4U^2-(4v+a^2v^2)\,m^2.$$

The Lee bound is $Q_2>0$, and a quadratic with $Q_2>0$ is nonnegative on $y\ge0$ if and only if $Q_0\ge0$ and either $Q_1\ge0$ or $Q_1^2\le4Q_2Q_0$. A flat wing ($m=0$) has $y=0$ and $Q=Q_0=16v^2$.

$Q_0$ is $Q$ at the end knot seen from the wing. Seen from the end cell, $Q(\hat z)=Q_0+8v^2f''(\hat z)$. For a natural spline $f''(\hat z)=0$: the two agree, and obligation 2 on the end cell already gives $Q_0\ge0$. For a family whose shape can curve at an end knot, such as `Clamped`, they differ: with $f''(\hat z)>0$ the end cell can pass while the density is negative just beyond the end knot. The wing test therefore checks $Q_0\ge0$ itself, for every family.

## Between and before expiries (no extra obligation)

**Between expiries.** For $T_i<t<T_{i+1}$ the surface uses
$$c(t,x)=(1-\alpha)\,c(T_i,x)+\alpha\,c(T_{i+1},x).$$
The weight $\alpha(t)$ does not depend on the strike. GJ Lemma 5.1 (§5.3) takes $\alpha$ linear in $\sqrt{\theta(t)}$ for a monotone interpolation $\theta(t)$ of ATM total variance, which makes the ATM price only nearly consistent with $\theta(t)$. Here, with $\theta_i=a_i^2f_i(0)$ the ATM total variance $w_i(0)$ of slice $i$ (`Surface.atm`, from the family's float evaluation, for every family; $\theta_i=a_i^2$ for `Natural`, where $f(0)=1$), $\alpha(t)$ is the share of the way from $\operatorname{erf}(\sqrt{\theta_i/8})$ to $\operatorname{erf}(\sqrt{\theta_{i+1}/8})$ covered by $\operatorname{erf}(\sqrt{\theta(t)/8})$, the Black ATM price at the total variance $\theta(t)$ interpolated linearly in $t$ between $\theta_i$ and $\theta_{i+1}$ (`Surface.weight`). The blend's ATM price is then the Black price of $\theta(t)$, so the ATM total variance is exactly linear in time, whatever the family. If $\theta_{i+1}\le\theta_i$, or if the two ATM prices are equal in binary64, the weight falls back to linear in time. Any weight that increases from 0 to 1 would keep the guarantee. Since $\operatorname{erf}(\sqrt{\theta/8})\approx\sqrt{\theta/(2\pi)}$ for small $\theta$, GJ's weight is its short-maturity limit. A weight linear in $t$ would bias interpolated ATM vols low, because the ATM call grows like $\sqrt{t}$.

- A convex combination keeps every strike condition.
- Obligation 4 gives $c(T_i,\cdot)\le c(T_{i+1},\cdot)$, so $c$ is nondecreasing in $t$.

This is the interpolation argument of GJ Lemma 5.1. `Surface.iv` inverts the blended price between $w_i(k)$ and $w_{i+1}(k)$, which bracket it, by Newton steps on the log price from the lower end, kept inside the bracket.

**Inserted slices.** `insert`, which `build_surface` and so both fits call by default, adds no obligation either: it builds a new `Surface` whose inserted slices are ordinary slices of the same family, so the constructor certifies them and their adjacent pairs like any fitted expiry, and the blend above then applies across the shorter sub-gaps. Inserted slices that fail are repaired in floating point and certified again; the repair, as for fitted slices, decides nothing.

**Before the first expiry.** For $0<t<T_1$ the surface uses $w(k,t)=\lambda w_1(k)$ with $\lambda=t/T_1$.

- *Calendar.* At fixed $k$, $w$ increases with $t$, and $c\to(1-x)^+$ as $t\to0$.
- *Butterfly.* Under $w\mapsto\lambda w$:
    - the term $(1-kw'/2w)^2$ does not change;
    - the terms $w'^2/(4w)$ and $w''/2$ scale by $\lambda$;
    - the term $w'^2/16$ scales by $\lambda^2$.

  So $g_\lambda=G_0+\lambda G_1-\lambda^2G_2$ with $G_0,G_2\ge0$, which is concave in $\lambda$.
  Since $g_0=G_0\ge0$ and $g_1=g\ge0$, we get $g_\lambda\ge0$ for all $\lambda\in[0,1]$, on each side of every knot.
- *Wings.* Slopes scale by $\lambda\le1$, so the Lee bound and the sign of $m$ still hold.

## Outcome classes

`certify` returns `True` only when every obligation is proven.

- `Violation`: the exact spline provably breaks a necessary condition. On a cell (obligations 1, 2 and 4) the exception's $k$ is a witness, where an end ordinate, a value of the polynomial, is negative; for reversed tail slopes it is $\pm\infty$. A failed wing (obligation 3: a negative outward slope, a breached Lee bound, $Q_0<0$ or a failing wing quadratic) is reported at the end knot where the wing starts. The conditions fail at that knot, on its wing side, when $Q_0<0$, and beyond it otherwise, so that $k$ need not be a witness.
- `Inconclusive`: subdivision stopped at depth 9 ($2^{-9}$ of a cell) without either a proof or a witness. This happens for example near a tangency, such as a density touching zero.

Both exceptions subclass `Rejected`, and `Surface` refuses both. The certificate is sound but not complete: a rejection is not a proof of arbitrage. Invalid input, a family that fails its check included, raises plain `Rejected`.

Obligations 1–3 are proven per slice and obligation 4 per adjacent pair, each with that slice's or pair's own common denominators. Each proof is a function of the family's exact coefficients and of the exact rationals that the stored floats denote, so proofs are cached on those coefficients, not on the family object, and those floats: a slice or pair already proven is not proven again. Only proofs are cached; a failure raises every time, with the position of its slice in the current call.

The numerical proposal in `repair.py` uses linearized cuts and a more conservative wing condition ($Q_1\ge0$, the slope of the wing quadratic at the end knot), with a cut $Q_0\ge0$ of its own at an end knot where some basis function has a nonzero second derivative, so never for `Natural`. It runs only on slices that the certificate rejects, and never decides acceptance.

## Outside the scope

- **The spline that is evaluated.** The certificate proves the spline that `family.exact()` describes, while `Surface`, `repair` and `insert` evaluate `family.at()`. Nothing in the certificate ties the two: the family check reads `exact()` alone. That the float evaluation of a family is the spline of its exact coefficients is therefore the family's responsibility. The two built-in families are consistent: `at()` matches the exact spline to about $2\times10^{-14}$, wings included, and `exact()` is checked in rationals against an independent definition: for `Natural`, the knot values of each basis function, $C^2$ continuity at the interior knots and $f''=0$ at the end knots, which determine a natural spline (`tests/test_certificate.py`); for `Clamped`, the B-splines that the Cox–de Boor recursion gives at rational points of every cell (`tests/test_bspline.py`). The tests hold `Basis.at`, the evaluation of `Natural`, to $10^{-13}$ relative against the rational spline (`tests/test_certificate.py`), and both `Clamped.at` and `Clamped.exact()` to $10^{-12}$ against SciPy's `BSpline` (`tests/test_bspline.py`). For a family of your own, that `at()` evaluates the spline that `exact()` describes is yours to test.
- **Floating-point evaluation.** Even for a consistent family, `Surface` evaluates the certified spline, the Black prices and the blend weight in binary64: its values carry rounding errors, which the proof does not bound.
- **IV inversion.** The IV accessor is only round-trip tested. Use `Surface.otm` for out-of-the-money prices: computing call minus intrinsic in the money loses relative precision.
- **Range and assumptions.** The proof does not cover maturities past the last expiry, discrete dividends, stochastic rates, or executable spreads.
- **Rounding.** Parameters rounded during serialization must be certified again.
