# What the certificate proves

This note lists the proof obligations of `smileforge.exact.certify` against the static-arbitrage conditions in Gatheral and Jacquier, [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646) (GJ), Section 2. The obligations are the same for every spline family (`smileforge.family`): LSCW's natural spline, the default, or a clamped cubic B-spline such as CVI's. It also lists what the certificate does not cover.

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

Obligations 1 to 4 are the conditions above on the slices. Obligation 5 is for two slices or more. It is not a condition of static arbitrage on the slices but a bound that keeps the smiles between them free of arbitrage ([Between the expiries](#between-the-expiries)).

| # | Obligation | Condition | Method | Outcome when it fails |
|---|---|---|---|---|
| 1 | Positive variance on each knot cell | $f_i>0$, hence $w_i>0$ | Strict Bernstein positivity of the cubic, de Casteljau subdivision to depth 9 | `Violation` if an end ordinate is $\le0$ (the polynomial's value at a point); otherwise `Inconclusive` |
| 2 | Density on each cell | $Q=16f^2g\ge0$ with $z=k/a$; $Q=4(2f-zf')^2-(4f+a^2f^2)f'^2+8f^2f''$ is a polynomial of degree 10 in the cell coordinate, with the cell's own $f''$ at its two knots | Nonnegative Bernstein form, depth 9 | `Violation` with witness $k$, or `Inconclusive` |
| 3 | Both affine wings | Outward slope $m\ge0$ (otherwise $w$ reaches 0); Lee bound $a\,m<2$, i.e. $\lvert dw/dk\rvert<2$; along the wing $f=v+y$ with $y\ge0$, and $Q$ is exactly the quadratic $Q_2y^2+Q_1y+Q_0$ | Exact sign test of the quadratic ($Q_2>0$ and $Q_0\ge0$, then $Q_1\ge0$ or $Q_1^2\le4Q_2Q_0$). No bisection | Always `Violation` |
| 4 | Calendar at fixed $k$ between adjacent expiries | $w_{i+1}(k)-w_i(k)\ge0$ for all $k$ | The difference is a cubic on each cell of the merged partition $\{a_iz_j\}\cup\{a_{i+1}z_j\}$, affine continuations included. Nonnegative Bernstein form, depth 9. Beyond the merged partition, both slices are affine. Gap $\ge0$ at the last breakpoint and ordered outward slopes then give gap $\ge0$ to infinity | `Violation` (negative end ordinate or reversed tail slopes, witness $k=\pm\infty$) or `Inconclusive` |
| 5 | Averages along rays between adjacent expiries, on each side of the money | Some ray $k/\sqrt w=\pm Y$ splits the side in two. Before it, both slices have $w-\tfrac12kw'\le24$. From it on, both are on their wings, and the wings meet the condition below | On each cell, $24-a^2(f-\tfrac12zf')$ is a cubic: nonnegative Bernstein form, depth 9. On the wings, a comparison of rationals | Always `Inconclusive`: the slices are free of arbitrage, the smiles between them are not proven to be |

Obligation 3 covers the conditions as $k\to\pm\infty$:
- In the right wing, a slope below 2 gives $d_1\to-\infty$, so calls vanish.
- In the left wing, it gives $d_2\to+\infty$, so there is no mass at zero.
- A slope of exactly 2 is rejected as a violation of the strict bound.

**The wing quadratic and $Q_0$.** Let $\hat z$ be the end knot of a wing, $v=f(\hat z)$, $m$ the outward slope of $f$ there and $U=2v-\hat z\,f'(\hat z)$, which is $2v-\lvert\hat z\rvert\,m$ when the end knots lie on either side of zero. On the wing $f''=0$, and

$$Q_2=4-a^2m^2,\qquad Q_1=8U-(4+2a^2v)\,m^2,\qquad Q_0=4U^2-(4v+a^2v^2)\,m^2.$$

The Lee bound is $Q_2>0$, and a quadratic with $Q_2>0$ is nonnegative on $y\ge0$ if and only if $Q_0\ge0$ and either $Q_1\ge0$ or $Q_1^2\le4Q_2Q_0$. A flat wing ($m=0$) has $y=0$ and $Q=Q_0=16v^2$.

$Q_0$ is $Q$ at the end knot seen from the wing. Seen from the end cell, $Q(\hat z)=Q_0+8v^2f''(\hat z)$. For a natural spline $f''(\hat z)=0$: the two agree, and obligation 2 on the end cell already gives $Q_0\ge0$. For a family whose shape can curve at an end knot, such as `Clamped`, they differ: with $f''(\hat z)>0$ the end cell can pass while the density is negative just beyond the end knot. The wing test therefore checks $Q_0\ge0$ itself, for every family.

## Between the expiries

**The rule.** Plot a smile as total volatility $V=\sqrt w$ against $k$. On a slice that passes obligations 1 to 3, $y=k/V$ increases with $k$ from $-\infty$ to $\infty$, since both $d_1=-y+V/2$ and $d_2=-y-V/2$ decrease (Fukasawa, cited above, Propositions 2.1 and 2.2). So every ray from the origin meets the smile once, and the smile is a function $v(y)$. For $T_{i-1}<t<T_i$ the surface is the average of the two smiles on each ray:

$$v_t(y)=(1-u)\,v_{i-1}(y)+u\,v_i(y).$$

In terms of strikes, the point $(k,V)$ of the average is the average of the points $(k_0,V_0)$ and $(k_1,V_1)$ of the two slices with $k_0/V_0=k_1/V_1=k/V$. The weight $u(t)$ is the same for all rays (`Surface.weight`):

$$u=\frac{\sqrt{\theta(t)}-\sqrt{\theta_{i-1}}}{\sqrt{\theta_i}-\sqrt{\theta_{i-1}}},$$

where $\theta_i=w_i(0)$ is the ATM total variance of slice $i$ (`Surface.atm`) and $\theta(t)$ is linear in $t$ between $\theta_{i-1}$ and $\theta_i$; if these are equal, $u$ is linear in $t$ too. On the ray $y=0$ the average is then $\sqrt{\theta(t)}$: ATM total variance is exactly linear in time, whatever the family. Any weight that increases from 0 to 1 would keep the guarantee.

**Calendar.** Two smiles are ordered at each strike if and only if they are ordered on each ray, because each ray meets each smile once. So obligation 4 gives $v_{i-1}\le v_i$ on every ray, $v_t$ increases with $u$ on every ray, and $w(k,t)$ is nondecreasing in $t$ at each strike.

**Butterfly.** Write $p=v'(y)$, $q=v''(y)$ and $P=v+yp=dk/dy>0$. Then

$$g=\frac{v^2\,\Psi}{P^3},\qquad \Psi(v,p,q)=P\Bigl(1-\frac{p^2}4\Bigr)-\frac{2p^2}v+q.$$

On a fixed ray, $\Psi$ is linear in $q$. Its Hessian in $(v,p)$ has the determinant $\frac{p^2}4\bigl(\frac{24P}{v^3}-1\bigr)$ and, where this is nonnegative, a negative trace. So $\Psi$ is concave on the set $v^3\le24P$, which is convex. The average of two smiles in this set has $\Psi\ge(1-u)\Psi_{i-1}+u\Psi_i\ge0$. In terms of the slice, $v^3/P=w-\tfrac12kw'$: this is the bound of obligation 5. At a knot, all this holds with the $q$ of either side.

**Wings.** The bound fails far out on any wing that rises, where $w=\alpha+\beta\lvert k\rvert$ and $w-\tfrac12kw'=\alpha+\tfrac12\beta\lvert k\rvert$. There another argument replaces it. On such a wing

$$\Psi=P\Bigl(1-\frac{p^2}4-\frac{p^2}{v^2}\Bigr),\qquad\frac{v^2}{p^2}=y^2+\frac{4\alpha}{\beta^2},$$

so $q-2p^2/v=-P\,p^2/v^2$. The function $p^2/v$ is convex and $P$ is linear in $(v,p)$. So if $p_i^2/v_i^2\le\rho^2$ on both slices, their average has $\Psi\ge P\,(1-p^2/4-\rho^2)$. With $\lvert p_i\rvert\le\mu$ and the formula for $v^2/p^2$, a sufficient condition on all rays $\lvert y\rvert\ge Y$ is

$$\Bigl(Y^2+\min_i\frac{4\alpha_i}{\beta_i^2}\Bigr)\Bigl(1-\frac{\mu^2}4\Bigr)\ge1.$$

A flat wing ($\beta=0$) has $p=q=0$ and meets both this condition and the bound of its end knot.

**What is checked.** On each cell of each slice, the bound $w-\tfrac12kw'\le24$. A wing that rises meets the bound up to $\lvert k\rvert=(48-2\alpha)/\beta$; on each side of the money, for two adjacent slices, $Y$ is the smaller $\lvert y\rvert$ of these points. If both wings of a side are flat, the bound holds on the whole side. Otherwise the certificate requires that both end knots of the side lie on rays $\lvert y\rvert\le Y$, and the condition above with

$$\mu=\max_i\,\beta_i\max\Bigl(1,\frac{3+r_i}4\Bigr),\qquad r_i=\frac{Y^2}{Y^2+4\alpha_i/\beta_i^2}.$$

This $\mu$ is valid, since $\lvert p_i\rvert=\tfrac12\beta_i\bigl(1+\sqrt{y^2/(y^2+4\alpha_i/\beta_i^2)}\bigr)$ and $\sqrt r\le(1+r)/2$. All these numbers are rational: no square root enters the comparison. The certificate first tries it once for all slices together, with the smallest $Y$; that proves every pair, and is enough on market data. Where it fails, the pairs are tried one by one.

**Is it needed?** Obligations 1 to 4 alone do not suffice. `tests/test_surface.py` has two slices that pass them, with ATM total standard deviations 4.95 and 8, whose average has a negative density at the money, in rational arithmetic (`test_the_bound_is_needed`). Nor would a number larger than 24 do: two smiles with zero density at the money, just beyond 24 there, can have an average with a negative density (`test_no_larger_bound_would_do`). The bound matters only at such total variances: a flat smile meets it up to $\sqrt w=\sqrt{24}\approx4.9$, an implied volatility of 490% over one year. A wing whose slope is close to 2 can also leave obligation 5 unproven.

## Before the first expiry (no extra obligation)

For $0<t<T_1$ the surface is the average along rays of the first slice and the smile zero, with weight $u=\sqrt{t/T_1}$: $v_t(y)=u\,v_1(y)$, that is

$$w(k,t)=u^2\,w_1(k/u).$$

The smile keeps its shape in $k/\sqrt\theta$, and ATM total variance is linear in time from zero.

- *Calendar.* On each ray $v_t$ increases with $t$, so $w$ does at each strike, and $c\to(1-x)^+$ as $t\to0$.
- *Butterfly.* On each ray $\Psi_t=uP_1(1-u^2p_1^2/4)-2up_1^2/v_1+uq_1\ge u\Psi_1\ge0$, without any bound on $w$.
- *Wings.* Slopes in $k$ scale by $u\le1$, so the Lee bound and the sign of $m$ still hold.

## Outcome classes

`certify` returns `True` only when every obligation is proven.

- `Violation`: the exact spline provably breaks a necessary condition. On a cell (obligations 1, 2 and 4) the exception's $k$ is a witness, where an end ordinate, a value of the polynomial, is negative; for reversed tail slopes it is $\pm\infty$. A failed wing (obligation 3: a negative outward slope, a breached Lee bound, $Q_0<0$ or a failing wing quadratic) is reported at the end knot where the wing starts. The conditions fail at that knot, on its wing side, when $Q_0<0$, and beyond it otherwise, so that $k$ need not be a witness.
- `Inconclusive`: either subdivision stopped at depth 9 ($2^{-9}$ of a cell) without a proof or a witness, for example near a tangency, such as a density touching zero; or obligation 5 failed (the exception's `check` is `"interpolation"`). In the second case the slices themselves passed obligations 1 to 4. On a cell, $k$ is then a strike where the bound fails or is unresolved; on a wing, it is the end knot of the slice whose bound stops first.

Both exceptions subclass `Rejected`, and `Surface` refuses both. The certificate is sound but not complete: a rejection is not a proof of arbitrage. Invalid input, a family that fails its check included, raises plain `Rejected`.

Obligations 1–3 and the cells of obligation 5 are proven per slice and obligation 4 per adjacent pair, each with that slice's or pair's own common denominators; the wings of obligation 5 are compared once per surface, or per pair where that fails. Each proof is a function of the family's exact coefficients and of the exact rationals that the stored floats denote, so proofs are cached on those coefficients, not on the family object, and those floats: a slice or pair already proven is not proven again. Only proofs are cached; a failure raises every time, with the position of its slice in the current call.

The numerical proposal in `repair.py` aims at obligations 1 to 4 only. It uses linearized cuts and a more conservative wing condition ($Q_1\ge0$, the slope of the wing quadratic at the end knot), with a cut $Q_0\ge0$ of its own at an end knot where some basis function has a nonzero second derivative, so never for `Natural`. It runs only on slices that the certificate rejects, and never decides acceptance.

## Outside the scope

- **The spline that is evaluated.** The certificate proves the spline that `family.exact()` describes, while `repair` and `Surface` evaluate `family.at()` (between expiries, `Surface` evaluates the cubics that the values and slopes of `family.at()` at the knots define). Nothing in the certificate ties the two: the family check reads `exact()` alone. That the float evaluation of a family is the spline of its exact coefficients is therefore the family's responsibility. The two built-in families are consistent: `at()` matches the exact spline to about $2\times10^{-14}$, wings included, and `exact()` is checked in rationals against an independent definition: for `Natural`, the knot values of each basis function, $C^2$ continuity at the interior knots and $f''=0$ at the end knots, which determine a natural spline (`tests/test_certificate.py`); for `Clamped`, the B-splines that the Cox–de Boor recursion gives at rational points of every cell (`tests/test_bspline.py`). The tests hold `Basis.at`, the evaluation of `Natural`, to $10^{-13}$ relative against the rational spline (`tests/test_certificate.py`), and both `Clamped.at` and `Clamped.exact()` to $10^{-12}$ against SciPy's `BSpline` (`tests/test_bspline.py`). For a family of your own, that `at()` evaluates the spline that `exact()` describes is yours to test.
- **Floating-point evaluation.** Even for a consistent family, `Surface` evaluates the certified spline, the averages along rays and the Black prices in binary64: its values carry rounding errors, which the proof does not bound. Between expiries, an equation in one unknown per strike gives the ray, by Newton steps with bisection as a fallback; `FloatingPointError` is raised if neither converges. On the fixtures, the tests hold the result to $4\times10^{-15}$ relative against the same average in 40-digit arithmetic.
- **In-the-money prices.** Use `Surface.otm` for out-of-the-money prices: computing call minus intrinsic in the money loses relative precision.
- **Range and assumptions.** The proof does not cover maturities past the last expiry, discrete dividends, stochastic rates, or executable spreads.
- **Rounding.** Parameters rounded during serialization must be certified again.
