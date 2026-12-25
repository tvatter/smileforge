# What the certificate proves

This note lists the proof obligations of `smileforge.exact.certify` against the static-arbitrage conditions in Gatheral and Jacquier, [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646) (GJ), Section 2. The obligations are the same for every spline family (`smileforge.family`): LSCW's natural spline, which a bare knot grid means, or a clamped cubic B-spline such as CVI's. It also lists what the certificate does not cover.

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

Every binary64 parameter is read as an exact dyadic rational. A family gives the certificate the exact cubic coefficients of each basis function on each cell (`family.exact()`), computed once over the rationals: by solving the spline system for `Natural`, by the Cox–de Boor recursion for `Clamped`. All later tests use Python integers; for obligation 2, a [floating-point filter](#the-floating-point-filter) comes first. The certificate therefore concerns the mathematical spline that the stored floats define exactly.

**The family check.** The certificate first checks what the family gives it: integers with positive scales, strictly increasing knots, one coefficient per cell, power and parameter, $\varphi_0\in\{0,1\}$, the knots equal to `family.knots`, and the value and the slope of every basis function continuous at every interior knot, in exact arithmetic. A family that fails raises plain `Rejected`. The $C^1$ check is part of the proof: at a kink of $f$ the density has an atom, negative if the slope drops, and no test on a cell or a wing would see it. Continuity of $f''$ is not required.

## Obligations

Obligations 1 to 4 are the conditions above on the slices. Obligation 5 is for two slices or more. It is not a condition of static arbitrage on the slices but a bound that keeps the smiles between them free of arbitrage ([Between the expiries](#between-the-expiries)).

| # | Obligation | Condition | Method | Outcome when it fails |
|---|---|---|---|---|
| 1 | Positive variance on each knot cell | $f_i>0$, hence $w_i>0$ | Strict Bernstein positivity of the cubic, de Casteljau subdivision to depth 9 | `Violation` if an end ordinate is $\le0$ (the polynomial's value at a point); otherwise `Inconclusive` |
| 2 | Density on each cell | $Q=16f^2g\ge0$ with $z=k/a$; $Q=4(2f-zf')^2-(4f+a^2f^2)f'^2+8f^2f''$ is a polynomial of degree 10 in the cell coordinate, with the cell's own $f''$ at its two knots | Nonnegative Bernstein form, depth 9, on the cells that the [filter](#the-floating-point-filter) leaves | `Violation` with witness $k$, or `Inconclusive` |
| 3 | Both affine wings | Outward slope $m\ge0$ (otherwise $w$ reaches 0); Lee bound $a\,m<2$, i.e. $\lvert dw/dk\rvert<2$; along the wing $f=v+y$ with $y\ge0$, and $Q$ is exactly the quadratic $Q_2y^2+Q_1y+Q_0$ | Exact sign test of the quadratic ($Q_2>0$ and $Q_0\ge0$, then $Q_1\ge0$ or $Q_1^2\le4Q_2Q_0$). No bisection | Always `Violation` |
| 4 | Calendar at fixed $k$ between adjacent expiries | $w_{i+1}(k)-w_i(k)\ge0$ for all $k$ | The difference is a cubic on each cell of the merged partition $\{a_iz_j\}\cup\{a_{i+1}z_j\}$, affine continuations included. Nonnegative Bernstein form, depth 9. Beyond the merged partition, both slices are affine. Gap $\ge0$ at the last breakpoint and ordered outward slopes then give gap $\ge0$ to infinity | `Violation` (negative end ordinate or reversed tail slopes, witness $k=\pm\infty$) or `Inconclusive` |
| 5 | Averages along rays between adjacent expiries, on each side of the money | Some ray $k/\sqrt w=\pm Y$ splits the side in two. Before it, both slices have $w-\tfrac12kw'\le24$. From it on, both are on their wings | On each cell, $24-a^2(f-\tfrac12zf')$ is a cubic: nonnegative Bernstein form, depth 9. On the wings, a comparison of rationals | Always `Inconclusive`: the slices are free of arbitrage, the smiles between them are not proven to be |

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

where $\theta_i=w_i(0)$ is the ATM total variance of slice $i$ (`Surface.atm`) and $\theta(t)=\theta_{i-1}(t/T_{i-1})^p$, with the power $p$ that gives $\theta(T_i)=\theta_i$; if $\theta_{i-1}=\theta_i$, $u$ is linear in $\log t$. On the ray $y=0$ the average is then $\sqrt{\theta(t)}$: ATM total variance is exactly a power of time, whatever the family, and an ATM volatility that is the same at both expiries stays the same in between. Any weight that increases from 0 to 1 would keep the guarantee.

**Calendar.** Two smiles are ordered at each strike if and only if they are ordered on each ray, because each ray meets each smile once. So obligation 4 gives $v_{i-1}\le v_i$ on every ray, $v_t$ increases with $u$ on every ray, and $w(k,t)$ is nondecreasing in $t$ at each strike.

**Butterfly.** Write $p=v'(y)$, $q=v''(y)$ and $P=v+yp=dk/dy>0$. Then

$$g=\frac{v^2\,\Psi}{P^3},\qquad \Psi(v,p,q)=P\Bigl(1-\frac{p^2}4\Bigr)-\frac{2p^2}v+q.$$

On a fixed ray, $\Psi$ is linear in $q$. Its Hessian in $(v,p)$ has the determinant $\frac{p^2}4\bigl(\frac{24P}{v^3}-1\bigr)$ and, where this is nonnegative, a negative trace. So $\Psi$ is concave on the set $v^3\le24P$, which is convex. The average of two smiles in this set has $\Psi\ge(1-u)\Psi_{i-1}+u\Psi_i\ge0$. In terms of the slice, $v^3/P=w-\tfrac12kw'$: this is the bound of obligation 5. At a knot, all this holds with the $q$ of either side.

**Wings.** The bound fails far out on any wing that rises, where $w=\alpha+\beta\lvert k\rvert$ and $w-\tfrac12kw'=\alpha+\tfrac12\beta\lvert k\rvert$. Where both slices are on their wings, no bound is needed. Let $y>0$. On a wing

$$\Psi=P\Bigl(1-\frac{p^2}4-\frac{p^2}{v^2}\Bigr),\qquad q=\frac{p^2}v-\frac{y\,p^3}{v^2},\qquad p\ge0,$$

so obligation 3 says that $p_i^2/v_i^2\le1-p_i^2/4$ on both slices. For the average, with $\langle\cdot\rangle$ for the average of the two slices,

$$\Psi=\Bigl[v\Bigl(1-\frac{p^2}4\Bigr)-\frac{2p^2}v+\Bigl\langle\frac{p_i^2}{v_i}\Bigr\rangle\Bigr]+y\Bigl[p\Bigl(1-\frac{p^2}4\Bigr)-\Bigl\langle\frac{p_i^3}{v_i^2}\Bigr\rangle\Bigr].$$

In the second bracket, $p_i^3/v_i^2\le p_i-p_i^3/4$, and $p-p^3/4$ is concave for $p\ge0$: the bracket is nonnegative. In the first, $p^2/v$ is convex, so the bracket is at least $v(1-p^2/4)-p^2/v$. This is nonnegative if and only if $v\ge p\,(1-p^2/4)^{-1/2}$. Both slices satisfy this, and the right side is convex in $p$, so the average does too.

**What is checked.** On each cell of each slice, the bound $w-\tfrac12kw'\le24$. A wing that rises meets the bound up to $\lvert k\rvert=(48-2\alpha)/\beta$, and a flat wing meets it everywhere if its end knot does. On each side of the money, for two adjacent slices, $Y$ is the smaller $\lvert y\rvert$ of the points where the bound stops, and both end knots of the side must lie on rays $\lvert y\rvert\le Y$. The certificate compares the squares of these numbers, which are rational.

**Is it needed?** Obligations 1 to 4 alone do not suffice. `tests/test_surface.py` has two slices that pass them, with ATM total standard deviations 4.95 and 8, whose average has a negative density at the money, in rational arithmetic (`test_the_bound_is_needed`). Nor would a number larger than 24 do: two smiles with zero density at the money, just beyond 24 there, can have an average with a negative density (`test_no_larger_bound_would_do`). The bound matters only at such total variances: a flat smile meets it up to $\sqrt w=\sqrt{24}\approx4.9$, an implied volatility of 490% over one year.

## The floating-point filter

In integers, obligation 2 takes about 60% of the time of a certificate, although on nearly every cell $Q$ is far from zero. So `filter.py` first computes its Bernstein coefficients in binary64. Where all of them exceed a proven bound on their rounding errors, $Q>0$ on the cell, and the exact test, which would succeed at its first step, is skipped. The filter never rejects: every other cell and every other obligation is decided in exact arithmetic. It changes the time of a certificate, not its outcome.

**What is computed.** On a cell with left knot $l$ and width $h$, let $z=l+ht$ and $f=\sum_{e\le3}p_et^e$ for $0\le t\le1$, and let $D$ and $S$ be the first two derivatives of $f$ in $t$. Then

$$h^2Q=4U^2-(4+a^2f)\,f\,D^2+8f^2S,\qquad U=2hf-zD.$$

The exact numbers $p_e$, $l$, $h$ and $a$, all quotients of integers, are rounded to binary64 once each. $h^2Q$ is then evaluated at eleven nodes $t$, multiples of $1/32$, where the powers of $t$ and their derivatives are exact in binary64. A matrix, computed over the rationals and rounded once, turns these values into the Bernstein coefficients $b_0,\dots,b_{10}$ of $h^2Q$. Beside each number $x$, the program computes its *magnitude* $X$: the same expression with $\lvert p_e\rvert$, $\lvert l\rvert$ and the absolute values of the matrix, and with a plus for every minus. $B_i$ is the magnitude of $b_i$, and hats denote what is computed.

**Theorem.** Let each of the numbers $p_e$, $l$, $h$ and $a$ be zero or, once rounded, between $2^{-80}$ and $2^{80}$ in absolute value. If $\hat b_i>2^{-45}\hat B_i$ for all $i$, then $b_i>0$ for all $i$, and $Q>0$ on the cell.

**Proof.** Three things are assumed. An operation on binary64 numbers returns the exact result rounded to nearest (IEEE 754), so with a relative error of at most $\varepsilon=2^{-53}$, unless it overflows or underflows. Python rounds the quotient of two integers in the same way, once. NumPy's `einsum` adds up products in some order, in its own loops: no BLAS library is involved. Say that $\hat x$ has *order* $n$ if $\lvert x\rvert\le X$, $\lvert\hat x-x\rvert\le((1+\varepsilon)^n-1)X$ and $\hat X\ge(1-\varepsilon)^nX$: order 0 if it is exact, 1 if it is rounded once.

- If $\hat x$ and $\hat y$ have orders $m$ and $n$, their computed product has order $m+n+1$, since $\lvert\hat x\hat y-xy\rvert\le\lvert\hat x-x\rvert\lvert\hat y\rvert+\lvert x\rvert\lvert\hat y-y\rvert\le((1+\varepsilon)^{m+n}-1)XY$ and one rounding follows. Their computed sum or difference has order $\max(m,n)+1$, likewise. Zeros and factors $\pm2^j$ cost nothing.
- So a sum of $N$ products of order $n$ has order $n+N-1$, whatever the order of summation, and no more if additions are fused with multiplications.

This gives:

| Computed number | Order |
|---|---|
| $f$, $D$ and $S$: four, three and two products of some $p_e$ with an exact number | $(1+0+1)+3=5$, then $4$ and $3$ |
| $z=l+h\cdot t$, then $U=2h\cdot f-z\cdot D$ | $3$, then $(3+4+1)+1=9$ |
| $4U\cdot U$ and $8f\cdot f\cdot S$ | $19$ and $15$ |
| $4+a\cdot a\cdot f$, then its product with $f$, $D$ and $D$ | $10$, then $10+5+4+4+3=26$ |
| $h^2Q$ at a node, then $b_i$: eleven products with rounded entries | $28$, then $(28+1+1)+10=40$ |

Nothing underflows or overflows. The rounded numbers are multiples of $2^{-132}$, the exact ones of $2^{-15}$ and the matrix of $2^{-56}$. The exponents add up in products, a sum keeps the larger, and rounding a multiple of $2^{-s}$, $s\le1022$, gives a multiple of $2^{-s}$. So every computed number, $2^{-45}\hat B_i$ included, is a multiple of $2^{-953}$, hence never subnormal, and none exceeds $2^{600}$.

Hence $\lvert\hat b_i-b_i\rvert\le((1+\varepsilon)^{40}-1)(1-\varepsilon)^{-40}\hat B_i<41\,\varepsilon\hat B_i$, while $\hat b_i>2^{-45}\hat B_i=256\,\varepsilon\hat B_i$. $\square$

In the other rounding modes of IEEE 754, $\varepsilon$ is $2^{-52}$ and the margin still suffices. A slice with a number out of range gets the exact test on all its cells. The count does not depend on the family or its number of knots, as the filter starts from the exact $p_e$, which obligation 4 needs anyway. `tests/test_filter.py` counts the roundings again on the code itself and compares its results with rational arithmetic. The largest error that a search found is about $19\,\varepsilon\hat B_i$.

## Before the first expiry (no extra obligation)

For $0<t<T_1$ the surface is the average along rays of the first slice and the smile zero, with weight $u=\sqrt{t/T_1}$: $v_t(y)=u\,v_1(y)$, that is

$$w(k,t)=u^2\,w_1(k/u).$$

The smile keeps its shape in $k/\sqrt\theta$, and ATM total variance is linear in time from zero.

- *Calendar.* On each ray $v_t$ increases with $t$, so $w$ does at each strike, and $c\to(1-x)^+$ as $t\to0$.
- *Butterfly.* On each ray $\Psi_t=uP_1(1-u^2p_1^2/4)-2up_1^2/v_1+uq_1\ge u\Psi_1\ge0$, without any bound on $w$.
- *Wings.* Slopes in $k$ scale by $u\le1$, so the Lee bound and the sign of $m$ still hold.

## Outcome classes

`certify` returns `True` only when every obligation is proven.

- `Violation`: the exact spline provably breaks a necessary condition. On a cell (obligations 1, 2 and 4) the exception's $k$ is a witness, where an end ordinate, a value of the polynomial, is negative, or zero for obligation 1; for reversed tail slopes it is $\pm\infty$. A failed wing (obligation 3: a negative outward slope, a breached Lee bound, $Q_0<0$ or a failing wing quadratic) is reported at the end knot where the wing starts. The conditions fail at that knot, on its wing side, when $Q_0<0$, and beyond it otherwise, so that $k$ need not be a witness.
- `Inconclusive`: either subdivision stopped at depth 9 ($2^{-9}$ of a cell) without a proof or a witness, for example near a tangency, such as a density touching zero; or obligation 5 failed (the exception's `check` is `"interpolation"`). In the second case the slices themselves passed obligations 1 to 4. On a cell, $k$ is then a strike where the bound fails or is unresolved; on a wing, it is the end knot of the slice whose bound stops first.

Both exceptions subclass `Rejected`, and `Surface` refuses both. The certificate is sound but not complete: a rejection is not a proof of arbitrage. Invalid input, a family that fails its check included, raises plain `Rejected`.

Obligations 1–3 and the cells of obligation 5 are proven per slice and obligation 4 per adjacent pair, each with that slice's or pair's own common denominators; the wings of obligation 5 are compared per pair. Each proof is a function of the family's exact coefficients and of the exact rationals that the stored floats denote, so proofs are cached on those coefficients, not on the family object, and those floats: a slice or pair already proven is not proven again. Only proofs are cached; a failure raises every time, with the position of its slice in the current call.

The numerical proposal in `_repair.py` aims at obligations 1 to 4 only. It uses linearized cuts and a more conservative wing condition ($Q_1\ge0$, the slope of the wing quadratic at the end knot), with a cut $Q_0\ge0$ of its own at an end knot where some basis function has a nonzero second derivative, so never for `Natural`. It runs only on slices that the certificate rejects, and never decides acceptance.

## Outside the scope

- **The spline that is evaluated.** The certificate proves the spline that `family.exact()` describes, while `repair` and `Surface` evaluate `family.at()` (between expiries, `Surface` evaluates the cubics that the values and slopes of `family.at()` at the knots define). Nothing in the certificate ties the two but their knots: the family check compares those of `exact()` with `family.knots`, and never calls `at()`. That the float evaluation of a family is the spline of its exact coefficients is therefore the family's responsibility. The two built-in families are consistent: `at()` matches the exact spline to about $2\times10^{-14}$, wings included, and `exact()` is checked in rationals against an independent definition: for `Natural`, the knot values of each basis function, $C^2$ continuity at the interior knots and $f''=0$ at the end knots, which determine a natural spline (`tests/test_certificate.py`); for `Clamped`, the B-splines that the Cox–de Boor recursion gives at rational points of every cell (`tests/test_bspline.py`). The tests hold `Basis.at`, the evaluation of `Natural`, to $10^{-13}$ relative against the rational spline (`tests/test_certificate.py`), and both `Clamped.at` and `Clamped.exact()` to $10^{-12}$ against SciPy's `BSpline` (`tests/test_bspline.py`). For a family of your own, that `at()` evaluates the spline that `exact()` describes is yours to test.
- **Floating-point evaluation.** Even for a consistent family, `Surface` evaluates the certified spline, the averages along rays and the Black prices in binary64: its values carry rounding errors, which the proof does not bound. Between expiries, an equation in one unknown per strike gives the ray, by Newton steps with bisection as a fallback; `FloatingPointError` is raised if neither converges. On the fixtures, the tests hold the result to $4\times10^{-15}$ relative against the same average in 40-digit arithmetic.
- **In-the-money prices.** Use `Surface.otm` for out-of-the-money prices: computing call minus intrinsic in the money loses relative precision.
- **Range and assumptions.** The proof does not cover maturities past the last expiry, discrete dividends, stochastic rates, or executable spreads.
- **Rounding.** Parameters rounded during serialization must be certified again.
