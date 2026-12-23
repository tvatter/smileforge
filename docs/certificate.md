# What the certificate proves

This note lists the proof obligations of `smileforge.exact.certify` against the static-arbitrage conditions in Gatheral and Jacquier, [Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646) (GJ), Sections 2–5. It also lists what the certificate does not cover.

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

Write $w(k)=T\sigma(k)^2$ with $k=\log x$. Then (GJ Lemma 2.2 and Section 2):

- A slice satisfies the strike conditions if and only if
    - $w>0$,
    - $g(k)\ge0$,
    - $d_1(k)\to-\infty$ as $k\to\infty$, where
      $$g(k)=\Bigl(1-\frac{kw'}{2w}\Bigr)^2-\frac{w'^2}{4}\Bigl(\frac1w+\frac14\Bigr)+\frac{w''}{2}.$$
- Black prices increase with $w$ at fixed $k$. So the maturity condition is equivalent to $w(k,T)$ being nondecreasing in $T$ at each fixed $k$ (GJ Lemma 2.1).

## Spline and exact arithmetic

Each slice is $w_i(k)=a_i^2f_i(k/a_i)$, where:

- $f_i$ is a natural cubic spline on a shared normalized grid $z_{-p}<\dots<z_0=0<\dots<z_q$;
- $f_i(0)=1$;
- $f_i$ continues along its tangent lines outside $[z_{-p},z_q]$.

Every binary64 parameter is read as an exact dyadic rational. The basis functions of a grid are solved once over the rationals. All later tests use Python integers. The certificate therefore concerns the mathematical spline that the stored floats define exactly.

## Obligations

| # | Obligation | Condition | Method | Outcome when it fails |
|---|---|---|---|---|
| 1 | Positive variance on each knot cell | $f_i>0$, hence $w_i>0$ | Strict Bernstein positivity of the cubic, de Casteljau subdivision to depth 9 | `Violation` if an end ordinate is $\le0$ (the polynomial's value at a point); otherwise `Inconclusive` |
| 2 | Density on each cell | $Q=16f^2g\ge0$ with $z=k/a$; $Q=4(2f-zf')^2-(4f+a^2f^2)f'^2+8f^2f''$ is a polynomial of degree 10 in the cell coordinate | Nonnegative Bernstein form, depth 9 | `Violation` with witness $k$, or `Inconclusive` |
| 3 | Both affine wings | Outward slope $m\ge0$ (otherwise $w$ reaches 0); Lee bound $a\,m<2$, i.e. $\lvert dw/dk\rvert<2$; along the ray $f=v+mu$, $Q$ is exactly a quadratic $Ay^2+By+C$ with $y=mu\ge0$ | Exact sign test of the quadratic ($A>0$, then $B\ge0$ or $B^2\le4AC$). No bisection | Always `Violation` |
| 4 | Calendar at fixed $k$ between adjacent expiries | $w_{i+1}(k)-w_i(k)\ge0$ for all $k$ | The difference is a cubic on each cell of the merged partition $\{a_iz_j\}\cup\{a_{i+1}z_j\}$, affine continuations included. Nonnegative Bernstein form, depth 9. Beyond the merged partition, both slices are affine. Gap $\ge0$ at the last breakpoint and ordered outward slopes then give gap $\ge0$ to infinity | `Violation` (negative end ordinate or reversed tail slopes, witness $k=\pm\infty$) or `Inconclusive` |
| 5 | Density of total variance linear in time between adjacent slices (`certify_gaps`, only where it is tried) | $g\ge0$ for $w=(1-u)w_i+uw_{i+1}$, all $k$ and all $u\in[0,1]$ | On each merged cell, $16w^2g$ is a polynomial of degree 10 in the cell coordinate and 4 in $u$: nonnegative tensor Bernstein form, subdivided in either direction, depth 9 each and at most 4,096 boxes per cell. Beyond the merged partition both slices are affine and $16w^2g=c_2\sigma^2+c_1\sigma+c_0$ with $\sigma=P_1(u)s\ge0$ ($P_1$ the outward slope) and $c_i$ polynomials in $u$; $\sigma=x/(1-x)$ maps the whole ray to $x\in[0,1)$, where $(1-x)^2$ times it has ordinates $(c_0,c_1/2,c_2)$: same test, no truncation | Not a rejection of the surface: the gap blends calls instead (below). `certify_gaps` reports the `Violation` (witness $k$; the message also gives $u$) or `Inconclusive` |

Obligation 3 covers the conditions as $k\to\pm\infty$:
- In the right wing, a slope below 2 gives $d_1\to-\infty$, so calls vanish.
- In the left wing, it gives $d_2\to+\infty$, so there is no mass at zero.
- A slope of exactly 2 is rejected as a violation of the strict bound.

## Between and before expiries

**Linear total variance (obligation 5).** Where obligation 5 is proven, the surface uses $w(k,t)=(1-u)\,w_i(k)+u\,w_{i+1}(k)$ with $u=(t-T_i)/(T_{i+1}-T_i)$:

- *Calendar.* $\partial_tw=(w_{i+1}-w_i)/(T_{i+1}-T_i)\ge0$ by obligation 4.
- *Strike direction.* $w>0$ as a convex combination; outward slopes in $k$ are convex combinations of slopes in $[0,2)$, so the wing conditions hold; $g\ge0$ is obligation 5, which needs its own proof because the set where $g\ge0$ is not convex in $(w,w',w'')$ at fixed $k$, so nothing makes the mixture of two valid slices valid by construction.
- `Surface.iv` needs no inversion there.

`Surface` tries obligation 5 on the gaps its `linear` argument flags (all by default). `fit` with `slices=0` tries every gap between fitted expiries; with refinement, the gaps between inserted slices blend calls (they are short, and the proof costs about 3 ms per gap), and a gap that refinement leaves without inserted slices tries obligation 5 before falling back to the blend.

**Blended calls.** In any other gap, for $T_i<t<T_{i+1}$ the surface uses
$$c(t,x)=(1-\alpha)\,c(T_i,x)+\alpha\,c(T_{i+1},x).$$
The weight $\alpha(t)$ does not depend on the strike. GJ Lemma 5.1 (§5.3) takes $\alpha$ linear in $\sqrt{\theta(t)}$ for a monotone interpolation $\theta(t)$ of ATM total variance, which makes the ATM price only nearly consistent with $\theta(t)$. Here $\alpha$ is chosen so that the ATM call equals the Black ATM price $\operatorname{erf}(\sqrt{\theta(t)/8})$ at the ATM total variance $\theta(t)$ interpolated linearly in $t$ between $a_i^2$ and $a_{i+1}^2$. If $a_{i+1}=a_i$, the weight falls back to linear in time. Any weight that increases from 0 to 1 would keep the guarantee. This one keeps ATM total variance exactly linear in time. Since $\operatorname{erf}(\sqrt{\theta/8})\approx\sqrt{\theta/(2\pi)}$ for small $\theta$, GJ's weight is its short-maturity limit. A weight linear in $t$ would bias interpolated ATM vols low, because the ATM call grows like $\sqrt{t}$.

- A convex combination keeps every strike condition.
- Obligation 4 gives $c(T_i,\cdot)\le c(T_{i+1},\cdot)$, so $c$ is nondecreasing in $t$.

This is the interpolation argument of GJ Lemma 5.1. `Surface.iv` inverts the blended price between $w_i(k)$ and $w_{i+1}(k)$, which bracket it, by Newton steps on the log price from the lower end, kept inside the bracket.

**Refinement.** `refine`, which `fit` calls by default, adds no obligation: it builds a new `Surface` whose inserted slices are ordinary slices, so the constructor certifies them and their adjacent pairs like any fitted expiry, and the blend above then applies across the shorter sub-gaps. Inserted slices that fail are repaired in floating point and certified again; the repair, as for fitted slices, decides nothing.

**Before the first expiry.** For $0<t<T_1$ the surface uses $w(t,k)=\lambda w_1(k)$ with $\lambda=t/T_1$.

- *Calendar.* At fixed $k$, $w$ increases with $t$, and $c\to(1-x)^+$ as $t\to0$.
- *Butterfly.* Under $w\mapsto\lambda w$:
    - the term $(1-kw'/2w)^2$ does not change;
    - the terms $w'^2/(4w)$ and $w''/2$ scale by $\lambda$;
    - the term $w'^2/16$ scales by $\lambda^2$.

  So $g_\lambda=A+\lambda B-\lambda^2C$ with $A,C\ge0$, which is concave in $\lambda$.
  Since $g_0=A\ge0$ and $g_1=g\ge0$, we get $g_\lambda\ge0$ for all $\lambda\in[0,1]$.
- *Wings.* Slopes scale by $\lambda\le1$, so the Lee bound and the sign of $m$ still hold.

## Outcome classes

`certify` returns `True` only when every obligation is proven.

- `Violation`: the exact spline provably breaks a necessary condition. The exception carries a witness $k$.
- `Inconclusive`: subdivision stopped at depth 9 ($2^{-9}$ of a cell) without either a proof or a witness. This happens for example near a tangency, such as a density touching zero.

Both exceptions subclass `Rejected`, and `Surface` refuses both. Invalid input raises plain `Rejected`.

Obligations 1–3 are proven per slice and obligations 4 and 5 per adjacent pair, each with that slice's or pair's own common denominators. Each proof is a function of the exact rationals that the stored floats denote, so proofs are cached on those floats: a slice or pair already proven is not proven again. Only proofs are cached; a failure raises every time, with the position of its slice in the current call.

The numerical proposal in `repair.py` uses linearized cuts and a more conservative tail condition ($Q'(0)\ge0$). It never decides acceptance.

## Outside the scope

- **Floating-point evaluation.** `Basis.at` agrees with the rational spline to about $10^{-13}$ relative (`tests/test_certificate.py`).
- **IV inversion.** The IV accessor is only round-trip tested. Use `Surface.otm` for out-of-the-money prices: computing call minus intrinsic in the money loses relative precision.
- **Range and assumptions.** The proof does not cover maturities past the last expiry, discrete dividends, stochastic rates, or executable spreads.
- **Rounding.** Parameters rounded during serialization must be certified again.
