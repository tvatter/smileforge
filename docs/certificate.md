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

- A slice with $w>0$ of class $C^2$ satisfies the strike conditions, with no mass at zero, if and only if
    - $g(k)\ge0$,
    - $d_1(k)\to-\infty$ as $k\to\infty$ (calls vanish), and
    - $d_2(k)\to+\infty$ as $k\to-\infty$ (no mass at zero), where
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

Obligation 3 covers the conditions as $k\to\pm\infty$:
- In the right wing, a slope below 2 gives $d_1\to-\infty$, so calls vanish.
- In the left wing, it gives $d_2\to+\infty$, so there is no mass at zero.
- A slope of exactly 2 is rejected as a violation of the strict bound.

## Between and before expiries (no extra obligation)

**Between expiries.** For $T_i<t<T_{i+1}$ the surface uses
$$c(t,x)=(1-\alpha)\,c(T_i,x)+\alpha\,c(T_{i+1},x).$$
The weight $\alpha(t)$ does not depend on the strike. GJ Lemma 5.1 (§5.3) takes $\alpha$ linear in $\sqrt{\theta(t)}$ for a monotone interpolation $\theta(t)$ of ATM total variance, which makes the ATM price only nearly consistent with $\theta(t)$. Here $\alpha$ is chosen so that the ATM call equals the Black ATM price $\operatorname{erf}(\sqrt{\theta(t)/8})$ at the ATM total variance $\theta(t)$ interpolated linearly in $t$ between $a_i^2$ and $a_{i+1}^2$. If $a_{i+1}=a_i$, the weight falls back to linear in time. Any weight that increases from 0 to 1 would keep the guarantee. This one keeps ATM total variance exactly linear in time. Since $\operatorname{erf}(\sqrt{\theta/8})\approx\sqrt{\theta/(2\pi)}$ for small $\theta$, GJ's weight is its short-maturity limit. A weight linear in $t$ would bias interpolated ATM vols low, because the ATM call grows like $\sqrt{t}$.

- A convex combination keeps every strike condition.
- Obligation 4 gives $c(T_i,\cdot)\le c(T_{i+1},\cdot)$, so $c$ is nondecreasing in $t$.

This is the interpolation argument of GJ Lemma 5.1. `Surface.iv` inverts the blended price between $w_i(k)$ and $w_{i+1}(k)$, which bracket it, by Newton steps on the log price from the lower end, kept inside the bracket.

**Refinement.** `refine`, which `fit` calls by default, adds no obligation either: it builds a new `Surface` whose inserted slices are ordinary slices, so the constructor certifies them and their adjacent pairs like any fitted expiry, and the blend above then applies across the shorter sub-gaps. Inserted slices that fail are repaired in floating point and certified again; the repair, as for fitted slices, decides nothing.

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

- `Violation`: the exact spline provably breaks a necessary condition. On a cell (obligations 1, 2 and 4) the exception's $k$ is a witness, where an end ordinate, a value of the polynomial, is negative; for reversed tail slopes it is $\pm\infty$. A failed wing (obligation 3: a breached Lee bound, a negative outward slope or a failing wing quadratic) is reported at the end knot where the wing starts; the conditions hold there and fail beyond it, so that $k$ is not a witness.
- `Inconclusive`: subdivision stopped at depth 9 ($2^{-9}$ of a cell) without either a proof or a witness. This happens for example near a tangency, such as a density touching zero.

Both exceptions subclass `Rejected`, and `Surface` refuses both. The certificate is sound but not complete: a rejection is not a proof of arbitrage. Invalid input raises plain `Rejected`.

Obligations 1–3 are proven per slice and obligation 4 per adjacent pair, each with that slice's or pair's own common denominators. Each proof is a function of the exact rationals that the stored floats denote, so proofs are cached on those floats: a slice or pair already proven is not proven again. Only proofs are cached; a failure raises every time, with the position of its slice in the current call.

The numerical proposal in `repair.py` uses linearized cuts and a more conservative tail condition ($Q'(0)\ge0$). It never decides acceptance.

## Outside the scope

- **Floating-point evaluation.** `Basis.at` agrees with the rational spline to about $10^{-13}$ relative (`tests/test_certificate.py`).
- **IV inversion.** The IV accessor is only round-trip tested. Use `Surface.otm` for out-of-the-money prices: computing call minus intrinsic in the money loses relative precision.
- **Range and assumptions.** The proof does not cover maturities past the last expiry, discrete dividends, stochastic rates, or executable spreads.
- **Rounding.** Parameters rounded during serialization must be certified again.
