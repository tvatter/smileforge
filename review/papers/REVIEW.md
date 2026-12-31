# Review of the two volatility papers

December 31, 2026, by Claude for Thibault Vatter. Three readings: a senior
editor, a professor of mathematical finance and a practitioner. Replacement
texts for both papers are in [text](text), the scripts behind the numbers in
[checks](checks).

Both papers are mathematically correct, and neither is ready to send. This
review covers *Interpolating Volatility Smiles between Expiries without
Arbitrage* (the averaging paper, with its supplement) and *Fit, Repair, Certify,
Interpolate* (the certified-surfaces paper), as they stand on `main` at commit
d47f142.

## Verdicts

| Reader | Averaging paper | Certified surfaces |
| --- | --- | --- |
| Senior editor | Revise before sending. The question is clear and the theorems lead. But half of nearly every table of results is about the volatility at the money, which is not the subject. The abstract has about 350 words where SIAM allows 250, and the disclosure on AI reads "TBD". | Not ready. The idea is good and simple: repair any spline fit, then prove the result. The paper also sells a fit, a comparison with CVI and a rule from the other paper. Eight references still read "XX". |
| Professor of mathematical finance | Strong. I derived every statement again and found no error. The theorem for every power, the sharp bound and the impossibility at equal strike deserve publication. One idea explains all of them, and Section 3 does not say so. | Correct. The lemmas are elementary, which suits their purpose. The certificate is the contribution. An exact certificate for raw SVI smiles already exists and is not cited. |
| Practitioner | I would use the shape. My desk sets its own volatility at the money, with its own clock and its own events. So I need to know how wrong it may be before the shape stops mattering, and one figure can tell me. | I would use the certificate. My first question is how far the repair moves my marks, and the text does not say. Then I would ask what I get on a day when the surface is rejected, and when the local volatility becomes smooth enough to use. |

## What to do first

In order of importance. Items 1 to 6 are about the averaging paper, 7 to 9 about
the certified surfaces, 10 about both.

1. **Finish the simplification of the averaging paper.** Leaving out the trading
   clock and the power of time was right. The interpolated half of the tables is
   a clock and a law, too, so it belongs in the supplement. One figure can take
   its place (below).
2. **Say what the tables test of White's rule:** the shape that it gives, with
   your volatility at the money. Two sentences are enough. The claim in line 144
   has to change.
3. **Say which quotes were used before, and what became of the claims fixed in
   advance.** It helps you: the comparison that you keep was itself fixed in
   advance, on the sparse chains of two indexes and on the stocks, and there it
   held every time. The four-expiry chain came later, and the text should say
   so.
4. **Rewrite the abstract:** at most 250 words, with the condition and the size
   of the gain.
5. **Cite Lucic's rule of 2022.** It is the same rule as "equal probability" in
   Table 1.
6. **Turn inequality (2.6) into a numbered corollary.** It is a remark inside a
   paragraph, and the other paper rests on it.
7. **Give the certified-surfaces paper one subject:** repair and certify any
   spline fit. Move LSCW to an appendix, or to a paper of its own.
8. **Correct its claim of novelty.** Cite the exact certificate for raw SVI
   smiles, and two methods that remove or avoid arbitrage after a fit.
9. **Print what a desk asks first:** how far the repair moves its volatilities.
   I measured it, and the answer is good: with CVI, 99% of the quotes move by at
   most 0.5 basis points. And say what to publish on a day of rejection.
10. **Your own homework:** read every cited work, write the disclosure on AI,
    and post the averaging paper on arXiv before the other one is sent anywhere.

## The one question that the simpler paper must still answer

![Error of the prices against the error of the volatility at the money](figures/atm-error.png)

*S&P 500, four monthly expiries kept, 126 days from July to December 2025,
hidden expiries beyond two weeks, smiles by CVI. The volatility with its error
is clipped to the range of its two neighbors, as in the paper. Script:
[checks/atm_error.py](checks/atm_error.py).*

How wrong may the volatility at the money be before the choice of the rule stops
mattering? Here both rules get the observed one plus the same error. Equal
strike is closer only to the right of the crossing, where its flat skew hides a
part of the error. The usual interpolation is there on average, which is why the
usual rule wins on two chains of the S&P 500 in Table 4. On the other chains the
crossing is at about +10 basis points (monthly) and +13 (factor 2.2). At the
factor 5 rays win up to the +30 that I tried.

## How the two papers fit together

One paper says what to do between the expiries, the other what to do at them.
The second rests on the first: its Theorem 1 is Theorem 2.3 with inequality
(2.6). So the averaging paper has to be public before the other one is
submitted. A referee will read both, and six points need attention first.

| Point | Averaging paper | Certified surfaces | Suggestion |
| --- | --- | --- | --- |
| "Averages along rays" | of V (ρ = 1) | of V² (ρ = 2) | Name the quantity every time: "V along rays", "V² along rays". |
| The loss on the S&P 500 | Comes from the at-the-money volatility, "not from the rays" (Section 4.2) | "The price of the guarantee" (line 1235) | The first is right for both. On the full S&P 500 chain, your supplement has averages of V² along rays at 0.170 against 0.167 with the interpolated volatility, and at 0.014 against 0.016 with the observed one. |
| Mass at zero | Allowed: the price may vanish (Section 2.1) | "Does not treat mass at zero" (line 500) | Say that it allows such mass, and that the average creates none if the two slices have none. |
| Example of a negative density | −0.7%, without a picture | −0.55%, with a picture | One example and one picture, in the averaging paper, computed on the exact smiles. |
| The power | Recommends ρ = 1; the errors with ρ = 2 are 31% higher on average, given the volatility at the money | Uses ρ = 2 | Say why: with V² the wings need no test, and nothing has to be compared across two slices. |
| At the money | "Volatility at the money", 74 times in the article | "ATM" | Define ATM once and use it in both. |

**Journals.** The *SIAM Journal on Financial Mathematics* remains the right
place for the averaging paper. The author pages that I could read give no page
limit for it, and [at most 250 words for the
abstract](https://epubs.siam.org/journal-authors). At 39 pages it is long, and
the section notes say where to cut.

For the certified surfaces, *Quantitative Finance* is the natural home. It
published the papers of Fengler, of Gatheral and Jacquier, and of Mingone that
the text builds on. The *Journal of Computational Finance* fits too: its
publisher asks for [at most 10,000
words](https://www.risk.net/static/risk-journals-submission-guidelines), and the
text has about 8,000 without its tables and captions. *Risk* takes [at most
5,500 words](https://www.risk.net/node/1496595), so only a short version on
repair and certificate would do there, as an answer to the CVI article of
February 2026.

## What was checked, and what was not

- **Read in full:** both papers, the supplement, both bibliographies, and the
  descriptions of pull requests 17 to 20. All of it was typeset with other
  fonts, without an undefined reference.
- **Derived again:** every theorem, lemma and proposition of both papers, by
  hand and with my own algebra, not with the scripts of the repository.
- **Computed again from their descriptions:** the worked examples of both
  papers.
- **Compared:** the numbers in the text with the tables, by hand for the main
  claims.
- **Run, to support three findings:** your present code on the 126 days of the
  S&P 500 from July to December 2025. For the averaging paper I changed only the
  volatility at the money: its clock, its law, and its error. For the certified
  surfaces I measured how far the repair moves the volatilities, and whether it
  adds noise. You said that no rerun was needed, and nothing else was run.
- **Not checked:** the quotes of 2023, 2024 and 2026, the Nasdaq-100, the
  Russell 2000 and the single stocks, which I do not have. The timings of the
  certified surfaces were not measured again.
- **Sources:** I opened the pages linked in this review. I could not open
  Klassen's slides, the CVI paper, White's document or Lucic's note. For White I
  rely on your equation (3.1), and for Lucic on an extracted text.

## Interpolating Volatility Smiles between Expiries without Arbitrage

The theorems are right, the question is clear, and the text is simpler than a
week ago. What still needs work is the evidence, the abstract, and what the text
says about its own history. Line numbers refer to `averaging-smiles.tex` at
d47f142.

### Findings, most important first

#### 1. The simplification stops halfway

You took out the trading clock and the power of time so that the paper is about
the rays. I agree with that cut. Time enters the rule only through the
volatility at the money, the theorem holds for every nondecreasing choice of it,
and a better clock helps every rule.

For the same reason the *interpolated* volatility at the money should go. It is
a clock and a law, too: calendar days, and a total variance that is linear in
time. It takes up half of Tables 4, 6, 7, 8 and 9 and about 26 sentences in
Sections 4 and 5. And it is not neutral. On the four-expiry chain of the S&P 500
it is too high at 71% of the hidden expiries, by 16 basis points on average
(line 915). Equal strike makes the skew too flat, which hides a part of this
error, so on that chain the rule with the wrong skew comes out ahead.

One question about it does belong in the paper. Nobody knows the observed
volatility in advance, so a referee and a desk will both ask how wrong it may be
before the choice of the rule stops mattering.

**Evidence.** I ran your present code on the S&P 500 from July to December 2025,
with CVI. Both rules get the observed volatility at the money plus the same
error, between −20 and +30 basis points.

| Chain | V along rays is closer | Its error against equal strike, if the volatility is exact (95% interval) | Error of the usual interpolation, on average |
| --- | --- | --- | --- |
| four monthly expiries | up to about +14 bp | −82% (−88% to −76%) | +21 bp |
| monthly | up to about +10 bp | −66% (−79% to −46%) | +17 bp |
| factor 2.2 | up to about +13 bp | −79% (−83% to −74%) | +1 bp |
| factor 5 | at every error that I tried | −76% (−81% to −72%) | +35 bp |

So on these days rays win if the volatility at the money is about right or too
low, whatever clock it comes from. They lose if it is clearly too high. On
average the usual interpolation is, on the two chains of the S&P 500 where the
paper reports a loss.

**Fix.**

1. **Main tables with the observed volatility only.** Then every table has one
   message: the same volatility at the money, another shape.
2. **One figure** with the error on the horizontal axis, like the one in the
   overview, and a paragraph that still names the two losses, 14% and 16%. A
   referee who finds them only in the supplement will ask why.
3. **The interpolated halves in the supplement**, in one section.

The figure needs one more run, with the same smiles. My 126 days with two rules
took about ten minutes on two cores. The texts are in
[text/averaging](text/averaging).

**The clock and the power of time** can become a short note of their own. They
matter in practice, for every rule: on these days, counting trading days alone
lowers the errors of the usual rule by 7% to 57%. And there is some theory for
the power of time. The numbers and a lemma are at the end of the texts for this
paper.

#### 2. Say what the tables test of White's rule

Your equation (3.1) is White's rule with its own volatility at the money, as
line 1771 says. The tables give it the paper's volatility instead, and solve for
its weight (line 823). That is right for a comparison of shapes. But a reader
will take Table 7 for a test of the published rule, so the text has to say what
it is.

**One claim goes too far:** "White's rule is also no more accurate than the
usual rule in many of our tests" (line 144). As published, his rule does better.
In trading days, on the S&P 500 from July to December 2025, its errors are 32%
to 55% below those of the usual rule. (I tested your equation (3.1), between two
expiries. White puts a spline through four.) What Tables 4 and 7 do show is
about the shape: given the volatility at the money, his rule is farther from the
quotes than equal strike in 5 of your 12 rows.

A reader who knows the version of December 28 will also ask why your errors were
4.8% above White's then and are 52% below now. The reason is the same: then both
rules had White's own volatility at the money, and now both have that of the
hidden expiry.

**Fix.** Two sentences in Section 4.5: [white.tex](text/averaging/white.tex). In
line 144, the claim about the shape, or nothing.

#### 3. The text no longer says which quotes were used before

The version of December 28 had a paragraph on claims fixed in advance: 54 tests,
and four failed claims. It is gone, and with it your best answer to a referee
who suspects that the rule was picked on the data. The comparison that you keep
was among these claims. Before you requested the quotes, your protocol claimed
errors at least 10% below those at equal strike, with the volatility at the
money of the hidden expiry, on the two sparse chains of the Nasdaq-100 and the
Russell 2000 and in two designs on single stocks. All of it held. The errors
were 38% to 76% lower on the indexes and 12% to 39% on the stocks.

The same paragraph has to say what does not flatter the rule. It was chosen with
the quotes of the S&P 500 from January to June 2025 in view, and they are in
your sample. The first claim failed: with a total variance linear in trading
time, rays had errors 7% and 13% above those of the usual rule on the sparse
chains of the S&P 500 in 2023 and 2024. And the limit of two weeks came after a
loss below it, on the quotes of early 2025. The repository is public, so an
editor who looks will find all this. It is better told by you.

**Fix.** One paragraph in Section 4.1. A draft:
[history.tex](text/averaging/history.tex). Link `protocol.md` by its commit.

#### 4. The abstract promises more than the tables show

- It has about 350 words, and SIAM allows
  [250](https://epubs.siam.org/journal-authors). The paper's own idea arrives in
  sentence 8 of 15.
- It says without a condition that the usual rule "is also inaccurate". But with
  the interpolated volatility, which is part of the usual rule by your
  definition, that rule has the *smallest* error of all your rules on the
  four-expiry and the monthly chain of the S&P 500 (0.807 and 0.558, Tables 4, 6
  and 7).
- The condition "given the volatility at the money" comes in sentence 14, where
  a reader may not notice how much depends on it. With that volatility the rule
  at equal strike is no longer the usual rule (line 822).
- It gives no size for any gain.

**Fix.** The [new abstract](text/averaging/abstract.tex) has 244 words, or 219
without its last sentence, which needs the new figure. It states the condition
plainly and gives the size of the gain.

#### 5. The closest competitor has a source that you do not cite

Averaging the strikes at equal probability needs no condition on the smiles at
all. With the observed volatility it is significantly closer to the quotes than
your rule in 2 of 12 rows, both monthly chains, and farther in 8. So line 1005,
"the closest to the quotes, or nearly so", is right once the tables have only
this volatility. With the interpolated one it is closer in 6 rows and farther in
5.

The rule is also in [Lucic's note of March
2022](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4059511), *A Variation
on the Theme of Carr-Pelts*. He averages, at equal probability u, the part of
the mean that comes from prices below the u-quantile. Its derivative in u is the
quantile, that is, the strike, so the two rules are the same. I computed both
for two skewed laws, and the prices agree at five strikes. Table 1 rightly
credits Gope and Fries (2011), but a referee who knows Lucic's note will miss
it.

**Fix.** Cite the note in Table 1. The introduction already says that this rule
is closer in some tests and that it tilts flat smiles, and that is fair.

#### 6. One idea explains every theorem, and Section 3 does not say so

Take any coordinate and any averaged quantity X. At a fixed value of the
coordinate, the absence of butterfly arbitrage reads X″ + E(X, X′) ≥ 0 for some
function E. Where E is concave, averages are safe. Where E is convex in some
direction, there are two smiles whose averages all fail. The text says this for
rays, after Theorems 2.3 and 2.4. For the other coordinates it stands only in
Appendix C, under the words "Averages fail where *E* is convex". So Theorem 3.1
and Proposition 3.2 read as separate facts, although they are the same one.

| Averaged quantity, at equal | E at slope zero | Mixed derivative there | So averages |
| --- | --- | --- | --- |
| V, on rays | V | 0 | are safe under (1.3) |
| V, at equal delta (θ = ±½) | V | −4θ | can fail at every delta |
| V², at equal strike | 2 | 2k/V⁴ | can fail at every strike but the money |
| V, at equal strike | 1/V, convex in V | 4k/V³ | can fail at every strike |
| log σ, at equal k/√T (White) | 1/σ², convex in log σ | 4k√T/V² | can fail at every strike |
| call price, at equal strike | 0 | 0 | are always safe |
| normal volatility, on its rays | V | 0 | are always safe |

**Fix.** State it as a proposition in Section 3.1, with this table. It answers
the question that every reader has, *why rays?*, in half a page: they are the
only member of the delta family for which the mixed derivative vanishes. The
statement: [one-function.tex](text/averaging/one-function.tex).

#### 7. The inequality that the other paper needs is hidden in a paragraph

Inequality (2.6), −k(V²)′ ≤ 24 for averages of V², is the one that a desk can
check at a glance, and Theorem 1 of the certified surfaces is this inequality.
It has no theorem number, and it comes after ten lines about h and the weaker
condition (2.5). For ρ = 2 the bound 36 of Table 1 is sharp only where V² = 12.
Everywhere else (2.5) allows more, so 36 is the worse one to show.

**Fix.** A corollary right after Theorem 2.3: V² − kVV′ ≤ 24 for averages of V,
and −k(V²)′ ≤ 24 for averages of V². Move (2.5) to the appendix, and use the
corollary in Table 1.

#### 8. It is long, and two pictures are missing

- The largest cut is that of finding 1: half of five tables, and about 26
  sentences.
- The main results appear three times: in the bullets of the introduction, in
  Section 4, and in Section 5. The introduction alone has about 2,000 words,
  without its table and figures.
- The caption of Table 1 has about 175 words. It defines what a guarantee is,
  which belongs in the text.
- The paragraphs on single stocks (Section 4.6) have about 500 words and 32
  numbers. Keep the right half of the table and three sentences: rays are closer
  in every row; much of the gain before announcements is Tesla's; and across an
  announcement nobody should interpolate the volatility at the money, because
  with either rule the prices are then about 3 half-spreads off.
- No figure shows the arbitrage that the paper is about. Draw the density that
  the usual rule gives between two smiles, below zero, next to the one along
  rays. The other paper has such a picture.
- Figure 1 averages over days, so errors of opposite sign cancel. On the
  Nasdaq-100 and the Russell 2000, equal strike never leaves the median spread,
  and a reader concludes that the usual rule is good enough. Add one hidden
  expiry of one day, with its quotes and both smiles, as in the version of
  December 28.

#### 9. Three statements that a referee will question

**"For most underlyings they are" (line 73).** This counts names: 825 of 5,384
have weekly expiries. The names with most of the volume are among the 825, so by
volume the opposite holds. Line 75 gives the other names four monthly expiries
at a time. The Options Industry Council says [at least
four](https://www.optionseducation.org/referencelibrary/faq/leaps-and-expiration-cycles),
and many large names also list options that expire in the following Januaries.

**White's rule "adds arbitrage" on 92% of the days (line 142).** This is true
and says little. Between all expiries of the S&P 500, the later volatility is
too low for 2,588 of 47,572 pairs. The median of these falls rounds to 0.00
basis points, and the largest is 24. Give the median size next to the 92%, or
count only falls above a tenth of the half-spread. Likewise, the 128 basis
points of line 1115 are on a chain where half the spread is about 354. Your real
argument does not need these counts: one check of each smile settles every date.

**The usual rule can be checked, too.** On December 28 the paper said that Le
Floc'h (2026) gives sufficient conditions on the two smiles under which the
usual rule has no arbitrage. The present version cites him only for his
counterexamples. A referee from the field will object to this first. Bring the
sentence back, and answer it with Theorem 3.1: no check of the value and the
slope alone can do this at equal strike.

#### 10. What only you can do before it is sent

The section "Disclosure on AI use" reads "TBD". [SIAM's
policy](https://epubs.siam.org/artificial-intelligence) asks for this section in
every submission, with a sentence in which the authors take responsibility for
all content. It also requires that the authors have read every work they cite.
The header of `references.bib` says that the cited passages were looked up with
Claude Code, mostly in preprints, and that one text was never opened. That file
is public, and so is the longer draft of the section that you removed on
December 27.

**Fix.** Read the 45 cited works, or cut those that you do not need. Then write
the section yourself, and correct the header of the file.

#### 11. What a desk would still want

- **A hedge.** With the weight held fixed, a small change of a smile moves the
  volatility in between by explicit factors, and I checked the formula to six
  digits. It tells a trader which listed strikes hedge an unlisted one. One
  remark is enough, and there is a draft: [hedge.tex](text/averaging/hedge.tex).
- **Where it matters in money, and early.** Section 5 has the best numbers for
  this: 13 basis points between the two rules for a variance swap, where half
  the spread of its options is worth 39, against 49 and 37 basis points of error
  in the local volatility. A practitioner wants them in the introduction. They
  say who needs the rule: whoever builds a local volatility, not whoever quotes
  one vanilla price. (The 13 basis points are with the interpolated volatility.
  Two rules that share the volatility at the money should differ by about as
  much with another one: your protocol has 12 and 14 with the power of time.)

### The mathematics

I derived all of it again, with my own algebra and with numbers of high
precision, not with the scripts of the repository. **I found no error.** Nothing
below needs a correction, and the last column has only options.

| Statement | What I checked | Option |
| --- | --- | --- |
| Lemmas 2.1 and 2.2 (smiles read along rays, density on a ray) | The formula for the density, and the limits that make every ray meet the smile once | – |
| Theorem 2.3 (the guarantee) | The second derivatives of E, exactly for ρ = 1, 2, 3 and in numbers for other powers; that the region of the condition is convex; the condition for the wings; the order in time | Add the corollary of finding 7. |
| Inequalities (2.5) and (2.6) | That (2.5) follows from (1.3), with equality only at V² = 4(ρ + 1) | – |
| Theorem 2.4, Propositions B.3 and B.4 (the bound is sharp, powers below one fail) | The two smiles built from straight lines, and the limit 24 for ρ = 2 | – |
| Corollary 2.5 (all dates) | The three cases, before, between and after the listed expiries | – |
| Theorem 3.1 (equal strike, equal delta) | The second derivatives at slope zero, and the completion to whole smiles | It can say more. For averages of V, or of any power below V², at equal strike, E is convex in X itself, so the average can fail at the money too. V² is the smallest power for which it cannot. This is a small point in favor of the usual rule. |
| Proposition 3.2 (White) | The proof, and the version with the usual volatility at the money | – |
| Proposition 3.3 and (3.2) (the skew) | The chords, every factor of Table 2, and the bound 1.46 halfway | – |
| Theorem C.1 (any rule at equal strike) | All four steps | This is the result that a mathematician will remember. Give it one more sentence in the introduction. |
| Theorem D.1 (normal volatility) | The map of the proof, the powers from −1 on, and the counterexample below −1 | – |
| Section 2.4 (local volatility) | Both forms of the formula | – |

The examples hold as well: the probability of −0.7% between 77.5% and 84% of the
forward (I get −0.67%), the bound of 490% at one year, the value 599, and the
tilted flat smile of Section 4.4 (19.2%, 20% and 20.7%).

### Section by section

| Part | What it does | Verdict | Change |
| --- | --- | --- | --- |
| Title | Names the problem and the property | Good | Keep |
| Abstract | Sells the rule | Too long, and too strong without its condition | Replace (finding 4) |
| 1 Introduction | Question, known rules, the rule, results | The order is right, and Table 1 is very useful | Shorten the last page, which repeats Section 4. Put money first (finding 11). |
| 2.1 Smiles and rays | Reads a smile along rays | Excellent. Lemma 2.1(b) does much work in one line. | – |
| 2.2 The theorem | The guarantee and its bound | Excellent. The idea of the proof stands where a reader wants it. | Corollary for the two powers, (2.5) to the appendix (finding 7) |
| 2.3 The condition on market smiles | Shows that the bound is far away | The tangent picture is the best sentence of the paper for a desk | Move the paragraph on events and defaults to the appendix |
| 2.4 All dates | Before, between and after the expiries, a recipe, the local volatility | Exactly what a practitioner needs | Add the hedge (finding 11) |
| 3.1 Equal strike and equal delta | Why other coordinates fail | Strong, and the example is right | Open with the idea of finding 6. The two opposite slopes can then go. |
| 3.2 The skew | Why rays are accurate | Elegant: one small table predicts the experiments | – |
| 4.1 Design | Data, fits, rules, chains, errors | Clear, but one volatility at the money is enough | The new paragraph on this volatility, and the history of the choices (findings 1 and 3) |
| 4.2 Against the usual rule | The main experiment | The right half of Table 4 is the main result. The paragraph on the two errors that cancel is good, and a figure says it faster. | The right half only, then the figure (finding 1) |
| 4.3 Do the rays follow the skew? | Tests the prediction of 3.2 | The best empirical section: theory first, then a figure that agrees | – |
| 4.4 Closest rule with a guarantee | Five published rivals | Fair, and clearer with one panel | The lower panel only (finding 1), and one more source (finding 5) |
| 4.5 What the guarantee costs | Three rivals without a guarantee | "What it buys" holds the main argument, one check for every date | The lower panel only (finding 1), two sentences on White (finding 2), sizes next to counts (finding 9) |
| 4.6 Two weeks and events | Where rays do not help | Honest, and too dense | Half as long (finding 8) |
| 5 Discussion | Limits, and advice | Honest and complete. "Which we leave open" (line 1223) is the right thing to say about the volatility at the money. | Shorten what it says about the interpolated volatility (lines 1214 to 1223) |
| Appendices A to E | Proofs | Right place, right level | Shorter C and D once finding 6 is in the text |
| Supplement | Robustness, products, methods | Good, and easy to search | One section takes the interpolated halves of the tables (finding 1) |

## Fit, Repair, Certify, Interpolate

The method is sound and useful, and the certificate is the best idea in the two
papers for a bank. The text buries it under a fit and a comparison. Line numbers
refer to `certified-surfaces.tex` at d47f142.

### Findings, most important first

#### 1. It has three subjects, and the new one is hidden

The title has four verbs. Only on page 2 does the text say "New here are the
repair and the certificate" (line 182). Before that, the abstract has spent its
last sentence on the speed of LSCW against CVI. LSCW has a section, a figure and
the longest paragraph of the results. And line 1255 argues against giving it so
much room: what separates the fits "is the objective, more than the
parametrization".

**Fix.** One subject: *any spline fit can be turned into a certified surface*.
P-splines and CVI are the right two examples, a naive fit that needs much repair
and a careful one that needs little. LSCW becomes an appendix, or a short paper
of its own. Then the title can lose two verbs, for example *Certified
Arbitrage-Free Volatility Surfaces from Spline Fits*.

#### 2. The claim of novelty needs four citations, and then it holds

| Work | What it does | Where it belongs |
| --- | --- | --- |
| Robert Martin's result in [Coelho's library in Lean](https://arxiv.org/pdf/2606.01356) (2026) | Decides exactly, by signs of polynomials in the five parameters, whether one raw SVI smile has butterfly arbitrage. The proof is checked by a computer. | Lines 131 and 238. This is the closest relative of your certificate. |
| [Chevallier, De Marco and Lévy-dit-Vehel](https://arxiv.org/abs/2501.12195v2) (2025) | Remove the arbitrage from finitely many option prices, by optimal transport | Line 233, next to Cohen, Reisinger and Wang |
| [Zetocha](https://www.risk.net/cutting-edge/7959188/volatility-shape-shifters-arbitrage-free-shaping-of-implied-volatility-surfaces) (*Risk*) | Changes a whole surface without creating arbitrage, by transport maps | The same place |
| [Corlay](https://arxiv.org/abs/1306.0995) (*Journal of Computational Finance*, 2016) | Uses B-splines for smooth implied volatility surfaces without arbitrage, through the density | Line 210, among the splines |

What remains is still new, as far as I can find: a *whole* surface, of
*flexible* smiles, proved free of arbitrage at every strike and date, from the
numbers that are stored. A paragraph that says this:
[new.tex](text/certified/new.tex).

#### 3. It does not yet fit the averaging paper

- Eight references read "XX". The numbers are at the end of the texts for this
  paper.
- It averages V², and the other paper recommends V. The reason is good, and it
  is missing. With V² the condition concerns each slice alone, and it always
  holds where the total variance rises away from the money, so the wings need no
  test. With V, the test of one slice depends on where its neighbor becomes
  straight. Line 1240 says that V is closer to the quotes, and not why it is not
  used.
- Line 1235 calls the loss of 1.3 to 1.4% on the S&P 500 "the price of the
  guarantee". It is not. On the full chain of the same index, the supplement of
  the averaging paper has averages of V² along rays at 0.170 against 0.167 with
  the interpolated volatility at the money, and at 0.014 against 0.016 with the
  observed one. The loss comes from that volatility, as its Section 4.2 says.
  Once the averaging paper compares shapes only, do the same here, or cut the
  comparison and cite it.
- Line 500 says that the averaging paper "does not treat mass at zero". It
  allows it (Section 2.1). What it does not say is that averages create none,
  and your two sentences prove exactly that.

#### 4. The motivation promises more than the result gives

The reason to care is the local volatility: on 482 of 496 days, the fitted
slices of CVI allow none at some strikes. The violations themselves are not
worth their trading cost, as line 146 says honestly. But after the repair, the
local volatility between two expiries is above four times the implied one at 2.4
to 3.6% of the strikes (line 1169), and the conclusion calls a smooth one an
open question. A reader who came for the local volatility leaves disappointed.

**Fix.** Say in the introduction that the local volatility then *exists*, and is
not yet smooth. And add a second reason, which you deliver in full: **proof for
model validation**. A certificate can be checked again by anyone, from the
stored numbers alone, and most of the code that it rests on is two short files,
`exact.py` and `filter.py`, of about 600 lines with their comments. I know of no
other method for flexible smiles that offers this to an auditor, and the text
never says it.

#### 5. The question that a desk asks first has a good answer, and the paper does not give it

**How far does the repair move my volatilities?** The text gives errors at
held-out quotes, and says that 99.8% of the quotes stay inside the spread. It
never gives the move itself. I measured it with your code, on all quotes of the
S&P 500 from July to December 2025 (126 days, 1.4 million quotes, the four fits
of the paper).

| Fit | 99% of the quotes move by at most | 99% near the money, by at most | Largest move | Largest move, in half-spreads |
| --- | --- | --- | --- | --- |
| CVI | 0.5 bp | 0.05 bp | 62 bp | 0.6 |
| CVI, optimized | 1.8 bp | 0.3 bp | 126 bp | 0.9 |
| LSCW | 12 bp | 0.8 bp | 803 bp | 4.2 |
| P-splines | 21 bp | 1.1 bp | 2,995 bp | 2.9 |

Near the money means within one standard deviation. The median move is below
0.03 basis points for every fit. This table is the best argument of the paper
for a desk: with CVI, the repair moves no quoted price by a full half-spread. It
also says that a careful fit needs little repair, and that LSCW needs much more
than CVI.

**Does the repair make my marks jump when the quotes jitter?** No, and one
sentence can say so. You were right to cut the stability test: when every mid
price is drawn again between its bid and its ask, all four fits move by about
the same, 0.09 to 0.10 half-spreads, so it does not compare them. But the repair
adds nothing to this. On 14 days of the same half-year, the average move falls
slightly for every fit, for example from 0.0848 to 0.0846 for CVI and from 0.101
to 0.095 for the P-splines.

**What do I publish when it is rejected?** Line 564 says that none is published.
A desk must show something. Say what: the last certified surface, moved to
today's forward and volatility at the money and certified again, for example.
And say here, not only in Section 6, that with the metric of the fit it never
happened in 66,924 fits.

#### 6. The comparison with CVI will be attacked first

- The CVI of the paper is your own code (line 1103), and the abstract ends with
  how much faster LSCW is. The author of CVI is a natural referee. Take the
  speed out of the abstract, write "our implementation of CVI" next to every
  time, and send him the draft before you submit it.
- "Repairing CVI was also cheaper than constraining it further" (line 1209)
  rests on an earlier version of the code. Your own comment above it says "Not
  run again". Run it again or cut it.

#### 7. The evidence is a third of the text, and hard to read

Section 6 has about 2,600 words of the paper's 7,900, and most numbers are in
sentences. Data, protocol and settings take 1,100 of them before the first
result: move them to an appendix. On the S&P 500 the column "Strikes" of Table 2
no longer separates the fits, since the errors there are 0.0008 to 0.0048
half-spreads. One sentence can replace it, and the table of finding 5 can take
its place.

#### 8. The example of Figure 2 mixes two errors

The usual rule gives a probability of −0.55% to prices between 82.7% and 86.5%,
but between two *fits*. Between the true smiles of the same example I get
−0.31%, between 83.1% and 86.3%. So almost half of the printed number comes from
the fits. Use the true smiles, or the example of the averaging paper.

#### 9. Small things of form

- The abstract has bullets and a citation. Most journals want one plain
  paragraph.
- Two columns and "Working note" are fine for arXiv, not for a submission.
- `docs/certificate.md` was deleted in pull request 20, and `AGENTS.md` still
  links it twice, once as the place of the proof of the filter's error bound.

### The mathematics and the numbers

I derived the statements again and **found no error**. The certificate proves
what the text says that it proves.

| Statement | What I checked |
| --- | --- |
| Lemma 1 (cells) | The formula Q = 16f²g, and that its degree is at most 10 |
| Lemma 2 (wings) | The three numbers Q₀, Q₁, Q₂, the limit of d₁ and d₂, and both directions of the equivalence |
| Lemma 3 and Propositions 1 and 2 | The order in the wings, the jumps of the second derivative at the knots, and that no mass at zero appears |
| Theorem 1 | It is Theorem 2.3 of the averaging paper for ρ = 2, with inequality (2.6) |
| The certificate | The bound after nine halvings, and the constant 2⁻⁴⁵ of the filter |
| The remark on CVI (end of Section 2) | That d₁d₂ > 1 at the end knot makes the condition on Q₁ follow. I proved it, and tried 16,147 random cases without a violation. |

The numbers in the text agree with the tables in every place where I compared
them. The example of Figure 2 is the only number that I would change (finding
8).

### Section by section

| Part | What it does | Verdict | Change |
| --- | --- | --- | --- |
| Title and abstract | Four steps and a comparison | Neither says what is new | Finding 1. A new one: [abstract.tex](text/certified/abstract.tex). |
| 1 Introduction | Four wishes of a desk, the gap, the steps, related work | The four wishes are an excellent opening. The gap is honest. | Say what is new on page 1. Existence, not smoothness, of the local volatility (finding 4). Four citations (finding 2). |
| 2 Spline slices | Defines the class and the exact conditions | Right, clear, and short enough | – |
| 3 From slices to surfaces | Order, averages along rays, Proposition 2 | Good. "What the bound excludes" is what a reader wants to know. | The eight XX, the reason for V², the sentence on mass at zero (finding 3) |
| 4 Repair, certify, interpolate | The method | The best section: every claim has its limit next to it, for example "We claim neither convergence nor…" | What to publish after a rejection (finding 5) |
| 5 The LSCW slice | A new fit | Well written, and in the wrong place | Appendix, or a paper of its own (finding 1) |
| 6 Numerical evidence | Removal, cost, between the expiries, LSCW, thin markets | Careful and complete. The order hides the main result. | Start with "What the steps remove" and the size of the moves. Data and settings to an appendix (findings 5 and 7). |
| 7 Conclusion | Summary and limits | The limits are honest | One sentence on model validation (finding 4) |

## Line edits

These are single sentences that I would change whatever you decide on the
findings. Longer passages are in [text](text). Line numbers refer to commit
d47f142.

### Averaging paper

| Line | Now | Better | Why |
| --- | --- | --- | --- |
| 65 | Neural networks … "take minutes to calibrate from scratch" | "take minutes to calibrate from scratch, or years of quotes to train" | One network can serve all days: see [Operator Deep Smoothing](https://arxiv.org/abs/2406.11520), which should be cited here. |
| 73 | "for most underlyings they are" | "for most underlyings, though not for the most traded ones, they are" | The count is by name. |
| 75 | "has four monthly expiries at a time" | "has at least four monthly expiries at a time" | So says the Options Industry Council. |
| 127 | "The most common one has neither property." | "The most common one has half of the first property, and not the second." | Two sentences later you say that it excludes calendar arbitrage. |
| 136 | "but nothing excludes arbitrage" | "but none of them excludes arbitrage" | As it stands, the sentence denies your own theorem. |
| 144 | "White's rule is also no more accurate than the usual rule in many of our tests." | "Given the volatility at the money, White's rule is farther from the quotes than averages at equal strike in 5 of our 12 tests." | The published rule does better (finding 2). |
| 235 | "What we add is the average in this coordinate" | "As far as we know, the average in this coordinate is new" | A claim of novelty needs the hedge. |
| 290 | "have errors 41% to 72% lower" | "have errors 41% to 72% below those at equal strike with the same volatility at the money" | Lower than what? By line 822 it is not the usual rule. |
| 469 | "Market smiles are rarely that steep." | "Between the quotes of our data no smile comes near the bound: the left side is less than 1." | You have the number, and it is far stronger. |
| 681 | "Nor does it help to leave averages and to stay at equal strike." | "Nor does it help to give up averages and stay at equal strike." | "To leave averages" reads like "to keep them". |
| 820 | "We mean averages of V along rays by *our rule* and by averages along rays where we name no quantity." | "*Our rule* is the average of V along rays, and ‘along rays' alone means this rule." | It takes two readings now. |
| 822 | "With another one we speak of averages at *equal strike*." | "With another volatility at the money we call it an average at *equal strike*." | "Another one" has no clear noun. |
| 832 | "cut to the range of its two neighbors" | "clipped to the range of its two neighbors" | The usual word |
| 895 | "in 12 of the 12 rows" | "in all 12 rows" | – |
| 904 | "falls from 2 to 5, depending on the index, to 1 to 2" | "falls from 2–5 to 1–2 basis points, depending on the index" | Four numbers and three times "to" |
| 1044 | "are 40% and 0.6% above ours" | "are 40% above ours" | One volatility at the money is enough (finding 1). |
| 1114 | "The failures are too small to trade on." | Put this sentence last, after the sizes | Evidence first |
| 1143 | "counted for each company by itself" | "counted per company" | – |
| 2086 | "TBD" | Your own words | Finding 10 |

### Certified surfaces

| Line | Now | Better | Why |
| --- | --- | --- | --- |
| 77–100 | Abstract with bullets | One paragraph: [abstract.tex](text/certified/abstract.tex) | It ends on speed, not on what is new. |
| 131 | "We know of no flexible method in implied variance that proves the conditions for the surface that it returns." | "Exact tests exist for single raw SVI smiles. For flexible smiles, we know of no method that proves the conditions for the whole surface that it returns." | Finding 2 |
| 149 | "allow no local volatility at some strikes" | Add: "The repair makes it exist everywhere, but not smooth." | Finding 4 |
| 182 | "New here are the repair and the certificate." | The same sentence, on page 1 | It is the most important one of the introduction. |
| 238 | "our certificate covers every strike of a fitted surface" | "our certificate covers every strike and every date of a fitted surface, for smiles of any shape that a spline can take" | This is what the others do not have. |
| 471 | "Our surface follows the same rule, but along rays." | "Our surface also averages the total variance, but along rays." | By the definition of both papers, the rule at equal strike is the usual rule. |
| 500 | "does not treat mass at zero, which the second half of (ii) excludes. This half persists:" | "allows mass at zero, which the second half of (ii) excludes. Averages create none:" | Finding 3 |
| 564 | "the surface is rejected, and none is published" | Add what a desk shows instead | Finding 5 |
| 607 | "as fits rarely come near it" | "as no fit of our tests came near it: the left side is at most 3.5 as fitted, against 24" | You have the number, in line 552. |
| 1157 | "Few violations are worth their trading cost" | Move up to the start of the paragraph on what the steps remove | An honest reader asks this first. |
| 1209 | "Repairing CVI was also cheaper than constraining it further" | Delete, or run it again | Finding 6 |
| 1223 | "a probability of −0.55% to prices between 82.7% and 86.5%" | "−0.31% … between 83.1% and 86.3%", between the true smiles | Finding 8 |
| 1235 | "the price of the guarantee" | "because the volatility at the money is interpolated, too \\citep\[Section 4.2 and Table SM1\]{vatter2026averaging}" | With the observed volatility, averages of V² along rays win on the full chain, 0.014 against 0.016 (finding 3). |
| 1251 | "This gap comes from the second half of 2025, when the coupling chosen on 2023 is too loose for LSCW" | Move to the appendix with LSCW | It explains a detail of a fit that is not the subject. |
| 1310 | "three steps, repair, certify and interpolate" | "two steps, repair and certify," and then the interpolation as a consequence | The interpolation is the theorem of the other paper. |
| 1322 | "Its local volatility exists, but is not smooth" | Keep, and say it in the introduction as well | Finding 4 |

## Text to paste

Every piece below compiles in place: I typeset both papers with all of them, at
commit d47f142. "XX" marks a number that needs your full sample. The corollary
and the proposition change the numbers of theorems and tables, so refer to
labels.

### Averaging paper

#### Abstract (244 words)

Replaces lines 27 to 46. The last sentence needs the new figure. Without it the
abstract has 219 words.

File: [text/averaging/abstract.tex](text/averaging/abstract.tex)

#### Corollary for the two powers

After inequality (2.6), before "The idea of the proof". Table 1 can then show 24
for both powers.

File: [text/averaging/corollary.tex](text/averaging/corollary.tex)

#### Why rays, in one statement

In Section 3.1, after the definition of the coordinate with the parameter θ.
Theorem 3.1 and Proposition 3.2 then need two sentences each: this proposition,
and Lemma B.1, which extends the two points to whole smiles.

File: [text/averaging/one-function.tex](text/averaging/one-function.tex)

#### The volatility at the money

Replaces the paragraph at line 830.

File: [text/averaging/atm-volatility.tex](text/averaging/atm-volatility.tex)

#### How wrong the volatility at the money may be

Replaces lines 907 to 920 in Section 4.2, and needs the new figure. On my 126
days the first "XX" is 14. All other numbers are the ones that you have now.

File: [text/averaging/atm-error.tex](text/averaging/atm-error.tex)

#### What was seen before

At the end of Section 4.1. Compare every sentence with `protocol.md` before you
use it.

File: [text/averaging/history.tex](text/averaging/history.tex)

#### What the tables test of White's rule

Before line 1095, "White's rule is farther from the quotes than ours".

File: [text/averaging/white.tex](text/averaging/white.tex)

#### The usual rule can be checked, too

In the introduction, after the paragraph on the usual rule (line 134).

File: [text/averaging/usual-rule.tex](text/averaging/usual-rule.tex)

#### The hedge

At the end of Section 2.4, before the recipe. I checked the formula against
finite differences, to six digits.

File: [text/averaging/hedge.tex](text/averaging/hedge.tex)

#### For a separate note: time at the money

This is not for the paper. The lemma gives the errors of the two laws of time.
The usual one is exact if the forward variance at the money is constant between
the expiries, and the power of time if the elasticity α is. Neither is better in
general. In a model with mean reversion at speed 2, for example, the power of
time is closer up to one or two years, and the linear law beyond. So the choice
depends on the market and not on the rays.

File: [text/averaging/law-of-time.tex](text/averaging/law-of-time.tex)

The clock matters as well. These are mean errors in half-spreads on the S&P 500
from July to December 2025, with CVI, at hidden expiries beyond two weeks:

| Chain | Usual rule, calendar days | Usual rule, trading days | V along rays, power of time, trading days | White as published, trading days |
| --- | --- | --- | --- | --- |
| four monthly expiries | 0.898 | 0.511 | 0.231 | 0.246 |
| monthly | 0.659 | 0.283 | 0.208 | 0.192 |
| factor 2.2 | 0.894 | 0.526 | 0.301 | 0.270 |
| factor 5 | 2.753 | 2.560 | 1.222 | 1.145 |

Two cautions:

- The standard monthly contracts settle at the open, so their last day has a
  night and no session. The table counts 0.6 of it, as on December 28. With one
  half, the gain of the rays over the usual rule on the four monthly expiries is
  about the same, 54% instead of 55%. If the last day counts fully or not at
  all, half of the gain is gone. Script: [checks/clocks.py](checks/clocks.py).
- Before earnings the power of time fails, by your own earlier tests, because it
  does not know the event.

The source on weekends and holidays, French and Roll (1986), was in your
bibliography until pull request 19.

### Certified surfaces

#### Abstract (218 words)

Replaces lines 77 to 100. For "XX" I get 0.5 on the S&P 500 from July to
December 2025.

File: [text/certified/abstract.tex](text/certified/abstract.tex)

#### What is new, on page 1

Replaces lines 182 to 184, and moves up. The bibliography entries are in
[references.bib](text/references.bib).

File: [text/certified/new.tex](text/certified/new.tex)

#### Proof for model validation

After the paragraph above.

File: [text/certified/validation.tex](text/certified/validation.tex)

#### Mass at zero

Replaces the two sentences from line 500 on.

File: [text/certified/mass-at-zero.tex](text/certified/mass-at-zero.tex)

#### Why the total variance

Right after it.

File: [text/certified/why-variance.tex](text/certified/why-variance.tex)

#### After a rejection

Replaces the sentence at line 563. Old shapes at new levels are not always free
of arbitrage, so they are certified again, which takes about 25 ms.

File: [text/certified/rejection.tex](text/certified/rejection.tex)

#### The eight references that read XX

| Line | What is cited | Number at d47f142 | Label in the averaging paper |
| --- | --- | --- | --- |
| 476 | Every ray meets a smile once | Lemma 2.1 | `lem:coordinate` |
| 489 | Averages along rays (two numbers) | Theorem 2.3 and (2.6) | `thm:rays`, `eq:variance` |
| 509 | A lower level with the same shape | Proposition A.1 | `prop:ends` |
| 540 | After the last expiry | Corollary 2.5 | `cor:surface` |
| 554 | No constant above 24 | Proposition B.3 | `prop:beyond` |
| 846 | Increasing levels of one shape | Proposition A.1 | `prop:ends` |
| 1225 | An example of the same kind | Section 3.1 | `sec:deltas` |

Fill them in last: with the corollary above, 2.5 becomes 2.6.

#### New bibliography entries

The first two are for the averaging paper, the others for the certified
surfaces.

File: [text/references.bib](text/references.bib)

## Scripts

The first five need no quotes. The others need the snapshots of the benchmark
(`SMILEFORGE_DATA`), run from the root of the repository with `src` on
`PYTHONPATH`, and use the evaluation code of commit d47f142.

| Script | What it supports |
| --- | --- |
| [checks/algebra.py](checks/algebra.py) | The density along rays, the Hessian of E for every power, the table of finding 6, the factor of equal delta |
| [checks/examples.py](checks/examples.py) | The worked examples of both papers |
| [checks/equal_probability.py](checks/equal_probability.py) | Averages of strikes at equal probability are Lucic's rule |
| [checks/hedge.py](checks/hedge.py) | The remark on hedging |
| [checks/law_of_time.py](checks/law_of_time.py) | The lemma for a separate note |
| [checks/atm_error.py](checks/atm_error.py) | Finding 1 of the averaging paper. Its command `figure` draws the figure from any run, so also from the full sample |
| [checks/clocks.py](checks/clocks.py) | The table of the separate note, and White's rule as published |
| [checks/repair_size.py](checks/repair_size.py) | The table of finding 5 of the certified surfaces |
| [checks/repair_noise.py](checks/repair_noise.py) | The paragraph below that table |
