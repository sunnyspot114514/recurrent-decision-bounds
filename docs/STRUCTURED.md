# How much predictability survives structured errors?

[中文](STRUCTURED.zh-CN.md) · [Previous bound](HORIZON.md) · [Archived tables](../results/structured)

On 768 fresh MarsMV4 boards, a signed margin envelope certified the next agreement bit in 134 trials versus 24 with independent balls. None of the state or margin envelopes certified two consecutive steps. The 371 trials selected by the most permissive directed envelope came from only 36 boards, all with unchanged decisions at the first step.

## Propagation and cancellation

Use the same row maps, score column and destination segments 4 / 5–6 / 7–9 as in the [previous experiment](HORIZON.md). Let the nominal path add a known correction $c_i$ to its affine update. Set it to zero or normalize each of the 24 predicted spin triples to unit length after every update. Write $u_i$ for the true one-step residual on the true input, with the affine offset included in the map. Starting at zero difference, the state error obeys

$$
e_i=e_{i-1}A_i+u_i-c_i,\quad v_{i,t}=A_{i+1}\cdots A_t e_1,\quad
E_t=\sum_{i=4}^t L_{i,t},\quad L_{i,t}=(u_i-c_i)v_{i,t}.
$$

Here $e_1$ in the product denotes the score basis column. The identity uses the realized correction on the nominal path, so no derivative of normalization is needed. For each world let osc denote maximum minus minimum over moves. If k is the nominal winner, define

$$
U_t=\sum_i\mathrm{osc}(L_{i,t}),\qquad
S_t=\mathrm{osc}(E_t),\qquad
P_t=\max_j(E_{t,j}-E_{t,k}).
$$

**Nested error statistics.** $0\le P_t\le S_t\le U_t$ by set inclusion and the triangle inequality. Common shifts disappear. For ordered move pairs let X contain the contrasts of the six terms L, zero-padded. The signed scale is the square root of $\mathbf1^\top M_t\mathbf1$ where $M_t=\mathbb E[XX^\top]$ averages uniformly over training boards, worlds and ordered pairs with replacement within each board. The diagonal control uses the square root of the trace. Reversing the pair gives zero mean. Off-diagonal terms can increase or decrease variance. These scales weight the horizons. A covariance estimate alone gives no deterministic guarantee.

## Sharp contrast horizon

Use the [previous critical deficit](HORIZON.md) D. For nominal winners that agree it is the smaller top-two gap. Otherwise it is the minimum over moves of the larger deficit across the two worlds. Assume a per-world cap $P_t\le B_t$, independently across times and worlds, with all tied winners possible. A move can win exactly when its deficit is at most B. Necessity follows by comparing it with k. Sufficiency follows by raising only that move by its deficit, optionally recentering all scores. This also satisfies the symmetric cap $S_t\le B_t$. Two identical singleton winner sets force agreement and disjoint sets force disagreement. Hence the sharp robust prefix **in either relaxed contrast set** is

$$
H=\min(\{h\in\{1,\ldots,6\}:D_{3+h}\le B_{3+h}\}\cup\{7\})-1.
$$

This gives a sufficient guarantee for any subset of these sets. The same construction just above threshold reversed 104,592 bits across both nominal paths in the relaxed sets. It does not require a realizable engine perturbation.

**Spin constraint on the original ball.** At an intermediate cut i, suppose each true spin has norm at most $1+10^{-4}$. Split the propagated column into score coefficient a and spin triples b. If the pairwise score error at i is bounded by $B_i$, the contribution through i is at most

$$
|a|B_i+2(1+10^{-4})\sum_h\|b_h\|_2+
\max_w\mathrm{osc}(\widehat s_i^w b).
$$

This follows by bounding the two true spin projections by their norms and adding the nominal contrast. Add the independent ball costs after i and take the minimum over cuts and the original bound. The resulting shell bound can only tighten. The observed maximum norm deviation was $2.38\times10^{-6}$. At step 9 the median shell width was 145.76 versus 480.15, still too large to extend any prefix. Projecting the nominal path is a separate experiment.

## Protocol and results

We reused 2,000 fit boards and 404 calibration boards. For each envelope take the 365th smallest board maximum of the statistic divided by its fixed scale across six times and all 13 worlds. Multiply that quantile by the scale for B. Unsigned and signed use the same signed scale. The diagonal row retains signed errors with diagonal scaling. The two projected-path rows share a projected-path signed scale. Prior ball and score controls use their original gains. These are separate nominal 90% marginal envelopes under exchangeability. Observed coverage differs. A certificate is conditional on the envelope holding.

We used [evaccorp MarsMV4](https://github.com/evaccorp/MarsMV4) champion weights and CPU reference with [pinned inputs](../mars/inputs.sha256). Seed 509317 produced 768 filtered 16-move positions disjoint under all eight symmetries from earlier splits. The original 12 interventions per board left 8,716 step-3 agreements, with 2,589 first changes over steps 4–9. Steps 4–8 use diagnostic readouts. The main forecasts and widths were hashed before suffix replay.

| Envelope | Covered boards / 768 | Certified at least one step | Step 9 width |
|---|---:|---:|---:|
| Independent ball | 707 | 24 | 480.15 |
| Ball with spin shell | 707 | 24 | 145.76 median |
| Prior projected score | 688 | 64 | 407.76 |
| Unsigned U | 694 | 11 | 14.56 |
| Signed S, diagonal scale | 677 | 70 | 8.99 |
| Signed S, joint scale | 699 | 134 | 10.47 |
| Sphere rollout, S | 693 | 144 | 10.26 |
| Sphere rollout, P | 677 | 371 | 8.20 |

No selected prefix was wrong. At nominal 95%, signed S covered 729 boards with 61 one-step certificates, projected scores covered 738 with 18 and balls covered 740 with zero. See [sensitivity](../results/structured/sensitivity.csv). At step 9, mean signed spread was 5.73 versus 10.65 unsigned, even though joint variance was 1.59 times diagonal variance. Cancellation relative to a triangle bound can coexist with positive cross terms. There is only one contribution at step 4. Its certificate count changes through shared calibration across times.

**Timing.** Projection raised exact first-change hits from 288 to 315 of 2,589 (+1.04 points, paired 95% interval −0.04 to 2.15). Mean correct prefix fell from 3.865 to 3.826. The previous clean quadratic hit 387 times. With 3,378 alerts each, the classifier hit 577 versus 315 for projection. Intervals resample boards 3,000 times with fixed fits and selections.

## Exploratory first-error calibration

After inspecting the main results we tested a weaker acceptance rule on the same split. For each trial let C be the running minimum of D divided by signed scale. Use the maximum C at the first wrong bit across eligible trials on each calibration board, zero if none. Since C cannot increase, a board has any wrong accepted bit exactly when this maximum exceeds the threshold. Calibrate as above and accept while C exceeds the threshold. This targets board-level selection risk. It gives no deterministic state bound or conditional accuracy guarantee.

At nominal 90%, the unprojected signed rule had 683/768 boards free of accepted errors. Of 230 six-step selections, 214 were correct throughout. The unscaled gap control had 75/75. Among all accepted prefixes with an actual change, the signed rule timed only 2/220 correctly. At nominal 95% it accepted 28 full prefixes, all correct. These exploratory numbers require fresh confirmation.

## Reproduction

Run the first command for full regeneration with the previous experiment's dependencies. The remaining commands use the archive alone.

~~~bash
bash mars/structured.sh ../mars
python3 scripts/timing_check.py
python3 scripts/horizon_score.py results/structured
python3 scripts/structured_score.py results/structured
python3 scripts/structured_prefix.py results/structured
~~~

Rows in envelopes.csv follow summary.csv. Shell widths in locked.csv override the uncut widths. The archive includes [paired contrasts](../results/structured/paired.csv), [timing baselines](../results/structured/scores.csv), [equal budgets](../results/structured/budget.csv) and [selection errors](../results/structured/first.csv).
