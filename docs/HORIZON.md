# How long does a segmented forecast remain reliable?

[中文](HORIZON.zh-CN.md) · [Data](../results/horizon) · [Previous experiment](QUADRATIC.md)

A predictor can stay correct forever with zero residual and a fixed positive margin. An upper bound on error alone therefore cannot force an actual mistake. We can bound the **longest prefix guaranteed correct for every allowed error path**. This also gives a testable distinction between losing a guarantee and observing a mistake.

## Sharp horizon for a fixed schedule

Start from the measured state at step 3. For each legal move and each world (clean or perturbed), let a row state evolve as

$$
z_t=z_{t-1} A_t+c_t(s)+u_t,\qquad \|u_t\|_2\le b_t.
$$

The schedule is known, maps may repeat within segments, and the nominal forecast sets all residuals to zero. The first coordinate is a score. Assume a product of Euclidean balls across moves, worlds and times. Define

$$
v_{i,t}=A_{i+1}\cdots A_t e_1,\quad v_{t,t}=e_1,\qquad
R_t=\sum_{i=4}^t b_i\|v_{i,t}\|_2,\quad G_t=\sum_{i=4}^t\|v_{i,t}\|_2.
$$

**Proof of attainability.** Subtract the nominal recurrence. The score error is the sum of the inner products of each residual with its corresponding column. Cauchy–Schwarz gives the upper endpoint. Choosing each residual along that column with length equal to its budget attains it (use zero for a zero column). Negation and scaling fill the interval. Independence gives the whole product of intervals at any one time. A prefix can be invalidated at a single time, so simultaneous attainment across times is unnecessary.

Write $d^w_j$ for move j's deficit from the nominal maximum in world w and $m^w$ for the second smallest deficit. Count every tied maximizer as possible. Raising one move and lowering all others makes it a possible winner exactly when its deficit is at most $2R_t$. Agreement is forced if both possible sets are the same singleton. Disagreement is forced if they are disjoint. Hence define

$$
D_t=\begin{cases}
\min(m^0,m^1)&\text{same nominal winner},\\
\min_j\max(d^0_j,d^1_j)&\text{different nominal winners}.
\end{cases}
$$

**Theorem.** The clean/perturbed agreement bit is robust exactly when $2R_t<D_t$. For a common radius $\epsilon$, the sharp guaranteed prefix length through six future steps is

$$
r_t=D_t/(2G_t),\qquad H=\min(\{h\in\{1,\ldots,6\}:\epsilon\ge r_{3+h}\}\cup\{7\})-1.
$$

Six is right-censored. At equality a fixed engine tie rule can preserve the prediction. Strictly above threshold the opposite bit is attainable. Correct bits through a predicted first change imply correct timing. After that change, correctness of later bits is a stronger requirement.

**Segment bound.** If a segment starts after step k and each backward product of lag l inside it has score-column norm at least $\alpha^l$, then $R_{k+n}\ge\epsilon\sum_{l=0}^{n-1}\alpha^l$. A sufficient condition is a minimum singular value at least $\alpha$ for each map there. If $D_{k+n}\le B$, the first n inside that segment with twice this lower bound at least B gives $H\le k+n-4$. If none exists the coarse test is silent. Earlier segments only add to the radius. Use the exact column products for the experiment.

## MarsMV4 replay

We used the [evaccorp MarsMV4](https://github.com/evaccorp/MarsMV4) champion and CPU reference with the [pinned inputs](../mars/inputs.sha256). We reused training records for 2,404 boards and drew 768 fresh 16-move positions (seed 380125, same legal-move filter, excluding prior boards under eight symmetries). Three directions in the early margin kernel, two signs and two amplitudes give 9,216 trials. Step-3 agreement leaves 8,786. Steps 4–8 are diagnostic readouts and 9 is the final decision. Of 2,763 first disagreements, 2,173 had disappeared by step 9.

We fit teacher-forced ridge maps using the centered score and 72 spin coordinates per legal square, square geometry and a constant. The penalty is 0.01 times each feature's summed squared value with a small floor. Both worlds roll forward from step 3 without later observations. Segment labels refer to **destination steps**. The grouping is a modeling choice. The previous direct models and three-fold cross-fitted logistic classifier use the same training boards. Predictions were hashed before replay. Classifier ranking uses the largest of the six event probabilities, with stable ties.

| Method | Exact first step / 2,763 | Alerts | False alerts | Mean correct bit prefix |
|---|---:|---:|---:|---:|
| One map | 280 (10.13%) | 3411 | 2065 | 3.745 |
| 4 / 5–9 | 311 (11.26%) | 3401 | 2025 | 3.785 |
| 4 / 5–6 / 7–9 | 352 (12.74%) | 3419 | 2026 | 3.800 |
| Six maps | 365 (13.21%) | 3433 | 2033 | 3.733 |
| Joint linear | 295 (10.68%) | 2238 | 1239 | — |
| Joint quadratic | 296 (10.71%) | 2223 | 1236 | — |
| Clean quadratic applied to both worlds | 399 (14.44%) | 3334 | 1973 | — |
| Classifier at three-segment budget | 604 (21.86%) | 3419 | 1926 | — |

Three segments gained 2.61 percentage points over pooling (paired 95% interval 0.26 to 4.87), differed by −1.70 from clean quadratic (−3.77 to 0.46) and by −9.12 from the matched classifier (−11.63 to −6.65). Intervals resample 768 boards 3,000 times with fixed predictions and selections, without multiplicity correction. The classifier's 34.24% conditional mode always names a step. Never alerting scores 68.55% seven-class accuracy and misses every event.

## What the bound predicts

The three-segment gain at step 9 fell to 29.09 from 50.07 pooled. At a hypothetical radius 0.01 its mean guaranteed horizon is 3.38. The separate calibration fit used 2,000 boards and rank 365 of 404 held-out board maxima for each envelope. The ball statistic maximizes teacher-forced residual norm over all times, moves and worlds. The projected statistic maximizes absolute rollout score error divided by gain. It only bounds scores. A nominal 90% marginal interpretation requires exchangeable boards and does not imply conditional coverage after selection.

| Envelope | Radius | Boards covered | One step certified | Two steps certified |
|---|---:|---:|---:|---:|
| State balls | 8.248 | 703/768 | 18/8786 | 0 |
| Projected scores | 7.004 | 701/768 | 66/8786 | 0 |

All selected first steps were correct. Independent balls allow errors inconsistent with centering, spin constraints and shared dynamics. The sharp result for these balls is conservative for the engine. Replay verified 23,040 board–model–time error bounds. The constructive check reversed all 52,716 three-segment bit predictions just above threshold in the affine model.

Exploratory ranking by minimum critical radius through step 9 retained 2,196 trials with 72.22% full-prefix accuracy versus 47.09% overall. Ranking by minimum unscaled D reached 74.64%. The radius subset included only 464 events and timed 22 correctly. This selection favors stable cases.

## Reproduce

Run from the repository root with the same dependencies as the quadratic experiment.

~~~bash
bash mars/horizon.sh ../mars
python3 scripts/timing_check.py
python3 scripts/horizon_score.py results/horizon
python3 scripts/horizon_check.py results/horizon
~~~

The first command regenerates raw states, witnesses and summaries. The last three use archived CSVs. In limits.csv the prefix tracks every agreement bit. In scores.csv and contrasts.csv it tracks whether a first change has occurred by each time, available even for timing-only baselines. The s columns give prefix survival and h90 counts consecutive steps at or above 90%. In errors.csv model IDs follow model_summary.csv from zero. Board IDs are local to the split.
