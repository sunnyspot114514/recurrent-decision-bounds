# Do quadratic corrections improve first-crossing forecasts?

## Criterion and corrections

For signed amplitude a, consider each clean winner-minus-rival margin g at a fixed horizon. With third derivative bounded in magnitude by M along the intervention, its second-order approximation is

$$
p(a)=g(0)+ag'(0)+a^2 g''(0)/2,\qquad |g(a)-p(a)|\le M|a|^3/6.
$$

A first crossing is certified if all preceding margins exceed their error bounds and at least one current margin falls below its negative bound. This follows from Taylor's theorem and the [first disagreement criterion](JOINT.md). Additional errors in the clean winner, transport and derivative estimates must be included for a certificate. For fixed sign let S(t) contain the radii at which any quadratic margin is negative. Excluding ties, the first-crossing set at t consists of S(t) minus the union of all earlier post-cut sets. Crossings can disappear at larger radii. For example, 1 − 3r + 2r² is negative only between 0.5 and 1.

- **Frozen operator.** Keep the clean margins and [early propagation matrix](OPERATOR.md) fixed. For each projected direction v = K^h d, evaluate the step-3 margin map at both signs along its unit vector. Subtract the center from the mean and multiply by squared norm over squared probe radius. This estimates half the directional second derivative. Add this times squared intervention radius to the previous linear forecast. Repeat at probe radii 0.05 and 0.025. This tests early curvature, without using any future test derivative.
- **Joint response.** The [previous fitted surrogate](JOINT.md) maps the measured step-3 displacement d to L(c)d, with L affine in clean spin coordinates c. Integrating L along the segment from c to c+d gives L(c)d plus half of [L(c+d) − L(c)]d. The correction uses squared spin differences and existing interaction coefficients. This integral is exact for the fitted field. It need not reproduce the actual network Hessian.
- **Block residual.** Keep the linear response fixed and ridge-fit the remaining centered score errors on 145 quadratic terms, comprising a squared centered score difference and six products per three-component spin. The penalty is 0.01 times each column's training energy. Decisions still use direct crossings.
- **Clean polynomial.** Compare the first-order Taylor change and the exact quadratic change of the fitted clean map itself. This is a separate paired ablation.
- **Classifier.** Repeat the joint timing classifier with three-fold board cross-fitting, training-only scaling and seven-class logistic regression. Score its conditional mode and a separate rule that alerts only above 50% total event probability.

## Experiment

Use 2,404 training boards and 768 fresh boards sampled with seed 264317. Exclude all dihedral matches to the previous 3,172 boards and within the new set. The archived prefix table contains the training rows followed directly by the fresh test rows. We reused the original training tensors and checked the regenerated early training records byte for byte. The full script regenerates the tensors. The prediction SHA-256 before suffix replay was 7b067df180cc34c28d83590c19a1a26360a2529d8fd308d058c52f85b8b69f1d.

Keep both signs at radii 0.5 and 1 on all three early axes if the step-3 winner stays unchanged. Compare each subsequent step to its own clean winner. Steps 4–8 are diagnostic readouts and step 9 is normal. The 8,759 eligible interventions yielded 2,684 first changes and 6,075 non-events. Exact timing uses all 2,684 events as denominator, counting missed alerts as misses.

| Rule | Exact hits | Exact rate | Alerts | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Frozen linear | 129 | 4.81% | 1,802 | 1,148 | 2,030 |
| Frozen quadratic | 167 | 6.22% | 2,087 | 1,302 | 1,899 |
| Joint linear | 292 | 10.88% | 2,528 | 1,429 | 1,585 |
| Joint quadratic | 292 | 10.88% | 2,512 | 1,419 | 1,591 |
| Block residual | 294 | 10.95% | 2,514 | 1,425 | 1,595 |
| Clean linear | 375 | 13.97% | 3,481 | 2,089 | 1,292 |
| Clean quadratic | 393 | 14.64% | 3,500 | 2,112 | 1,296 |
| Classifier at 50% | 143 | 5.33% | 610 | 238 | 2,312 |

Frozen curvature gained 1.42 percentage points (95% paired interval 0.45 to 2.36). Of 38 net hits, 22 came from retiming shared alerts. The extra 154 false positives reduced seven-class accuracy from 57.72% to 56.40%. Halving probe radius yielded 166 hits and 99.68% prediction agreement. Joint curvature gained and lost seven hits each (interval −0.26 to +0.27 points). The clean polynomial gained 18 hits with the interval touching zero. Intervals resample whole boards 3,000 times, holding models fixed, without multiplicity adjustment.

The classifier's conditional mode hit 859 of 2,684 (32.00%) when scored only on events without requiring an alert decision. Its 50% rule had 60.98% precision and 13.86% recall. In a post-hoc equal-budget analysis, rank all trials by the largest unconditional step probability and predict that step for the top K. At K = 2,512 the classifier hit 439 (16.36%) versus 292 (10.88%) for joint quadratic. At K = 3,500 it hit 540 (20.12%) versus 393 (14.64%) for clean quadratic. Ranking by total event risk yielded 428 and 538 hits. Budgets use the batch of predictions and do not specify an online threshold.

## Reproduction

Use the [pinned upstream setup](EXPERIMENTS.md), Python, NumPy and scikit-learn. Run from the repository root without disabling assertions.

~~~bash
bash mars/quadratic.sh ../mars
python3 scripts/timing_check.py
python3 scripts/quad_score.py results/quadratic
~~~

The last two commands check and score saved records without the engine. [Forecasts](../results/quadratic/predictions.csv) use step 10 for no crossing. The final seven columns are class probabilities. [Scores](../results/quadratic/scores.csv) include radius and direction subgroups. [Contrasts](../results/quadratic/contrasts.csv), [alert transitions](../results/quadratic/transitions.csv) and [matched budgets](../results/quadratic/budget.csv) separate timing changes from alert selection. [MarsMV4 terms](../mars/LICENSE) apply to the model material and derived benchmarks.
