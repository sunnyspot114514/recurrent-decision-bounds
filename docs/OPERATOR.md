# Forecasting with an early local operator

The operator alone was less accurate than the snapshot for the exact first disagreement. Adding it to the snapshot helped risk estimation slightly, with little improvement in timing.

## Restricted dynamics

Hold the board and all side inputs fixed. Use central differences at ±0.025 on the same 24 initial tangent probes as the [timing study](TIMING.md). Let X and Y be the 4,608 × 24 derivatives of the states at steps 2 and 3, and A the derivative of every legal winner-minus-rival margin at step 3. All derivatives use initial probe coordinates. Select maximum-gain, minimum-gain and random directions in the early kernel of A.

For the local update Jacobian J, the chain rule gives $Y=JX$. With X of full column rank, the minimum-norm linear extension matching these probe responses is $\widehat J=YX^+$. It agrees on the column space of X and vanishes on its orthogonal complement. Write $K=(X^\top X)^{-1}X^\top Y$. Since $\widehat J Y=YK$, induction gives $\widehat J^hYd=YK^hd$ for a probe direction d. Freezing the early readout derivative predicts a margin change of $srAK^hd$ at horizon h for sign s and radius r.

Holding the clean margin vector m fixed gives a direct threshold rule. Report the first step 3+h at which the largest component of $-srAK^hd$ divided componentwise by m exceeds 1. This exactly detects strict overtaking in the frozen linear approximation. For actual trajectories the forecast would need error bounds smaller than each earlier positive predicted minimum margin and the magnitude of the first negative predicted minimum margin.

For learned forecasts we use the gain and cosine from Xd to Yd, relative squared projection residual, and six horizons of predicted response length, largest absolute margin change and signed relative loss. Magnitudes include radius. See [feature transforms](../scripts/operator_fit.py). The operator includes early margin information. Both variants share the probes needed for axis selection. The operator additionally retains step-2 derivatives and cross products. Snapshot features are unchanged from the preceding study. All learned models use training-only scaling and multinomial logistic regression with C = 0.0002.

## Paired comparison

Train on the previous 1,636 boards. Draw 768 boards with seed 971523 under the previous continuation filters, excluding rotations and reflections of training and new boards. Test both signs, radii 0.5 and 1 and all three axes. Keep 8,765 trials preserving the early decision. Save probabilities before replaying the test suffixes. Compare each intervention to the corresponding clean winner at the same step. Truncated readouts at steps 4–8 are diagnostic. The first event counts at steps 4–9 were 743, 593, 412, 323, 311 and 227. There were 6,156 trials without an event.

| Model | Risk AUC | Exact step | Conditional time log loss | Time MAE |
|---|---:|---:|---:|---:|
| Direction and radius | 0.6251 | 27.83% | 1.7090 | 1.369 |
| Snapshot | 0.6211 | 31.47% | 1.6998 | 1.384 |
| Operator | 0.6197 | 28.44% | 1.7093 | 1.373 |
| Both | 0.6287 | 31.35% | 1.6994 | 1.384 |

Timing uses only the 2,609 observed events, renormalizing the six step probabilities. Use the mode for hits and median for MAE. The operator minus snapshot accuracy difference was −3.03 percentage points (paired 95% board bootstrap interval −5.63 to −0.51). The combination minus snapshot difference was −0.12 points (−0.73 to +0.50). On the 1,058 maximum-gain events alone the respective snapshot, operator and combined accuracies were 32.70%, 31.19% and 32.80%.

Factor each event probability into occurrence probability times conditional timing probability. The combined model reduced joint log loss per trial by 0.002220, of which 0.002114 came from occurrence and 0.000106 from timing. With explicit direction and radius controls, adding operator features changed joint loss by +0.000241 (95% interval −0.001072 to +0.001467). Intervals resample 768 boards with replacement 3,000 times with fits fixed.

The direct rule flagged 1,797 trials, including 600 events and 105 exact hits. Median squared residual fraction was 26.27%. The engine switches stages at step 4. At the first disagreement, the clean winner had changed since step 3 in 1,678 events. These observations motivate forecasting both trajectories without identifying the causal contribution of each factor.

## Reproduction

Use the [pinned checkout](EXPERIMENTS.md), AVX2/FMA, GCC with OpenMP, Python, NumPy and scikit-learn. Training labels come from the previous archived replays. From the project root run

~~~bash
bash mars/operator.sh ../mars
python3 scripts/timing_check.py
python3 scripts/operator_check.py
python3 scripts/operator_score.py results/operator
~~~

The three Python checks can use the saved CSVs directly. [Scores](../results/operator/scores.csv) use the previous study's schema plus the reference model for paired deltas. [Predictions](../results/operator/predictions.csv) add the direct crossing step, with 10 meaning no crossing. [Diagnostics](../results/operator/diagnostics.csv) give gain, cosine, squared residual fraction and horizon ratios. The saved probability file hash before test replay was eeafa95217912eedcbca9d5f2c67c3297c3ee5e8f420367214ed9afba1764224.
