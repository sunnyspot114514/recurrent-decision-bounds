# First disagreement under time-varying dynamics

## Exact condition

Fix the input and side channels. Let the clean state be $x_t$ and the perturbed state $x_t+d_t$. Then $x_{t+1}=F_t(x_t)$ and $d_{t+1}=F_t(x_t+d_t)-F_t(x_t)$. Write $z_t=R_t(x_t)$ and $u_t=R_t(x_t+d_t)-z_t$. Both trajectories have the same legal actions at each comparison. Let $w_t$ be the current clean winner and $g_{ij,t}=z_{i,t}-z_{j,t}$.

$$
b_t=\min_{j\ne w_t}\left(g_{w_t j,t}+u_{w_t,t}-u_{j,t}\right).
$$

Assume agreement at cut s. Without ties, the first disagreement is k iff all earlier post-cut values of b are positive and $b_k<0$. Each bracket is exactly the perturbed margin of the current clean winner against a rival. For ties pick the smallest index on both sides, so a rival also wins at equality if its index is smaller. Recompute the clean winner every step. Drift here means changing score differences along the trajectory. The frozen policy head does not identify the shape of a global decision surface.

For affine updates and scores with linear parts J and C and initial difference $rv$ for nonnegative r, the exact response is $ra_t$ where $a_t=C_tJ_{t-1}\cdots J_s v$. Define

$$
r_t=\min_{j:\ a_{j,t}>a_{w_t,t}}\frac{g_{w_t j,t}}{a_{j,t}-a_{w_t,t}}.
$$

An empty minimum is infinite. Excluding ties and conditioning on initial agreement, the radii giving first disagreement at k are precisely $r_k<r<\min_{s<t<k}r_t$. Substitute the linear response into each margin and solve for the first crossing. Only record-low thresholds can yield a first crossing. For nonlinear dynamics this radius formula is a local approximation. The finite difference criterion above remains exact.

If the maximum coordinate errors of the clean scores and score changes are bounded by e and f at a step, a predicted clean lead greater than 2e guarantees the predicted winner. Then the minimum perturbed margin has absolute error at most 2(e+f) by the triangle inequality and nonexpansiveness of the minimum. A certified first crossing needs the winner guarantee through k and predicted margins beyond these bounds, positive before k and negative at k. Observed RMSE is not a uniform certificate.

## Design

Rerun all 2,404 existing boards. All 173,088 training suffix rows matched the archived moves. Generate 768 new boards with seed 785921 excluding rotations and reflections of old or new boards. Use the same axes, signs, radii and diagnostic steps as the [operator study](OPERATOR.md). Freeze forecasts before evaluating test suffixes. Trials start with matching winners at update 3.

Record 72 spin coordinates and the score centered across legal actions for each legal square. Fit two multi-output ridge models with separate outputs at horizons 1 through 6. Clean features include the local state and centered score, squared spins, board means and square geometry. Difference features include paired changes, interactions with the clean spins and pooled changes. Predict clean states and scores, and their perturbations, simultaneously. Subtract predicted clean scores pairwise to obtain margin drift. This is a legal-square surrogate with extra supervision and broader input coverage than the two-square snapshot.

Training-board trajectory features use out-of-fold predictions, splitting by board index modulo three. The final test surrogate uses all training boards. Direct predictions compare the two predicted winners. Calibrated forecasts use the predicted clean margin, winner changes, score concentration, spin displacement, perturbed margin against the predicted clean winner and perturbation features at six horizons. All logistic models use training-only scaling and C = 0.0002. The clean-only ablation freezes the perturbation at step 3. The delta-only ablation freezes the clean trajectory. Static uses the same legal-square summaries at step 3. Augmented combines the joint features with snapshot and operator features.

## Results on matched boards

There were 8,820 eligible interventions on 767 of 768 boards. First disagreements at steps 4–9 numbered 710, 608, 419, 331, 312 and 299. Of these 2,679 events, 2,080 agreed again at step 9. Risk uses all eligible interventions. Exact step accuracy and MAE use the conditional mode and median on actual events.

| Method | Risk AUC | Exact step | MAE in steps |
|---|---:|---:|---:|
| Direction and radius | 0.629 | 26.35% | 1.417 |
| Snapshot | 0.635 | 28.78% | 1.421 |
| Operator | 0.626 | 26.50% | 1.426 |
| Snapshot + operator | 0.640 | 28.70% | 1.430 |
| Static summaries | 0.634 | 28.97% | 1.429 |
| Delta only | 0.659 | 28.89% | 1.404 |
| Clean only | 0.659 | 32.25% | 1.361 |
| Joint | 0.680 | **33.48%** | **1.339** |
| Augmented | **0.689** | 32.36% | 1.348 |

Joint gained 4.78 percentage points over snapshot + operator (95% interval 2.65 to 7.00) and 1.23 over clean only (0.45 to 2.07). These paired intervals use 3,000 board resamples with fits fixed and no multiplicity adjustment. On 1,075 maximum-gain events, joint achieved 36.28% versus 31.07% for snapshot + operator. Most of the improvement came from modeling the changing clean competition.

The direct frozen rule flagged 1,836 trials with 677 actual events and 112 exact steps. Direct joint forecasts flagged 2,486 with 1,036 events and 264 exact steps (9.85% of events). The 33.48% result uses the trained timing classifier.

Step-9 clean winner accuracy was 59.90% versus 25.52% for carrying the early winner forward. [Trajectory ratios](../results/joint/trajectories.csv) divide pooled forecast RMSE by the RMSE of copying step 3. Clean metrics use all boards, delta metrics use eligible interventions. Lower is better for the four ratios.

## Reproduction

Use the [pinned model and compiler setup](EXPERIMENTS.md), Python, NumPy and scikit-learn. The temporary spin records are regenerated during the full run. The old prefix table is included.

~~~bash
bash mars/joint.sh ../mars
python3 scripts/timing_check.py
~~~

For a saved-data check, run the second command and then run the scorer below. The scorer regenerates timing scores and paired comparisons. Full trajectory errors require the model run.

~~~bash
python3 scripts/joint_score.py results/joint
~~~

[Predictions](../results/joint/predictions.csv) contain two direct estimates and nine distributions over steps 4–9 and class 10 (no event). SHA-256 before suffix replay was 97a388fe167a486794c89ed76c691433cecb3479f79304c0581bbbe9e6e1e7e4. [Scores](../results/joint/scores.csv) use subset −1 for all, 0 maximum, 1 minimum and 2 random. [Contrasts](../results/joint/contrasts.csv) report joint minus each listed reference. The [upstream terms](../mars/LICENSE) apply to MarsMV4 material and derived benchmarks.
