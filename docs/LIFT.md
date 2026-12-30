# Does the sign of a spinor help predict the first change of move?

[中文](LIFT.zh-CN.md) · [Replay](../results/lift/replay/scores.csv) · [Fresh boards](../results/lift/fresh/scores.csv) · [Engine check](../results/lift/fresh/engine.csv)

**No sign advantage on the tested channel.** On 17,510 eligible interventions the independent quaternion and rotation fits agreed on every predicted first change, including forecasts of no change. They also chose the same alert sets. Many of those predictions were wrong.

## 1. Which distinction could carry information?

Write $R(q)x=q(0,x)q^*$ for the vector action of a unit quaternion. Its kernel is $\{1,-1\}$. For the rotation vector $v$ of MarsMV4, take $q=(1,v)/\sqrt{1+\|v\|^2}$. Expanding the product gives

$$
R(q)x=x+\frac{2}{1+\|v\|^2}\,[v\times x+v\times(v\times x)].
$$

This is the [Rot3_64 rule](https://github.com/evaccorp/MarsMV4/blob/420e29b58196f2a6270bd178c97a2411ea9bc08f/src/marsv4_cpu_ref.h#L1049-L1073). The LLG relaxation uses the rotated vector and the field. It need not be a rotation. The [AVX2 path](https://github.com/evaccorp/MarsMV4/blob/420e29b58196f2a6270bd178c97a2411ea9bc08f/src/marsv4_cpu_ref.h#L2035-L2065) uses approximate floating-point operations.

**Path invariance.** Fix all other inputs, interventions, randomness and tie rules. Suppose each step reads each lift only through its vector action, and the field, policy and interventions depend only on these projected states and common inputs. Replacing each $q_{t,h}$ independently by $s_{t,h}q_{t,h}$ with $s_{t,h}=\pm1$ leaves both branches unchanged by induction. Identical states yield identical next fields, and the two signs cancel in the action. Thus the entire score path, including every first crossing and recovery, agrees in exact arithmetic. Neither constant fields nor a common rigid rotation of all points is required. This statement concerns re-encoding an existing step. A new sign sensor or a sign-dependent policy changes the experiment.

**Prediction criterion.** Let $X$ contain the observations shared by both methods, including projected rotations. Let $S$ be extra lift information and $Y$ the true first-change class. Under log loss the Bayes improvement is $I(Y;S\mid X)$ in the chosen log units. For exact timing with a compulsory answer it is

$$
\mathbb E_{X,S}\max_j p(j\mid X,S)-\mathbb E_X\max_j p(j\mid X).
$$

This follows by optimizing conditional log loss and conditional accuracy separately. The second gain is zero precisely when, for almost every $X$, some common maximizing class remains optimal almost surely over $S$ (ties allowed). Indeed, subtract the probability of a fixed coarse maximizer inside the finer expectation. The integrand is nonnegative. Extra information can change probabilities without changing the winning class.

For a batch with exactly $B$ alerts and a fixed information set, the optimal expected hit count is the sum of the $B$ largest values of $\max_{j=4,\dots,9}p_i(j\mid\text{information})$. Each alert earns at most its best conditional probability, and selecting those maxima attains the bound. Dependence among trials does not affect additivity. A finer observation can help by changing the optimal set or the time assignments. A deterministic encoding of shared observations or an independent random gauge adds no such information. Invariance of the engine alone does not imply conditional independence for a partial observation if a lift was constructed using privileged history.

**Positive control.** A static path and a full turn about z have the same terminal rotation. A continuous lift starting at +1 ends at +1 and −1 respectively. A synthetic readout compares the final quaternion with a fixed reference using the sign of its real part. With equal prior mass the terminal rotation gives at most 1/2 accuracy. Both the lift and twelve small SO(3) increments recover 2/2 by accumulating the signed angle. The example assumes known start and the short-arc interpolation. It illustrates the cost of dropping history. An unrestricted real state model can implement the same quaternion recurrence with four real coordinates. Resource limits, regularization and numerical conditioning can still matter.

## 2. Independent fits and direct engine check

We used the [coupled protocol](COUPLED.md) with 2,404 training boards, 24 heads, the same three time segments, step-3 states, common clean forecast and score row. The existing rotation fit solves proper orthogonal Procrustes by SVD. For each head and segment the new fit maximizes $f(q)=\sum_i y_i^T R(q)x_i$ for observed spin differences $x_i,y_i$. Extend the sandwich homogeneously to arbitrary quaternions. Polarization gives $K_{ij}=[f(e_i+e_j)-f(e_i-e_j)]/4$. The top unit eigenvector of $K$ maximizes the same correlation because rotations preserve norm. The smallest top eigengap divided by the Frobenius norm across 72 fits was 0.403. This avoids an ambiguity between distinct optimal rotations. Each rollout also ran with random signs per board, head and step.

| Check | Historical replay | Fresh split |
|---|---:|---:|
| Boards | 768 | 768 |
| Eligible trials at step 3 | 8,783 | 8,727 |
| True first changes at steps 4–9 | 2,625 | 2,540 |
| Negative signs drawn | 55,098 | 55,098 |
| Max absolute score-response difference | 1.43e-14 or less | 1.32e-14 or less |
| Changed times / changed alert memberships | 0 / 0 | 0 / 0 |

The same sign schedule was replayed. Random sign flips left numerical states equal. As a separate FP32 check, we substituted a normalized quaternion sandwich into the vectorized LLG precession inside the engine on the 768 fresh clean boards at stops 4–9. All 4,608 legal argmax decisions agreed. The largest legal logit difference from the native implementation was 3.624e-5. The two opposite lifts had zero measured difference. Only this substep was substituted. The check does not exclude numerical flips near closer ties elsewhere.

## 3. Exact timing at 2,389 alerts per split

| Forecaster | Replay hits | Fresh hits | Fresh alerts with no event | Fresh wrong time |
|---|---:|---:|---:|---:|
| SU(2) lift | 262 | 236 | 1,410 | 743 |
| SO(3) rotation | 262 | 236 | 1,410 | 743 |
| Damped rotation | 254 | 235 | 1,422 | 732 |
| Block linear | 262 | 237 | 1,421 | 731 |
| Dense cross-head | 255 | 246 | 1,424 | 719 |
| Three segments | 256 | 231 | 1,421 | 737 |
| Keep one direction | 263 | 241 | 1,438 | 710 |
| Existing classifier | 477 | 423 | 1,330 | 636 |

Fresh lift minus dense was −0.39 percentage points of true events (95% interval −0.95 to +0.19). Lift minus classifier was −7.36 points (−9.57 to −5.17). [Intervals](../results/lift/fresh/pairs.csv) use 3,000 paired board resamples, fixed fits and alert sets. They omit retraining variability and multiplicity correction. The classifier uses different features and supervision. Its advantage applies to this pipeline. Only the two rotation fits isolate representation. Risk ranking is batch-based. The task measures policy disagreement, not game strength.

**Exploratory timing diagnostic.** The classifier called only steps 4 and 5 among its selected alerts on both splits. On fresh boards, using classifier times on the lift's alerts gave 375 hits. Constraining the classifier to the same 2,389 trials and the lift's exact counts per step gave 292 hits versus 236. We solved a maximum-probability assignment without test labels. At steps 6–9 the lift had 77 versus 45 hits, but randomly permuting its timing slots would yield 67.5 in expectation. On the replay it had 60 against a shuffle expectation of 64.8. The late advantage over shuffling did not replicate across splits. See [timing](../results/lift/fresh/timing.csv) and [quotas](../results/lift/fresh/quota.csv). No inference about unique SU(2) effects follows from this diagnostic.

## 4. Reproduction

From the repository root use absolute scratch paths, an empty new destination and [upstream](https://github.com/evaccorp/MarsMV4/tree/420e29b58196f2a6270bd178c97a2411ea9bc08f) as ENG. Use the [existing license](../mars/LICENSE). Tested with GCC 14.2, AVX2/FMA, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Compiler and BLAS differences can change ties.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
python3 scripts/lift_control.py
bash mars/coupled.sh "$ENG" "$OLD"
diff results/coupled/scores.csv "$OLD/scores.csv"
python3 scripts/lift.py "$OLD" predict
python3 scripts/lift.py "$OLD" score
bash mars/lift.sh "$ENG" "$NEW"
bash mars/lift_engine.sh "$ENG" "$NEW"
for split in replay fresh; do
  dir=$OLD
  if [ "$split" = fresh ]; then dir=$NEW; fi
  for f in results/lift/"$split"/*.csv; do diff "$f" "$dir/lift_${f##*/}"; done
done
```

The historical set is a replay. The new generator (seed 30122026) excludes D4 equivalents of the training, coupled replay, original exclusion list and four ICWM splits. Fresh prefix CSV SHA-256 is 1c547c69a3f7c62c379b85d6b10dadb7ce98a9f69f3ba43cb26b3b1077bd4c51. The fresh script uses the completed replay's training files and locks all predictions before the new suffix evaluation. Only aggregate and board-level counts are published.
