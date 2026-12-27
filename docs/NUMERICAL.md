# Which decision changes can finite endpoint records distinguish?

[中文](NUMERICAL.zh-CN.md) · [Continuous fibers](FIBER.md) · [Tables and raw data](../results/numerical)

## Observation model

Fix a clean trajectory and its unique winners. Work in a Euclidean intervention chart with $\|d\|_2\le R$, $R>0$. The vector e contains **all** clean winner-minus-rival gaps at the first and last observed steps. The endpoint channel records each gap with $Q_b(z)=\lfloor 2^b z\rfloor$, b nonnegative fractional bits and no clipping. The code is evaluated relative to the same clean winners. An invisible divergence keeps both endpoint winners strictly unchanged, matches both endpoint codes, and makes at least one intermediate clean-winner gap strictly negative. The question is about the precision of a measurement of an already computed trajectory. It does not specify state storage cost, precision of the recurrent arithmetic or inference speed.

Write the affine endpoint map as $e+Ed$ and one intermediate gap as $m+v^\top d$ with $m>0$. E is the stacked pullback Jacobian at the endpoints, and v is another pullback gradient. In a recurrent model both contain ordered products of state Jacobians. Thus the observation channel and decision dynamics enter the same test. The affine statement also holds for exact affine recurrence and readouts.

## 1. Exact fixed-grid test

Let $\Delta=2^{-b}$, $\ell=e-\Delta Q_b(e)$ and $u=\Delta\mathbf1-\ell$. Define

$$
H_b(v)=\max_{\|d\|_2\le R,\ -\ell\le Ed\le u} -v^\top d .
$$

A strict invisible divergence exists iff some intermediate gap has $H_b(v)>m$. Indeed, the closed box includes every admissible perturbation. If a maximizer strictly beats m, multiply it by a scalar slightly below one. This preserves strict crossing, removes all upper-face ties and makes every endpoint gap positive, even when the lower bound of a bin is zero. Scaling is valid here because the maps are affine. A tie at m is insufficient.

The support has the exact dual

$$
H_b(v)=\min_y\left[
 R\|v+E^\top y\|_2+u^\top y_++\ell^\top y_-
\right],\quad y_\pm=\max(\pm y,0).
$$

For any y, split $-v^\top d=-(v+E^\top y)^\top d+y^\top Ed$. The two terms are bounded by the ball and box supports. Equality after minimization follows by the normal-cone sum rule at a maximizer: the ball interior intersects the relative interior of the feasible polyhedron (scale a relative-interior point toward zero). The polyhedral normal is a signed sum of active endpoint rows with nonnegative upper and nonpositive lower coefficients, so both support bounds are attained. This includes clean values on grid faces. This is a support-function duality application, not a new duality principle.

The cells for a fixed origin are nested under dyadic refinement. Hence the worst normalized support $C_b=\max_{t,j}H_b(v_{tj})/m_{tj}$ is nonincreasing. Its limit is $C_\infty=\max_{t,j}R\|P_{\ker E}v_{tj}\|/m_{tj}$ by compactness of the nested feasible sets. If $C_\infty<1$ some finite b suffices. If $C_\infty>1$ even exact observations fail. At equality both behaviors are possible. For example use $R=m=1$, $E=(1,0)$, e=1, and $v=(0,-1)$ versus $v=(-1,-1)$. The former never exceeds one, but the latter achieves $s+\sqrt{1-s^2}>1$ at any sufficiently small positive s in the first coordinate.

## 2. Unknown grid alignment and minimum visible trace

For one gap reachable strictly inside the budget ($R\|v\|>m$), define

$$
D=\min_{\|d\|_2\le R,\ -v^\top d\ge m}\|Ed\|_\infty .
$$

This is the minimum endpoint trace at a tie or beyond. The infimum over strict crossings is identical by interpolation with a strict interior witness. For some choice of independent bin origins, a strict crossing can share the clean code iff $\Delta>D$, **when the channel tests code equality alone**. Necessity follows from the width of a half-open bin. For sufficiency choose a strict crossing with trace below Δ and place each bin around its two observations. To retain endpoint winners too, add $e+Ed\ge0$ to D and require existence of a strictly feasible crossing with positive endpoint margins. Equivalently the unrestricted result applies unchanged if $\Delta\le \min_i e_i$. A common offset across coordinates is a different problem.

For the code-only D, Lagrange duality gives

$$
D=\max_{\alpha\ge0,\ \|y\|_1\le1}
\left[\alpha m-R\|\alpha v+E^\top y\|_2\right].
$$

Use the epigraph of the infinity norm and nonnegative multipliers on the two slab faces. Minimizing over the epigraph variable leaves a signed multiplier of 1-norm at most one. Minimizing over the ball yields the displayed norm. A strictly feasible crossing supplies strict feasibility by increasing the epigraph variable. If endpoint positivity is included, add a nonnegative multiplier z for $-e-Ed\le0$, subtract $z^\top e$ and replace y by y−z in the norm. For the smallest D over all strictly reachable gaps, the alignment-independent fractional-bit budget is $\max(0,\lceil\log_2(1/D)\rceil)$ for positive finite D. D=0 admits no finite guarantee, while no reachable gap needs zero bits. This is not the number of bits needed to encode an entire history.

## 3. Constructive sufficient budgets and nonlinear extension

Any y gives an upper bound. The least-squares choice $y=-(E^\top)^\dagger v$ yields

$$
H_b(v)\le R\|P_{\ker E}v\|_2 +2^{-b}\|y\|_1 .
$$

When the residual margin $s=m-R\|P_{\ker E}v\|_2$ is positive, $2^{-b}\|y\|_1\le s$ is sufficient. Exact bin offsets tighten the multiplier term. For full column rank E with n rows, a coarser bound is $\sqrt n\Delta\|v\|_2/\sigma_{\min}(E)$. All bounds can be capped at $R\|v\|$. The decision-specific multiplier can be much smaller than the worst singular-direction penalty. The experiment uses these feasible dual evaluations, not the optimized support.

For a nonlinear map write the endpoint change as $Ed+r_E$ with $|r_{E,i}|\le\eta_i$ and the intermediate change as $v^\top d+r_f$ with $|r_f|\le\eta_f$. For every code-preserving perturbation the decline is at most

$$
R\|v+E^\top y\|+u^\top y_++\ell^\top y_-+
\eta^\top |y|+\eta_f .
$$

This follows by substitution. Componentwise Hessian bounds times $R^2/2$, derivative uncertainty times R and arithmetic error can contribute to the remainders. Conversely an intervention with $-\ell+\eta<Ed<u-\eta$ and $-v^\top d>m+\eta_f$ is a sufficient witness. A guarantee requires bounds over the relevant domain. Local finite differences alone provide none. Precision cannot remove a residual from dynamics or model error.

## 4. Measuring the derivative with limited precision

For centered differences at ±h, quantizing each endpoint readout before differencing introduces entrywise error at most $\Delta/(2h)$ relative to the same unquantized finite difference. A conservative spectral bound is $\sqrt{nd}\Delta/(2h)$ for d input coordinates. This excludes truncation and model arithmetic error. If the observed operator error is below the unquantized smallest singular value, full column rank survives. Its converse fails. Full rank of a quantized finite-difference matrix also does not certify visibility of discrete changes. The derivative experiment and the final recording channel are separate operations.

## Frozen-model protocol

Use the same 768 Section 15 boards, 24 spin coordinates at update 0, radius cap 0.5 and step 3/9 endpoint gaps. Test for any strict loss of a clean winner at 4–8. All methods receive the actual unquantized clean values and centered derivatives (h=0.025) from the FP32 CPU evaluator, including intermediate steps. The **observer** only receives the endpoint codes. The separate derivative sensitivity pass additionally floors the ±h scores after forming gaps and before differencing. Nothing is trained. Reusing these boards is exploratory. The model is not executing with b-bit arithmetic.

Within each rank stratum compare one attempt per board. The previous current-kernel and endpoint-kernel targets and iterative corrector are replayed on the original descending side at 0.5. Full column rank uses the Section 15 numerical threshold (relative 1e−6). No kernel-only method is scored on missing directions. The new methods choose the common intermediate gap with the smallest unconstrained linear distance to a tie. The primary metric counts any strict intermediate loss, strict endpoint preservation and equality of all endpoint codes. The targeted_joint column checks the common gap specifically. The original targets select their own competitor and may differ from it.

* gap takes the negative unit gradient scaled by 0.5. weakest selects the least observable right singular vector with its sign chosen for descent (one arbitrary basis vector for a repeated zero). ridge uses the direction of the negative gradient filtered by the inverse of E-transpose E plus the identity times the squared ratio of half-bin width to radius.
* symmetric and cell use a ball-constrained quadratic program. Project the negative unit gradient scaled by 2 onto the ball intersected with linearized endpoint slabs. The symmetric box allows 90% of a half-width in both directions. The cell box allows 90% of the actual lower and upper distances to the faces. This regularized, single-target search does not compute the optimal support in the theorem. Both use SLSQP with the same cap. Failed or infeasible solutions are replaced by zero and counted as misses. solved.csv checks paired successful solves alone.
* The two repair variants use up to six endpoint evaluations (12 single-step readout calls) to reduce the distance to their respective boxes. Apply the frozen E least-squares inverse with 0.02 identity augmentation, step factor 0.8 and projection back into the ball. Keep the lowest residual. Intermediate flips are not used to choose the repair iterate. The old corrected method re-estimates Jacobians and targets equality at fixed norm. Equal radius caps do not imply equal realized norms or costs. Mean extra calls exclude shared clean and derivative passes, setup, optimization and seven scoring calls per attempt.

Each adaptive method is recomputed at 2, 5 and 8 fractional bits. The fixed sweep instead freezes the 2-bit interventions or the original nonadaptive direction. In the raw archive separate is the first bit count with any differing endpoint code (25 means none through 24). At b bits the codes agree iff separate exceeds b. This uses dyadic nesting of exact powers of two. The archived columns predicted_gap and predicted_drift use the local linearization. The score script checks historical outcomes and generates paired exploratory 95% intervals by 5,000 board resamples without multiplicity correction.

For full-rank boards, bounds.csv compares three affine upper bounds on the worst gap-normalized decline at 0–16 bits. spectral uses the least singular value, box uses the 1-norm of a least-squares multiplier, phase uses the same multiplier with actual cell offsets. All are capped by the ball bound. Ratios below 1−1e−8 are labeled safe **for that affine model only**. transfer.csv counts actual nonlinear hits in each subset. The singular-value perturbation diagnostic uses measured operator error, not the coarser analytic bound. The algorithm does not access an external move oracle. A changed decision need not be a mistake.

## Reproduce

Use the [pinned MarsMV4 sources and weights](EXPERIMENTS.md), the Section 15 compiler setup, Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. The wrapper reuses fiber.cpp. Floating point, SVD basis and solver outcomes may vary by platform. The scoring script prefers plain CSV over gzip. Use a clean directory to avoid mixing versions.

~~~bash
python3 scripts/numerical_check.py
bash mars/numerical.sh ../MarsMV4 "$PWD/replay16" 768
bash mars/numerical.sh ../MarsMV4 "$PWD/replay16" 768 --replay
bash mars/numerical.sh ../MarsMV4 "$PWD/replay16" 768 --bounds
bash mars/numerical.sh ../MarsMV4 "$PWD/replay16" 768 --witness
python3 scripts/numerical_score.py replay16
# Regenerate summaries without model weights
python3 scripts/numerical_score.py results/numerical
~~~

## Results and limitations

The three gzip archives regenerate identical summaries. All 1,634 paired Section 15 checks (768 current targets, 433 endpoint targets and 433 corrections) matched winner outcomes, maximum drift and minimum intermediate margin. There were no measured ties. Of 4,608 initial slab optimizations, 102 failed the solver/feasibility check and were treated as misses in both the raw and repaired rows (204 flagged rows). Conclusions below compare search yields, not prevalence or guarantees.

| Fractional bits | Quantized rank 24 | Spectral bound | Symmetric dual bound | Actual-bin dual bound | Cell + repair hits | Symmetric + repair hits |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 15 | 15 | 15 | 69 | 1 |
| 5 | 148 | 15 | 32 | 65 | 26 | 0 |
| 8 | 325 | 19 | 171 | 217 | 21 | 0 |

Each entry counts boards out of the 335 originally full-rank cases. Bound columns count exclusions in the **affine approximation**. No tested method found a nonlinear hit inside these actual-bin exclusions. That observation does not prove transfer. At 8 bits the cell-aware method found 21/118 outside those exclusions. The other 97 are unresolved by that combination. All 21 had quantized finite-difference rank 24. The numerical rank count itself need not be monotone (335 at 9 bits, 333 at 10).

At 8 bits both repaired searches produced 47 ordinary hidden flips, but only the cell-aware method also kept the codes identical. Mean norms were 0.110 and 0.108 respectively. The paired difference was +6.27 percentage points (95% interval +3.88 to +8.96). All 21 hits persisted on the 334 jointly solved boards. Without repair the cell search found 0, 1 and 0 joint hits at 2, 5 and 8 bits. The old current-kernel target, weakest singular vector and ridge found none at 8 bits. Neither an uncorrected linear direction nor small drift alone sufficed in these trials.

On the 433 boards with a numerical kernel, the previous correction won at all three precisions (213, 213, 208 versus 157, 95, 31). It required about 248 extra evaluator calls per attempt versus 11.4 for the 8-bit cell repair, excluding the shared derivative work. Freezing the old interventions gave 208, 129 and 0 hits at 8, 12 and 16 bits. No universal threshold follows from that sample. Among the 335 full-rank boards the 69 hits found at 2 bits all disappeared at 3 bits when held fixed. Re-optimizing at 8 bits found 21, so a sweep over fixed probes can understate the remaining ambiguity.

**Concrete witness.** Board 2616 has 24 endpoint gaps in total. With coefficient norm 0.21337, the step-6 clean winner's gap against square index 34 changed from +0.0454235 to −0.0361443. Every step-3 and step-9 code matched at 8 bits. Nine endpoint codes differed at 9 bits. The 8-bit measured Jacobian still had rank 24. [All margins](../results/numerical/witness.csv) · [Intervention coefficients](../results/numerical/witness_vector.csv)

[Comparison](../results/numerical/comparison.csv) · [Paired intervals](../results/numerical/paired.csv) · [Bound sweep](../results/numerical/observability.csv) · [Fixed probes](../results/numerical/fixed.csv) · [Transfer check](../results/numerical/transfer.csv)
