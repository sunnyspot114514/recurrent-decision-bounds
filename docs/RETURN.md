# When a silent perturbation becomes decision-relevant

Fix the input and side channels. In a finite orthonormal chart of initial perturbations let A and B be the early and late Jacobians of all clean winner-minus-competitor margins. Require unique clean winners at both times. Let J be the early state Jacobian and Q an orthonormal basis of the kernel of A.

**Theorem.** A unit perturbation with zero early first-order margin response, early state gain above one and nonzero later first-order margin response exists exactly when

$$
\|JQ\|_2>1,\qquad BQ\ne0.
$$

Necessity is immediate. For sufficiency, take a top right singular vector of JQ. If it is invisible to BQ, add a sufficiently small nonzero multiple of a visible vector and normalize. Continuity preserves strict expansion. The maximizing direction itself need not become visible. For multiple early checkpoints stack their Jacobians vertically. When $B=C_t\Phi_{t,s}J$, all early silent directions remain silent exactly when the image of $\Phi_{t,s}JQ$ lies in the kernel of the later readout derivative $C_t$.

Let Z span the expanding spectral subspace in input coordinates, obtained by mapping eigenvectors of $Q^\top J^\top JQ$ above one through Q. The number of independent later responses there is rank(BZ) by restriction and rank-nullity. This subspace need not contain every expanding mixture.

**Decision threshold.** For affine margins, some sign of a fixed early-null unit vector v at radius h causes strict late overtaking exactly when

$$
h\max_j\frac{|(Bv)_j|}{m_{t,j}(0)}>1.
$$

Equality yields a tie. This follows by minimizing each margin over signs. Optimizing over unit vectors in Z replaces the numerator by the Euclidean norm of row $B_j Z$ by Cauchy–Schwarz. For a given sign, compare the minimum signed affine margin with zero. When each margin derivative has Lipschitz bound L in the chart, integration along the segment bounds the remainder by $Lh^2/2$. If the early clean minimum exceeds its remainder bound and any late affine margin is below the negative late bound, delayed overtaking is guaranteed. No such constants were certified here.

## Measurement

Run the frozen champion twice per perturbation. Stop one micro loop after update 3 and apply the original macro processing and policy head. Run the other normally for 9 updates. The early readout is diagnostic. This measures later visibility within one evaluation. It does not establish an earlier disappearance, cross-turn storage or reappearance of the exact previous experiment's terminal-null vectors.

For the first 256 policy rows, use the two leading early legal squares and one tangent probe per head. Central differences at radius 0.025 estimate A, B and the early state Gram matrix. Choose maximum, minimum and random directions in the early kernel using only early information. Axis 3 maximizes late margin response retrospectively. Replay on the same boards at different radii. The affine predictions use clean late margins and late derivatives. They are local approximations, not forecasts using only early information.

[Selection](../results/return/selection.csv) gives median kernel dimension 13, median expanding dimension 8 and median 7 singular values of BZ above 0.01 (range 2–10). These are FP32 estimates. [Replay](../results/return/replay.csv) codes axes as 0 maximum, 1 minimum, 2 random, 3 retrospective. Gain compares paired state distance to initial distance. Sensitivity is the maximum absolute central difference across legal margins. Board IDs start at zero.

[Summary](../results/return/summary.csv) counts a board when at least one sign preserves its own early winner but changes its own late winner. At radius 1 the maximum direction gives 48 boards, including 17 of the 64 with matching clean winners. Requiring both signs to preserve the early winner leaves 47 boards overall. The minimum direction gives 40 delayed boards despite contraction. Expansion alone is neither necessary nor sufficient.

[Predictions](../results/return/predictions.csv) are scored for signs preserving the early decision in [forecast](../results/return/forecast.csv). At radius 0.1 the maximum direction gives 6 true positives, 1 false positive and 0 misses among 508 eligible signs. At radius 1 these counts are 41, 16 and 12. Signs share boards. For board 54 at radius 0.1 the positive intervention leaves b6 ahead by 2.2613 at step 3. At step 9 its clean lead of 0.0112 becomes −0.0583 against the strongest competitor, switching to b5. The affine forecast is −0.0564.
