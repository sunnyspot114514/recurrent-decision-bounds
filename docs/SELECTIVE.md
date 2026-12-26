# Finite-horizon selective contraction

Fix all external inputs. In an orthonormal input tangent chart U let J be the derivative of the T-step state map and A the derivative of the terminal readout composed with that map. Let Q span the kernel of A and B its orthogonal complement, both with orthonormal columns. Assume both spaces are nonempty.

**Theorem.** Every readout-sensitive unit vector in the complement has gain at least a, and some k-dimensional subspace of the kernel has gain strictly below c on its unit sphere, exactly when

$$
\lambda_{\min}(B^\top J^\top J B)\ge a^2,\qquad
\#\{\lambda_i(Q^\top J^\top J Q)<c^2\}\ge k.
$$

Use a ≥ 1 and c = 1 for preservation and strict contraction. Squared gain is a Rayleigh quotient. The low eigenvectors span a feasible space. Any larger space intersects their orthogonal complement nontrivially and violates the strict bound. The minimum on the sensitive space follows from the same quotient. If U has r contracting dimensions, at least r minus rank(A) survive intersection with the kernel. One scalar margin can remove at most one contracting dimension. Existence alone is weak evidence for task specialization.

For a time-varying invariant splitting with stepwise lower gains on the signal and upper gains on nuisance, multiply the respective bounds by induction. A nuisance error at step t contributes at most its norm times the product of subsequent nuisance bounds. Sum by the triangle inequality. Leakage between spaces invalidates this argument. With an L-Lipschitz derivative in the chart, integration along a segment bounds the nonlinear residual at radius h by Lh²/2. A bound for the vector of all legal margins below the minimum clean margin would certify the decision. One margin alone cannot do so.

## Probe

The script inserts temporary callbacks before and after each of nine micro updates (3 + 6) of the champion CPU model. Only Scur is changed. S0, links, board features and skip inputs stay fixed. The 4,608 state coordinates comprise 24 heads on 64 squares with three components. Macro processing and the policy head enter the output margin but not state distances.

Project Gaussian probes onto spin tangents at the two clean leading legal squares. Group heads modulo four for the initial 1,124 boards. For the first 256 of these boards use one normalized probe per head. Estimate the state Jacobian and top-two gap gradient by central differences at radius 0.025. Select the gradient, two extreme right singular directions restricted to its kernel and one random kernel direction. Replay at radii 0.1 and 1.0 by spherical rotations. Gain is the ratio of terminal to initial distance between paired trajectories. Both signs are compared separately with the clean legal winner. Terminal margin, sensitivity and flip counts repeat at each step in raw files.

At radius 0.1 the median absolute relative differences from predicted gains are 0.078%, 0.025% and 0.159% for the gradient, minimum and maximum kernel directions. On 255 of 256 boards gradient gain exceeds the isotropic RMS gain in the probe space. Median paired ratio is 1.588. The kernel loses zero contracting dimensions on 175 boards and one on 81. At radius 1 the maximum kernel direction changes 126 of 512 decisions and the minimum changes 17. The gradient selection uses the final gap. Changing radius tests local predictions on the same boards. This exploratory FP32 experiment does not establish an invariant splitting, global contraction, training causality or cross-move memory.
