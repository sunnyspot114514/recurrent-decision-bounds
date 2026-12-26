# Robust decision memory under contraction

## Model

At a cut, a finite history p is encoded as a point of a bounded set Ω in a real normed space. The next n inputs are common to all histories. Fold them into possibly time-varying, nonlinear maps

$$
h_t=F_t(h_{t-1})+e_t,\qquad
\mathrm{Lip}(F_t)\le\rho_t,\qquad \|e_t\|\le\epsilon_t.
$$

The positive Lipschitz bounds cover all reachable states. Each error may be chosen anywhere in its closed ball. A query and any decoder side information arrive after the delay. Two histories conflict if some identical decoder input is valid for both and requires different answers. Write G for this graph and χ for its chromatic number. No other trace of history reaches the decoder. Require correct answers for every valid input and every error sequence. Time is known. Error sequences in two possible worlds need not match.

## Theorem

Put $P_t=\prod_{s=1}^t\rho_s$ and $R_n=\sum_{t=1}^n\epsilon_t/P_t$. Every conflicting pair must have initial distance **strictly greater** than $2R_n$. Existence of an encoding meeting those inequalities is also sufficient when maps and readout may be designed freely under the stated bounds, with no additional range limits after initialization.

For a closed d-dimensional cube of side D > 0 in the maximum norm and $R_n>0$, a solution exists exactly when

$$
\chi(G)\le K^d,\qquad K=\left\lceil D/(2R_n)\right\rceil .
$$

With a common full query set and no extra side information, χ equals the number of distinct response rows. Hence at most $\lfloor d\log_2 K\rfloor$ independent binary symbols can be recovered jointly. For partial queries, use the graph, since distinct rows need not conflict.

### Proof

Let two current states be distance u apart. Their next unperturbed images are at most $\rho_t u$ apart. Move the images toward one another along their connecting segment by up to $\epsilon_t$ each, stopping at their midpoint if possible. The resulting distance is at most $\max(0,\rho_t u-2\epsilon_t)$. Induction gives a final distance at most $P_n\max(0,u_0-2R_n)$. A merged pair cannot answer a distinguishing query. Equality already permits merging.

Conversely, use $F_t(h)=\rho_t h$. The reachable set from x is the closed ball centered at $P_n x$ with radius $P_nR_n$, by addition of scaled balls. No conflicting balls intersect. Given the query and state, select the common required answer among compatible histories. This construction proves sharpness over the class. A fixed network may collapse distinct states much earlier.

Partition each axis into K disjoint intervals of diameter at most $2R_n$, assigning shared boundaries to one cell. Each occupied cell is an independent set. This gives the necessary coloring. Conversely, for K > 1 use K equally spaced sites including the endpoints on each axis. Their spacing $D/(K-1)>2R_n$ permits one grid site per color. For K = 1 use the center. This proves both directions.

### Memory horizon and precision

Let $m=\lceil\chi^{1/d}\rceil>1$. Feasibility is equivalent to $2(m-1)R_n<D$. At constant per-step error ε and rate $0<\rho<1$,

$$
\epsilon < \frac{D(1-\rho)}{2(m-1)(\rho^{-n}-1)},\qquad
n < \frac{\log(1+D(1-\rho)/(2\epsilon(m-1)))}{\log(1/\rho)}.
$$

For positive ε take the ceiling of the rightmost expression minus one. For ρ = 1 the condition is $2(m-1)n\epsilon<D$. A zero Lipschitz step erases all history. With χ = 1 no memory is needed. When all errors vanish, distinct real points remain distinguishable under nonzero scalar contraction at every finite delay with an ideal decoder. Contraction alone imposes no finite universal horizon.

Suppose an error contract allows every error up to $c2^{-b_t}$, with c positive. Uniform nonnegative integer precision for n ≥ 1 has exact class optimum

$$
b_{\min}=\max\left(0,1+\left\lfloor\log_2\left(\frac{2c(m-1)}D\sum_{t=1}^n P_t^{-1}\right)\right\rfloor\right).
$$

At fixed ρ below one this grows as $n\log_2(1/\rho)+O(1)$. For variable precision, applying arithmetic–geometric mean to the n summands of R gives

$$
\sum_t b_t> n\log_2\frac{2cn(m-1)}D-\sum_t\log_2 P_t.
$$

For unrestricted real budgets the infimum is approached by equalizing $c2^{-b_t}/P_t$ just below $D/[2n(m-1)]$. Integer and nonnegative constraints can raise this cost. This error model does not establish necessity for deterministic rounding, correlated errors or probabilistic recall.

## Verification

The frozen [MarsMV4 policy](../mars/policy.csv) supplies a finite decision problem. The encoder looks up the response row, then stores its index on a 2D grid of side 2. Computation of that lookup is free here. The decoder gets only the delayed state, time and query. A fresh CPU replay matched all 5,620 moves. Of 1,124 minimum score gaps, 958 differed, at most 0.000006676 in absolute value. The analysis uses the discrete moves.

[Policy results](../results/memory/policy_memory.csv) cover 40 settings. Exact fractions check every row at every corner at the last feasible delay. Coordinate rounding is monotone. At the next delay, opposite constant errors along one axis merge the first two codes. The minimum lost count subtracts the frequency sum of the most common K² rows from 1,124, since the subset of histories robust on every query must itself obey the theorem. This is an external memory test. MarsMV4's own recurrence was not assigned a contraction factor.

[Training](../scripts/train_memory.py) uses 16 cues with 4 × 4 ordinal targets. A learned 16 × 2 embedding starts near the target grid with Gaussian noise. The update is $(1-g)h+g\tanh(Wh)$ with g = 1 or 0.5, followed by additive error. Nonnegative W has row sums at most $(\rho-1+g)/g$. Projected Adam optimizes both arrays for 500 steps at delay 32 using a smooth minimum of clean adjacent group gaps. We save the best training objective. Numerical gradients are checked before training. All cues are seen in training. Delays 8, 16, 56 and 96 test transfer across time only.

Order preservation makes the all-negative and all-positive errors exact coordinate extrema. For [noise sweeps](../results/memory/training.csv), 42 bisections bracket the tolerance for strict separation with thresholds calibrated per delay and error budget. Zero indicates initial failure when the clean gap is nonpositive. The [fixed-budget audit](../scripts/check_memory.py) checks all 256 corner sequences at delay four against the extrema, then tests consecutive delays at ε = 1/1024. All trained W became diagonal. Thus each reachable set is a rectangle by continuity and independence of coordinates. At first failure, two rectangles overlap in both coordinates with positive width in every checkpoint. Even unrestricted decoders cannot recover all cues there. [Witnesses](../results/memory/horizons.csv) use zero-based cue indices. Neural checks use float64 without directed rounding. Only the grid checks use exact rational arithmetic.

These small structured networks do not establish an advantage for a family of architectures on general data. No novelty or broad empirical universality claim is made.
