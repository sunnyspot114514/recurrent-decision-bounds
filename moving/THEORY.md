# When can an observer date the first change?

[Results](README.md) · [中文](README.zh-CN.md)

## 1. A discrete mode attached to a continuous state

Use a discrete-time hybrid **observer**. The physical engine need not use its current argmax to update its state. The continuous coordinates are the joint clean and perturbed hidden states. Order the clean scores c at tick t by a permutation π. This output mode changes on equality surfaces of pairs of clean scores. In score coordinates those surfaces are fixed. In response coordinates the threshold and its active normal move. Define d as perturbed minus clean scores, w as the clean winner, and

$$
g_{tj}=c_{tw}-c_{tj},\quad B_{tj}=(e_j-e_w)^T d_t-g_{tj},\qquad m_t=\max_{j\ne w} B_{tj}.
$$

The monitor starts in agreement. Its first transition to disagreement is latched even if the system recovers. With unique winners, the event time is the first positive m, or H+1 for no event. For ties use lexicographic comparisons of score and negative move index. All strict bounds below abstain at equality. A change in clean winner alone need not cause disagreement.

This target differs from full mode and continuous state reconstruction studied in [De Santis, Di Benedetto and Pola](https://arxiv.org/abs/0802.4045). We only need the first time that the two branches select different moves.

## 2. Exact finite-window observability criterion

Let F(y) be the nonempty set of complete joint paths consistent with the observation prefix y, admissible errors and the dynamics. No independent switching between paths is allowed. Let A(t) be the subset agreeing through t. Set A(0)=F(y). The time T is identifiable from y exactly when

$$
A(T-1)=F(y),\qquad A(T)=\varnothing
$$

for a finite event, or A(H)=F(y) for no event. Indeed, the paths with first event t are precisely the set difference of consecutive survival sets. If two nonempty time classes survive, a deterministic observer sees identical data on two different answers. The criterion also allows different competitors on different paths. For a completely known deterministic state with exact dynamics identifiability can be trivial, even when prediction is costly.

For compact, tie-free path sets and continuous score coordinates, the finite-event condition is equivalent to

$$
\max_{x\in F(y)}\max_{s<T} m_s(x)<0,\qquad
\min_{x\in F(y)}\max_{j\ne w_T(x)} B_{Tj}(x)>0.
$$

Take the empty maximum as negative infinity. Swapping the second minimum and maximum can wrongly require a common challenger. For example, with a common clean leader and two feasible advantage vectors (1,−2) and (−2,1), every path switches although neither challenger wins on both. For affine scores on a finite union of polyhedral path cells, one may enumerate modes and check survival or earlier crossing by linear feasibility on each cell. The engine tests below approximate path distributions and do not perform that enumeration.

## 3. Error propagation through a moving boundary

In each feasible mode let each score-response error be at most ε in absolute value and each gap error at most η. The maximum guard error in that mode is at most 2ε+η by subtraction and the Lipschitz property of max. For uncertain modes, use the minimum of the mode-specific lower bounds and maximum of their upper bounds. If these enclose the true m at each tick, the first positive upper bound gives an earliest possible tick and the first positive lower bound gives a latest tick, using H+1 if absent and excluding ties. Coincidence certifies timing. Different extrema need not form a feasible path, so the interval can be conservative.

For a local hidden-state error recursion with transition A and additive remainder r, the fixed-pair readout error for row L at t is bounded by

$$
\|L_t\Phi(t,0)\|\,\|e_0\|+
\sum_{s<t}\|L_t\Phi(t,s+1)\|\,\|r_s\|,
\quad \Phi(t,s)=A_{t-1}\cdots A_s .
$$

This follows by unrolling. It captures finite-time directional growth even for stable individual transitions. For a reduced response map add the projected truncation residual. A small average reconstruction error cannot replace a uniform bound over the feasible modes. A truncated candidate set is safe if it contains the clean winner and every excluded clean deficit exceeds the entire response range. Our top-six heuristic is audited for coverage and has no such certificate.

## 4. What the joint distribution contributes

For a tie-free path the first-event indicator equals

$$
I_t=\mathbf 1[m_t>0]\prod_{s<t}\mathbf 1[m_s<0].
$$

Its conditional expectation is a probability over whole paths. Multiplying unconditional tick survival rates would silently remove temporal dependence. Even a single tick can require the coupling of identities and gaps. Fix responses for three moves at (0,1,3), the first move leading cleanly. Give the last-ranked move deficit 6. Let the runner be either of the other two with equal probability. When runner response 1 pairs with gap 2 and response 3 with gap 4, no path changes. Exchange the gaps and half change. The identity and sorted gap marginals are identical.

For any path event, the error from substituting a different joint law is bounded by total variation distance by definition. The example establishes possible dependence, not its predictive benefit for the engines. The experiment shifts entire sampled gap paths relative to identity paths. This preserves both empirical marginals, but a single cyclic shift need not equal the independent product law. The statistical features use sampled first crossings and the final predictions use supervised logistic regression. They are not deterministic certificates.
