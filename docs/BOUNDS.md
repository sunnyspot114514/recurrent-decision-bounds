# Decision preservation at a recurrent cut

## 1. What is being counted?

Write $h_{t+1}=F_t(h_t,u_{t+1})$ with a deterministic decision rule on the resulting trajectory. The state can include external memory. Fix a finite family of prefixes $P$, and possible continuations or readout requests $Q$ after a time cut. Include any legal-action masking and tie rule in the reference decision $D(p,q)$. Allow a partial domain $E$ of valid pairs. The encoder sees the prefix before the request. The decoder receives the fixed-length code and request. All public parameters and lookup tables are free. Any data-dependent cache, skip path, mask or copy of the prefix crossing the cut must be counted or explicitly declared as side information.

This is a worst-case zero-error question at **one cut**. The query may be a whole future input string. The cost of implementing the encoder, retaining a code at other times, training, and numerically evaluating the decoder are separate questions.

## 2. Distinguishability theorem

Make a graph on prefixes. Connect two if there exists a query valid for both that requires different answers. With decoder side information $s(p,q)$, additionally require the same side information for that query. Assume one required label per pair, including a canonical label for any globally defined action equivalence.

**Claim.** With arbitrary encoding and decoding, the exact number of fixed-length bits at this cut is

$$B^*=\lceil\log_2\chi(G)\rceil.$$

**Proof.** A common code on an edge would give identical decoder inputs and contradictory required outputs. Every valid code is a proper coloring. Conversely, given a coloring, for each color, request and side value, the required answer is unique wherever defined. Store that answer in a table. Use arbitrary values on empty entries. Encoding the color gives the upper bound. ∎

If the encoder sees only $h_t$, first identify prefixes with identical available states. If a merged vertex would have a self-conflict, no state-only solution exists. For a complete rectangular domain with no side information, the graph is complete multipartite. Classes are exactly the distinct response rows $R_p=(D(p,q))_{q\in Q}$. Write their number as $M$. Then $B^*=\lceil\log_2 M\rceil$. With $d$ coordinates of $b$ bits each, $db\ge B^*$ is necessary. It need not suffice for a specified coordinate quantizer. When the decoder also knows the current action, count the largest number of distinct response rows within a single current-action class.

**Limited errors.** For a rectangular table and $2^B$ codes, each code decodes to a single response row. Therefore, to maximize the number of prefixes correct on *every* request, keep the $2^B$ most frequent distinct rows. Sum their frequencies. This bound is attainable. It does not measure average accuracy on individual requests.

**Across time.** For a fixed horizon with all strings valid, partition histories at each time by equality of all remaining decision responses, including immediate outputs if required. If histories agree, extending both by the same input gives histories that agree at the next cut, since every continuation there was already tested with this input prepended. The class transition is well defined. Thus a time-aware machine with free transition tables can attain the maximum of these per-cut widths. This extension need not follow for arbitrary partial domains or fixed continuous dynamics. A constant decision requires no information, so no positive architecture-only lower bound can hold universally.

## 3. Spatial extension

Consider a finite directed communication network embedded in the plane. Each edge e transports at most $b_e$ fixed bits during a fixed schedule. Include padding, timing and route choices if informative. All relevant prefix information starts on one side of a cut. Requests arrive on the receiving side **after** the transcript is sent, with no subsequent information from the prefix side. Any other receiver input is public or accounted for as side information. Concatenate the forward messages across this cut. Given their contents and fixed initial data, the receiving side can be simulated. Hence their total bit count is at least the cut's distinguishability bound. Feedback *after* a query reaches the sender would invalidate this reduction.

For each unoriented line with normal angle $\theta\in[0,\pi)$ and offset $s$, let $L(\theta,s)$ be a valid lower bound on the sum of crossing bits. Set it to zero where no reduction is justified. For an edge of length $\ell$ and direction $\phi$, the measure of offsets cutting it is $\ell |\cos(\theta-\phi)|$. Integrating over angles gives $2\ell$. Summing the finite edge contributions proves

$$\sum_e b_e\ell_e \ge \tfrac12\int_0^\pi\int_{\mathbb R} L(\theta,s)\,ds\,d\theta.$$

If one source must supply the same $B^*$-bit decision capability at every other terminal, every separating line needs at least $B^*$ bits. The integral of the projection width of a convex polygon is its perimeter. Indeed the sum of absolute projected boundary-edge lengths equals twice the width, and each edge integrates to twice its length. The result is $B^*$ times the convex hull half-perimeter. For a segment take twice its length as perimeter. More generally a shared hyperedge paid at its half-perimeter obeys the same identity using its projected width. Do not sum per-task lower bounds for correlated requests without proving a joint bound.

This elementary bit-accounting argument shares a geometric functional with arithmetic tensor geometry. It does not establish an adelic comparison, tensor approximation result, or a physical bandwidth bound for the CPU evaluator. The MarsMV4 prefix experiment has one logical receiver.

## 4. Precision for contractive scalar recurrences

Consider bits $u_t$ updating $x_0=0$ by $x_t=F_{u_t}(x_{t-1})$. Both maps take $[0,1]$ into itself, are increasing, and have lower and upper secant slopes $0<\lambda\le\rho<1$. Assume $F_0(0)=0$ and $F_1(0)-F_0(1)\ge\gamma>0$. At horizon T the decoder receives an exact threshold chosen from the midpoints between consecutive distinct reachable states and answers whether the final state is strictly above it. Threshold precision is free. There is no claim for a fixed readout with one constant threshold.

**History cost.** Two words that last differ at step j have states separated there by at least $\gamma$. Their common suffix leaves separation at least $\gamma\lambda^{T-j}$. All $2^T$ words have distinct response rows, so arbitrary fixed-length encoding needs exactly T bits. Storing the word attains it.

**Truncated dynamics.** Restrict the implementation to $Q_b(x)=2^{-b}\lfloor 2^b x\rfloor$ after each update, with unchanged comparisons. Here b counts fractional places. An explicit endpoint at 1 may require a separate flag in a general implementation. From initial 0, the maps above never reach 1 in finite time because of positive lower slope and $F_i(1)\le1$.

* Packing bound. Fix the last $T-m$ bits to zero. All $2^m$ truncated states lie in $[0,\rho^{T-m}]$ by the anchored contraction and downward rounding. Distinguishability forces
$$2^b\rho^{T-m}\ge 2^m-1\qquad (1\le m\le T).$$
* Anchored pair. The all-zero history and a 1 followed by zeros require different answers. The second truncated trajectory never exceeds its exact trajectory by monotonicity. It must end at least one grid step above zero. Thus $2^{-b}\le F_0^{T-1}(F_1(0))$.
* Sufficient precision. The trajectory error is strictly smaller than $2^{-b}\sum_{j=0}^{T-1}\rho^j$ by induction. If twice that upper bound is at most $\gamma\lambda^{T-1}$, no threshold decision changes. This is sufficient only.

**Exact affine family.** For $M=2^k$ with integer $k\ge1$, take $F_u(x)=(x+(M-1)u)/M$. Then

$$b_{\min}=k(T-1)+1.$$

The anchored pair gives $b\ge\lceil kT-\log_2(M-1)\rceil=k(T-1)+1$. For sufficiency, truncating after each step equals truncating just once at T. On the scaled grid, each step takes the floor after adding the integer $2^b(M-1)u$ and dividing by M. Discarding a previous fractional part cannot change that floor. Exact final numerators over $M^T$ are distinct multiples of $M-1$ by the base-M expansion. At the proposed b, the grid stride in numerator units is $M/2$. The error is at most $M/2-1<(M-1)/2$, so every comparison survives. ∎

**Nonlinear family.** Use $F_u(x)=x/4+\max(0,x-1/2)/8+11u/16$. We may take $\lambda=1/4$, $\rho=3/8$, $\gamma=3/8$. For $T\ge2$ the anchored positive state is $(25/128)4^{-(T-2)}$, giving $b\ge2T-1$. The [all-horizon proof](PRECISION.md) reaches this bound for every T from 3 onward. At T=2, three bits keep the two states distinct but fail a threshold comparison. Four bits work. This illustrates the gap between distinct storage and a prescribed readout.

## 5. General numerical perturbations

For a differentiable or nondifferentiable vector recurrence with per-step Lipschitz constants $L_t$ over both trajectories and additive errors bounded by $r_t$, telescoping the norm inequalities gives

$$\|\widetilde h_T-h_T\|\le\sum_{t=1}^T r_t\prod_{j=t+1}^T L_j.$$

For a winning action w and competitor j, let the logit difference be $K_j$-Lipschitz and initially positive by $g_j$. Multiplying the bound by $K_j$ and requiring a value strictly below $g_j$ for all j suffices. A failed test gives no lower bound.

For an affine recurrence $h_t=A_t h_{t-1}+v_t+e_t$ and affine logit differences with linear parts $c_j$, take independent error boxes $\|e_t\|_\infty\le r_t$. The largest possible loss of gap j equals

$$R_j=\sum_{t=1}^T r_t\left\|(A_T\cdots A_{t+1})^\top c_j\right\|_1.$$

Expand the recurrence and choose each error coordinate opposite to the sign of the propagated vector. Each summand simultaneously attains its bound for that rival. Thus strict winners survive all admissible errors iff $g_j>R_j$ for each competitor. This exact necessity uses independent attainable errors. It does not follow for deterministic rounding or for linearization of nonlinear trajectories.

## 6. Scope and antecedents

The coloring theorem and distinguishable-continuation reasoning are standard tools in zero-error coding and automata theory. The examples, derivations and evaluation code here are working research material. We make no priority claim. See [sources](SOURCES.md).
