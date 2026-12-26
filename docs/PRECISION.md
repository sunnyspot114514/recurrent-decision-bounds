# Precision of scalar contractive recurrences

All results here use a specific decision family. Start at zero. Each of T bits selects one of two increasing maps from [0,1] into [0,1]. The ideal outputs answer strict comparisons with **every midpoint between adjacent reachable states**. Query precision is free. The implementation applies the unchanged maps and rounds down to a multiple of $2^{-b}$ after every step. We count fractional places. The midpoints are always those of the ideal dynamics. An output at its lower midpoint fails. A smaller b can never repair such a failure because the grids nest and the updates are monotone.

## 1. A rate controlled by the shortest image interval

Assume positive gap $\gamma$ between the two first-level images, slopes of every secant in $[\lambda,\rho]$ with $0<\lambda\le\rho<1$, and bounded distortion. Specifically, for every finite composition w all its secant slopes are within a fixed factor K of each other. Write $d_n$ for the smallest length of a depth-n image of the unit interval, with $d_0=1$.

**Claim.** For T at least two, the optimal grid width satisfies

$$ b_T=-\log_2 d_{T-1}+O(1)=\alpha T+O(1),\qquad
\alpha=\lim_{n\to\infty}\frac{-\log_2 d_n}{n}.$$

The unrestricted history code uses exactly T bits by distinguishability. All constants in the grid estimate are independent of T.

**Lower bound.** Fix a suffix of length T−2 attaining the smallest interval. Vary the first two bits. There are four distinct ordered states in an interval of length $d_{T-2}$. The two middle reconstructed states must be distinct and inside this interval, because the adjacent midpoint queries bracket them. This holds even if other histories intervene. Hence $2^{-b}<d_{T-2}$. Removing the last update of a minimizing word gives $d_{T-1}\ge\lambda d_{T-2}$. Together these yield $b>-\log_2 d_{T-1}+\log_2\lambda$.

**Upper bound.** At the last differing bit, two trajectories separate by at least $\gamma$. Their common suffix of length s has every secant slope at least $d_s/K$. Since $d_{s+1}\le\rho d_s$, the smallest final gap is at least $\gamma d_{T-1}/K$. Rounding errors accumulate to strictly less than $2^{-b}/(1-\rho)$. It suffices to make the latter at most half the gap.

**Limit.** Bounded distortion gives $d_n d_m/K\le d_{n+m}\le Kd_nd_m$ by composing two words and comparing the outer slope on a subinterval to its slope on the unit interval. For $a_n=-\log_2 d_n$, $a_n+\log_2 K$ is subadditive and $a_n-\log_2 K$ superadditive. Their normalized limits agree because they differ by $2\log_2 K/n$. Applying the infimum and supremum characterizations gives $|a_n-n\alpha|\le\log_2 K$.

Both examples below have just one kink at 1/2. After the first input all trajectories with that same input are on one side of the kink. Thus all later slopes for a fixed word are identical across starting points. Only the first factor contributes to distortion.

## 2. Exact result for the earlier ReLU cell

$$F_u(x)=x/4+(x-1/2)_+/8+11u/16.$$

**Claim.** The minimum is 1 for T=1, 4 for T=2, and $2T-1$ for every $T\ge3$.

For T=1 compare 0 and 11/16. For T=2 the ordered states have numerators 0,25,88,113 over 128. At b=3 the last word 11 rounds to 96/128 and misses the midpoint 201/256. At b=4 the four grid numerators are 0,24,88,112. For longer words, 1 followed by zeros reaches $(25/128)4^{-(T-2)}$. At b below $2T-1$ it collapses to zero.

For sufficiency, measure everything in units of the proposed grid. Put $A=2^{2T-1}$ and $C=11A/16$. Both C and A/16 are integers. The scaled update is $x/4+Cu$ below the kink, $3x/8-A/16+Cu$ above it. The preceding input selects the branch for the exact and rounded paths alike. Each rounding loses at most 7/8 of a unit. Thus the total deficit stays strictly below $(7/8)/(1-3/8)=7/5$.

It suffices to check that the higher endpoint remains strictly above the midpoint for every adjacent pair. If their last differing bit is at position j at least 2, the gap is at least $(3/8)A/4^{T-j}\ge3$. Otherwise only the first bit differs. At step two the gap is $H=25A/128$. Let m be the number of ones in positions 2 through T−1. The final gap equals $(25/16)(3/2)^m$.

- For m at least two, half the gap exceeds 7/5.
- For m zero, the lower endpoint is $Cu_T$, and the higher rounded endpoint is $Cu_T+\lfloor25/16\rfloor$. Nested floors under division by four collapse to a single floor. The midpoint offset is 25/32.
- For m one, write r for the position of that one, and $n=T-r-1$. Immediately after step r the higher exact endpoint is $C+G$ where $G=(25/16)4^{T-r}$. Its rounded value is $C+\lfloor G\rfloor$, with deficit $\delta\le1/4$. One upper branch and n lower branches remain. The exact lower endpoint is $Cu_T+L$ with $L=H/4^n=(25/16)4^{r-1}$, and its fractional part is either 0 or 1/4. The rounded higher endpoint is
$$Cu_T+\left\lfloor L+75/32-3\delta/(8\cdot4^n)\right\rfloor.$$
The last term subtracted is at most 3/32. Thus the rounded higher endpoint exceeds the exact lower one by at least $2-1/4=7/4$, greater than the midpoint offset 75/64.

This exhausts the cases. The experiment independently enumerates all input words through T=16.

## 3. A family whose hardest history alternates

Let $M=2^k$, $k\ge3$, and $D=1-2/M$. Set

$$F_0(x)=\frac{3x-(2x-1)_+}{M},\qquad
F_1(x)=D+\frac{x+(2x-1)_+}{M}.$$

**Claim.** For all $T\ge2$, $b_T=k(T-1)$. Here $d_n=2M^{-n}$ for n positive. After the first step, switching symbols selects slope $1/M$, repeating selects $3/M$. Constant words alone give the wrong rate.

**Proof.** Put $N=M^{T-1}$. At time t, each ideal state is an even integer divided by $M^t$, by induction using the formulas. Therefore both grids with N and N/2 subdivisions reproduce all updates before T exactly. Only the last floor matters.

For two states whose last differing bit is at position j at least two, the final gap in N-grid units is at least $(1-4/M)M^{j-1}\ge4$. If only the first bit differs, the lower endpoint starts with zero, hence has even integer final coordinate in these units. At step two the gap multiplied by M is $2-6/M$ if the second symbol is one and $2-2/M$ otherwise. Each subsequent step adds a factor 1 or 3 to the gap in final scaled units. In particular the final gap g exceeds one. Since $\lfloor g\rfloor>g/2$ for every $g>1$, the N-grid preserves all the required decisions.

For necessity, choose first symbol zero versus one and the common suffix 1010… starting at step two. The scaled gap is $2-6/M<2$. Both outcomes fall on the same N/2-grid point after flooring because the lower endpoint is even in N-grid units. The higher answer fails its lower midpoint query. Every coarser grid fails by monotonicity. ∎

[Exact integer tests](../scripts/alternating.py) cover eight choices of k and all horizons from 2 through 16. These checks support the proofs and do not replace them.
