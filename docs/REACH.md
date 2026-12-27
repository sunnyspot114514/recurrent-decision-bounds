# Reachable rounding schedules and signed gap changes

[中文](REACH.zh-CN.md) · [Section 17](ROUNDING.md) · [Data](../results/reach)

## Finite response theorem

Fix a board and internal precision p. A bit s_k switches nearest rounding on after update k. Each error is determined by the actual pre-round state z_k under the earlier bits, with value s_k times (Q_p(z_k) − z_k). For each time and rival let m be the positive clean winner gap and D(s) its decrease under schedule s. All gaps use the winner of that time's clean run. A strict loss occurs iff D(s)>m. Ties are separate.

For history h of length k−1 define a signed effect with all later switches off

$$
w_k(h)=D(h1\,0^{T-k})-D(h0\,0^{T-k}),\qquad
D(s)=\sum_{k=1}^T s_k w_k(s_{<k}).
$$

**Proof.** Insert switches in time order. Consecutive hybrid runs differ by the displayed increment for a one and coincide for a zero. Their differences telescope from D(0)=0. This identity includes nonlinear propagation and changes of rounding cells. It needs a deterministic evaluator and no derivative. The attribution depends on insertion order. The same vector identity holds jointly for endpoint changes and intermediate decreases.

Partition earlier histories at each k by a label c_k. Replace each increment by the maximum over histories sharing the label. Define

$$
U(c)=\max_s\sum_k s_k\max_{h:c_k(h)=c_k(s_{<k})} w_k(h).
$$

**Bound.** The true maximum is at most U(c). Refinement can only decrease it, with equality to the true maximum for singleton cells. Each summand dominates the corresponding true contribution since bits are nonnegative, and refinement shrinks its maximization set. Taking maxima preserves this ordering. For the last L bits as labels,

$$
\max_s D(s)=U_{T-1}\le\cdots\le U_0
=\sum_k\max(0,\max_h w_k(h))\le\sum_k\max_h|w_k(h)|.
$$

For example w_1=1, w_2(0)=1, w_2(1)=−1 gives U_0=2 but U_1=1. For a fixed all-on path, compare the signed sum with the sum of absolute values on that same path. The absolute bound also loses favorable signs even without cancellation.

Given the suffix tables, keep the greatest partial sum per suffix, append either bit, add its weighted table entry and merge equal suffixes by maximum. Induction gives U_L in O(T 2^L) operations per rival. Building the tables here still uses all schedules. A second refinement adds the vector of floor-coded gaps at the previous attained state (from update 3 onward) to L=2. We enumerate paths for this refinement. No assumption that the readout is a sufficient state is needed. Sampled maxima alone would invalidate the bound.

## Joint endpoint test

At updates 3 and 9 require every actual gap to remain positive and in the clean interval [floor(2^b e)/2^b, (floor(2^b e)+1)/2^b). Require a negative gap at some update 4–8. Unconditional scalar maxima can come from different schedules. For a joint outer test split schedules by the first r bits, take the convex hull of the complete gap vectors within each group and test the union. Each real vector belongs to its group hull. Each child hull lies inside its parent, so candidates can only disappear. At r=0 this is Section 17. At r=T the original strict and half-open tests recover exactly the finite set.

The LP uses one common vector of nonnegative mixture weights summing to one, closes the endpoint intervals and maximizes one decrease at a time. It screens rivals without any strict crossing in the group and allows 1e−7 slack on objective comparisons. Solver outputs are numerical diagnostics. Exact counts instead compare archived FP32 scores in double precision. Prefix search discards failed step-3 codes immediately and skips step 9 for histories with no intermediate loss. Causality makes both deletions exact. The script checks all mask identities. Its query counts simulate cached prefix readouts against 1016 per board (sum of 2^t for t=3…9), excluding the clean reference. They do not measure runtime.

## MarsMV4 results

We reused the first 64 boards (2404–2467) and exhaustively evaluated the last 64 (3108–3171) from the same 768-board sweep. The latter already had fixed-schedule results. Each board has 512 masks at each p, bit zero for update 1. Only the recurrent state is quantized after selected updates, leaving FP32 operations unchanged. This covers this schedule family only.

Boards with maximum bound divided by clean gap above one over intermediate rivals, **without endpoint constraints**.

|Block, p|Absolute|Signed independent|L1|L2|L4|L2 + 5-bit gap codes|Exact L8|
|---|---:|---:|---:|---:|---:|---:|---:|
|First, 8|21|15|15|12|10|7|7|
|Last, 8|16|14|11|9|7|6|6|
|First, 12|0|0|0|0|0|0|0|
|Last, 12|1|1|1|1|1|1|1|

At p=8 the fixed all-on path flagged 20 boards with absolute contributions and actually crossed on 4. Over schedules, L2 plus five fractional bits per gap matched all board classifications but differed from the exact maximum ratio on 4 boards by more than 1e−10. It occupied 61,798 of 65,408 possible history cells summed over boards and updates. At p=12 it occupied 9,419. Tightness at p=8 comes with little compression.

With **both endpoint codes preserved**, p=8 board counts pooled over the two blocks are

|b|Section 17 global hull|r=3|r=6|Exact boards|Exact board-mask pairs|
|---|---:|---:|---:|---:|---:|
|0|11|9|9|9|311|
|2|10|7|7|7|92|
|5|5|4|2|2|3|
|6|4|2|0|0|0|
|8|1|1|0|0|0|

Six prefix bits matched the exact classifications here. No general six-bit guarantee follows. At p=12 board **3108** accounts for all 32 intermediate losses. The update-4 gap against the same rival is +0.000826 clean, +0.002263 with update 1 alone, +0.000337 with 4 alone, −0.000466 with both, and +0.001824 with all four. Single-step superposition predicts a positive gap. Every continuation of mask 9 modulo 16 retains both endpoint codes at b=2. None does at b=5. These are dependent schedules on one board.

## Reproduction

From the repository root with NumPy and SciPy, use the first command to recompute the tables. The second regenerates the last block with the pinned upstream checkout from Section 17. Native floating-point differences may trigger the exact shared-logit check. Use the archived scores for the reported comparisons.

~~~bash
OPENBLAS_NUM_THREADS=1 python3 scripts/reach_score.py results/reach
bash mars/reach.sh /absolute/path/to/MarsMV4
~~~

[Direction bounds](../results/reach/memory_summary.csv) · [Endpoint tests](../results/reach/prefix_summary.csv) · [Witnesses](../results/reach/witnesses.csv) · [Derived data license](../mars/LICENSE)
