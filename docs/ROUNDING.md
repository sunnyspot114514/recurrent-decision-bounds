# Internal state rounding and endpoint resolution

[中文](ROUNDING.zh-CN.md) · [Endpoint-only theory](NUMERICAL.md) · [Data](../results/rounding)

## A time-indexed observation bound

Fix one input, a finite horizon and the unique clean winners. Compare a clean recurrence with one that rounds selected state coordinates **after** each update. At step k write the realized injected error as

$$
w_k=Q_{p_k}(F_k(\tilde h_{k-1}))-F_k(\tilde h_{k-1}),\qquad
\|w_k\|_\infty\le q_k=2^{-p_k-1}.
$$

This is nearest rounding on a fixed dyadic grid without clipping. Set q to zero for unrounded updates. The bound refers only to the added quantizer. For an affine recurrence and affine readouts, stack the endpoint reference-winner gaps into e and take one intermediate gap m>0. Their changes equal

$$
\delta e=\sum_k E_k w_k,\qquad \delta m=\sum_k v_k^\top w_k .
$$

For readout gradient c at step t, the block acting on error k is $c^\top A_t\cdots A_{k+1}$ for $k\le t$, and zero otherwise. This follows by induction on the state difference. A prior intervention can be included as another block with its own support function. In particular the radius-R Euclidean block from Section 16 contributes $R\|v_0+E_0^\top y\|_2$.

An observer records $\lfloor 2^b e\rfloor$ without clipping. Let $\Delta=2^{-b}$, $\ell=e-\Delta\lfloor 2^b e\rfloor$ and $u=\Delta\mathbf1-\ell$. Define $y_+=\max(y,0)$ and $y_-=\max(-y,0)$ componentwise.

**Claim.** Over independent additive boxes, the supremum of the gap decrease consistent with the same endpoint codes and positive endpoint gaps is

$$
H_{p,b}=\min_y\left[
\sum_k q_k\|v_k+E_k^\top y\|_1
+u^\top y_++\ell^\top y_-\right].
$$

**Proof.** Maximize $-\sum_k v_k^\top w_k$ in the boxes under $-\ell\le\sum E_kw_k\le u$. The polytope contains zero and is bounded. Dualizing the upper and lower endpoint rows and subtracting their nonnegative multipliers gives y. For fixed y the cheapest split is its positive and negative parts. Each box contributes its support in the residual direction. Linear programming duality gives equality. Scaling toward zero approaches every optimum while excluding the open upper faces and keeping endpoint gaps positive. Thus $H_{p,b}>m$ is necessary and sufficient for a strict loss **in the box model**. To rule out all strict losses check every intermediate rival. Equality does not rule out a tie.

Actual deterministic errors depend on previous states. Every realized path of this affine quantized recurrence belongs to the box, but the optimizer need not be physically attainable. A positive test is not a witness for deterministic rounding. The box bound is monotone with finer internal grids and nested observation cells. Actual rounding paths need not be nested.

For uniform p and any y, a simple sufficient tradeoff is

$$
2^{-p-1} A(y)+2^{-b}B(y)\le m,
\quad A(y)=\sum_k\|v_k+E_k^\top y\|_1,\quad B(y)=\|y\|_1.
$$

If $m>2^{-b}B(y)$ and A is positive, it suffices to take $p\ge\lceil\log_2[A(y)/(2(m-2^{-b}B(y)))]\rceil$ with nonnegative integer p. If A vanishes no internal precision term remains for this multiplier. Setting y=0 ignores endpoint observations. The coordinate-sensitive terms also permit different bit allocations by time. This is a sufficient budget for the relaxation, not a general lower bound on processor precision.

**Nonlinear extension.** Suppose the stacked input-to-gap maps have remainders bounded componentwise by η at the endpoints and by η_m for the intermediate gap over the whole error box. Add $|y|^\top\eta+\eta_m$ inside the bound. This follows by substituting the remainders in the same support inequality. Validated Hessian or interval bounds would be needed for a model-wide certificate. The FP32 experiment below does not assume these bounds or exact affine behavior.

## Exact finite schedule test

For a fixed precision, let S be the finite set of masks that switch rounding on or off at each step. Each mask produces actual endpoint drift d_s and intermediate gap decrease a_s, including all nonlinear interactions. Enumerating masks with the true half-open codes and strict winner tests settles existence on S. A cheaper mathematical description of the convex relaxation is

$$
\min_y\left[\max_{s\in S}(a_s-y^\top d_s)+u^\top y_++\ell^\top y_-\right].
$$

This follows from the same LP with convex weights over S. It can mix incompatible schedules. Here it requires the observed trajectories and tests tightness only. For each rival that ever strictly crosses, the script fits y by LP and re-evaluates its support over every mask. It skips rivals that never cross. A ratio above 1−1e−7 is retained as a candidate. The exact count uses measured margins without this tolerance. This is a finite audit, not a cheaper online forecast.

The response to a mask admits an exact multilinear expansion on the Boolean cube: for each subset J the coefficient is the alternating sum of responses to subsets of J. Inclusion-exclusion reconstructs the response. Single and pair models retain only terms of degrees one and up to two, respectively, plus the clean intercept. These are finite changes of the actual rounded model, not Taylor derivatives. We verify both the two-step interpolation and agreement of all shared prefix replays. Errors of the truncated models are evaluated only on masks with three or more rounded steps.

## Protocol

Reuse the 768 Section 14 boards (2404–3171), without selected initial perturbations. Only the 4,608 FP32 Scur entries are rounded after each selected complete recurrent update. Use round-to-nearest, ties-to-even and no renormalization. Weights, links, S0, intermediate arithmetic and the policy head remain as in the CPU evaluator. Internal p counts binary fractional bits, not an IEEE format. The diagnostic readouts at steps 3 through 9 use the original legal mask. The baseline winners match the Section 14 archive at all 5,376 positions.

Compare rounding every update, only update 3, updates 4–9, and only the last update of each diagnostic run. The latter is a separate readout control, not one shared recurrent path. A hidden flip preserves the unique winners at both 3 and 9 relative to their respective clean winners, and loses a clean winner strictly at least once at 4–8. A code-hidden flip also preserves every endpoint gap code from Section 16. Observation alone cannot change a decision. Section 16 optimized the initial perturbation using future information, so its search yields are not a matched baseline. We reuse its observer and vary only rounding here.

In a separate exhaustive audit use the first 64 boards, p=8 and 12, and all 512 masks per board. Bit 0 selects update 1. Shared prefixes need one evaluation only. Mask events are clustered by board and are not independent samples. Negative b in the mask tables means winners only. In trials and events, separate is the first distinguishing b, 25 if none through 24. Intervals use 3,000 paired board resamples without multiplicity correction. Results are exploratory and specific to these boards.

## Reproduce

Follow the [pinned checkout](EXPERIMENTS.md) and use GCC 14, Python 3.12, NumPy 2.3 and SciPy 1.17. Use one binary for both passes. Separate compilations in development differed by small FP32 amounts. Only the final same-binary pair is included. Hardware and compiler variation may affect ties and bin edges.

~~~bash
python3 scripts/rounding_check.py
bash mars/rounding.sh ../MarsMV4 "$PWD/replay17"
# From archived scores alone, with the previous winner records
python3 scripts/rounding_score.py results/rounding
~~~

The NPZ suffix gives the starting board ID. Each file stores the common step, precision and mask order, board legal bitsets, maximum injected coordinate error per evaluation and FP32 legal scores concatenated in increasing square order. raw blocks have 64 boards and masks blocks have 8. The clean row uses p=0 and mask zero. The wrapper generates trials.csv, archived as trials.csv.gz. The upstream [license](../mars/LICENSE) applies to derived data.

## Findings

At p=8 the all-step run produced 34 winner-hidden cases versus 11 with one rounding at step 3 (27 unique to all-step and 4 unique to once, paired difference +2.99 percentage points, 95% interval +1.56 to +4.43). The last-update control found 12 and rounding after step 3 found 18. At p=12 the all-step run still had 3 cases, all indistinguishable at b=2. At p=8 none of the 34 survived b=2. Finer internal precision changed which boards flipped and how visible their endpoint changes were. No winner-hidden cases were seen in all-step mode at p=16 or 20. This does not establish a universal precision threshold.

| Internal p | Once at 3 | All steps | All steps and b=0 | All steps and b=2 |
|---:|---:|---:|---:|---:|
|4|151|235|0|0|
|6|48|94|0|0|
|8|11|34|10|0|
|10|2|10|5|2|
|12|0|3|3|3|
|16|0|0|0|0|
|20|0|0|0|0|

In the 64-board audit at p=8, 422 of 32,768 board–mask pairs were winner-hidden across 7 boards. Testing only all steps found 2 boards. At b=0,2,5,6 the exact numbers of affected boards were 6,5,2,0. The convex relaxation retained 7,6,4,3 candidates respectively. No p=12 mask produced a winner-hidden flip on this subset. Board 2447, mask 296 (updates 4,6,9), crossed at step 8 with margin +0.008811 to −0.001450. Endpoint codes first differed at b=6.

On schedules with at least three injections, 401 winner-hidden events occurred at p=8. Adding pair interactions to single-step superposition raised true positives from 81 to 200, but also raised false positives from 317 to 773. At b=2, true positives fell from 33 to 12 out of 70, with false positives falling from 112 to 22. Pair terms do not consistently improve detection. This is an offline finite-response comparison, not a direct comparison against trained timing predictors.

[Counts](../results/rounding/summary.csv) · [Paired estimates](../results/rounding/paired.csv) · [Masks](../results/rounding/mask_summary.csv) · [Relaxation](../results/rounding/relaxation.csv)
