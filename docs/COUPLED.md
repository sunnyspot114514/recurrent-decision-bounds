# Cross-head amplification and decision-selective damping

[中文](COUPLED.zh-CN.md) · [Scores](../results/coupled/scores.csv) · [Paired contrasts](../results/coupled/paired.csv) · [Growth](../results/coupled/growth.csv)

## A finite-horizon invariant

Use column vectors for the proof and transposed row maps in code. At a legal square let u=(s,d) contain the perturbed minus clean centered score and 24 three-component spin differences. We forecast the clean scores separately with the original three-segment model. The response model is

$$
u_{k+1}=A_k u_k,\qquad A_k=\begin{pmatrix}\alpha_k&w_k^T\\0&D_k\end{pmatrix}.
$$

The same score row is used throughout. Independent rotations are SO(3) actions induced by SU(2). Adding a per-head scalar in [0,1] gives the open baseline. A dense D mixes heads within a square. In its singular basis, a gain above one amplifies the corresponding input direction. Clipping gains at one gives the nearest spectral contraction in Frobenius norm by singular-value projection. This bounds spin growth alone. The score can still accumulate.

Immediately after update k, stack the spin parts of the future score rows into F. For every t from k+2 to 9, include the row

$$
e_s^T A_{t-1}\cdots A_{k+1} E_d,
$$

where E inserts spin coordinates with zero score. A spin edit delta is invisible to every future score exactly when F delta is zero. With P the orthogonal projection onto the row space of F, replace the spin after the step by

$$
L d = [I-\eta(I-P)]d,\qquad 0\le\eta\le1.
$$

**Proof.** The current score is untouched. Each future score shift is a row of F applied to the edit. Since F(I-P)=0, all vanish. With multiple edits, expand the edited trajectory using the original maps and an additive impulse at each edited state. Each impulse lies in its own future kernel even though it depends on previous edits. Their contributions sum to zero. All square scores, margins and deterministic first-change times are preserved. At most five score rows remain after step 4, leaving at least 67 of 72 spin dimensions invisible per square. This conclusion is specific to these maps, readout and horizon.

For any other edit the stacked score error squared is delta-transpose times F-transpose F times delta. Keeping the leading right singular direction minimizes worst-case leakage among rank-one protected subspaces, with operator leakage eta times the second singular value (zero for rank one). This follows from the best rank-one approximation theorem. It does not optimize first-change accuracy. With independent edits of size at most r after each step, sum the individual row norms times r for a score bound. Shared errors require their joint support function.

**Finite precision.** For a score row v pulled back to step 3, two independently rounded square states in floor cells with b fractional bits have a pairwise margin radius of 2^(-b) times the L1 norm of v about their cell centers. The clean path stays fixed. Check that the strongest rival's lead over the clean winner lies outside this radius at each step through the first predicted change, or through step 9 if none. The certificate concerns the surrogate under input quantization only. The null edit preserves the whole score map and thus every such radius. Computation uses floating point, strict tests and the repository tie convention. No interval arithmetic is used.

## Experiment

We reuse 2,404 training boards and draw 768 evaluation boards using seed 8261049, excluding D4-equivalent positions from the joint, quadratic, horizon, structured and crossing prefix files. Each board has twelve interventions. The step-3 winner must agree. The training trajectories were reused after matching training directions and early records. The replay script regenerates them. No test suffix is needed to fit or rank. The [older split](../results/coupled/horizon/scores.csv) is a retrospective check.

The response fit pools square-level samples within steps 4, 5–6 and 7–9. Rotation uses proper Procrustes, open uses the same rotation with the fitted scalar clipped to [0,1]. Block and dense use ridge with a 1% diagonal penalty scaled by input energy. Capped clips singular values of dense after fitting. After steps 4–8, null damps the exact invisible subspace by 25%, keep1 damps all but the leading direction, damp1 damps just that direction, and uniform damps everything by 25%. These edits affect different numbers of dimensions. The old segments baseline also allows score-to-spin feedback. Compare block with dense to isolate cross-head terms.

Of 8,783 eligible trials, 2,625 changed by step 9. Hits require the exact first step. FP counts alerts on trials without changes. We report native alerts and a retrospective common budget of 2,389, the smallest native count across the ten dynamical variants on both splits. Rank by maximum predicted rival lead over six steps, retaining first-crossing times. The previous classifier ranks by maximum event-step probability and predicts its mode among event steps. Its native alarm threshold is 0.5 on event probability. Frozen2 and joint2 have native counts only. The classifier uses different features. Paired intervals resample 768 boards 3,000 times with fixed selected alerts, conditional on the fitted models and rankings, without multiplicity correction. No deployment threshold was tuned.

Spin SSE sums squared response errors over all steps, trials, legal squares and coordinates. Gap SSE uses the change in the score difference of the true clean top two at each step, for evaluation only. Both are divided by segments SSE. Growth counts increases above 1e-10 in squared spin difference over legal squares. This is an observed projection of the state, not a full-system stability test.

Dense reduced spin SSE by 36.6% versus block but timed 255 versus 262 changes at equal budget. The dense score map changed by at most 3.56e-15 under null damping, despite spin SSE rising from 0.669 to 1.063 relative to segments. Keep1 hit 263 versus 255 for dense and 477 for the classifier. Its eight-hit gain reversed to minus one on the older split. At eight fractional bits dense and null both certified 4,795 trials, of which 2,813 matched the engine. This illustrates the separation between state fidelity, decision invariance and prediction quality.

## Replay

Use the [horizon setup](HORIZON.md) with NumPy and scikit-learn. Run from the repository root with a new work directory. Derived data follow [the MarsMV4 license](../mars/LICENSE).

~~~bash
bash mars/coupled.sh ../MarsMV4 ../coupled-run
diff results/coupled/counts.csv ../coupled-run/counts.csv
~~~

For the older split, use the horizon prefixes in place of the fresh generator line. The two splits use local board numbers. The boards file gives eligible, event and matched hit counts per board. No weights or raw activations are required for inspecting the summaries.
