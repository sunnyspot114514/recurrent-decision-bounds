# Finite flips on an endpoint level set

[中文](FIBER.zh-CN.md) · [Previous timing task](CROSSING.md) · [Audit](../results/fiber)

## A finite-amplitude sufficient condition

Work in a Euclidean intervention chart. Fix the clean winners and the legal action set. Let E collect their score differences against every competitor at the first and last observed steps. Let f be one clean winner-minus-competitor margin at an intermediate step, with m=f(x)>0. Other steps may change too. Strictly negative f certifies divergence from the clean decision at that step. Ties are excluded. The following is a deterministic statement about smooth maps, independent of the empirical estimator.

Assume E and f are C² on a neighborhood of the closed radius-R ball about x. Assume DE has constant positive rank there and its smallest nonzero singular value is at least σ>0. Write M for the level set E=E(x). Use the following uniform bounds on the ball:

$$
\|D^2E[u,u]\|\le H_E,\quad |D^2 f[u,u]|\le H_f,\quad
\|P_{(\ker DE)^\perp}\nabla f\|\le G_N,\qquad \|u\|=1.
$$

Set

$$
a=\|P_{\ker DE(x)}\nabla f(x)\|,\qquad
K=H_f+G_N H_E/\sigma .
$$

Let r be the infimum of Euclidean distances to points on M in the ball with f<0 (infinity for the empty set). For a>0,

$$
r\ge r_-=\frac{2m}{a+\sqrt{a^2+2Km}}.
$$

If additionally $a^2>2Km$ and

$$
r_+=\frac{2m}{a+\sqrt{a^2-2Km}}<R,
$$

then a strict hidden flip exists on M and $r\le r_+$. The upper bound concerns an infimum. At the root itself the path might only tie. A zero discriminant cannot guarantee strict crossing. For K=0 both radii reduce to m/a. For constant E use K=H_f. With a=0 the lower bound follows directly from the quadratic inequality below, but the upper test is inconclusive.

**Lower bound.** Let λ be the minimum-norm multiplier satisfying
$DE(x)^\top\lambda=P_{(\ker DE(x))^\perp}\nabla f(x)$.
Its norm is at most $G_N/\sigma$. The function
$g(z)=f(z)-\lambda^\top(E(z)-E(x))$
equals f on M, has gradient norm a at x and second directional derivatives bounded by K on the entire chord. Taylor's inequality gives $f(z)\ge m-a d-Kd^2/2$ for $z\in M$, $d=\|z-x\|$. Solving yields the lower bound, even for disconnected components. A geodesic lower bound alone would not imply this chord bound.

**Upper bound.** Follow a unit-speed geodesic γ on M from x along the negative normalized tangent gradient. Constant rank gives a local embedded level manifold. A geodesic exists for every length s<R: its displacement is at most s, and on any shorter closed ball its position and unit velocity stay in a compact subset of the tangent bundle, allowing continuation. C² suffices for existence, without needing uniqueness. The acceleration is normal, so twice differentiating the constraint gives

$$
\gamma''=-DE(\gamma)^\dagger D^2 E(\gamma)[\gamma',\gamma'] .
$$

Consequently $|(f\circ\gamma)''|\le K$. Integrating from the initial slope −a gives $f(\gamma(s))\le m-as+Ks^2/2$. This becomes strictly negative just after the smaller root. Chord distance never exceeds path length. This proves the upper bound. The construction uses all endpoint margins, a stronger constraint than equal endpoint winners. For multiple competitors take the minimum lower bound over all margins and the minimum upper bound over margins passing the test.

**Measured endpoint tolerance.** If $\|E(z)-E(x)\|_\infty\le\epsilon$, the same chord proof gives
$f(z)\ge m-\epsilon\|\lambda\|_1-ad-Kd^2/2$. Replace m in the lower radius by $\max(0,m-\epsilon\|\lambda\|_1)$. The exact-fiber upper construction still satisfies the relaxed constraint. The relaxed lower bound becomes vacuous when endpoint leakage alone can consume the margin. The real-arithmetic result does not bound FP32 rounding error without additional enclosures.

## Sharp cases and failure modes

For E(u,v)=v and f=m−au±Ku²/2 at the origin, the minus and plus signs attain the lower and upper thresholds, respectively, in a large enough ball. With the plus sign and $a^2\le2Km$ no strict flip occurs despite a nonzero tangent gradient. With $f=m-u^2$ the tangent gradient vanishes yet finite flips occur. Thus a rank increase is neither necessary nor sufficient for nonlinear finite flips.

A curved check uses $E(u,v)=v-u^2/2$ and $f=.1-u+v$. The tangent line leaves the fiber immediately. On the exact parabola the first tie is at $u=1-\sqrt{.8}$, and the chord length is $\sqrt{u^2+u^4/4}$. On the unit ball one can take σ=1, H_E=1, H_f=0 and $G_N=\sqrt2$. See [analytic checks](../scripts/fiber_check.py). These bounds and examples do not establish novelty.

## What a finite-difference test can measure

At a regular point with unit tangent v the geodesic second derivative is

$$
D^2 f[v,v]-Df\,DE^\dagger D^2E[v,v].
$$

The second term accounts for bending of the endpoint level set. This motivates comparing linear, straight quadratic and constrained quadratic predictions. A pointwise second derivative cannot substitute for uniform K. A numerical endpoint correction may reach another branch, so its observed chord is neither a guaranteed geodesic nor the minimum flip radius. Full trajectories enter the derivatives. This is retrospective geometry, with no online speedup claim.

## Frozen MarsMV4 protocol

Use all 768 held-out boards of Section 14 (IDs 2404–3171). Use the same 24 coordinates and spin exponential at update 0 as [timing.cpp](../mars/timing.cpp), and the same diagnostic readouts at steps 3–9. E stacks step 3 and 9 clean-winner gaps against every other legal move. Test the five intermediate steps 4–8 against their respective clean winners, allowing natural winner changes. A hidden event has both endpoint winners strictly preserved and some intermediate gap strictly negative. A near-invariant hidden event additionally has maximum absolute endpoint gap drift ≤0.001 in raw score units. Also report 0.0001 and 0.01 sensitivity. A tie is neither strict preservation at an endpoint nor a strict loss for that competitor. The ordinary hidden counts use all attempted interventions in the paired sample as denominator, unlike Section 8's fraction conditional on a prior change.

Estimate the 7 gap Jacobians B by centered differences at ±0.025. Use SVD with relative cutoff 1e−6. Pair methods only on boards with a nonempty endpoint tangent space U. Report excluded boards in coverage.csv. The rank is numerical, restricted to these coordinates. It cannot exclude finite flips outside this linearized subspace. Let Q be the step-3 kernel.

* random, current and endpoint_random draw Gaussian directions in the full chart, Q and U. Seeds are board-specific. The archived random control uses the earlier RNG stream.
* high and low maximize and minimize step-3 spin gain in Q. Check their two-sign counts against [archived step 3](../results/crossing/eligibility.csv) and [steps 4–9](../results/crossing/test.csv).
* current_target and endpoint_target choose the projected intermediate gap gradient with largest projected norm divided by clean gap, in Q and U respectively. Both use future information. linear_radius is the reciprocal of the latter maximum, or −1 when U is empty.
* corrected starts from endpoint_target at the requested coefficient norm. At most six times, solve the joint linearized endpoint and fixed-radius equations by minimum-norm least squares, renormalize to the requested radius and accept the first residual decrease with step size 1, 1/2, 1/4 or 1/8. Jacobians use ±0.003. Stop at drift below 0.00005 or no improvement. Keep all failures. This procedure targets the endpoint equations, without optimizing the intermediate loss after initialization. corrected_random uses the same procedure on endpoint_random for the first and last 128 boards separately. This exploratory control was added after inspecting the first 128 outcomes. The last block was selected before its correction outcomes were examined, with the same radii, threshold and two signs. Both blocks come from the same historical dataset.

For each direction test both signs at chart radii 0.5 and 1.0. Cost is unequal. The common audit logs 391 evaluator calls per board, excluding setup and seven final measurements per trial. This count includes redundant evaluations and diagnostics that individual methods could skip. Correction adds calls per trial. The separate curvature run repeats the clean and Jacobian measurements plus two evaluations per step per difference scale. No speed comparison is intended.

For the descending sign of endpoint_target, predict any negative intermediate margin on the corrected trial using linear, straight quadratic and constrained quadratic approximations. Use the requested radius as local path length and central differences ±0.05 and ±0.1. The two signs may yield different events. The curvature replay skips boards with at least 24 endpoint rows, so the score script checks that none of these has a numerical null direction on this sample. Report all attempts and the postselected subset within tolerance separately. The curved model is a local approximation to the geodesic, while the numerical corrector fixes chord length. This test mixes approximation and path errors. Paired percentile intervals resample boards 3,000 times with both signs together where applicable, without multiplicity correction. The boards were used previously. Treat all comparisons as exploratory.

## Reproduce

Follow [the pinned checkout instructions](EXPERIMENTS.md). Use Linux x86-64 with GCC 14, Python 3 and NumPy (tested with 2.3.5). Run from the repository root, passing absolute output directories. The CSV reader prefers uncompressed replays over archived gzip files. The upstream license is in [mars/LICENSE](../mars/LICENSE).

~~~bash
python3 scripts/fiber_check.py
bash mars/fiber.sh ../MarsMV4 "$PWD/replay" 768
bash mars/fiber.sh ../MarsMV4 "$PWD/replay" 768 --curvature
bash mars/fiber.sh ../MarsMV4 "$PWD/replay" 128 --control
bash mars/fiber.sh ../MarsMV4 "$PWD/replication" 128 --control --last
cp replication/control.csv replay/replica.csv
python3 scripts/fiber_score.py replay
# Or regenerate summaries directly from the archive
python3 scripts/fiber_score.py results/fiber
~~~

## Results

Of 768 boards, 433 had a nonzero numerical endpoint kernel. The other 335 do not enter the paired rates. The archive contains 20,556 main interventions including controls on excluded boards. One intermediate tie occurred in an uncorrected endpoint_target trial. The high and low gain two-sign event counts agreed with the original archive board by board at both radii.

| Direction | Hidden at 0.5 | Hidden at 1 | Hidden with drift ≤0.001 at 0.5 / 1 |
|---|---:|---:|---:|
| Current kernel, high gain | 214 | 257 | 0 / 0 |
| Current kernel, low gain | 131 | 200 | 0 / 0 |
| Current kernel, targeted | 365 | 382 | 0 / 0 |
| Endpoint kernel, targeted | 249 | 342 | 0 / 0 |
| Endpoint kernel, targeted and corrected | 248 | 357 | 248 / 349 |

Each cell uses 866 trials per radius. The current-kernel target found more winner-only events. Correction primarily improved margin preservation. The corrected trials kept both winners in all 1,732 attempts and met the drift criterion in 1,688. The 597 near-invariant events spanned 279 boards and survived tightening the threshold to 0.0001. Board 2636 at radius 1, descending sign, reached an intermediate gap of −4.877 with endpoint drift 0.0000229. Across the two radii, correction added 247 and 346 evaluator calls per attempt on average.

With identical correction, targeted versus random near-invariant events were 32 vs 21 and 48 vs 29 per 142 attempts in the first block. In the last block they were 44 vs 22 and 60 vs 39 per 140. Last-block differences were +15.7 and +15.0 percentage points (paired 95% intervals 8.6 to 22.9 and 8.6 to 21.4).

For the descending sign, at difference scale 0.05, the linear and straight quadratic rules each classified 406/433 correctly at radius 0.5 and 388/433 at radius 1. The constrained quadratic rule reached 422 and 397. Its paired accuracy differences from linear were +3.70 points (95% interval 1.62 to 6.00) and +2.08 (−0.92 to 4.85). Scale 0.1 gave 424 and 398. These labels concern any intermediate divergence on a selected direction, not the exact first step in Section 14. The measured endpoint tolerance and pointwise curvature estimates do not certify uniform smoothness, constant rank or a rigorous MarsMV4 radius.

[Full summary](../results/fiber/summary.csv) · [Archive check](../results/fiber/archive.csv) · [Corrected controls](../results/fiber/control_summary.csv) · [Paired differences](../results/fiber/control_paired.csv) · [Curvature](../results/fiber/forecast.csv)
