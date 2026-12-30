# Recurrent Decision Bounds

[🇺🇸 English](README.md) | [🇨🇳 中文说明](README.zh-CN.md)

**How many bits must a recurrent system retain to make the same decisions after a future input?**

This research archive studies three costs that can differ sharply. A history can be encoded by the answers it must support, a numerical trajectory can be stored on a fixed grid, and a distributed model can exchange messages at specified precision.

## 1. Future decisions determine the information required at a cut

Fix a set of input histories. After a state is encoded, a decoder receives a continuation and must return the reference decision. If every continuation is valid for every history and there is no free side information, the exact fixed width is $\lceil\log_2 M\rceil$ bits for M distinct rows of answers. Two rows that disagree on any common request cannot share a code. Sending a row index attains this bound with a free lookup table.

**MarsMV4 policy test.** The same 1,124 legal histories are used throughout. STOP asks for the present move. Each added request asks for a response after one legal continuation.

| Requests available to the decoder | Distinct response rows | Minimum bits |
|---|---:|---:|
| STOP | 51 | 6 |
| + g4 | 561 | 10 |
| + g3 | 862 | 10 |
| + g5 | 992 | 10 |
| + g6 | 1,042 | **11** |

A 10-bit code must fail at least one request on **18 of the 1,124 histories**. If the current decision is supplied for free, 6 additional bits suffice. A free copy of the board reduces the message cost to zero.

[Proof and side information](docs/BOUNDS.md) · [Recorded output](results/policy.txt) · [Policy table](mars/policy.csv)

## 2. Contraction can increase the precision required by a fixed grid

For binary inputs, start at zero and update $x_t=(x_{t-1}+(2^k-1)u_t)/2^k$. Ask threshold questions at the midpoints between adjacent reachable states. An arbitrary representation needs T bits. With downward truncation at every step and the original comparisons, the exact minimum is **k(T−1)+1 fractional bits**.

| Horizon | Contraction factor | History code | Truncated grid |
|---:|---:|---:|---:|
| 12 | 1/2 | 12 | 12 |
| 12 | 1/4 | 12 | 23 |
| 12 | 1/16 | 12 | 45 |
| 12 | 1/64 | 12 | 67 |

The query family can resolve exponentially small differences. For a nonlinear ReLU recurrence at T=10, full enumeration gives 10 bits for history coding and 19 for the prescribed grid. A separate pilot covers five initializations each of tanh RNNs and GRUs.

[Derivation](docs/BOUNDS.md) · [Integer and neural checks](results/recurrent.txt) · [Rational checks](results/contractive.txt)

## 3. Five boards exclude 380 cheaper communication schedules

For the frozen MarsMV4 CPU model, we quantize only remote spin vectors used by microscopic attention. Each octahedral coordinate uses a bits for three steps and b bits for six. Five legal boards jointly rule out every nonnegative integer allocation with $a+2b<38$. The allocation (14,12) preserves the exact move on 6,466 tested boards.

| Objective | Minimum on the test set |
|---|---:|
| Fixed two-stage message, average bits per spin | 76/3 |
| Same precision in both phases, bits per spin | 28 |

These are costs of one specific codec. The 11-bit result above counts history information in a separate streaming task. [Evidence and code](mars/precision/) · [Spatial cut argument](docs/BOUNDS.md)

## 4. Exactly 57 placements for a literal history window

Two legal histories begin with d3 and c4, then share 56 placements and the same legal mask. The CPU policy chooses a4 and c8 respectively. With the move count and the current legal mask supplied, a 57-placement window always suffices on pass-free histories. This is a window length, not a bit count.

[Witness and vector noise bound](docs/SUFFIX.md) · [All-horizon precision proofs](docs/PRECISION.md) · [Exact integer checks](results/precision-rate.txt)

## 5. Sharp tradeoff between contraction and robust memory

[Theorem and proof](docs/CAPACITY.md) give the zero-error capacity under bounded errors in the maximum norm. The table shows maximum safe delays for 16 cues in two dimensions with initial side 2 and per-step error 1/1024. All five seeds agree within each setting.

| Lipschitz limit | Class optimum | tanh | Leaky tanh |
|---|---|---|---|
| 0.90 | 33 | 27 | 30 |
| 0.95 | 56 | 39 | 45 |
| 0.99 | 147 | 60 | 73 |

The [external memory benchmark](results/memory/policy_memory.csv) with MarsMV4 decisions at 0.95 and the same error budget supports 41 steps for the current move and 18 for all five queries. This measures only the external store.

## 6. Selective contraction inside MarsMV4

[Proof and protocol](docs/SELECTIVE.md) separate gap insensitivity from state contraction. Across 256 boards, the 23-dimensional gap kernel within a 24-dimensional probe has 4 to 11 contracting dimensions, median 7. The [measurements](results/internal/summary.csv) below use radius 0.1 and nine updates.

| Direction | Median gain | Move changes |
|---|---|---|
| Gap gradient | 2.535 | 59/512 |
| Minimum in kernel | 0.643 | 0/512 |
| Maximum in kernel | 3.364 | 0/512 |
| Random in kernel | 1.497 | 0/512 |

Reproduction requires the upstream checkout and weights, AVX2/FMA, OpenMP and NumPy.

```bash
bash mars/internal.sh ../mars
python3 scripts/internal_summary.py
```

## 7. Can an early silent direction change a later move?

[Theory and interventions](docs/RETURN.md) use all legal margins. Select the largest state gain within the early first-order kernel using only the first three updates. Count boards with at least one sign preserving the diagnostic step-3 winner while changing the normal step-9 winner.

| Radius | Delayed changes | Of those, same clean winner at both times |
|---|---|---|
| 0.1 | 6/256 | 1 |
| 0.5 | 26/256 | 7 |
| 1.0 | 48/256 | 17 |

Contracting directions can also change decisions. [Local predictions](results/return/forecast.csv) use late derivatives.

```bash
bash mars/return.sh ../mars
python3 scripts/return_summary.py
```

## 8. Can step 3 predict the first changed move?

On 512 fresh boards, 689 maximum-gain interventions changed the move at least once at steps 4–9. **482 agreed again by step 9.** Endpoint-only evaluation would miss about 70% of the events. The paired step-3 snapshot and the direction-and-radius baseline both predicted the exact first step in 27.87% of those 689 events.

[Protocol and reproduction](docs/TIMING.md) · [Fresh scores](results/snapshot/scores.csv) · [Forecasts](results/snapshot/predictions.csv)

## 9. Local dynamics versus state snapshots

We estimated a local operator from perturbation responses at steps 2 and 3 and evaluated both approaches on 768 new boards. Across 2,609 first disagreements, exact timing accuracy was **31.47% for snapshots, 28.44% for operator features and 31.35% for both**. Most of the small improvement in joint log loss came from predicting whether a disagreement would occur.

[Derivation and reproduction](docs/OPERATOR.md) · [Scores](results/operator/scores.csv)

## 10. Joint forecasts of clean states, perturbations and margin drift

On 768 fresh boards, the joint trajectory classifier predicted the exact step in **33.48%** of 2,679 first disagreements versus 28.70% for snapshot plus operator. The paired gain was 4.78 percentage points (95% interval 2.65 to 7.00). Forecasting the clean trajectory with fixed perturbations reached 32.25%. Direct comparison of extrapolated moves reached 9.85%.

[Time-varying criterion and experiments](docs/JOINT.md) · [Scores](results/joint/scores.csv) · [Trajectory errors](results/joint/trajectories.csv)

## 11. Quadratic corrections to direct forecasts

Across 2,684 first changes on 768 new boards, frozen-operator timing accuracy rose from 4.81% to 6.22% with 154 additional false positives. Joint direct timing accuracy stayed at **10.88%**. At 2,512 alerts each, the trained classifier hit the exact step 439 times versus 292 for the quadratic joint rule.

[Quadratic criterion and experiments](docs/QUADRATIC.md) · [Scores](results/quadratic/scores.csv) · [Matched budgets](results/quadratic/budget.csv)

## 12. Segmented dynamics and the robust prediction horizon

On 768 fresh MarsMV4 boards, three segments raised exact first-change hits from 280 to 352 of 2,763. The classifier hit 604 at the same alert count. The segmented forecast stayed correct for 3.80 steps on average. A separate calibrated state-ball model certified one step in only 18 of 8,786 trials.

[Proof and replay](docs/HORIZON.md) · [Timing](results/horizon/scores.csv) · [Horizons](results/horizon/limits.csv)

## 13. Structured error and directional cancellation

Signed move contrasts certified one step in 134 of 8,716 interventions, up from 24 with independent balls. Adding sphere projection and a one-sided winner test selected 371 trials from 36 boards. All were stable at the next step. No margin envelope certified two consecutive steps.

[Derivation and replay](docs/STRUCTURED.md) · [Coverage](results/structured/summary.csv) · [Matched budgets](results/structured/budget.csv)

## 14. Timing errors at the decision boundary

At 2,911 alerts each, adding signed margins and speed raised exact hits from 527 to 542 of 2,721 first changes. Adding curvature gave 533. The paired interval for the 15-hit gain includes zero. The sharp scalar timing bound passed 27,084 checks, but the calibrated sphere envelope forced no change within six steps.

[Timing theorem and replay](docs/CROSSING.md) · [Equal budgets](results/crossing/scores.csv) · [Step controls](results/crossing/controlled.csv)

## 15. Finite flips with nearly unchanged endpoint margins

On 433 of 768 boards with a nonzero numerical endpoint kernel, constrained corrections produced **597 intermediate divergences in 1,732 attempts** with all endpoint gap changes ≤0.001. The geometric quadratic approximation improved retrospective classification at radius 0.5. At radius 1 the interval included zero. These observations do not certify the model's curvature bounds.

[Theorem and replay](docs/FIBER.md) · [Paired audit](results/fiber/summary.csv) · [Curvature](results/fiber/forecast.csv)

## 16. How many fractional bits distinguish endpoint observations?

At eight fractional bits, cell-aware correction found **21 hidden divergences on 335 boards** with full-column-rank endpoint derivatives. All 21 retained measured rank 24 even after quantizing the finite-difference observations. On the other 433 boards the previous correction remained stronger (208 vs 31). The bounds describe the observation channel and affine approximation, with explicit nonlinear remainder terms.

[Derivation and replay](docs/NUMERICAL.md) · [Precision sweep](results/numerical/observability.csv) · [Comparison](results/numerical/comparison.csv)

## 17. Internal rounding and endpoint resolution

Rounding the recurrent state to eight fractional bits after every update yielded **34 hidden flips on 768 boards** versus 11 with one rounding at step 3. Testing all 512 rounding schedules on 64 boards identified seven affected boards, versus two for uniform rounding. The theory separates independent error boxes from realizable trajectories.

[Proof and replay](docs/ROUNDING.md) · [Precision sweep](results/rounding/summary.csv) · [Schedule audit](results/rounding/mask_summary.csv)

## 18. Which rounding paths are reachable?

Across 128 boards at eight fractional bits, absolute contributions flagged 37 boards for possible intermediate loss. Keeping signs reduced this to 29, four steps of history to 17, and exhaustive replay to 13. With five fractional bits of endpoint observation, splitting the global hull by six initial switches reduced five candidates to the two verified boards. The tables require offline replay.

[Proof and audit](docs/REACH.md) · [Data](results/reach)

## 19. Cross-head amplification and selective damping

On 768 new boards, cross-head regression cut spin response squared error by 36.6% versus independent blocks. It timed 255 versus 262 changes at 2,389 alerts. Damping only directions invisible to the remaining scores preserved every predicted first-change time.

[Proof and replay](docs/COUPLED.md) · [Scores](results/coupled/scores.csv)

## 20. Nonlinear transport from two local updates

On 768 new boards, a quadratic surrogate trained on 64 boards timed 354 changes at 3,419 alerts. Only 66 came after the training horizon, versus 134 for the full three-segment model. [ICWM study and reproduction](icwm/README.md)

## 21. Which two updates should a local model observe?

Moving one training observation from update 5 to 7 raised late hits from 54 to 98 but cost 50 exact hits overall on 768 additional boards. Matching coverage removed most of the spacing effect. [Sampling study](icwm/SAMPLING.md) · [Scores](icwm/confirm/sampling_scores.csv)

## 22. Can early margin loss guide sampling?

Across 3,072 test boards the margin rule gained 0.03 percentage points over randomized allocation. Separate phase maps gained 1.69 points over a shared map on the same observations. [Paired experiment](icwm/ACTIVE.md) · [New holdout](icwm/holdout/active_scores.csv)

## 23. Does the sign of a spinor change a forecast?

Independent SU(2) and SO(3) fits returned identical first-change predictions on 17,510 eligible interventions. At 2,389 alerts on 768 fresh boards, both timed 236 changes exactly. The classifier timed 423 but called only steps 4 and 5. Replacing AVX2 precession with a quaternion action also preserved all 4,608 tested clean moves.

[Proof and reproduction](docs/LIFT.md) · [Fresh scores](results/lift/fresh/scores.csv) · [Timing quotas](results/lift/fresh/quota.csv)

## 24. Can a shrinking perturbation reverse a larger lead?

MarsMV4 and HexODE S7/S8 yielded 27 fixed-pair counterexamples, 25 followed by recovery. At two response coordinates per legal move, balanced reduction changed 313/8,781, 0/565 and 1/530 unforced timing classes relative to the full linear surrogate. Classifiers still achieved more exact hits on the engines.

[Derivation and replication](control/README.md) · [Matched Mars comparison](control/results/mars_comparison.csv) · [S8 witnesses](control/results/s8_witness.csv)

## 25. Does forecasting direction improve timing?

On new boards, predicted directions tracked responses better than frozen directions in all three engines. Exact first-change hits changed by +5, −3 and +4 versus previous classifiers at matched budgets. On Mars, replacing both clean move order and sorted scores removed 2,064 timing-class errors in a separate retrospective diagnostic.

[Results and replication](direction/README.md)

## 26. First changes under moving decision boundaries

Across two new MarsMV4 panels, joint ranking and gap scenarios raised exact hits from 452 to 489 and 428 to 492. Shifting the pairing gave 502 and 493. Neither HexODE model gained exact hits with the joint method over the original classifier.

[Theory, controls and replication](moving/README.md)

## Methods and reproducibility

Use Python 3.10+ without -O. Only the final two commands require NumPy. Training regenerates the saved checkpoints.

```bash
python3 scripts/check.py
python3 scripts/certificate.py
python3 scripts/recurrent.py
python3 scripts/contractive.py
python3 scripts/precision_rate.py
python3 scripts/alternating.py
python3 scripts/suffix.py
python3 scripts/noise.py
python3 scripts/mars_memory.py
python3 scripts/train_memory.py results/memory
python3 scripts/check_memory.py
```

| File | Purpose |
|---|---|
| [docs/BOUNDS.md](docs/BOUNDS.md) | Proofs, assumptions and error bounds |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Experimental design and C++ reproduction |
| [docs/SOURCES.md](docs/SOURCES.md) | Related work and scope |
| [mars/LICENSE](mars/LICENSE) | Upstream terms for MarsMV4 material and derived benchmarks |

## Research context and acknowledgments

We extend our [Algebraic Information Complexity](https://github.com/sunnyspot114514/algebraic-information-complexity) project to decision preservation. We derive bounds on memory under bounded errors, characterize selective contraction and delayed changes in decisions, and test these conditions through interventions inside MarsMV4.

We thank the [MarsMV4 authors](https://github.com/evaccorp/MarsMV4/tree/420e29b58196f2a6270bd178c97a2411ea9bc08f) for releasing the Othello engine, CPU evaluator, champion weights, and Probe and L22 evaluation data. We used these resources to generate move histories, design perturbations and track states and decisions across updates.

We thank OpenAI for the spatial communication model in *Arithmetic Tensor Geometry*. Our decision codes draw on H. S. Witsenhausen’s graph coloring approach to zero-error coding and the distinguishing continuations of the Myhill–Nerode theorem. Minhao Liu’s work on precision complexity informed our study of representation precision. See [sources and methods](docs/SOURCES.md).

## Scope of the results

The exact bounds depend on the input domain, available side information, decision rule and numerical implementation. The experiments measure agreement with the reference policy. A task that always returns one action needs zero bits of history.

The MarsMV4 material and derived benchmarks are subject to [MITNC-1.0](mars/LICENSE). See [reproduction notes](docs/EXPERIMENTS.md) for obtaining the upstream weights.
