# ICWM · Nonlinear path transport

[🇺🇸 English](README.md) | [🇨🇳 中文说明](README.zh-CN.md)

**Can two local updates predict the first change of a recurrent policy six updates ahead?**

## 1. Most exact hits occur inside the training horizon

MarsMV4 was stopped at update 3. The forecast compares clean and perturbed legal moves through update 9. A new set of 768 boards yielded 8,779 eligible pairs, 2,698 changes and 1,334 first changes after update 5. All rows below use 3,419 alerts.

| Forecast | Training boards | Exact hits | Hits at 6–9 | False alerts |
|---|---:|---:|---:|---:|
| Affine | 64 | 298 | 56 | 2,254 |
| Quadratic reference + tangent | 64 | 353 | 69 | 2,234 |
| Quadratic secant | 64 | 354 | 66 | 2,243 |
| Three segments | 2,404 | 334 | **134** | 2,069 |
| Classifier | 2,404 | **585** | 0 | 1,923 |

A short model sees 832 two-update paths on 64 boards. Full baselines see six updates. The secant term adds one exact hit over tangent propagation. On late events the secant trails three segments by 5.10 percentage points (paired board bootstrap 95% interval −7.95 to −2.16). The original split gave a similar late deficit of 5.34 points. A separate phase fit improved late hits on replay and failed to replicate on fresh boards.

[New scores](fresh/scores.csv) · [Paired contrasts](fresh/paired.csv) · [Replay](replay/scores.csv) · [Conditional timing control](fresh/timing_null.csv)

## 2. What the theory covers

Lift states to formal point masses and extend each nonlinear update linearly. Quotient by the common kernel of future queries closed under action prefixes. The relative graph cohomology class vanishes exactly when histories reaching the same node agree on every such query. This lift may require infinite dimension. A finite set of polynomial observations cannot in general fix the next crossing.

The experiment tests paired paths on fixed boards. It does not establish multi-cycle recovery, a calibrated error certificate, or Othello playing strength. The exact secant of the fitted quadratic map equals two direct surrogate rollouts.

[Derivation and protocol in Chinese](THEORY.zh-CN.md) · [Reproduction](RUN.md)

## Research context and acknowledgments

This study extends [Recurrent Decision Bounds](https://github.com/sunnyspot114514/recurrent-decision-bounds) and uses the [MarsMV4 CPU evaluator](https://github.com/evaccorp/MarsMV4/tree/420e29b58196f2a6270bd178c97a2411ea9bc08f). We thank its authors for the evaluator and weights. The [upstream license](LICENSE) applies to the derived benchmark.

## 3. Sampling coverage at a fixed training budget

On a third set of 768 held-out boards, replacing update 5 with update 7 raised exact late hits from 54 to 98 of 1,365. Total hits fell from 342 to 292 of 2,697. With the frequency of each update held fixed, spacing the two observations farther apart changed late hits by just one on average.

| Training targets | Exact hits | Hits at 6–9 | False alerts |
|---|---:|---:|---:|
| 4 and 5 | 342 | 54 | 2,201 |
| 4 and 7 | 292 | 98 | 2,163 |
| 4 and 9 | 303 | 95 | 2,206 |
| Balanced adjacent | 283.7 | 86.7 | 2,104.7 |
| Balanced spaced | 281.3 | 87.7 | 2,103.7 |
| Original three segments, full training | 338 | 110 | 2,068 |

Each short learner uses 64 boards and 1,664 transitions. Balanced rows average three separate assignments. Each method issues 3,419 alerts. Late training targets require deeper engine runs. They test transfer across boards at known stages. Only the first row learns exclusively from the first two updates.

[Design and diagnostics](SAMPLING.md) · [Confirmation scores](confirm/sampling_scores.csv) · [Paired differences](confirm/sampling_pairs.csv)

## 4. Can the cut margin guide sampling?

Across four splits, selecting the earlier training observation by relative margin loss timed 1,347 changes, compared with 1,343.875 on average under eight randomized assignments. On the new 768-board holdout, the higher-pressure sign changed first in 49.17% of untied pairs. Fitting separate phase maps on the same samples gained 181 hits over a shared map.

[Protocol and limitations](ACTIVE.md) · [Holdout results](holdout/active_scores.csv) · [Paired contrasts](active_summary.csv)
