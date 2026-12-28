# ICWM 05 · Choosing when to observe a trajectory

[🇺🇸 English](README.md) | [🇨🇳 中文说明](README.zh-CN.md)

**Does early margin erosion help allocate sparse training observations?** Across four disjoint test sets, assigning the earlier observation to the more sensitive member of a pair gained 3.125 exact hits over the mean of eight random schedules in 10,722 first disagreements. The estimated difference in exact timing recall was +0.029 percentage points (95% paired interval −0.288 to +0.345).

## 1. Separate the choice of sample from the choice of model

At update 3, let a be the clean winner. For a legal competitor j write m_j for the positive clean margin of a over j and m'_j for its margin after perturbation. The pressure score is

$$
P=\max_{j\ne a}\left(1-\frac{m'_j}{m_j}\right).
$$

It measures relative erosion of the clean lead under a finite perturbation. A large ratio can reflect a small denominator. This is neither an exact Jacobian nor a calibrated probability.

On each of 64 training boards, group the 12 perturbations into six pairs by direction and radius. Each pair consists of opposite signs. All trajectories supply the transition ending at 4. The clean trajectory also supplies 5. In each pair the higher P supplies 5 and the other supplies 7. Positive sign wins exact ties. Reverse swaps them. Random schedules flip one fair coin per pair, with eight independent assignments from a fixed random stream. Every arm has 13, 7 and 6 transitions ending at 4, 5 and 7 per board, respectively. The same schedules are reused on all four test splits. These are offline subsamples from full records. The count of fitted transitions is fixed at 1,664, with no claim of equivalent collection cost.

Fit the same quadratic ridge model as before. Reuse the map fit on target 4 once, the map for 5 at 5–6, and the map for 7 at 7–9. The pooled control fits just one map on the identical rows. Therefore active vs random isolates the assignment rule, while active vs pooled includes model capacity and phase information. The old 4,5 and 4,7 policies use a pooled map and change both exposure and model. The original segments baseline has 2,404 training boards.

## 2. Fixed budget results

Each split has 768 held-out boards and 3,419 alerts per method. A hit requires the exact first different legal winner at 4–9. Early means 4–5 and late means 6–9. No-event alerts count only alarms on paths with no change in this window. Random counts are averages over eight separately trained models. Rankings are computed per split as in [the sampling protocol](SAMPLING.md). No future test state is a predictor input.

| Split | Events | Active | Reverse | Random mean | Active minus random |
|---|---:|---:|---:|---:|---:|
| [Replay](replay/active_scores.csv) | 2,767 | 338 | 368 | 355.250 | −17.250 |
| [Fresh](fresh/active_scores.csv) | 2,698 | 339 | 316 | 320.625 | +18.375 |
| [Confirm](confirm/active_scores.csv) | 2,697 | 368 | 363 | 368.250 | −0.250 |
| [New holdout](holdout/active_scores.csv) | 2,560 | 302 | 297 | 299.750 | +2.250 |

Only the fourth set is new to this study. Its 8,687 eligible comparisons produced 1,277 early and 1,283 late events. Active hit 216 early and 86 late. Random averaged 222 and 77.75. The total difference was +0.088 points (−0.550 to +0.740). Natural crossings without budget matching gave 317 active vs 318.125 random hits with 3,705 vs 3,737.125 alerts. The combined comparison is descriptive and includes three previously analyzed sets.

| Combined | Early hits | Late hits | Total | No-event alerts |
|---|---:|---:|---:|---:|
| Active | 1,008 | 339 | 1,347 | 8,505 |
| Reverse | 1,010 | 334 | 1,344 | 8,455 |
| Random mean | 1,009.875 | 334 | 1,343.875 | 8,496 |
| Active, pooled | 857 | 309 | 1,166 | 8,488 |
| Fixed 4,5 | 1,133 | 228 | 1,361 | 8,972 |
| Fixed 4,7 | 746 | 369 | 1,115 | 8,620 |
| Original segments | 867 | 507 | 1,374 | 8,296 |

Against pooled fitting, the active three-map model gained 181 hits, 151 early. The recall gain was 1.69 points (0.66 to 2.74). Against fixed 4,5 it gained 111 late hits but lost 125 early hits. The evidence supports phase-specific modeling in this comparison. It does not establish that margin-based selection preserves both horizons.

## 3. Is the ranking itself informative?

As an independent diagnostic, keep opposite-sign test pairs where both branches agree with clean at update 3 and have distinct P. Compare their first disagreement times, assigning 10 to no change. For unequal times let p be the chance the high-pressure member changes first. Under unit reward for assigning the earlier target to the earlier event, expected gain over random is exactly p−1/2 by subtraction. This identity concerns the ordering task only. It does not bound the effect of refitting a shared model.

On the [new holdout](holdout/pressure.csv), times tied for 2,415 of 4,278 pairs. High pressure led in 916 and low pressure in 947. Conditional accuracy was 49.17% (46.06–52.20%). The other three sets gave 50.82%, 51.29% and 48.59%. This explains why we would not prioritize this signal for future allocation. A trajectory change over multiple observations remains an open alternative.

[Combined contrasts](active_summary.csv) · [Holdout contrasts](holdout/active_pairs.csv) · [Reproduction](RUN.md)

Intervals use 3,000 paired board resamples within each split, preserving all rows of a board, with fixed fitted models and alert ranks. They exclude training-set variation and uncertainty from additional random schedules. No multiplicity adjustment was made. These experiments concern internal policy updates on fixed boards. They do not measure game strength or establish a general property of world models.

## 4. 中文解读

以第 3 步干净首选对各竞争落点的分差为基准，用扰动后最大的相对分差损失作为边界信号。对同一方向、同一幅度的正负扰动，分差损失较大的一条采第 5 步，另一条采第 7 步。所有轨迹都采第 4 步。反向和八组随机分配保持每盘各阶段样本量完全一致。每组在 64 个棋盘上拟合 1,664 次转移。

第四批是本轮唯一新增的 768 个棋盘。固定 3,419 次报警，主动方法命中 302 次，随机平均 299.75 次。四批合计主动方法相对随机仅多 3.125 次，命中率差 +0.029 个百分点，95% 区间为 −0.288 至 +0.345。与相同样本的单一映射相比，按阶段分别拟合多命中 181 次，其中 151 次在早期。这项差异同时涉及阶段信息和模型容量。

进一步检查信号本身。在第四批中，剔除同一时刻改选或都未改选的配对后，分差损失较大的一方更早改选的比例只有 49.17%。这个单时刻信号无法稳定判断谁先改选。相对原先固定采第 4、5 步，主动方案虽然多命中 111 次晚期改选，却少命中 125 次早期改选，仍未同时改善两端。
