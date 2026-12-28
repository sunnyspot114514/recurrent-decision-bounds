# ICWM 04 · Coverage and spacing / 阶段覆盖与采样间隔

[🇺🇸 English](README.md) | [🇨🇳 中文说明](README.zh-CN.md)

**Does a model benefit from seeing later stages, or from observing transitions farther apart?**

## 1. Three disjoint board sets

Each split uses the same first 64 training boards, 13 trajectories per board, two transitions per trajectory and 3,419 alerts. A target t means the pair of states at t−1 and t. The cut stays at 3. Previously analyzed splits are labeled replay and fresh. The third split excludes both under all eight board symmetries. No test suffix is an input to the forecast. All runs use the same quadratic feature map and ridge penalty. The full baseline uses 2,404 boards.

| Split | Late events | 4,5 | 4,7 | Balanced adjacent | Balanced spaced | Full segments |
|---|---:|---:|---:|---:|---:|---:|
| [Replay](replay/sampling_scores.csv) | 1,366 | 52 | 107 | 100.3 | 98.3 | 125 |
| [Fresh](fresh/sampling_scores.csv) | 1,334 | 66 | 89 | 71.0 | 71.7 | 134 |
| [Confirmation](confirm/sampling_scores.csv) | 1,365 | 54 | 98 | 86.7 | 87.7 | 110 |

Late events first occur at 6–9. Training on 4 and 7 raised late hits in all three sets and reduced overall hits in all three. On confirmation the late difference was +3.22 percentage points (95% paired interval +0.82 to +5.67). Overall it was −1.85 points (−4.27 to +0.46). Among 8,654 eligible pairs, natural zero crossings without matched alert counts gave 46 vs 91 late hits at 3,103 vs 3,114 alerts.

## 2. Matched coverage

Each of three axes has four radius/sign combinations. Assign the axes to adjacent pairs (4,5), (6,7), (8,9) or spaced pairs (4,7), (5,8), (6,9). Rotate assignments by board ID and offset 0, 1 or 2. Keep the clean path at (4,5). Every board contributes exactly (5,5,4,4,4,4) targets in either arm. Each offset trains a separate learner. Report mean counts without pooling votes. The three-stage variant fits separate maps for 4, 5–6 and 7–9.

On confirmation, spaced minus adjacent late recall was +0.07 points (−0.35 to +0.54). The three-stage version gave +0.02 points (−0.41 to +0.48). These are descriptive comparisons with 3,000 paired board resamples, fixed rankings and no multiplicity correction. They do not establish equivalence. Training rows are matched, while the cost of reaching later states differs. Transfer to held-out boards at observed stages is distinct from temporal extrapolation.

## 3. One-step fit and propagation

For the signed agreement margin G, define e as the one-step prediction from the true preceding state minus true G. Let d be the free-running prediction minus that one-step prediction. The mean squared error is the sum of mean e², mean d² and twice mean ed. This identity preserves cancellation. True states are used only in the retrospective diagnostic. The four rows use assignment 0 where applicable.

| Confirmation, update 9 | Free MSE | Reset MSE | Propagation MSE | Cross term |
|---|---:|---:|---:|---:|
| Early | 10.392 | 4.686 | 9.621 | −3.914 |
| 4,7 | 3.751 | 1.860 | 3.728 | −1.837 |
| Spaced | 1.861 | 1.259 | 1.564 | −0.962 |
| Spaced, three maps | 0.954 | 0.257 | 0.898 | −0.202 |

Better margin reconstruction need not improve first-event timing. A single earlier sign error can invalidate every later candidate. These are correlated error components, not causal shares. No direct test of SU(2) recovery or a cohomological performance advantage is claimed.

## 4. 中文解读

每个棋盘有三种扰动方向，每方向四种半径和符号组合。均衡对照给三个方向各分配一对目标步，连续组为 (4,5)、(6,7)、(8,9)，分散组为 (4,7)、(5,8)、(6,9)。干净路径均用 (4,5)。每个棋盘在六个阶段的转移数都是 (5,5,4,4,4,4)。轮换三次，独立训练并平均计数。各方案只匹配拟合样本量，生成后期状态需要额外计算。

第三批 8,654 个有效配对中，4、7 相对 4、5 的晚期命中率差为 +3.22 个百分点，棋盘配对重采样 95% 区间为 [+0.82,+5.67]。总命中率差为 −1.85 个百分点，区间为 [−4.27,+0.46]。均衡分散相对均衡连续的晚期差仅 +0.07 个百分点，区间为 [−0.35,+0.54]。这支持优先研究阶段覆盖，尚不足以断言两种间隔等效。

误差诊断将真实前一状态输入模型得到单步误差 e，再将自由递推与单步预测之差记为 d。两者交叉项为负，不能把两项平方直接相加解释误差占比。第 9 步的分差均方误差随覆盖改善而下降，首次改选仍可能因之前某步符号错误而错失。只有诊断脚本读取测试中间真值。

[Reproduction](RUN.md) · [Contrasts](confirm/sampling_pairs.csv) · [Diagnostic](confirm/diagnostic.csv)
