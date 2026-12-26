# 循环系统的决策信息下界

[🇺🇸 English](README.md) | [🇨🇳 中文说明](README.zh-CN.md)

**循环系统至少要记住多少位信息，才能在后续输入到来时保持原来的决策？**

本仓库分别研究历史编码、固定网格数值精度和分布式消息载荷。同一任务在不同表示约束下，三种成本可以相差很大。

## 1. 用未来决策区分历史

给定一组输入历史。编码器先压缩状态，随后解码器收到一个后续输入，必须复现参考系统的决策。如果每个后续输入对所有历史都有效，且没有免费提供的额外信息，设不同回答组合数为 M，固定长度消息的精确下界就是 $\lceil\log_2 M\rceil$ 位。两段历史只要在一个共同问题上给出不同答案，就不能共用编码。允许免费查表时，存下回答组合的编号即可达到下界。

**MarsMV4 策略测试。** 固定同一批 1,124 段合法棋局历史。STOP 询问当前首选，后续每加入一个问题，就要求模型在指定位置落子后给出下一方的首选。

| 解码器可能收到的问题 | 不同回答组合数 | 最少记忆位数 |
|---|---:|---:|
| STOP | 51 | 6 |
| 加入 g4 | 561 | 10 |
| 再加入 g3 | 862 | 10 |
| 再加入 g5 | 992 | 10 |
| 再加入 g6 | 1,042 | **11** |

用 10 位编码时，至少有 **18 段历史**会答错其中至少一个问题。如果免费提供当前首选，只需额外 6 位。如果免费提供完整棋盘，直接重新求值即可，消息成本降至零。

[证明与附加信息](docs/BOUNDS.md) · [运行记录](results/policy.txt) · [逐局答案](mars/policy.csv)

## 2. 收缩更快的系统可能需要更细的数值网格

对二进制输入，从零开始迭代 $x_t=(x_{t-1}+(2^k-1)u_t)/2^k$。在相邻可达状态的中点设置阈值，要求系统判断最终状态是否严格高于指定阈值。任意表示需要 T 位。若每一步向下截断并沿用原比较器，精确最低小数位数为 **k(T−1)+1**。

| 输入长度 | 收缩因子 | 历史编码 | 逐步截断 |
|---:|---:|---:|---:|
| 12 | 1/2 | 12 | 12 |
| 12 | 1/4 | 12 | 23 |
| 12 | 1/16 | 12 | 45 |
| 12 | 1/64 | 12 | 67 |

这个问题允许阈值区分指数级缩小的差别。在非线性 ReLU 递推中，T=10 时穷举得到历史编码需要 10 位，固定网格需要 19 位。另有 tanh RNN 和 GRU 各五个随机初始化的对照。

[数学推导](docs/BOUNDS.md) · [整数与神经网络实验](results/recurrent.txt) · [有理数精确实验](results/contractive.txt)

## 3. 五个棋局排除 380 种更低成本的通信方案

固定 MarsMV4 CPU 权重，仅量化微观注意力读取的跨区自旋。八面体编码每个坐标前三步使用 a 位，后六步使用 b 位。五个合法棋局共同排除了全部 $a+2b<38$ 的非负整数配置。(14,12) 在 6,466 个测试局面上全部保留原始选步。

| 目标 | 测试集最低值 |
|---|---:|
| 固定两阶段编码，每条自旋消息的平均位数 | 76/3 |
| 两阶段使用同一精度，每条自旋消息位数 | 28 |

这两项限定了具体编码器。第一节的 11 位衡量另一个流式任务中的历史信息，两者不能直接换算。[验证代码与反例](mars/precision/) · [空间切割推导](docs/BOUNDS.md)

## 4. 连续历史窗口的精确长度为 57 手

两盘棋分别以 d3、c4 开局，之后 56 手相同，最后合法着也相同。模型分别选择 a4、c8。限定标准开局且无停着，已知总手数和合法着集合时，最近 57 手总能复原所需决策。这个数字衡量连续窗口长度，单位是手。

[中文推导](docs/RESULTS.zh-CN.md) · [反例与抗扰动界](docs/SUFFIX.md) · [任意长度精度证明](docs/PRECISION.md) · [精确整数核验](results/precision-rate.txt)

## 5. 收缩与长期记忆的精确权衡

[定理与证明](docs/CAPACITY.zh-CN.md)给出最大范数下的零错误容量。下表固定二维状态、边长 2、16 个线索、每步误差上限 1/1024，列出能保证全部召回的最长步数。每组五个种子结果一致。

| 收缩系数上界 | 允许自由设计时的最优值 | tanh | 带泄漏连接的 tanh |
|---|---|---|---|
| 0.90 | 33 | 27 | 30 |
| 0.95 | 56 | 39 | 45 |
| 0.99 | 147 | 60 | 73 |

[MarsMV4 外接记忆实验](results/memory/policy_memory.csv)在系数 0.95 和相同噪声下，支持当前走法可保持 41 步，支持全部五问可保持 18 步。该结果只刻画外接存储。

## 6. MarsMV4 内部的选择性收缩

[定理和干预协议](docs/SELECTIVE.zh-CN.md)区分分差不敏感和状态收缩。在 256 个棋局的 24 维局部探针中，23 维分差零空间内有 4 至 11 个收缩维度，中位数为 7。下表为半径 0.1、9 步后的[实测结果](results/internal/summary.csv)。

| 方向 | 增益中位数 | 走法变化次数 |
|---|---|---|
| 分差梯度 | 2.535 | 59/512 |
| 零空间最小增益 | 0.643 | 0/512 |
| 零空间最大增益 | 3.364 | 0/512 |
| 零空间随机方向 | 1.497 | 0/512 |

重跑需准备上游源码与权重、支持 AVX2/FMA 的 CPU、OpenMP 和 NumPy。

```bash
bash mars/internal.sh ../mars
python3 scripts/internal_summary.py
```

## 7. 早期不改变走法的扰动能否影响最终决策

[定理及实验](docs/RETURN.zh-CN.md)使用全部合法走法分差。在第 3 步一阶不敏感的方向中，只按前三步的状态放大程度选取最大增益方向。统计同一符号下第 3 步走法不变、第 9 步改变的棋局。第 3 步使用提前退出的诊断读出。

| 扰动半径 | 延迟改选棋局 | 其中两次干净走法相同 |
|---|---|---|
| 0.1 | 6/256 | 1 |
| 0.5 | 26/256 | 7 |
| 1.0 | 48/256 | 17 |

收缩方向也能导致改选。[逐符号预测检验](results/return/forecast.csv)使用晚期导数，不能仅凭早期状态预测。

```bash
bash mars/return.sh ../mars
python3 scripts/return_summary.py
```

## 8. 第 3 步能否预测首次改选？

在 512 个新棋局中，最大增益方向有 689 次干预在第 4 至 9 步改变走法，其中 **482 次到第 9 步恢复一致**。只看终点会漏掉约七成事件。仅用第 3 步成对状态快照和只用方向类别与半径，两者在这 689 次事件中预测首次改选步数的命中率均为 27.87%。

[预测条件与实验](docs/TIMING.zh-CN.md) · [新棋局评分](results/snapshot/scores.csv) · [逐次预测](results/snapshot/predictions.csv)

## 方法与复现

使用 Python 3.10 及以上版本，不开启 -O。仅最后两条命令需要 NumPy。重新训练会覆盖已保存的检查点。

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

| 文件 | 内容 |
|---|---|
| [docs/BOUNDS.md](docs/BOUNDS.md) | 定理、假设与误差界 |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | 实验设计与 C++ 重跑方式 |
| [docs/SOURCES.md](docs/SOURCES.md) | 参考资料及适用范围 |
| [mars/LICENSE](mars/LICENSE) | MarsMV4 材料及衍生评测的上游许可 |

## 研究脉络与致谢

本项目延续我们的[代数信息复杂度研究](https://github.com/sunnyspot114514/algebraic-information-complexity)，将表示成本与决策联系起来。我们推导了有界误差下的记忆容量、选择性收缩与延迟改选条件，并在 MarsMV4 内部干预实验中检验了这些条件。

感谢 [MarsMV4 作者团队](https://github.com/evaccorp/MarsMV4/tree/420e29b58196f2a6270bd178c97a2411ea9bc08f)公开黑白棋引擎、CPU 评估器、冠军权重及 Probe 和 L22 评测数据。我们在此基础上生成棋局历史、设计扰动并记录逐步状态和走法。

感谢 OpenAI 的《算术张量几何》对空间通信成本建模的启发。决策编码借鉴了 H. S. Witsenhausen 的零误差图着色方法和 Myhill–Nerode 定理中的可区分后续输入。Minhao Liu 的代数计算精度复杂度研究为我们分析表示精度提供了参照。详见[文献与方法来源](docs/SOURCES.md)。

## 结果适用范围

精确界依赖输入域、可用侧信息、选步规则与数值实现。实验以复现参考模型的走法为目标。若任务始终输出同一动作，保存历史所需的信息量为零。

MarsMV4 材料及衍生评测适用 [MITNC-1.0](mars/LICENSE)。复现实验需从上游获取权重，具体步骤见[复现说明](docs/EXPERIMENTS.md)。
