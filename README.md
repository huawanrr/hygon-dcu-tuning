# 海光 DCU 算子优化 Skill · 从数学改写到上卡验证

**分块大小、流水级数、访存布局都调过了，算子还是不够快。接下来，能不能让它少算一点？**

这个 **Agent Skill** 帮你在海光 DCU 上开发和调优 HIP / Triton 算子。给编程助手一段前向代码、一份精度失败样例，或者一张性能时间线，它会从一个输出元素追到整次调用，帮你判断哪些运算可以合并，哪些状态必须保留，以及怎样设计实验验证收益。

[让 Agent 开始工作](SKILL.md) · [数学优化方法](references/math-optimization.md) · [海光上卡指南](references/dcu.md) · [超算互联网排查](references/scnet.md)

## KDA 的数学优化，能省掉多少历史计算？

以 **Kimi Delta Attention（KDA）** 为例。处理长序列时，当前块需要把键和查询投影到上一个块留下的状态上。假如后面只需要这个投影，我们能不能跳过一次完整状态的写回和重读？

把当前块的键和查询叠成矩阵 `Z`，要算的就是 `Z S_prev`。上一块传来的状态 `S_prev` 可以拆成两部分。

- **刚写入的更新** `Rᵀ U`。其中 `R` 是经过衰减调整的键，`U` 是上一块算出的更新量。
- **更早的历史** `D S_old`。对角矩阵 `D` 决定旧状态 `S_old` 的每个通道保留多少。

![KDA 投影分解。Z 乘上一块状态，等于相邻块更新的投影加上更早历史的投影。前者有一个 32×16 的中间矩阵，后者仍要保留。](assets/kda-projection.svg)

当块长为 16，键维和值维都为 128 时，先算 `Z Rᵀ`，会得到一个 **32 × 16** 的小矩阵。可以试着把它留在寄存器里，接着乘 `U`，再测量省下的显存流量能否抵消新增计算。若调用者还需要完整末态，重建和写回也得计时。

最容易误判的是右边的历史项。**换括号在实数域里成立，删掉一项就引入了近似。** 即使两项都保留，跨过一次 BF16 状态舍入也可能改变结果。

### 用三组输入检验这个想法

在下面的合成小矩阵里，完整展开与直接投影的误差始终为零。现在只保留相邻块更新，把绝对误差容限设为 `0.001`，看结果如何变化。

| 历史保留比例 | 初态幅值 | 删去历史后的最大投影误差 | 判定 |
| ---: | ---: | ---: | --- |
| 1/4096 | 1 | 0.000244 | 该样例通过 |
| 1/4096 | 16 | 0.003906 | 超差 |
| 7/8 | 1 | 0.875000 | 超差 |

前两行只改了初态幅值。**仅凭衰减足够强，无法决定历史能不能丢。** 如果你正在设计快速路径，这个反例可以直接变成一条回归测试。

用 Python 3.9+ 标准库就能复现，无需 GPU。第一条实验比较两种衰减，第二条放大初态。

```bash
git clone https://github.com/huawanrr/hygon-dcu-tuning.git
cd hygon-dcu-tuning
python3 scripts/history_demo.py
python3 scripts/history_demo.py --decay 1/4096 --amplitude 16
```

[实验源码](scripts/history_demo.py)用有理数计算，方便单独观察删项引入的误差。想继续看为什么某些方向上的记忆会保留很久、低秩近似何时失效，以及怎样只补算出错的段，可以读 [KDA 的几何解释与完整推导](references/kda-math.md)。

## 让 Agent 接手你的算子

把仓库放在编程助手能读取的位置，保留目录结构。让它先读根目录的 [SKILL.md](SKILL.md)，再提供你的算子入口、测试脚本和最关心的输入。没有卡时也能先做推导和实验设计。

> 读完 SKILL.md 后，帮我检查这个 KDA 前向。现在时间主要花在跨块状态更新上。请写出保留全部历史的等价改写，标明哪一步会跨过 BF16 舍入，再设计一个能让截断方案失败的输入。先不要上卡。

如果已经有可用的海光 DCU，可以接着问。

> 用同一批输入交错测试原版和候选。分别测无异常、少量补算、全部回退，把检查、排队和修正都算进完整前向。告诉我哪类输入值得切换，哪类应保留原版。

一份有用的[优化报告](assets/report-template.md)应该能让你做出决定。它会列出改动的数学条件、首个超差位置、两版耗时、峰值空间和最差退步。没有实测的数据会标明待验证。

## 换一个算子，先查什么？

| 你遇到的现象 | 可以先做的实验 |
| --- | --- |
| [Group-GEMM](references/operators/gemm.md) 小组很多，矩阵核利用率低 | 比较有效乘加和填充工作量，再试按组长分桶。空组和跨片边界单独验写回。 |
| [MoE](references/operators/moe.md) 平均每个专家的 token 数相同，耗时却差很多 | 固定总量，切换均匀和偏斜路由，检查分派是否跟随当次输入。 |
| [FLA / Flash-KDA](references/operators/fla.md) 短序列正确，跨块后开始漂移 | 保持前缀和初态相同，逐块比较首次出现差异的投影与状态。 |
| [Softmax](references/operators/reduction.md) 长行需要反复读入 | 合并分块最大值与指数和，再核对最终写回需要保留或重读的数据。 |
| [RMSNorm](references/operators/normalization.md) 融合后反而变慢 | 对比整行缓存与二次读取，检查寄存器溢出以及残差是否还要返回。 |
| [逐元素与转置](references/operators/elementwise.md) 只有部分切片出错 | 固定形状，只改首地址偏移和行跨度，检查向量对齐与尾部掩码。 |

## 从纸面推导走到设备实测

- **先估收益。** 用 [Roofline](references/roofline.md) 和[峰值空间估算](references/memory-optimization.md)算清当前方案的成本。改了算法，重新计算工作量和访存量。
- **再看实际发射。** 在[海光 DCU 环境](references/dcu.md)核对架构、wave、LDS 和编译产物，用[性能采样](references/profiling.md)检查候选是否真的改变了关键路径。
- **最后决定是否保留。** 按[正确性](rules/correctness.md)、[配对计时](rules/benchmarking.md)和[回退规则](rules/optimization-loop.md)复核。单个核节省的时间可能被重排、临时分配和同步抵消。

仓库提供 [8 个 Python 工具](references/tools.md)和三个可运行的 PyTorch 示例，分别演示 [GEMM](examples/gemm/guide.md)、[RMSNorm](examples/rmsnorm/guide.md) 和 [Softmax](examples/softmax/guide.md)。示例默认运行在 CPU。海光实测需要匹配的 DTK 环境和 HIP 版 PyTorch，具体收益以你的输入和完整前向为准。
