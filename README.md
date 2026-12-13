# 海光 DCU 算子优化 Skill · 从数学改写到上卡验证

**一个算子还能快多少，往往取决于你有没有必要算出那些中间结果。**

三个矩阵连乘，换个顺序，乘加次数可能相差 32 倍。做 Softmax 时，两个分块各自算得都对，合并后却可能给出错误的概率。同一个 MoE 层，处理同样多的 token，换一种专家分布，执行的行块数就可能多出一半。

这个 Agent Skill 帮你从算子源码、数学公式或一份性能报告出发，找出能省掉的计算和读写，构造能推翻方案的反例，再到海光 DCU 上用 HIP / Triton 做同卡对测。**遇到仓库里没列过的算子，也可以从它的输入、输出和依赖关系开始。**

[给 Agent 的入口](SKILL.md) · [数学优化方法](references/math-optimization.md) · [性能瓶颈诊断](references/bottleneck-analysis.md) · [海光上卡指南](references/dcu.md) · [超算互联网](references/scnet.md)

## 从公式里找优化机会

先选一个最贵的中间量。谁会读它？读者需要完整张量，还是只需要一个和、一个最大值、一次投影？答案会把你带向不同的改写。

| 问题 | 可尝试的改写 | 最容易忽略的条件 |
| --- | --- | --- |
| 能换顺序吗？ | 比较矩阵链不同乘法顺序的计算量和中间矩阵大小 | 激活、量化和舍入会影响等价性 |
| 能分块归约吗？ | Softmax 每块保留最大值与指数和，再合并统计量 | 写回每个概率时可能还得重读输入 |
| 能复用结果吗？ | RMSNorm 每行共用一个均方根倒数 | 保留中间量会占用寄存器 |
| 哪些块可以跳过？ | 因果注意力跳过完全遮住的块，分组乘跳过空组 | 边界块仍有有效元素，筛选也有成本 |
| 能拆开递推吗？ | 把连续更新写成可组合的分段变换，尝试并行扫描 | 保持组合顺序，计入状态重建成本 |

### 四个小实验，先在 CPU 上把账算清

仓库里的[离线实验](scripts/rewrite_demo.py)只用 Python 3.9+ 标准库。你可以替换维度、行宽和专家分布，观察原来的判断何时会反过来。

```bash
git clone https://github.com/huawanrr/hygon-dcu-tuning.git
cd hygon-dcu-tuning
python3 scripts/rewrite_demo.py
```

**矩阵链 · 乘法顺序会改变工作量。** 给定 `A[1024,32]`、`B[32,1024]`、`C[1024,32]`，两种写法得到的结果形状相同。

| 写法 | 中间矩阵 | 中间矩阵占用（BF16） | 标量乘加次数 |
| --- | --- | ---: | ---: |
| `(AB)C` | 1024 × 1024 | 2 MiB | 67,108,864 |
| `A(BC)` | 32 × 32 | 2 KiB | 2,097,152 |

再运行 `python3 scripts/rewrite_demo.py --chain 32 1024 32 1024`，这次先算 `AB` 更省。32 倍是乘加次数之比。实际延迟还受矩阵形状、访存和并行度影响。

**Softmax · 局部正确，合并后仍可能出错。** 把 `[0, 0, ln 3, ln 3]` 切成两块。各块单独归一化都会得到 `[0.5, 0.5]`。若给两块相同权重，会得到四个 0.25，行和依然为 1。把两块的指数和换算到共同的最大值下，才会得到 `[0.125, 0.125, 0.375, 0.375]`。这也是为什么只检查行和会漏掉错误。

**残差加法与 RMSNorm · 少搬多少字节？** 一行 4096 个 BF16 元素，若残差和只供归一化使用，融合最多能省下中间张量的一写一读，共 16 KiB。如果调用方还要返回残差和，就得保留写回，最多省 8 KiB。换一个输出约定，收益预算就减半了。

**MoE 与 Group-GEMM · 平均值藏起了尾块。** 每个专家独立分块，每块 8 行。`[8,8,8,8]` 和 `[29,2,1,0]` 都有 32 行，前者需要 4 块，后者需要 6 块。先统计真正执行的块数，再决定要不要为长组和短组分别选择分块。

## 如何交给 Agent 处理自己的算子

让编程助手读取仓库根目录的 [SKILL.md](SKILL.md)，保留同级文件夹。给出实际入口、关键形状、精度要求和现有基线。还没有设备时，可以先这样问。

> 从我的前向代码里选出最贵的两个中间量，列出它们的形状、读写次数和所有消费者。试着改写公式，对比改写前后的计算量与临时空间。指出哪些地方会改变舍入顺序，给我一个能让候选失败的小输入。

有了可用的海光 DCU，再让 Agent 验证最有希望的一项。

> 先确认两版都通过精度检查，再用相同输入轮换先后顺序做完整前向对测。覆盖常见形状、尾块和极端分布。把重排、分派、同步和回退都算进去，说明哪些输入值得切换，哪些应该保留原版。

交付时看三件事。**公式里省掉了什么，设备上实际省了多少，在哪些输入上会失效。** 可直接使用[优化报告模板](assets/report-template.md)记录条件和证据。

## 按问题深入

| 你手上的问题 | 推荐阅读 |
| --- | --- |
| 第一次接触某个算子，想定位关键路径 | [拆解一次调用](references/optimization-workflow.md) · [Roofline](references/roofline.md) · [显存与访存](references/memory-optimization.md) |
| 稠密乘、分组乘、专家路由和负载偏斜 | [GEMM](references/operators/gemm.md) · [MoE](references/operators/moe.md) · [分块与流水](references/tiling-and-pipeline.md) |
| 归约、归一化、广播和布局转换 | [Softmax](references/operators/reduction.md) · [RMSNorm / LayerNorm](references/operators/normalization.md) · [逐元素与转置](references/operators/elementwise.md) |
| 状态递推、低秩结构和历史截断 | [FLA](references/operators/fla.md) · [KDA 矩阵推导与反例](references/kda-math.md) |
| 融合后退步，或换了设备就变慢 | [融合判断](references/fusion.md) · [性能采样](references/profiling.md) · [自动调优](references/autotuning.md) |
| 跑分变快，但不确定能否采用 | [精度诊断](references/precision.md) · [配对计时](rules/benchmarking.md) · [回退规则](rules/optimization-loop.md) |

[工具说明](references/tools.md)提供独立脚本和项目接入方法。另有 [GEMM](examples/gemm/guide.md)、[RMSNorm](examples/rmsnorm/guide.md)、[Softmax](examples/softmax/guide.md) 三个 PyTorch 示例，默认使用 CPU。数学推导与离线实验可跨平台使用。海光上卡步骤需要匹配的 DTK 环境与 HIP 版 PyTorch。
