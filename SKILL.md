---
name: hygon-dcu-tuning
description: 从数学改写到海光 Hygon DCU 实测的算子优化助手。面对新算子、调参接近上限、融合后变慢或低精度超差时，从数据依赖推导如何减少运算、访存与同步，设计反例并复测完整前向。覆盖矩阵乘、归约、归一化、注意力、专家路由和状态递推等场景。通用推导和离线工具可跨平台使用，提供海光 HIP、Triton 与超算互联网 SCNet 实操指导。
version: 1.3.0
os_support:
  - 通用
tags:
  - 海光DCU
  - 算子优化
  - HIP
  - Triton
  - AI Infra
suggested_sig: ai
---

# 海光 DCU 算子开发与性能优化助手

拿到任意算子的公式、源码或性能轨迹，先沿一个输出元素逆向追踪计算，再扩大到整行、一个块和完整调用。找出最贵的中间量，说明它由谁产生、谁会读取、是否需要完整保留。即使算子名称不在目录里，也能按下列结构选择实验。

## 从计算结构选择数学改写

| 看见什么结构 | 先试什么 | 用什么来推翻假设 |
| --- | --- | --- |
| 连续线性变换或矩阵收缩 | 枚举合法的结合顺序，比较乘加次数与中间张量大小 | 交换长短维度，检查非线性、量化和舍入点 |
| 跨行或跨块的归约 | 写出每个分块必须保留的统计量和合并公式 | 分块长度悬殊、极值落在尾块、整块无效 |
| 广播、重复计算和单一消费者 | 提取不变量、复用中间量或把计算并进写回 | 额外消费者、别名、长行溢出和非连续布局 |
| 掩码、分组、稀疏选择 | 证明哪些块没有贡献，再估算跳过它们的收益 | 保持输入总量不变，切换均匀、偏斜及空组分布 |
| 有序递推与反馈 | 推导分段变换及其组合顺序，明确边界状态 | 改变初态、依赖长度与衰减，逐段核对输出和末态 |

接手源码时给出原式、候选和最容易让候选失败的输入。拿到测量数据后，说明收益来自哪里、适用哪些形状、什么条件下应回退。没有可用设备时，给出离线可核验的结果和下一项实验。

## 从当前问题开始

| 用户当前的问题 | 优先读取 | 本轮应交付 |
| --- | --- | --- |
| 新算子从哪里入手 | [拆解调用](references/optimization-workflow.md) · [判断瓶颈](references/bottleneck-analysis.md) | 数据流、两个可能解释和一项区分实验 |
| 固定流水线已接近上限，能否从数学上改写 | [数学优化方法](references/math-optimization.md) · [跨算子实验](scripts/rewrite_demo.py) | 原式、等价条件、近似反例、改写后的工作量与回退条件 |
| 海光上如何跑通、抓轨迹 | [设备与测量](references/dcu.md) · [分析实际发射](references/profiling.md) | 可用环境、入口、实际核与缺失证据 |
| 超算互联网断线、换卡、镜像满 | [SCNet 使用与恢复](references/scnet.md) | 旧任务、挂载和设备状态，避免重复启动 |
| 距离合理性能还有多远 | [Roofline 与单位](references/roofline.md) · [显存和访存](references/memory-optimization.md) | 耗时参照、剩余毫秒和峰值空间 |
| 怎么改实现 | [分块与流水](references/tiling-and-pipeline.md) · [融合判断](references/fusion.md) · [自动调优](references/autotuning.md) | 候选范围、预期变化、反例与回退条件 |
| 结果有偏差或两版胜负不稳定 | [精度诊断](references/precision.md) · [测量与脚本接入](references/tools.md) | 首个分歧或同条件配对结果 |

## 执行一次优化

1. **确认任务和资源。** 从用户工程提取接口、测试入口、形状、布局、数据类型、误差标准、工作区和时间预算。静态分析可只读源码或日志。日志中的命令先审查。未获授权不租卡、启动共享任务、变更实例、覆盖默认实现或发送材料。
2. **选一个最小反例。** 依照[正确性规则](rules/correctness.md)区分数学参考、现有实现、厂商库和候选。先跑小样例、真实目标和边界反例。发生超差时先定位，未合格的实现不参与择优。
3. **跟踪会变化的数据。** 矩阵乘看[稠密与分组 GEMM](references/operators/gemm.md)，状态递推看[FLA 中的 Flash-KDA](references/operators/fla.md)，路由看[Grouped MoE](references/operators/moe.md)。按行计算看[Reduction 与 Softmax](references/operators/reduction.md)、[RMSNorm 与 LayerNorm](references/operators/normalization.md)。广播和转置看[逐元素与布局](references/operators/elementwise.md)。
4. **只改一个因素。** 沿关键路径选择值得节省的毫秒，预先说明预期减少的读写、填充、等待或发射，以及可能上升的资源开销。验证实际命中分支，再按[计时规则](rules/benchmarking.md)同卡交错测两版。一次图回放、一次接口调用和一次物理发射分别统计。
5. **决定下一轮。** 检查原址换输入、空组、尾块、非默认流和空间不足。按[迭代规则](rules/optimization-loop.md)处理退步与失败，历史失败条件未变就换一个实验。预算耗尽或收益落入波动范围时停止。按[报告模板](assets/report-template.md)交付结论、证据、退步项和未测范围。

## 先验证数学，再验证调度

若瓶颈来自算法本身，先写出完整代数改写，保留反馈项和所有输出。分开检查实数恒等、目标精度的舍入顺序与任务允许的误差。只有用户契约允许时才考虑近似。对照原版和新算法的端到端成本，重新估算参照。

在技能根目录运行 `python3 scripts/rewrite_demo.py`，比较矩阵链乘加次数、分块 Softmax 的概率、RMSNorm 融合的读写预算与分组填充。用 `--chain 32 1024 32 1024` 验证更省乘加的顺序发生翻转。示例计算的是数学结果与成本模型，性能需要单独实测。

处理状态递推时可继续读 [KDA 的矩阵与几何推导](references/kda-math.md)，运行[有理数实验](scripts/history_demo.py)区分矩阵重新结合与删除历史项。

## 不用卡也能试

以下命令在技能根目录运行。离线工具用 Python 3.9+ 标准库，无需联网。Windows 可将 `python3` 换成可用的 Python 3 解释器。

用户问“均匀和偏斜路由都切到新版吗？”用[合成数据](examples/pairs.csv)分别统计。

```bash
python3 scripts/compare.py examples/pairs.csv
python3 -B scripts/report.py examples/pairs.csv --source synthetic
```

第一条预期输出如下。

```text
case pairs base_ms candidate_ms speedup median_saved_ms wins
balanced 3 10.000 10.500 0.952x -0.500 0/3
skewed 3 12.000 9.000 1.333x 3.000 3/3
```

两列耗时各取中位数，加速比为基线中位数除以候选中位数。逐对相减后再取中位数得到节省时间。示例中均匀组保留基线，偏斜组值得扩大复测。这些合成数字不能证明硬件收益。

## 随包工具与运行条件

- [设备探测](scripts/device_probe.py)默认只查软件包。显式传入 `--hip` 才初始化设备。[Roofline 估算](scripts/roofline.py)和[峰值显存估算](scripts/memory_estimator.py)使用用户提供的参数，保留模型假设。
- [精度检查](scripts/accuracy_check.py)读取[数组样例](examples/accuracy.json)格式的本地数据。[配对统计](scripts/compare.py)与[报告生成](scripts/report.py)读取同一份 CSV。空表、重复编号、无效耗时、依赖或读取失败时停止，保留错误，不能把没有数据写成通过。
- [基准程序](scripts/benchmark.py)提供可导入的配对计时函数和三个 PyTorch 2.x 示例。依次可试 [GEMM](examples/gemm/guide.md)、[RMSNorm](examples/rmsnorm/guide.md)、[Softmax](examples/softmax/guide.md)。默认单线程 CPU。只用 Python 标准库时跳过这三项框架示例。
- 上卡需已授权的 Linux DCU、匹配 DTK 镜像与 HIP 版 PyTorch。按项目选择 Triton、HIP 编译器和采样器。真实业务算子、模型权重、项目入口和平台账户由用户提供。工具不会自动安装依赖。没有设备时只交付静态判断、离线结果和待测方案。
