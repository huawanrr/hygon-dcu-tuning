# 海光 DCU 算子开发与性能优化助手

一个面向海光 DCU、HIP 和 Triton 的 Agent Skill。用它从一份算子源码或一条性能回归开始，定位完整前向中的耗时，设计对照实验，检查精度，再决定保留哪个实现。

**[打开 SKILL.md](SKILL.md)** · [通用调优流程](references/optimization-workflow.md) · [海光设备与测量](references/dcu.md) · [超算互联网使用与恢复](references/scnet.md)

## 先试一个不用卡的实验

KDA 中，能否只保留上一块的更新，省去更早的历史？用一个小矩阵对比完整展开和删项的结果。以下命令使用 Python 3.9+ 标准库。

```bash
git clone https://github.com/huawanrr/hygon-dcu-tuning.git
cd hygon-dcu-tuning
python3 scripts/history_demo.py
python3 scripts/history_demo.py --decay 1/4096 --amplitude 16
```

第一条实验里，完整展开的误差为零。删去历史后，强衰减样例在容差内，弱衰减样例超差。第二条实验放大初态后，强衰减样例也超差。详见 [KDA 矩阵与几何推导](references/kda-math.md)。

## 按问题查找

| 想解决的问题 | 推荐入口 |
| --- | --- |
| 原有流水线接近上限，还能少做哪些计算 | [数学优化](references/math-optimization.md) · [Roofline](references/roofline.md) |
| 分块、访存和融合怎么选 | [瓶颈分析](references/bottleneck-analysis.md) · [分块与流水](references/tiling-and-pipeline.md) · [融合](references/fusion.md) |
| 矩阵乘、线性注意力与专家路由怎么调 | [GEMM](references/operators/gemm.md) · [FLA / Flash-KDA](references/operators/fla.md) · [MoE](references/operators/moe.md) |
| 规约、归一化、广播和转置怎么测 | [Softmax](references/operators/reduction.md) · [RMSNorm](references/operators/normalization.md) · [逐元素与布局](references/operators/elementwise.md) |
| 优化后的结果能否采用 | [正确性](rules/correctness.md) · [计时](rules/benchmarking.md) · [迭代与回退](rules/optimization-loop.md) |

## 在项目中使用

让 Agent 读取仓库根目录的 [SKILL.md](SKILL.md)，保留同级目录，方便按需读取参考文档和调用脚本。可以从这样的任务开始。

> 检查我的 Group-GEMM 实现。空组和非整块输入偶尔写错。先用小样例定位第一个错误元素，再设计同卡配对测试。

[工具说明](references/tools.md)包含配对计时、显存估算、精度检查和报告生成方法。三个 PyTorch 示例默认使用 CPU。上卡需匹配的 DTK 环境和 HIP 版 PyTorch。合成样例用于验证方法，具体性能与精度以目标设备上的完整前向为准。
