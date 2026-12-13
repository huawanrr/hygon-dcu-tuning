# GEMM 实验 · 逐行调用花在哪里

从技能根目录运行。需要兼容的 PyTorch。输入来自固定种子的 FP32 随机数，A 为 64×257，B 为 257×128。基线逐行执行向量矩阵乘并堆叠，候选执行整体矩阵乘。两版都先与 CPU FP64 的逐行参考对比。这是演示调用粒度的教学基线，无法证明胜过优化库。

```bash
python3 scripts/benchmark.py gemm --pairs 6 --out gemm.csv
python3 scripts/compare.py gemm.csv
python3 scripts/report.py gemm.csv --source cpu --accuracy pass --out gemm.md
```

首条成功且本轮明确输出 `check=passed` 后才运行后两条。预期输出六对 `gemm-cpu-fp32-wall` 数据和一份报告。文件已存在时使用新名称并同步修改后续命令。

分析时先数 API 次数，再用时间线确认物理发射与堆叠成本。下一步对比 K=256、257、258，其他条件固定。若目标是分组乘，还需按真实组长分布验证，不能沿用这个稠密示例的结论。
