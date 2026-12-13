# Softmax 实验 · 一行需要读几次

在技能根目录运行。基线逐步计算行最大值、平移、指数、行和与归一化。候选调用 `torch.softmax`。两版输入同为 64×257，归约维为最后一维。

```bash
python3 scripts/benchmark.py softmax --pairs 6 --out softmax.csv
python3 scripts/compare.py softmax.csv
```

预期产生六对 `softmax-cpu-fp32-wall` 耗时。即使候选胜出，原因仍需用数据验证。先估算分离路径中最大值、指数和归一化反复读取的字节，再查实际带宽与发射。

下一轮可以把各行整体加一个常数，检查输出是否在容差内稳定，再测不同长度。此例没有掩码，移植到注意力时另验全掩码行、因果边界和变长输入。
