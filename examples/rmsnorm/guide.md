# RMSNorm 实验 · 减少中间量是否值得

在技能根目录运行。基线显式计算平方、均值、加 epsilon、开方、除法与乘权重，候选调用 PyTorch 的 RMSNorm。输入为 64×257，沿末维归约，权重长度 257，epsilon 取 0.00001。

```bash
python3 scripts/benchmark.py rmsnorm --pairs 6 --out rmsnorm.csv
python3 scripts/compare.py rmsnorm.csv
```

预期精度检查通过并输出六对数据。若框架缺少 `torch.nn.functional.rms_norm`，选择项目认可的兼容版本或用已有工程入口。API 名字不能证明已融合，核对时间线中实际发射、临时张量与读写量。

下一轮测短行、非整块和长行。若长行候选退步，区分二次读取与寄存器溢出。改变 epsilon、平方前转换或权重乘法位置需要重新验证。
