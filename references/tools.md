# 工具如何接入自己的工程

所有命令都从技能根目录运行。示例使用 Python 3.9+ 的语法，PyTorch 示例还需所选框架支持该 Python 版本。工具通过命令行或普通 Python 函数接收输入，不接受任意代码字符串。先用合成数据确认流程，再替换为已审查的本地调用。

## 无需设备的数学实验

在技能根目录执行以下命令。四段结果依次是矩阵链成本、分块 Softmax 合并、残差归一化的最大可省字节，以及按组向上取整的行块数。

```bash
python3 scripts/rewrite_demo.py
python3 scripts/rewrite_demo.py --chain 32 1024 32 1024 --width 8192 --groups 0 1 31 0 --tile 8
```

`--chain M K N P` 对应 A[M,K]、B[K,N]、C[N,P]。两次运行应分别偏向先算 BC 和先算 AB。中间量和残差按 BF16 计算。`--width` 指每行的元素数。`--groups` 接受各组行数，允许空组。`--tile` 为每块行数。第二条命令应得到 5 个行块、8 个填充位置。Softmax 使用固定反例演示概率之和正确却分配错误的情况。

状态递推另有 `python3 scripts/history_demo.py`，用于比较完整展开和截断历史的误差。所有这些结果均为合成算例。

## 软件与硬件

```bash
python3 scripts/device_probe.py
python3 scripts/device_probe.py --hip
```

首条只读已安装的软件包信息。第二条仅在有权限的 HIP 环境使用，会查询当前可见设备，可加 `--index 0` 指定逻辑序号。架构或资源属性未暴露会返回 null，不能按零处理。原生 HIP 项目另查编译器和运行库。脚本不安装依赖，也不收集主机名、账户或连接参数。

## 三个内置前向

CLI 使用 PyTorch 2.x 的 FP32 推理接口，RMSNorm 需框架提供对应函数。采用 CPU 单线程或显式指定 HIP。先用同一批输入的 CPU FP64 结果按 `atol=5e-5`、`rtol=1e-4` 检查两个实现，再预热和计时。只覆盖演示输入。正式工程按项目契约调整。形状、类型和触发条件见各示例。

```bash
python3 scripts/benchmark.py softmax --device hip --timer wall --warmup 5 --pairs 10 --repeats 10 --out hip-wall.csv
python3 scripts/benchmark.py softmax --device hip --timer event --warmup 5 --pairs 10 --repeats 10 --out hip-event.csv
```

上卡前确认实例授权、空闲与预算。两条命令分开运行，各自生成新的文件。默认设备是 CPU，未指定 `--out` 时 CSV 写入标准输出，检查和中位数写到标准错误。示例参数每版每轮执行 10 次并摊到单次，每对交换先后。墙钟含结束同步，事件记录当前流。多流实现应先把辅助流合回计时流。若服务要求逐次同步延迟，把 `--repeats` 设为 1。不要把 CPU 与 DCU、事件与墙钟放在同一组。

## 接自备算子

在工程解释器中将随包 scripts 目录作为可信模块路径，在该目录启动 Python 时可直接导入。以下代码演示通用计时函数，使用同一份不可变输入，先在 CPU 上检查两种写法得到相同结果。

```python
from benchmark import measure_pair

x = tuple(range(128))
base = lambda: sum(v * v for v in x)
candidate = lambda: sum(map(int.__mul__, x, x))
assert base() == candidate()
rows = measure_pair(base, candidate, lambda: None, warmup=2, pairs=4, repeats=10)
print(len(rows), rows[0])
```

输出为配对数与第一对基线、候选毫秒数。换成自备实现时，两个无参函数分别封装完整前向，先在计时外独立验精度。HIP 同步函数可用 `torch.cuda.synchronize`，设备事件另传 `event_factory=lambda: torch.cuda.Event(enable_timing=True)`。多设备需绑定同一目标设备。可变输入必须确保每次具备等价初态，必要时改写测量驱动。通用函数本身不验证调用者提供的数学实现。

## 比较与报告

表头为 `case,pair,base_ms,candidate_ms`。条件与配对编号可用字母、数字、下划线、点、加号和连字符。以项目、形状、布局、分布、版本和计时口径划分条件。同组编号唯一，两列必须为正且有限。脚本不检查两个独立文件是否来自同卡。

```bash
python3 scripts/compare.py examples/pairs.csv
python3 scripts/report.py examples/pairs.csv --source synthetic
```

合成输入只演示计算。实际输入用 `--source cpu`、`--source hip` 或 `--source other`。精度默认未知，仅在两版通过所需检查后用 `--accuracy pass`。已失败用 `--accuracy fail`。缺少合格证据时报告不输出实测加速比。报告默认打印 Markdown，可用 `--out` 写新文件。统计工具仅读取本地输入，运行时建议带 Python 的 `-B` 参数避免本地模块字节码缓存。
