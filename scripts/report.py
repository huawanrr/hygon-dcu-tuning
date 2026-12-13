import argparse
from pathlib import Path
import csv
from compare import read_groups, summarize


def render(groups, source, accuracy):
    lines = ["# 算子配对耗时报告", "", f"数据来源为{source}，精度状态为{accuracy}。", "",
             "| 条件 | 对数 | 基线 ms | 候选 ms | 加速比 | 配对节省 ms | 胜 / 平 / 负 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, rows in sorted(groups.items()):
        a, b, delta, wins, ties, speedup = summarize(rows)
        ratio = f"{speedup:.4g}×" if accuracy == "通过" or source == "合成样例" else "不适用"
        lines.append(f"| {name} | {len(rows)} | {a:.6g} | {b:.6g} | {ratio} | "
                     f"{delta:.6g} | {wins} / {ties} / {len(rows)-wins-ties} |")
    lines.extend(["", "耗时各取中位数，节省时间取每对基线减候选的中位数。加速比为两列中位数之比。",
                  "来源和精度由调用者声明，脚本只统计耗时。合成样例仅演示计算，不能用于性能结论。",
                  "请补充设备、版本、输入分布、计时边界、精度依据、峰值空间和回退条件。"])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Make a Markdown report from paired CSV timings")
    p.add_argument("input", type=Path)
    p.add_argument("--source", choices=["synthetic", "cpu", "hip", "other"], required=True)
    p.add_argument("--accuracy", choices=["pass", "fail", "unknown"], default="unknown")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    sources = dict(synthetic="合成样例", cpu="CPU", hip="HIP", other="其他环境")
    states = {"pass": "通过", "fail": "未通过", "unknown": "未验证"}
    if a.source == "synthetic" and a.accuracy != "unknown":
        p.error("synthetic examples have no accuracy evidence")
    try:
        if not a.input.is_file():
            raise ValueError("expected a local CSV")
        body = render(read_groups(a.input), sources[a.source], states[a.accuracy])
        if a.out:
            with a.out.open("x", encoding="utf-8") as dest:
                print(body, file=dest)
        else:
            print(body)
    except (ValueError, OSError, csv.Error) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
