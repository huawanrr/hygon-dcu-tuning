import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns


def measure_pair(base, candidate, synchronize, warmup=3, pairs=10, repeats=5, event_factory=None):
    if warmup < 1 or pairs < 1 or repeats < 1:
        raise ValueError("counts must be positive")
    funcs = (base, candidate)
    for _ in range(warmup):
        for fn in funcs:
            fn()
    synchronize()
    events = (event_factory(), event_factory()) if event_factory else None
    if events:
        for event in events:
            event.record()
        synchronize()

    def sample(fn):
        synchronize()
        if events:
            events[0].record()
        else:
            start = perf_counter_ns()
        for _ in range(repeats):
            fn()
        if events:
            events[1].record()
        synchronize()
        elapsed = events[0].elapsed_time(events[1]) if events else (perf_counter_ns() - start) / 1e6
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid duration, increase repeats or check synchronization")
        return elapsed / repeats

    samples = []
    for i in range(pairs):
        row = [0.0, 0.0]
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            row[j] = sample(funcs[j])
        samples.append(tuple(row))
    return samples


def make_case(torch, op, device):
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(64, 257, generator=generator)
    y = torch.randn(257, 128, generator=generator)
    w = torch.randn(257, generator=generator)
    inputs = {"gemm": (x, y), "softmax": (x,), "rmsnorm": (x, w)}[op]
    args = tuple(t.to(device).clone() for t in inputs)
    if op == "gemm":
        def base(a, b):
            return torch.stack([row @ b for row in a])

        def candidate(a, b):
            return a @ b
    elif op == "softmax":
        def base(a):
            z = (a - a.amax(-1, keepdim=True)).exp()
            return z / z.sum(-1, keepdim=True)

        def candidate(a):
            return torch.softmax(a, dim=-1)
    else:
        def base(a, weight):
            return (a / (a.square().mean(-1, keepdim=True) + 1e-5).sqrt()) * weight

        def candidate(a, weight):
            return torch.nn.functional.rms_norm(a, (a.shape[-1],), weight, eps=1e-5)
    reference = base(*(t.double() for t in inputs))
    for fn in (base, candidate):
        result = fn(*args)
        if result.dtype != torch.float32 or not torch.isfinite(result).all().item():
            raise ValueError("unexpected dtype or nonfinite result")
        torch.testing.assert_close(result.cpu().double(), reference, atol=5e-5, rtol=1e-4)
        for t, original in zip(args, inputs):
            if not torch.equal(t.cpu(), original):
                raise ValueError("input changed")
    return lambda: base(*args), lambda: candidate(*args)


def main():
    p = argparse.ArgumentParser(description="Paired PyTorch FP32 demos, CPU by default")
    p.add_argument("op", choices=["gemm", "rmsnorm", "softmax"])
    p.add_argument("--device", choices=["cpu", "hip"], default="cpu")
    p.add_argument("--timer", choices=["wall", "event"], default="wall")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--pairs", type=int, default=10)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.timer == "event" and a.device != "hip":
        p.error("event timing requires --device hip")
    if min(a.pairs, a.warmup, a.repeats) < 1:
        p.error("counts must be positive")
    if a.out and a.out.exists():
        p.error("output already exists, choose a new path")
    try:
        import torch

        sync = lambda: None
        device = "cpu"
        factory = None
        if a.device == "hip":
            if not torch.version.hip or not torch.cuda.is_available():
                raise RuntimeError("no available PyTorch HIP device")
            sync = torch.cuda.synchronize
            device = "cuda"
            if a.timer == "event":
                factory = lambda: torch.cuda.Event(enable_timing=True)
        else:
            torch.set_num_threads(1)
        with torch.inference_mode():
            f, g = make_case(torch, a.op, device)
            rows = measure_pair(f, g, sync, a.warmup, a.pairs, a.repeats, factory)
        label = f"{a.op}-{a.device}-fp32-{a.timer}"
        print(f"{label} torch={torch.__version__} check=passed seed=7 "
              f"warmup={a.warmup} pairs={a.pairs} repeats={a.repeats}", file=sys.stderr)
        print(f"median_ms base={median(x for x, _ in rows):.6g} "
              f"candidate={median(y for _, y in rows):.6g}", file=sys.stderr)

        def emit(stream):
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["case", "pair", "base_ms", "candidate_ms"])
            for i, (x, y) in enumerate(rows, 1):
                writer.writerow([label, i, x, y])

        if a.out:
            with a.out.open("x", encoding="utf-8", newline="") as stream:
                emit(stream)
        else:
            emit(sys.stdout)
    except (ImportError, OSError, RuntimeError, AttributeError, AssertionError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
