import argparse
import math


def estimate(flops, traffic, tflops, gbps, measured_ms=None):
    values = [flops, traffic, tflops, gbps]
    if measured_ms is not None:
        values.append(measured_ms)
    if not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("inputs must be finite and positive")
    compute = flops / tflops / 1e9
    memory = traffic / gbps / 1e6
    bound = max(compute, memory)
    result = {
        "flop_per_byte": flops / traffic,
        "ridge_flop_per_byte": tflops / gbps * 1000,
        "compute_ms": compute,
        "memory_ms": memory,
        "model_ms": bound,
    }
    if measured_ms is not None:
        result.update(gap_ms=measured_ms - bound, attainment_pct=100 * bound / measured_ms)
    if bound <= 0 or not all(map(math.isfinite, result.values())):
        raise ValueError("numeric range exceeded")
    return result


def main():
    p = argparse.ArgumentParser(description="Single-stage Roofline, decimal TFLOP/s and GB/s")
    for field in ("flops", "bytes", "tflops", "gbps"):
        p.add_argument("--" + field, required=True, type=float)
    p.add_argument("--ms", type=float, help="measured milliseconds")
    a = p.parse_args()
    try:
        r = estimate(a.flops, a.bytes, a.tflops, a.gbps, a.ms)
    except ValueError as e:
        p.error(str(e))
    for key, value in r.items():
        print(f"{key}={value:.8g}")
    if r.get("attainment_pct", 0) > 100:
        print("check units, overlap, traffic and calibration")


if __name__ == "__main__":
    main()
