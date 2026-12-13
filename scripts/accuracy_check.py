import argparse
import json
import math
from pathlib import Path


def check(reference, candidate, atol, rtol):
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    if not isinstance(reference, list) or not isinstance(candidate, list):
        raise ValueError("use flat JSON arrays")
    if not reference or len(reference) != len(candidate):
        raise ValueError("empty input or unequal lengths")
    first = None
    bad = nonfinite = 0
    maximum = None
    for i, (x, y) in enumerate(zip(reference, candidate)):
        if any(type(z) not in (int, float) for z in (x, y)):
            raise ValueError(f"expected numbers at index {i}")
        if any(type(z) is int and abs(z) > 2**53 for z in (x, y)):
            raise ValueError("integer exceeds exact floating point range")
        if math.isfinite(x) and math.isfinite(y):
            err = abs(float(x) - float(y))
            limit = atol + rtol * abs(x)
            if not math.isfinite(err) or not math.isfinite(limit):
                raise ValueError("numeric overflow")
            maximum = err if maximum is None else max(maximum, err)
            if err <= limit:
                continue
        else:
            nonfinite += 1
        bad += 1
        if first is None:
            first = i
    return dict(total=len(reference), failed=bad, failed_fraction=bad / len(reference),
                first_bad=first, nonfinite_pairs=nonfinite, max_abs_finite=maximum)


def main():
    p = argparse.ArgumentParser(description="Compare two flat numeric JSON arrays in a local JSON file")
    p.add_argument("input", type=Path)
    p.add_argument("--atol", type=float, required=True)
    p.add_argument("--rtol", type=float, required=True)
    a = p.parse_args()
    try:
        if not a.input.is_file():
            raise ValueError("expected a file")
        data = json.loads(a.input.read_text(encoding="utf-8-sig"))
        result = check(data["reference"], data["candidate"], a.atol, a.rtol)
    except (OSError, ValueError, KeyError, OverflowError, TypeError) as e:
        p.error(str(e))
    print(json.dumps(result))
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
