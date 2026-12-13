import argparse
import csv
import math
import re
from pathlib import Path
from statistics import median


def read_groups(path):
    groups = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source, strict=True)
        if next(rows, None) != ["case", "pair", "base_ms", "candidate_ms"]:
            raise ValueError("expected header: case,pair,base_ms,candidate_ms")
        for row in rows:
            if len(row) != 4:
                raise ValueError(f"line {rows.line_num}: expected four columns")
            case, pair, a, b = (item.strip() for item in row)
            if not all(re.fullmatch(r"[\w.+-]+", key) for key in (case, pair)):
                raise ValueError(f"line {rows.line_num}: invalid case or pair ID")
            if (case, pair) in seen:
                raise ValueError(f"line {rows.line_num}: duplicate pair")
            try:
                times = float(a), float(b)
            except ValueError:
                raise ValueError(f"line {rows.line_num}: invalid time") from None
            if not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError(f"line {rows.line_num}: expected finite positive times")
            seen.add((case, pair))
            groups.setdefault(case, []).append(times)
    if not groups:
        raise ValueError("no measurement pairs")
    return groups


def summarize(pairs):
    base, candidate = (median(column) for column in zip(*pairs))
    saved = median(a - b for a, b in pairs)
    wins = sum(a > b for a, b in pairs)
    ties = sum(a == b for a, b in pairs)
    ratio = base / candidate
    if not all(math.isfinite(v) for v in (base, candidate, saved, ratio)) or ratio <= 0:
        raise ValueError("numeric range exceeded")
    return base, candidate, saved, wins, ties, ratio


def fmt(value):
    return f"{value:.5g}" if 0 < abs(value) < 0.001 else f"{value:.3f}"


def report(groups):
    lines = ["case pairs base_ms candidate_ms speedup median_saved_ms wins"]
    for case, pairs in sorted(groups.items()):
        base, candidate, saved, wins, _, ratio = summarize(pairs)
        count = len(pairs)
        lines.append(f"{case} {count} {fmt(base)} {fmt(candidate)} "
                     f"{fmt(ratio)}x {fmt(saved)} {wins}/{count}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare paired timings in milliseconds.")
    parser.add_argument("csv", type=Path, help="local UTF-8 CSV file")
    args = parser.parse_args()
    try:
        if not args.csv.is_file():
            raise ValueError("expected a local file")
        print(report(read_groups(args.csv)))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
