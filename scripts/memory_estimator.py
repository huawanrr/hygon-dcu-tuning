import argparse
import re


def peak(specs):
    events = {}
    names = set()
    for spec in specs:
        fields = spec.split(":")
        if len(fields) != 5 or not re.fullmatch(r"[\w.-]+", fields[0]):
            raise ValueError("expected name:elements:bytes_per_element:start:end")
        name = fields[0]
        count, size, start, end = map(int, fields[1:])
        if name in names or count < 0 or size <= 0 or not 0 <= start < end:
            raise ValueError("duplicate name, invalid size or invalid interval")
        names.add(name)
        for point, change in ((start, count * size), (end, -count * size)):
            events[point] = events.get(point, 0) + change
    if not events:
        raise ValueError("no buffers")
    live = 0
    best = -1
    for point in sorted(events):
        live += events[point]
        if live > best:
            best, when = live, point
    return best, when


def main():
    p = argparse.ArgumentParser(description="Peak live bytes across half-open stage intervals")
    p.add_argument("buffers", nargs="+", metavar="name:elements:bytes_per_element:start:end")
    try:
        size, stage = peak(p.parse_args().buffers)
        print(f"peak_bytes={size} peak_MiB={size / (2**20):.6f} stage={stage}")
    except (ValueError, OverflowError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
