import argparse
from fractions import Fraction as F


def mm(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def add(a, b):
    return [[x + y for x, y in zip(u, v)] for u, v in zip(a, b)]


def error(a, b):
    return max(abs(x - y) for u, v in zip(a, b) for x, y in zip(u, v))


def experiment(decay, amplitude):
    old = [[0, 0], [amplitude, -amplitude]]
    d = [[decay, 0], [0, decay]]
    rt = [[1], [0]]
    u = [[2, 1]]
    z = [[1, 0], [1, 1]]
    recent = mm(rt, u)
    full = add(mm(d, old), recent)
    direct = mm(z, full)
    local = mm(mm(z, rt), u)
    exact = add(local, mm(mm(z, d), old))
    if exact != direct:
        raise ArithmeticError("factorization mismatch")
    return error(direct, exact), error(direct, local), error(full, recent)


def main():
    p = argparse.ArgumentParser(description="Exact rational demonstration of cross-block history")
    p.add_argument("--decay", help="retention in [0,1], decimal or fraction")
    p.add_argument("--amplitude", default="1", help="nonnegative initial amplitude")
    p.add_argument("--atol", default="0.001", help="illustrative absolute tolerance")
    a = p.parse_args()
    try:
        amp, tol = F(a.amplitude), F(a.atol)
        decays = [F(a.decay)] if a.decay is not None else [F(1, 4096), F(7, 8)]
    except (ValueError, ZeroDivisionError):
        p.error("expected a decimal or a fraction with nonzero denominator")
    if amp < 0 or tol < 0 or any(not 0 <= x <= 1 for x in decays):
        p.error("require 0 <= decay <= 1, amplitude >= 0 and atol >= 0")
    print("decay exact_error dropped_projection_error dropped_state_error decision")
    for x in decays:
        full, projection, state = experiment(x, amp)
        decision = "within-sample" if max(projection, state) <= tol else "reject"
        print(x, full, projection, state, decision)


if __name__ == "__main__":
    main()
