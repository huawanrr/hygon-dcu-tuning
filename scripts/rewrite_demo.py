import argparse
import math


def matrix_chain(m, k, n, p):
    return {
        "(AB)C": (m * k * n + m * n * p, m * n),
        "A(BC)": (k * n * p + m * k * p, k * p),
    }


def softmax_demo():
    blocks = ((0.0, 0.0), (math.log(3), math.log(3)))
    maxima = [max(block) for block in blocks]
    shifted = [[math.exp(x - m) for x in block] for block, m in zip(blocks, maxima)]
    sums = [math.fsum(row) for row in shifted]
    naive = [v / s / len(blocks) for row, s in zip(shifted, sums) for v in row]
    maximum = max(maxima)
    scales = [math.exp(m - maximum) for m in maxima]
    total = math.fsum(scale * s for scale, s in zip(scales, sums))
    merged = [v * scale / total for row, scale in zip(shifted, scales) for v in row]
    return naive, merged


def group_tiles(groups, tile):
    blocks = sum((rows + tile - 1) // tile for rows in groups)
    return blocks, blocks * tile - sum(groups)


def main():
    p = argparse.ArgumentParser(description="Compare algebraic costs and a reduction counterexample, without hardware timing.")
    p.add_argument("--chain", type=int, nargs=4, metavar=("M", "K", "N", "P"), default=[1024, 32, 1024, 32])
    p.add_argument("--width", type=int, default=4096, help="BF16 elements per residual row")
    p.add_argument("--groups", type=int, nargs="+", help="row counts per expert")
    p.add_argument("--tile", type=int, default=8, help="rows per block")
    a = p.parse_args()
    if min(*a.chain, a.width, a.tile) < 1 or (a.groups and min(a.groups) < 0):
        p.error("dimensions and tile must be positive, group counts must be nonnegative")
    for order, (macs, elements) in matrix_chain(*a.chain).items():
        print(f"{order} MACs={macs} BF16_intermediate_bytes={elements * 2}")
    naive, merged = softmax_demo()
    for label, values in (("equal_block_weights", naive), ("rescaled_softmax", merged)):
        print(label, [round(x, 6) for x in values])
    print(f"RMSNorm max_saved_bytes private_sum={4 * a.width} returned_sum={2 * a.width}")
    for groups in ([a.groups] if a.groups else [[8, 8, 8, 8], [29, 2, 1, 0]]):
        blocks, padding = group_tiles(groups, a.tile)
        print(f"groups={groups} row_blocks={blocks} padding_rows={padding}")


if __name__ == "__main__":
    main()
