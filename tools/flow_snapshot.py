"""Capture traversal, scheduling and states for every directed three-node graph."""

import argparse
import json
from importlib import import_module
from pathlib import Path

from tqdm import tqdm


def capture(package):
    graph = import_module(f"{package}.graph").Graph
    flow = import_module(f"{package}.solve")
    bits = import_module(f"{package}.lattice").Bits()
    nodes = range(3)

    def transfer(node, state):
        return [(None, state | (1 << node))]

    def record(g, **kwargs):
        result = flow.solve(g, bits, transfer, {0: 0}, **kwargs)
        return [g.rpo, sorted(g.heads), result.IN, result.exit, list(result.stats.items())]

    rows = []
    for mask in tqdm(range(1 << 9), unit="graph"):
        edges = {n: [q for q in nodes if mask & (1 << (3 * n + q))] for n in nodes}
        g = graph(nodes, edges, [0])
        for order in ("rpo", "fifo", "lifo"):
            for direction in ("forward", "backward"):
                rows.append(record(g, order=order, direction=direction))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--module", default="deity_informant_analysis")
    args = parser.parse_args()
    args.output.write_text(json.dumps(capture(args.module), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
