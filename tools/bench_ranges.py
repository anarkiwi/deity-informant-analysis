"""Time :func:`deity_informant_analysis.ranges.index_ranges` on recorded inputs and check its
results.

``python tools/bench_ranges.py FILE...``: each file a pickle of ``(code, IN, ranges)``. Each runs
once to warm the opcodes' images, then with its graph read anew; prints its CPU seconds and
whether its result is the recorded one.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time

from tqdm import tqdm

from deity_informant_analysis import ranges


def bench(paths):
    """``[(path, seconds, same)]`` of each recorded call in ``paths``."""
    calls = []
    for path in paths:
        with open(path, "rb") as fh:
            calls.append((path, *pickle.load(fh)))
    for _, code, given, _ in calls:
        ranges.index_ranges(code, given)
    out = []
    for path, code, given, want in tqdm(calls, unit="call", file=sys.stderr):
        code.graph.programs.clear()
        start = time.process_time()
        got = ranges.index_ranges(code, given)
        seconds = time.process_time() - start
        out.append((path, seconds, got == want))
    return out


def main(argv=None):
    """Print each call's timing; 1 where a result differs from the recorded one."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="pickles of (code, IN, ranges)")
    args = ap.parse_args(argv)
    sys.setrecursionlimit(100_000)
    rows = bench(args.files)
    for path, seconds, same in rows:
        print("%-40s %7.3fs %s" % (path, seconds, "same" if same else "DIFFERS"))
    print("total %.3fs" % sum(r[1] for r in rows))
    return 0 if all(r[2] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
