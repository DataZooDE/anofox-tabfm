#!/usr/bin/env python3
"""Interleaved cold SQL A/B timing: AB, BA, AB; >=3 runs per binary.

Same seeded 1000-context/500-query/15-feature workload, query_batch=250 and
four CPU threads as peak_rss.py. A fresh process per run; no weight downloads.
Run without other builds/inference from this task. The host may be shared.
"""
import argparse
import json
from pathlib import Path
import statistics

from peak_rss import measure, sha256, sql_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/anofox-tabfm")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("at least three repeats per binary are required")
    args.extension = None  # statically linked executables for both arms
    sql = sql_for(args, 1000)
    binaries = {"before": args.before.resolve(), "after": args.after.resolve()}
    hashes = {name: sha256(path) for name, path in binaries.items()}
    times = {"before": [], "after": []}
    with args.out.open("x") as output:
        for pair in range(args.repeats):
            order = ("before", "after") if pair % 2 == 0 else ("after", "before")
            for name in order:
                result = dict(pair=pair + 1, arm=name, duckdb_sha256=hashes[name], sql=sql,
                              **measure(binaries[name], sql))
                output.write(json.dumps(result) + "\n")
                output.flush()
                print(f"pair={pair+1} {name} completed={result['completed']} "
                      f"wall={result['wall_seconds']:.2f}s peak={result['peak_rss_bytes']/2**30:.3f} GiB", flush=True)
                if not result["completed"]:
                    print(result["stderr"])
                    return 1
                times[name].append(result["wall_seconds"])
        medians = {name: statistics.median(values) for name, values in times.items()}
        passed = medians["after"] <= 1.1 * medians["before"]
        summary = dict(medians_seconds=medians, ratio=medians["after"] / medians["before"], passed=passed)
        output.write(json.dumps(summary) + "\n")
        print(json.dumps(summary), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
