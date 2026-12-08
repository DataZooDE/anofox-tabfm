#!/usr/bin/env python3
"""Issue #107 grid through SQL, one fresh process per point (Linux ru_maxrss).

No download calls: tabfm_load must find already cached Mitra regression weights.
--baseline compares a candidate run with a previously saved baseline. The
default records cold process wall time, including load, compile and both batches.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def sql_for(args, rows):
    load = f"LOAD {quote(args.extension)};" if args.extension else ""
    cols = ", ".join(f"random() AS x{i}" for i in range(15))
    return f"""{load}
SET anofox_tabfm_cache_dir = {quote(args.cache)};
SET anofox_tabfm_device = 'cpu';
SET anofox_tabfm_threads = 4;
SET threads = 1;
SET anofox_tabfm_max_rows = 10000;
CALL tabfm_load('regression', model := 'mitra');
SELECT setseed(0.42);
CREATE TABLE ctx AS SELECT *, 2*x0 + random() AS y FROM (SELECT {cols} FROM range({rows}));
CREATE TABLE qry AS SELECT *, 2*x0 + random() AS y FROM (SELECT {cols} FROM range(500));
SET threads = 4;
SELECT 'PREDICTED_ROWS', count(*) FROM tabfm_regress('ctx', 'y', test := 'qry', model := 'mitra', opts := MAP{{'query_batch': '250'}});
SELECT 'SERVED_BY', device FROM tabfm_models() WHERE model = 'mitra' AND task = 'regression';
"""


def measure(duckdb, sql):
    started = time.monotonic()
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen([str(duckdb), "-unsigned", "-batch", "-bail", "-csv", "-noheader"],
                                stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                                env=dict(os.environ, DATAZOO_DISABLE_TELEMETRY="1"))
        proc.stdin.write(sql.encode())
        proc.stdin.close()
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        stdout.seek(0)
        stderr.seek(0)
        output = stdout.read().decode(errors="replace")
        error = stderr.read().decode(errors="replace")
    return dict(returncode=proc.returncode, peak_rss_bytes=usage.ru_maxrss * 1024,
                wall_seconds=time.monotonic() - started, stdout=output, stderr=error,
                completed=proc.returncode == 0 and "PREDICTED_ROWS,500" in output and "SERVED_BY,cpu" in output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duckdb", type=Path, required=True)
    parser.add_argument("--extension", type=Path)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/anofox-tabfm")
    parser.add_argument("--rows", type=int, nargs="+", default=[1000, 2000, 4000])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--skip-wall-check", action="store_true",
                        help="use interleaved.py for timing on a busy shared host; keep the RSS gates")
    args = parser.parse_args()
    # Refuse to overwrite the before evidence by accident.
    with args.out.open("x") as output:
        meta = dict(duckdb_sha256=sha256(args.duckdb), platform=platform.platform(),
                    extension_sha256=sha256(args.extension) if args.extension else None,
                    threads=4, features=15, test_rows=500, query_batch=250, seed=0.42)
        results = []
        for rows in args.rows:
            sql = sql_for(args, rows)
            rec = dict(meta, context_rows=rows, sql=sql, **measure(args.duckdb, sql))
            output.write(json.dumps(rec) + "\n")
            output.flush()
            results.append(rec)
            print(f"rows={rows} rc={rec['returncode']} completed={rec['completed']} "
                  f"peak={rec['peak_rss_bytes']/2**30:.3f} GiB wall={rec['wall_seconds']:.2f}s", flush=True)
            if rec["stderr"]: print(rec["stderr"], flush=True)
    passed = all(r["completed"] for r in results)
    if args.baseline:
        before = {r["context_rows"]: r for r in map(json.loads, args.baseline.read_text().splitlines())}
        after = {r["context_rows"]: r for r in results}
        checks = {
            "2000 RSS <= 50% baseline": after[2000]["peak_rss_bytes"] <= before[2000]["peak_rss_bytes"] * 0.5,
            "4000 completes under 15 GB": after[4000]["completed"] and after[4000]["peak_rss_bytes"] < 15_000_000_000,
        }
        if not args.skip_wall_check:
            checks["1000 time <= 110% baseline"] = after[1000]["wall_seconds"] <= before[1000]["wall_seconds"] * 1.1
        for name, ok in checks.items(): print(f"{'PASS' if ok else 'FAIL'} {name}")
        passed &= all(checks.values())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
