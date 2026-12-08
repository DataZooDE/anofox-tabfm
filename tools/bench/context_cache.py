#!/usr/bin/env python3
"""#37 CPU cache gate: cold-process AB/BA/AB, per-call timers and single-call RSS.

Run with uv; only the standard library is needed. No model is downloaded.
The existing bench runner owns child resource accounting and CLI execution.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys

import bench

MODELS = ("tabicl-v2", "orion-bix", "orion-msp", "kumo-tabular-small",
          "kumo-tabular-medium", "kumo-tabular-large", "tabdpt", "tabdpt-v1-3")
TIMER = re.compile(r"Run Time \(s\): real ([\d.eE+-]+) user ([\d.eE+-]+) sys ([\d.eE+-]+)")


def sql_for(model, task, s, q, h, mode, batch, threads, setup, purpose):
    fields = [f"((i * {2*k+3} + {7*k}) % 97 - 48) / 16.0 AS f{k}" for k in range(h)]
    target = "'c' || (i % 3)" if task == "classification" else "40 + ((i * 7) % 31) / 8.0"
    features = "[" + ",".join(f"'f{k}'" for k in range(h)) + "]"
    fn = "tabfm_classify" if task == "classification" else "tabfm_regress"
    opts = f", opts := MAP{{'query_batch':'{batch}'}}" if batch else ""
    query = f"SELECT count(*) FROM {fn}('t', 'target', features := {features}, model := '{model}'{opts});"
    # Give the combined backend the same chance to load/compile its session.
    # Comparing warm cached inference to a cold combined session would credit
    # the context cache for weight loading and ordinary session reuse.
    phases = (["off_load", "off", "off"] if purpose == "latency" else ["off"]) if mode == "off" else ["1st"] if mode == "first" else ["1st", "2nd", "warm"]
    sql = [".bail on", "LOAD anofox_tabfm;", setup,
           f"SET threads={threads}; SET anofox_tabfm_threads={threads};",
           "SET anofox_tabfm_device='cpu'; SET anofox_tabfm_context_cache_admit='second';",
           f"SET anofox_tabfm_context_cache={'false' if mode == 'off' else 'true'};",
           # Stable caller order isolates the pair from scan scheduling in the timing gate.
           f"CREATE TABLE t AS SELECT {','.join(fields)}, CASE WHEN i < {s} THEN {target} END AS target FROM range({s+q}) r(i) ORDER BY i;"]
    for phase in phases:
        sql += [f".print @@phase={phase}", ".timer on", query, ".timer off"]
    sql += ["SELECT 'served=' || coalesce(max(device), 'NONE') || ',split=' || "
            "count(*) FILTER (WHERE context_cache)::VARCHAR || ',hits=' || "
            "coalesce(sum(context_hits),0)::VARCHAR || ',misses=' || coalesce(sum(context_misses),0)::VARCHAR "
            f"FROM tabfm_models() WHERE model='{model}' AND task='{task}' AND loaded;",
            ".print @@done"]
    return "\n".join(sql) + "\n", phases


def measure(args, model, task, shape, mode, round_no, purpose):
    s, q, h = shape
    sql, phases = sql_for(model, task, s, q, h, mode, args.query_batch, args.threads, args.setup_sql, purpose)
    binary = args.combined_duckdb if mode == "off" and args.combined_duckdb else args.duckdb
    out, err, ok = bench.run_sql(binary, sql, args.timeout)
    timers = TIMER.findall(out + "\n" + err)
    served = re.search(r"served=([^,\s]+),split=(\d+),hits=(\d+),misses=(\d+)", out)
    expected = (0, 0, 0) if mode == "off" else (1, 0, 1) if mode == "first" else (1, 1, 2)
    observed = tuple(map(int, served.groups()[1:])) if served else None
    ok = ok and "@@done" in out and len(timers) == len(phases) and bool(served) and served[1] == "cpu" and observed == expected
    return {"kind": "sample", "model": model, "task": task, "S": s, "Q": q, "H": h,
            "query_batch": args.query_batch, "round": round_no, "mode": mode, "purpose": purpose,
            "calls": [{"phase": phase, "wall_s": float(real), "cpu_s": float(user)+float(system)}
                      for phase, (real, user, system) in zip(phases, timers)],
            "usage": dict(bench.LAST_USAGE), "served_by": served[1] if served else None,
            "cache_counters": observed, "ok": ok,
            "error": None if ok else (err or out)[-2000:]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--duckdb", default="build/release/duckdb")
    p.add_argument("--combined-duckdb", help="Optional pre-change binary for the off arm (including one-call RSS)")
    p.add_argument("--models", default=",".join(MODELS[1:]))
    p.add_argument("--tasks", default="classification,regression")
    p.add_argument("--shapes", default="64:16:10,375:16:10,1000:128:10", help="S:Q:H triples")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--query-batch", type=int, default=0)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--setup-sql", default="", help="Optional local fixture registration for harness checks")
    args = p.parse_args()
    models = args.models.split(",")
    if set(models) - set(MODELS) and not args.setup_sql:
        p.error("only #37 scoped models are allowed (or use --setup-sql for a test fixture)")
    if args.rounds < 3:
        p.error("at least three interleaved rounds are required (AB/BA/AB)")
    shapes = [tuple(map(int, shape.split(":"))) for shape in args.shapes.split(",")]
    if any(len(s) != 3 or min(s) <= 0 for s in shapes): p.error("shapes must be positive S:Q:H")
    tasks = args.tasks.split(",")
    if set(tasks) - {"classification", "regression"}: p.error("unknown task")
    print(json.dumps({"kind": "protocol", "binary_sha256": hashlib.sha256(Path(args.duckdb).read_bytes()).hexdigest(),
                      "combined_binary_sha256": hashlib.sha256(Path(args.combined_duckdb or args.duckdb).read_bytes()).hexdigest(),
                      "protocol": "cold-process AB/BA/AB; medians; separate single-call RSS pairs",
                      "first_call_includes": "weight/session construction and inference",
                      "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                      "argv": sys.argv[1:]}), flush=True)
    success = True
    for model in models:
        for task in tasks:
            if model.startswith("orion-") and task == "regression": continue
            for shape in shapes:
                rows = []
                for purpose in ("latency", "single_call_rss"):
                    for round_no in range(args.rounds):
                        arms = ["off", "on" if purpose == "latency" else "first"]
                        if round_no % 2: arms.reverse()
                        for mode in arms:
                            row = measure(args, model, task, shape, mode, round_no, purpose)
                            print(json.dumps(row), flush=True)
                            rows.append(row)
                            success &= row["ok"]
                medians = {}
                for phase in ("off", "1st", "2nd", "warm"):
                    calls = [c for r in rows if r["purpose"] == "latency" for c in r["calls"] if c["phase"] == phase]
                    medians[phase] = {k: statistics.median(c[k] for c in calls) for k in ("wall_s", "cpu_s")} if calls else None
                rss = {mode: statistics.median(r["usage"]["peak_rss_gb"] for r in rows
                        if r["purpose"] == "single_call_rss" and r["mode"] == mode and "peak_rss_gb" in r["usage"])
                       for mode in ("off", "first") if any(r["purpose"] == "single_call_rss" and r["mode"] == mode and "peak_rss_gb" in r["usage"] for r in rows)}
                valid = all(r["ok"] for r in rows)
                speed = valid and medians["warm"]["wall_s"] < medians["off"]["wall_s"]
                success &= speed
                print(json.dumps({"kind": "summary", "model": model, "task": task, "shape": shape,
                    "valid": valid, "median": medians, "single_call_peak_rss_gb": rss,
                    "single_call_rss_delta_gb": rss.get("first", 0)-rss.get("off", 0) if len(rss) == 2 else None,
                    "warm_faster": speed}), flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
