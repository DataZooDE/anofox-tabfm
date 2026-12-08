#!/usr/bin/env python3
"""Compile bundled CPU graphs and inventory attention shapes, without inference.

Uses small synthetic initializer storage; never loads/downloads any checkpoint
(including TabPFN). Score bytes are the logical unfused F32 size PER tensor,
not process RSS. CPU op counts show which softmaxes survive flash fusion.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, default=ROOT / "build/attention-memory/attention_probe")
    parser.add_argument("--rows", type=int, default=4000)
    parser.add_argument("--context", type=int, default=3750)
    parser.add_argument("--features", type=int, default=15)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = []
    with tempfile.TemporaryDirectory(prefix="tabfm-inventory-") as temp:
        for graph in sorted((ROOT / "resources").glob("graph_*.onnx")):
            if graph.stem.startswith(("graph_ext_", "graph_prepare_", "graph_query_")): continue
            path = Path(temp) / "out.json"
            proc = subprocess.run([str(args.probe), "inventory", str(graph), "-", str(args.rows),
                                   str(args.context), str(args.features), "107", str(path)],
                                  capture_output=True, text=True, env=dict(os.environ, DATAZOO_DISABLE_TELEMETRY="1"))
            report = dict(graph=graph.name, rows=args.rows, context_rows=args.context, features=args.features,
                          returncode=proc.returncode)
            if proc.returncode:
                report["error"] = proc.stderr
            else:
                data = json.loads(path.read_text())
                shapes = Counter(tuple(s["shape"]) for s in data["softmax"])
                report["ops"] = data["ops"]
                report["score_shapes"] = []
                for shape, count in sorted(shapes.items()):
                    size = 4
                    for d in shape: size *= d
                    report["score_shapes"].append(dict(shape=shape, graph_occurrences=count, unfused_bytes=size))
            reports.append(report)
            print(graph.stem, report.get("error") or {k: v for k, v in report["ops"].items()
                                                       if k in ("FLASH_ATTN_EXT", "SOFT_MAX")}, flush=True)
    with args.out.open("x") as output:
        json.dump(reports, output, indent=2)
        output.write("\n")
    return int(any(r["returncode"] for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
