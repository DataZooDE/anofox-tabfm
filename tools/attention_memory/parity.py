#!/usr/bin/env python3
"""Capture/replay real Mitra CPU outputs for #107, without downloading weights.

capture is deliberately separate and refuses to replace an existing fixture.
check never regenerates references. Run from the repository root.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CACHE_SLUGS = {
    "classification": "autogluon__mitra-classifier@c425e9fa0910a6be1c494321792e7ba2a1367b1a",
    "regression": "autogluon__mitra-regressor@5f277aa8f69042d39d6ac3612aed18bb9279bd95",
}

V2_CACHE_SLUGS = {
    "classification": "autogluon__mitra-classifier-2@edada0d20759c58ada8c8605c25f22f6e98ea5f0",
    "regression": "autogluon__mitra-regressor-2@246c7d310fff04296a2388df5f448e3ffe809283",
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(task, want, got, shape):
    if len(want) != len(got) or not want or any(not math.isfinite(x) for x in want + got):
        raise AssertionError("shape mismatch or nonfinite/empty output")
    if task == "classification":
        classes = shape[-1]
        flips = sum(max(range(classes), key=lambda c: want[i+c]) !=
                    max(range(classes), key=lambda c: got[i+c])
                    for i in range(0, len(want), classes))
        absolute = max(abs(a-b) for a, b in zip(want, got))
        return flips == 0 and absolute <= 1e-4, dict(label_flips=flips, max_abs_dlogit=absolute)
    relative = max(abs(a-b) / max(abs(a), 1e-12) for a, b in zip(want, got))
    return relative <= 1e-4, dict(max_relative_error=relative)


def self_test():
    # Prove each tolerance/label guard rejects its own failure (including a flip
    # smaller than the absolute-logit tolerance), plus invalid values.
    assert compare("classification", [0, 1], [0, 1], [1, 1, 2])[0]
    assert not compare("classification", [0, 1], [0, 1.0002], [1, 1, 2])[0]
    assert not compare("classification", [0, 1e-5], [2e-5, 0], [1, 1, 2])[0]
    assert compare("regression", [-2, 0, 3], [-2, 0, 3], [1, 3, 1])[0]
    assert not compare("regression", [-2, 3], [-2, 3.001], [1, 2, 1])[0]
    assert not compare("regression", [0], [1e-10], [1, 1, 1])[0]
    for bad in ([math.nan], [math.inf], []):
        try:
            compare("regression", [1], bad, [1, 1, 1])
        except AssertionError:
            continue
        raise AssertionError("invalid output was accepted")
    print("PASS parity gate self-test (label flip, logit drift, relative drift, zero, nonfinite, shape)")


def run_case(args, case):
    task = case["task"]
    v2 = case.get("model", "mitra") == "mitra-v2"
    weights = args.cache / (V2_CACHE_SLUGS if v2 else CACHE_SLUGS)[task] / "model.safetensors"
    graph_family = "mitra2" if v2 and task == "regression" else "mitra"
    graph = ROOT / "resources" / f"graph_ext_{graph_family}_{task}.onnx"
    if not weights.is_file():
        raise FileNotFoundError(f"cached weights required (no downloads): {weights}")
    identity = dict(weights_sha256=sha256(weights), graph_sha256=sha256(graph))
    for key, value in identity.items():
        if key in case and case[key] != value:
            raise AssertionError(f"{case['task']}: {key} differs from captured baseline")
    with tempfile.TemporaryDirectory(prefix="tabfm-parity-") as temp:
        output = Path(temp) / "output.json"
        subprocess.run([str(args.probe), "predict", str(graph), str(weights), str(case["rows"]),
                        str(case["context_rows"]), str(case["features"]), str(case["seed"]), str(output)],
                       check=True, env=dict(os.environ, DATAZOO_DISABLE_TELEMETRY="1"))
        result = json.loads(output.read_text())
    return dict(case, **identity, result=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["capture", "check", "self-test"])
    parser.add_argument("--probe", type=Path, default=ROOT / "build/attention-memory/attention_probe")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/anofox-tabfm")
    parser.add_argument("--model", choices=["mitra", "mitra-v2"], default="mitra")
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.fixture is None:
        stem = "mitra2" if args.model == "mitra-v2" else "mitra"
        args.fixture = ROOT / "test/fixtures/attention_memory" / f"{stem}_cpu_before.json"
    self_test()
    if args.mode == "self-test": return 0
    if args.mode == "capture":
        # Reserve before expensive inference; an interrupted capture is visibly
        # incomplete, and cannot silently turn a failed check into a new golden.
        with args.fixture.open("x") as output:
            cases = []
            for task in CACHE_SLUGS:
                for rows in [300, 1500]:
                    case = dict(model=args.model, task=task, rows=rows, context_rows=rows-64, features=15,
                                seed=107 + rows + (10000 if task == "regression" else 0))
                    cases.append(run_case(args, case))
                    print(f"CAPTURED {task} T={rows}", flush=True)
            provenance = {"git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                          "adapter_head": subprocess.check_output(["git", "-C", "vendor/anofox-ggml-adapter", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                          "probe_sha256": sha256(args.probe), "threads": 4, "batch_invariant": True,
                          "input_generator": "probe.cpp LCG32; seed per case; uniform features; y: thirds(x0) or 0.1+0.6*x0+0.2*x1; query y=-100",
                          "scope": "All raw model output rows, including 64 query rows per case; no SQL postprocessing",
                          "cases": cases}
            json.dump(provenance, output, indent=2, allow_nan=False)
            output.write("\n")
        return 0
    baseline = json.loads(args.fixture.read_text())
    passed = True
    for case in baseline["cases"]:
        candidate = run_case(args, case)["result"]
        reference = case["result"]
        if candidate["shape"] != reference["shape"]: raise AssertionError("output shape changed")
        ok, metrics = compare(case["task"], reference["logits"], candidate["logits"], reference["shape"])
        # A constant fixture is not a useful numerical gate.
        if max(reference["logits"]) - min(reference["logits"]) <= 1e-3:
            raise AssertionError("degenerate reference")
        print(f"{'PASS' if ok else 'FAIL'} {case['task']} T={case['rows']}: {metrics}", flush=True)
        passed &= ok
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
