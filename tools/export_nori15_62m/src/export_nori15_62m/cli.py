"""CLI: uv run export_nori15_62m --config real --out DIR.

Writes graph_nori15_62m_regression.onnx (weight-free), tensor_map_nori15_62m_regression.json and
export_report_nori15_62m_regression.json. The files are shipped in resources/ under these names.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

from export_nori15_62m import configs, export
from export_nori15_62m.patches import build_model

TASK = "regression"
CHECKPOINT = "Synthefy/Nori-1-5@91af7346989f7e00603561ae111909df64628622 :: nori.pt"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="export_nori15_62m")
    ap.add_argument("--config", required=True, choices=["fixture", "real"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args(argv)

    cfg = configs.get(args.config)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    graph_path = out / f"graph_nori15_62m_{TASK}.onnx"
    map_path = out / f"tensor_map_nori15_62m_{TASK}.json"

    print(f"[export_nori15_62m] building random-weight Nori ({args.config}) ...", flush=True)
    t0 = time.time()
    model = build_model(cfg.model_config, seed=args.seed)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[export_nori15_62m] {n_params:,} params ({time.time()-t0:.1f}s)", flush=True)

    t0 = time.time()
    wrapper = export.export_graph(model, graph_path, dim_rows=cfg.dim_rows, dim_train=cfg.dim_train,
                                  dim_features=cfg.dim_features, example=cfg.example)
    print(f"[export_nori15_62m] dynamo export done ({time.time()-t0:.1f}s)", flush=True)

    t0 = time.time()
    tensor_map = export.postprocess(graph_path, dict(model.state_dict()))
    print(f"[export_nori15_62m] postprocess done ({time.time()-t0:.1f}s): "
          f"{len(tensor_map['initializers'])} initializers mapped, "
          f"{len(tensor_map['unmatched_small'])} small inline constants", flush=True)
    export.write_tensor_map(map_path, tensor_map, task=TASK, safetensors_rel="model.ckpt")

    parity = None
    if not args.skip_parity:
        t0 = time.time()
        parity = export.check_parity(graph_path, wrapper, cfg.parity_shapes)
        print(f"[export_nori15_62m] parity ({time.time()-t0:.1f}s): worst {parity['worst']:.2e} "
              f"(budget {parity['tol']:.0e}) -> {'OK' if parity['ok'] else 'FAIL'}", flush=True)
        if not parity["ok"]:
            print("[export_nori15_62m] PARITY FAILED", file=sys.stderr)
            return 1

    export.delete_weight_data(graph_path)
    export.assert_weight_free(graph_path, tensor_map)

    from importlib.metadata import version

    import onnx as _onnx
    import onnxruntime as _ort
    import onnxscript as _onnxscript
    import torch as _torch
    report = {
        "command": ["export_nori15_62m"] + list(argv or sys.argv[1:]),
        "task": TASK, "config": cfg.name, "model_config": cfg.model_config,
        "n_params": n_params, "seed": args.seed, "opset": export.OPSET,
        "upstream": {
            "package": f"synthefy-nori=={version('synthefy-nori')}",
            "repo": "https://github.com/Synthefy/synthefy-nori",
            "code_license": "Apache-2.0",
            "weights_license": "Apache-2.0",
            "checkpoint": CHECKPOINT,
        },
        "input_signature": {"x": "[1,T,H] f32", "y": "[1,S] f32 (S=eval_pos, RAW training targets only)"},
        "output": {"logits": "[1,T,1] RAW-space point estimate per row: the mean of the quantile "
                             "head (upstream's default quantile_collapse='mean')"},
        "H_dynamic": True, "train_size": "runtime (implicit = len(y))",
        "dim_rows": list(cfg.dim_rows), "dim_train": list(cfg.dim_train),
        "dim_features": list(cfg.dim_features), "example_THS": list(cfg.example),
        "graph_bytes": graph_path.stat().st_size,
        "n_initializers_mapped": len(tensor_map["initializers"]),
        "unmatched_small_inline": tensor_map["unmatched_small"],
        "parity": parity,
        "versions": {"torch": _torch.__version__, "onnx": _onnx.__version__,
                     "onnxruntime": _ort.__version__, "onnxscript": _onnxscript.__version__},
    }
    (out / f"export_report_nori15_62m_{TASK}.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"[export_nori15_62m] graph: {graph_path} ({graph_path.stat().st_size/1e6:.2f} MB, weight-free)")
    print(f"[export_nori15_62m] map:   {map_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
