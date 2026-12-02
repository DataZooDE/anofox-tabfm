"""CLI: uv run export_inpriora --task classification|regression --config real --out DIR.

Writes graph_inpriora_<task>.onnx (weight-free), tensor_map_inpriora_<task>.json and export_report_inpriora_<task>.json."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from importlib.metadata import version

from export_inpriora import configs, export
from export_inpriora.inpriora_patches import build_model


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="export_inpriora")
    ap.add_argument("--task", required=True, choices=["classification", "regression"])
    ap.add_argument("--config", default="real", choices=["fixture", "real"])
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = configs.get(args.config, args.task)
    classes = cfg.model.get("native_classes") or 0
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"inpriora_{args.task}"
    graph_path = args.out / f"graph_{stem}.onnx"
    model = build_model(cfg.model, seed=args.seed)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[export_inpriora] {args.task}: {n_params:,} params", flush=True)
    wrapper = export.export_graph(model, graph_path, example=cfg.example, classes=classes)
    tensor_map = export.postprocess(graph_path, dict(model.state_dict()))
    export.write_tensor_map(args.out / f"tensor_map_{stem}.json", tensor_map, task=args.task,
                            safetensors_rel=f"{args.task}/model.safetensors")
    parity = export.check_parity(graph_path, wrapper, cfg.parity_shapes, classes)
    print(f"[export_inpriora] {len(tensor_map['initializers'])} tensors mapped; ORT vs torch worst {parity['worst']:.2e} "
          f"(budget {parity['tol']:.0e}) -> {'OK' if parity['ok'] else 'FAIL'}", flush=True)
    if not parity["ok"]:
        return 1
    export.delete_weight_data(graph_path)
    export.assert_weight_free(graph_path, tensor_map)
    (args.out / f"export_report_{stem}.json").write_text(json.dumps({
        "command": ["export_inpriora"] + list(argv or sys.argv[1:]), "task": args.task, "config": cfg.name,
        "model_config": cfg.model, "n_params": n_params, "seed": args.seed, "opset": export.OPSET,
        "upstream": {"repo": "https://github.com/ai-for-data/inpriora", "commit": "4b0d403c22100751e38765388273d3f32858d61c",
                     "code_license": "Apache-2.0", "weights_license": "Apache-2.0",
                     "checkpoint": f"ai-for-data/inpriora@{configs.REVISION}"},
        "input_signature": {"x": "[1,T,H] f32: engine-standardised features",
                            "y": "[1,S] f32: context labels (class ids, or the engine-standardised target); S = train size"},
        "output": "[1,T,10] class logits" if classes else "[1,T,1] bucket-distribution mean, standardised target space",
        "graph_bytes": graph_path.stat().st_size, "n_initializers_mapped": len(tensor_map["initializers"]),
        "unmatched_small_inline": tensor_map["unmatched_small"], "parity": parity,
        "versions": {p: version(p) for p in ("torch", "onnx", "onnxruntime", "onnxscript")},
    }, indent=2) + "\n")
    print(f"[export_inpriora] {graph_path} ({graph_path.stat().st_size / 1e6:.2f} MB, weight-free)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
