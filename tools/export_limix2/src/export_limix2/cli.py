"""CLI: uv run export_limix2 --task classification|regression --config real --out DIR.

Writes graph_limix2_<task>.onnx (weight-free), tensor_map_limix2_<task>.json and export_report_limix2_<task>.json."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from importlib.metadata import version

from export_limix2 import configs, export
from export_limix2.limix2_patches import build_model


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="export_limix2")
    ap.add_argument("--task", required=True, choices=["classification", "regression"])
    ap.add_argument("--config", default="real", choices=["fixture", "real"])
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = configs.get(args.config, args.task)
    classes = cfg.classes
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"limix2_{args.task}"
    graph_path = args.out / f"graph_{stem}.onnx"
    model = build_model(cfg.model, seed=args.seed)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[export_limix2] {args.task}: {n_params:,} params", flush=True)
    wrapper = export.export_graph(model, graph_path, example=cfg.example, classes=classes)
    tensor_map = export.postprocess(graph_path, dict(model.state_dict()))
    export.write_tensor_map(args.out / f"tensor_map_{stem}.json", tensor_map, task=args.task,
                            safetensors_rel="model.safetensors")
    parity = export.check_parity(graph_path, wrapper, cfg.parity_shapes, classes)
    print(f"[export_limix2] {len(tensor_map['initializers'])} tensors mapped; ORT vs torch worst {parity['worst']:.2e} "
          f"(budget {parity['tol']:.0e}) -> {'OK' if parity['ok'] else 'FAIL'}", flush=True)
    if not parity["ok"]:
        return 1
    export.delete_weight_data(graph_path)
    export.assert_weight_free(graph_path, tensor_map)
    (args.out / f"export_report_{stem}.json").write_text(json.dumps({
        "command": ["export_limix2"] + list(argv or sys.argv[1:]), "task": args.task, "config": cfg.name,
        "model_config": cfg.model, "n_params": n_params, "seed": args.seed, "opset": export.OPSET,
        "upstream": {"repo": "https://github.com/limix-ldm-ai/LimiX", "commit": configs.CODE_COMMIT,
                     "code_license": "Stable AI Technology Co., Ltd. License v1.0 (Apache-2.0 plus Section 10); Built with StableAI LimiX",
                     "weights_license": "StableAI LimiX Non-Commercial License",
                     "checkpoint": f"stable-ai/LimiX-2-1016@{configs.REVISION}"},
        "input_signature": {"x": "[1,T,H] f32: engine-encoded, un-normalised features, H <= 512",
                            "y": "[1,S] f32: context labels (dense class ids, or the raw target); S = train size"},
        "output": "[1,T,10] class logits" if classes else "[1,T,1] raw-space estimate, the mean of the bucket distribution",
        "graph_bytes": graph_path.stat().st_size, "n_initializers_mapped": len(tensor_map["initializers"]),
        "unmatched_small_inline": tensor_map["unmatched_small"], "parity": parity,
        "versions": {p: version(p) for p in ("torch", "onnx", "onnxruntime", "onnxscript")},
    }, indent=2) + "\n")
    print(f"[export_limix2] {graph_path} ({graph_path.stat().st_size / 1e6:.2f} MB, weight-free)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
