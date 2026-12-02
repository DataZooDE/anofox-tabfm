"""CI fixture for Inpriora: random weights at tiny dims, deterministic bytes, golden values for EVERY row.

Apache-2.0 architecture, OUR weights, zero checkpoint bytes (CLAUDE.md "license wall"). The golden inputs are exact in
binary floating point and expressible in SQL. The values go through ``engine_ref``, the replica of the engine's
standardisation, so the SQL test also checks that replica. ``check`` rejects a fixture that could hide a defect: labels and
ranks must move the query outputs, rounding noise must not, and no classification row may be a near-tie."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch
from safetensors.torch import save_file

from export_inpriora import configs, engine_ref, export
from export_inpriora.inpriora_patches import build_model

GOLDEN_SHAPE = dict(t=20, h=5, s=12)
TASKS = ("classification", "regression")
WAKE_STD, HEAD_GAIN = 0.6, 4.0
MIN_LABEL_SENSITIVITY, MAX_NOISE_RESPONSE, MIN_MARGIN = 0.05, 1e-3, 0.02


def sql_inputs(task: str):
    """(x [T,H], y [S]) as nested lists, from formulas the SQL test repeats verbatim.

    x[i][j] = ((i*7 + j*3 + (i*j) % 5) % 11) * 0.25 - 1.0     exact in float32
    classification y[i] = (i*5 + i//3) % 3                     labels 'c0','c1','c2'
    regression     y[i] = ((i*37) % 17) * 0.25 - 2.0           exact in float32
    """
    t, h, s = (GOLDEN_SHAPE[k] for k in ("t", "h", "s"))
    x = [[((i * 7 + j * 3 + (i * j) % 5) % 11) * 0.25 - 1.0 for j in range(h)] for i in range(t)]
    if task == "classification":
        y = [float((i * 5 + i // 3) % 3) for i in range(s)]
    else:
        y = [((i * 37) % 17) * 0.25 - 2.0 for i in range(s)]
    return x, y


def seeded_model(task: str, seed: int):
    model = build_model(configs.get("fixture", task).model, seed=seed, wake_std=WAKE_STD)
    with torch.no_grad():
        head = model.icl_stage.head[-1] if task == "classification" else model.icl_stage.head.output_projection
        head.weight.mul_(HEAD_GAIN)
    return model


def check(wrapper, x, y, task: str) -> str | None:
    """None if the fixture is well conditioned, else what is wrong with it."""
    s, n = y.shape[1], 3
    with torch.no_grad():
        base = wrapper(x, y)
        # one factor per COLUMN: equal cells stay equal, as they do through the engine. Noise per cell would break ties and
        # change the ranks, which is a different input, not rounding.
        noise = max((wrapper(x * (1 + 1e-6 * torch.randn(x.shape[-1], generator=torch.Generator().manual_seed(k))), y) - base)
                    .abs().max().item() for k in range(3))
        y2 = y.clone()
        y2[0, 0] = (y2[0, 0] + 1) % n if task == "classification" else y2[0, 0] + 1.5
        label = (wrapper(x, y2) - base)[0, s:].abs().max().item()
    if noise > MAX_NOISE_RESPONSE:
        return f"noise response {noise:.1e}"
    if label < MIN_LABEL_SENSITIVITY:
        return f"label sensitivity {label:.1e}"
    if task == "classification":
        top = base[0].topk(2, dim=-1).values
        if (top[:, 0] - top[:, 1]).min() < MIN_MARGIN or base[0].argmax(-1).bincount(minlength=n).min() < 3:
            return "near-tie or a class with fewer than 3 rows"
    elif base[0, :, 0].std() < 0.05:
        return "nearly constant output"
    return None


def build(out: pathlib.Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    weights = {}
    for task in TASKS:
        cfg = configs.get("fixture", task)
        classes = cfg.model.get("native_classes") or 0
        xs, ys = sql_inputs(task)
        x, y, (mean, std) = engine_ref.engine_inputs(np.array(xs), np.array(ys), regression=not classes)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        for seed in range(1000):
            model = seeded_model(task, seed)
            problem = check(export.ExportWrapper(model).eval(), x, y, task)
            if problem is None:
                break
        else:
            raise RuntimeError(f"no well-conditioned {task} fixture in 1000 seeds; last problem: {problem}")
        print(f"{task}: seed {seed}")
        st = out / f"model_{task}.safetensors"
        save_file({k: v.detach().contiguous().clone() for k, v in sorted(model.state_dict().items())}, str(st),
                  metadata={"origin": "anofox-tabfm CI fixture, random init, Apache-2.0 Inpriora architecture (our weights)"})
        graph = out / f"graph_inpriora_{task}.onnx"
        wrapper = export.export_graph(model, graph, example=cfg.example, classes=classes)
        tensor_map = export.postprocess(graph, dict(model.state_dict()))
        export.write_tensor_map(out / f"tensor_map_inpriora_{task}.json", tensor_map, task=task, safetensors_rel=st.name)
        parity = export.check_parity(graph, wrapper, cfg.parity_shapes, classes)
        assert parity["ok"], parity
        export.delete_weight_data(graph)
        export.assert_weight_free(graph, tensor_map)
        with torch.no_grad():
            logits = wrapper(x, y)
        per_row = ({"labels": [f"c{int(c)}" for c in logits[0].argmax(-1)]} if classes else
                   {"values": [round(v, 6) for v in (logits[0, :, 0].double() * std + mean).tolist()]})
        digest = hashlib.sha256(st.read_bytes()).hexdigest()
        (out / f"golden_{task}.json").write_text(json.dumps({
            "_doc": "fp32 outputs for EVERY row (rows < S are in-context fitted values) on "
                    "engine_ref.engine_inputs(fixture.sql_inputs(task)); y holds the S context labels only",
            "inputs": {"x": x.tolist(), "y": y.tolist()}, "outputs": logits.tolist(), "per_row": per_row, "seed": seed,
            "safetensors_sha256": digest}, indent=2) + "\n")
        weights[task] = {"repo": "local:test/fixtures/inpriora", "revision": "fixture-v1",
                         "files": [{"path": st.name, "bytes": st.stat().st_size, "sha256": digest}]}
    (out / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "id": "inpriora-fixture", "display_name": "Inpriora CI fixture (random init, schema v2)",
        "family": "icl-transformer",
        "license": {"id": "apache-2.0", "commercial": True, "redistributable": True, "gate_setting": None},
        "preprocessing_profile": "inpriora_v1_minimal", "weights": weights,
        "graph": {**{t: f"graph_inpriora_{t}.onnx" for t in TASKS},
                  "tensor_map": {t: f"tensor_map_inpriora_{t}.json" for t in TASKS}},
        "capabilities": ["classify", "regress"],
        "tensor_contract": {"inputs": {"features": {"name": "x", "dtype": "f32", "shape": ["1", "T", "H"]},
                                       "labels": {"name": "y", "dtype": "f32", "shape": ["1", "S"]}},
                            "outputs": {"logits": {"name": "logits", "dtype": "f32", "shape": ["1", "T", "C"]}}},
        "size_regime": {"max_rows": 4096, "max_features": 64, "max_classes": 3}, "compute": {"cpu": "f32"},
    }, indent=2) + "\n")
    total = sum(p.stat().st_size for p in out.iterdir())
    assert total < 5 * 1024 * 1024, total
    return {p.name: (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16]) for p in sorted(out.iterdir())}


def main() -> int:
    ap = argparse.ArgumentParser(prog="make_inpriora_fixture")
    ap.add_argument("out", type=pathlib.Path)
    print(json.dumps(build(ap.parse_args().out), indent=1))
    return 0
