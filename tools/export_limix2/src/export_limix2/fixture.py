"""CI fixture for LimiX-2: random weights at tiny dims, deterministic bytes, golden values for EVERY row.

OUR weights, zero checkpoint bytes (CLAUDE.md "license wall"); the network is upstream's (Built with StableAI LimiX). The graph takes raw features and targets, so
the golden inputs go in as they are; they are exact in binary floating point and expressible in SQL. ``check`` rejects a
fixture that could hide a defect: labels must move the query outputs, rounding noise must not, no row may be a near-tie."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import torch
from safetensors.torch import save_file

from export_limix2 import configs, export
from export_limix2.limix2_patches import LimiX2Wrapper, build_model

GOLDEN_SHAPE = dict(t=20, h=5, s=12)
TASKS = ("classification", "regression")
LABEL_GAIN, HEAD_GAIN = 4.0, 48.0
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
    model = build_model(configs.get("fixture", task).model, seed=seed)
    with torch.no_grad():
        for part in (model.cls_y_encoder[2].y_embedding, model.reg_y_encoder[0].numeric_encoder[3]):
            part.weight.mul_(LABEL_GAIN)
        for head in (model.cls_y_decoder, model.reg_y_decoder):
            head[-1].weight.mul_(HEAD_GAIN)
        if task == "classification":
            xs, ys = (torch.tensor(v, dtype=torch.float32)[None] for v in sql_inputs(task))
            bias = model.cls_y_decoder[-1].bias
            bias -= LimiX2Wrapper(model, regression=False)(xs, ys)[0].mean(dim=0)      # centred, so every class is predicted
            bias[3:] -= 50.0                                                           # 10 wide; three classes are in use
    return model


def check(wrapper, x, y, task: str) -> str | None:
    """None if the fixture is well conditioned, else what is wrong with it."""
    s, n = y.shape[1], 3
    with torch.no_grad():
        base = wrapper(x, y)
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
        classes = cfg.classes
        xs, ys = sql_inputs(task)
        x, y = torch.tensor(xs, dtype=torch.float32)[None], torch.tensor(ys, dtype=torch.float32)[None]
        for seed in range(1000):
            model = seeded_model(task, seed)
            problem = check(LimiX2Wrapper(model, regression=not classes).eval(), x, y, task)
            if problem is None:
                break
        else:
            raise RuntimeError(f"no well-conditioned {task} fixture in 1000 seeds; last problem: {problem}")
        print(f"{task}: seed {seed}")
        st = out / f"model_{task}.safetensors"
        save_file({k: v.detach().contiguous().clone() for k, v in sorted(model.state_dict().items())}, str(st),
                  metadata={"origin": "anofox-tabfm CI fixture, random init, LimiX-2 architecture (our weights); Built with StableAI LimiX"})
        graph = out / f"graph_limix2_{task}.onnx"
        wrapper = export.export_graph(model, graph, example=cfg.example, classes=classes)
        tensor_map = export.postprocess(graph, dict(model.state_dict()))
        export.write_tensor_map(out / f"tensor_map_limix2_{task}.json", tensor_map, task=task, safetensors_rel=st.name)
        parity = export.check_parity(graph, wrapper, cfg.parity_shapes, classes)
        assert parity["ok"], parity
        export.delete_weight_data(graph)
        export.assert_weight_free(graph, tensor_map)
        with torch.no_grad():
            logits = wrapper(x, y)
        per_row = ({"labels": [f"c{int(c)}" for c in logits[0].argmax(-1)]} if classes else
                   {"values": [round(v, 6) for v in (logits[0, :, 0].double()).tolist()]})
        digest = hashlib.sha256(st.read_bytes()).hexdigest()
        (out / f"golden_{task}.json").write_text(json.dumps({
            "_doc": "fp32 outputs for EVERY row (rows < S are in-context fitted values) on "
                    "fixture.sql_inputs(task); y holds the S context labels only",
            "inputs": {"x": x.tolist(), "y": y.tolist()}, "outputs": logits.tolist(), "per_row": per_row, "seed": seed,
            "safetensors_sha256": digest}, indent=2) + "\n")
        weights[task] = {"repo": "local:test/fixtures/limix2", "revision": "fixture-v1",
                         "files": [{"path": st.name, "bytes": st.stat().st_size, "sha256": digest}]}
    (out / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "id": "limix2-fixture", "display_name": "LimiX-2 CI fixture (random init, schema v2)",
        "family": "icl-transformer",
        "license": {"id": "limix-license-v1.0", "commercial": True, "redistributable": True, "gate_setting": None},
        "preprocessing_profile": "limix_v2_raw", "weights": weights,
        "graph": {**{t: f"graph_limix2_{t}.onnx" for t in TASKS},
                  "tensor_map": {t: f"tensor_map_limix2_{t}.json" for t in TASKS}},
        "capabilities": ["classify", "regress"],
        "tensor_contract": {"inputs": {"features": {"name": "x", "dtype": "f32", "shape": ["1", "T", "H"]},
                                       "labels": {"name": "y", "dtype": "f32", "shape": ["1", "S"]}},
                            "outputs": {"logits": {"name": "logits", "dtype": "f32", "shape": ["1", "T", "C"]}}},
        "size_regime": {"max_rows": 4096, "max_features": 64, "max_classes": 10}, "compute": {"cpu": "f32"},
    }, indent=2) + "\n")
    total = sum(p.stat().st_size for p in out.iterdir())
    assert total < 5 * 1024 * 1024, total
    return {p.name: (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16]) for p in sorted(out.iterdir())}


def main() -> int:
    ap = argparse.ArgumentParser(prog="make_limix2_fixture")
    ap.add_argument("out", type=pathlib.Path)
    print(json.dumps(build(ap.parse_args().out), indent=1))
    return 0
