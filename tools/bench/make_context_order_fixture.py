"""Tiny, deliberately order-sensitive exact pair for the Phase 3 engine tests.

uv run --with onnx --with numpy --with safetensors python tools/bench/make_context_order_fixture.py
No trained weights. Every row has distinct logits; the first support row and its
encoded label affect every answer. A misplaced inverse permutation, or a sort
only on the cache-on path, therefore fails visibly instead of passing on TabICL's
near-constant random-init fixture.
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h
from safetensors.numpy import save_file

OUT = Path(__file__).resolve().parents[2] / "test/fixtures/context_order"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save_file({"scale": np.array([0.125, 0.25, 0.5], dtype=np.float32)}, OUT / "model.safetensors")
    for half in ("", "prepare_", "query_"):
        stem = f"{half}order_classification"
        inputs = [h.make_tensor_value_info("x", T.FLOAT, [1, "rows", 3])]
        nodes = []
        inits = [h.make_tensor("zero", T.INT64, [1], [0]),
                 h.make_tensor("axes", T.INT64, [1], [2]),
                 h.make_tensor("scale", T.FLOAT, [3], [0.125, 0.25, 0.5])]
        if half == "query_":
            inputs += [h.make_tensor_value_info("state", T.FLOAT, [1, 1, 3])]
        else:
            inputs += [h.make_tensor_value_info("y", T.FLOAT, [1, "support"])]
            nodes += [h.make_node("Gather", ["x", "zero"], ["first_x"], axis=1),
                      h.make_node("Gather", ["y", "zero"], ["first_y"], axis=1),
                      h.make_node("Unsqueeze", ["first_y", "axes"], ["label"]),
                      h.make_node("Add", ["first_x", "label"], ["state"])]
        output = "context_logits" if half == "prepare_" else "logits"
        nodes += [h.make_node("Mul", ["state", "scale"], ["bias"]),
                  h.make_node("Add", ["x", "bias"], [output])]
        outputs = [h.make_tensor_value_info(output, T.FLOAT, [1, "rows", 3])]
        if half == "prepare_":
            outputs += [h.make_tensor_value_info("state", T.FLOAT, [1, 1, 3])]
        model = h.make_model(h.make_graph(nodes, stem, inputs, outputs, inits),
                             opset_imports=[h.make_opsetid("", 18)], ir_version=8)
        # Match production's external initializer contract, without a .data file.
        weight = next(t for t in model.graph.initializer if t.name == "scale")
        weight.ClearField("float_data")
        weight.data_location = T.EXTERNAL
        weight.external_data.add(key="location", value="model.safetensors")
        (OUT / f"graph_{stem}.onnx").write_bytes(model.SerializeToString())
        (OUT / f"tensor_map_{stem}.json").write_text(json.dumps({
            "initializers": {"scale": "scale"}, "complete": True,
            "transforms": {}, "task": "classification"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
