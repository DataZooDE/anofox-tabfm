"""LimiX-2 -> weight-free ONNX graph + tensor-name map. The steps of tools/export_kumo: dynamo export with
``optimize=False`` (initializers keep their dotted names), strip metadata, externalise every checkpoint tensor, build the
name map, check ORT against PyTorch on random weights over EVERY row, delete the weight data."""

from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np
import onnx
import onnx.external_data_helper
import torch

from export_limix2.graph_passes import split_sequences_to_slices
from export_limix2.limix2_patches import LimiX2Wrapper

OPSET = 18
PARITY_TOL = 1e-4
COLUMN_DRAW = "column_draw"


def example_inputs(t, h, s, classes, seed=0):
    """(x, y): one binary and one 3-level column from width 3 on, so every check sees tied ranks."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, t, h, generator=g)
    if h >= 3:
        x[..., 1] = (x[..., 1] > 0).float()
        x[..., 2] = x[..., 2].round().clamp(-1, 1)
    y = torch.randint(0, classes, (1, s), generator=g).float() if classes else torch.randn(1, s, generator=g)
    return x, y


def export_graph(model, graph_path: pathlib.Path, *, example, classes: int, opset: int = OPSET) -> LimiX2Wrapper:
    wrapper = LimiX2Wrapper(model, regression=not classes).eval()
    A = torch.export.Dim.AUTO
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper, example_inputs(*example, classes), str(graph_path),
            dynamo=True, dynamic_shapes=({1: A, 2: A}, {1: A}), opset_version=opset,
            input_names=["x", "y"], output_names=["logits"], external_data=True, optimize=False,
        )
    return wrapper


def _norm_name(name: str) -> str:
    # dynamo emits the wrapper attribute ('m.') as prefix; strip to the bare checkpoint key.
    for pre in ("m.", "p_m_", "b_m_", "p_", "b_"):
        if name.startswith(pre):
            return name[len(pre):]
    return name


def build_tensor_map(model_proto: onnx.ModelProto, state_dict: dict) -> dict:
    """ONNX initializer name -> checkpoint-namespace safetensors key."""
    sd_by_name = {k: k for k in state_dict}
    sd_by_sig, sd_by_sig_t = {}, {}
    for k, v in state_dict.items():
        arr = v.detach().cpu().numpy()
        sd_by_sig[(tuple(arr.shape), hashlib.sha1(arr.tobytes()).hexdigest())] = k
        if arr.ndim == 2:
            at = np.ascontiguousarray(arr.T)
            sd_by_sig_t[(tuple(at.shape), hashlib.sha1(at.tobytes()).hexdigest())] = k

    mapping, transforms, unmatched_small, unmatched_large, inline = {}, {}, [], [], []
    for init in model_proto.graph.initializer:
        key = sd_by_name.get(_norm_name(init.name))
        if key is None:
            arr = onnx.numpy_helper.to_array(init)
            sig = (tuple(arr.shape), hashlib.sha1(arr.tobytes()).hexdigest())
            key = sd_by_sig.get(sig)
            if key is None:
                key = sd_by_sig_t.get(sig)
                if key is not None:
                    transforms[init.name] = "transpose"
            if key is None and init.name.endswith(COLUMN_DRAW):
                inline.append(init.name)                                   # generated, not a checkpoint tensor
                continue
            if key is None:
                (unmatched_large if arr.nbytes >= 1024 else unmatched_small).append(init.name)
                continue
        mapping[init.name] = key
    if unmatched_large:
        raise RuntimeError(
            f"unmatched large (>=1KB) initializers: {unmatched_large}; the tensor "
            "map must cover 100% of them")
    return {"initializers": mapping, "transforms": transforms,
            "unmatched_small": unmatched_small + inline}


def postprocess(graph_path: pathlib.Path, state_dict: dict) -> dict:
    """Steps 2-4: strip metadata, externalize checkpoint initializers, build map."""
    model_proto = onnx.load(str(graph_path), load_external_data=True)
    del model_proto.metadata_props[:]
    model_proto.doc_string = ""
    model_proto.graph.doc_string = ""

    def _strip_graph(g):
        for node in g.node:
            node.doc_string = ""
            del node.metadata_props[:]
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    _strip_graph(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        _strip_graph(sub)
        for vi in list(g.value_info) + list(g.input) + list(g.output):
            vi.doc_string = ""
            del vi.metadata_props[:]

    _strip_graph(model_proto.graph)
    n_split = split_sequences_to_slices(model_proto)
    print(f"  rewrote {n_split} SequenceAt(SplitToSequence) into Slice")
    for fn in model_proto.functions:
        for node in fn.node:
            node.doc_string = ""
            del node.metadata_props[:]
        del fn.metadata_props[:]

    tensor_map = build_tensor_map(model_proto, state_dict)

    data_name = graph_path.name + ".data"
    data_path = graph_path.with_name(data_name)
    mapped = set(tensor_map["initializers"])
    for init in model_proto.graph.initializer:
        if init.name in mapped:
            onnx.external_data_helper.set_external_data(init, location=data_name)
    data_path.unlink(missing_ok=True)
    onnx.save(model_proto, str(graph_path))
    return tensor_map


def write_tensor_map(map_path: pathlib.Path, tensor_map: dict, *, task: str,
                     safetensors_rel: str, opset: int = OPSET) -> None:
    payload = {
        "task": task, "opset": opset, "safetensors": safetensors_rel,
        "initializers": tensor_map["initializers"],
        "transforms": tensor_map["transforms"],
    }
    map_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def check_parity(graph_path: pathlib.Path, wrapper: LimiX2Wrapper, shapes, classes: int, tol: float = PARITY_TOL) -> dict:
    """ORT vs PyTorch fp32 at shapes other than the export example; context and query rows reported separately."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(graph_path), providers=["CPUExecutionProvider"])
    results, worst = [], 0.0
    for t, h, s in shapes:
        x, y = example_inputs(t, h, s, classes, seed=1)
        t0 = time.time()
        (got,) = sess.run(["logits"], {"x": x.numpy(), "y": y.numpy()})
        ort_ms = (time.time() - t0) * 1e3
        with torch.no_grad():
            want = wrapper(x, y).numpy()
        if got.shape != want.shape:
            raise RuntimeError(f"shape mismatch at (T,H,S)=({t},{h},{s}): ORT {got.shape} vs torch {want.shape}")
        ctx, qry = float(np.abs(got - want)[:, :s].max()), float(np.abs(got - want)[:, s:].max()) if t > s else 0.0
        worst = max(worst, ctx, qry)
        results.append({"T": t, "H": h, "train": s, "max_abs_delta_context_rows": ctx, "max_abs_delta_query_rows": qry,
                        "ort_ms": ort_ms})
    return {"ok": worst < tol, "worst": worst, "tol": tol, "shapes": results}


def delete_weight_data(graph_path: pathlib.Path) -> None:
    graph_path.with_name(graph_path.name + ".data").unlink(missing_ok=True)


def assert_weight_free(graph_path: pathlib.Path, tensor_map: dict) -> None:
    data_path = graph_path.with_name(graph_path.name + ".data")
    if data_path.exists():
        raise RuntimeError(f"{data_path} still exists: weight bytes on disk")
    proto = onnx.load(str(graph_path), load_external_data=False)
    mapped = set(tensor_map["initializers"])
    for init in proto.graph.initializer:
        external = (init.data_location == onnx.TensorProto.EXTERNAL)
        if init.name in mapped and not external:
            raise RuntimeError(f"mapped initializer {init.name} is INLINE: weight bytes in graph")
