"""Random weights at the fixture dims: the wrapper is upstream's whole forward and the graph is the wrapper. Offline."""

from __future__ import annotations

import pathlib
import re
import types

import onnx
import pytest
import torch

from export_limix2 import configs, export
from export_limix2.limix2_patches import MAX_GROUPS, LimiX2Wrapper, build_model, column_draw, normalise, unpatched

MLX_OPS = pathlib.Path(__file__).resolve().parents[3] / "src" / "include" / "tabfm_mlx_ops.hpp"


@pytest.fixture(scope="module", params=("classification", "regression"))
def case(request):
    cfg = configs.get("fixture", request.param)
    return cfg, build_model(cfg.model, seed=3)


def upstream(model, x, y, classes, *, generator=None):
    """Upstream's ``forward`` and the steps its predictor does around it, on [context; rows]."""
    s = y.shape[1]
    mean, std = (0.0, 1.0) if classes else (y.mean(), y.std() if s > 1 else torch.tensor(1.0))
    with torch.no_grad(), unpatched():
        out = model(torch.cat((x[:, :s], x), dim=1), (y - mean) / std, eval_pos=s,
                    task_type="Classification" if classes else "Regression", feature_positional_embedding_generator=generator)
    if classes:
        return out["cls_output"]
    from ldm_limix.inference.v2_0.inference_utils import logits_to_output
    b = model._reg_borders
    return logits_to_output("mean", out["reg_output"][0], [], b, b[1:] - b[:-1]).unsqueeze(-1) * std + mean


def labels(y, classes):
    """The engine's class ids are dense: every id below the maximum occurs in the context."""
    return (torch.arange(y.shape[1]) % min(classes, 3)).float()[None] if classes else y


def test_the_fixed_column_draw_is_upstreams_for_every_width():
    """Upstream draws (groups, 64) from its generator; with seed 0 those are the first rows of the table in the graph."""
    table = column_draw(64)
    for groups in (1, 2, 3, 17, 100, MAX_GROUPS):
        assert torch.equal(torch.randn((groups, 64), generator=torch.Generator().manual_seed(0)), table[:groups])


@pytest.mark.parametrize("t,h,s", [(30, 7, 20), (30, 8, 1), (25, 16, 24), (40, 15, 2)])
def test_the_wrapper_is_upstreams_forward(case, t, h, s):
    cfg, model = case
    x, y = export.example_inputs(t, h, s, cfg.classes, seed=t)
    y = labels(y, cfg.classes)
    theirs = upstream(model, x, y, cfg.classes, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ours = LimiX2Wrapper(model, regression=not cfg.classes)(x, y)
    assert ours.shape == theirs.shape == (1, t, cfg.classes or 1)
    assert torch.allclose(ours, theirs, atol=2e-5, rtol=2e-5), (ours - theirs).abs().max()


@pytest.mark.parametrize("t,h,s", [(9, 1, 2), (12, 4, 5), (20, 3, 19)])
def test_the_wrapper_is_upstreams_forward_on_few_columns(case, t, h, s, monkeypatch):
    """torch.randn treats a draw that is not a multiple of 16 numbers differently, which the tiny fixture width hits and the real one (64)
    never does, so
    here upstream is handed the table."""
    cfg, model = case
    w = LimiX2Wrapper(model, regression=not cfg.classes)
    monkeypatch.setattr(model, "add_embeddings", types.MethodType(
        lambda self, v, generator=None: v + self.feature_positional_embedding(w.column_draw[:v.shape[2]]), model), raising=False)
    x, y = export.example_inputs(t, h, s, cfg.classes, seed=t)
    y = labels(y, cfg.classes)
    theirs = upstream(model, x, y, cfg.classes)
    with torch.no_grad():
        assert torch.allclose(w(x, y), theirs, atol=2e-5, rtol=2e-5)


def test_the_feature_preprocessing_is_upstreams(case):
    """Heavy tails beyond the clip, a context-constant column, odd width."""
    cfg, model = case
    g = torch.Generator().manual_seed(5)
    x = torch.randn(1, 60, 5, generator=g)
    x[..., 1] = torch.exp(4 * x[..., 1])
    x[:, :40, 2] = 3.0
    x[:, 50, 3] = 1e5
    padded = torch.cat((x, torch.zeros(1, 60, 1)), dim=-1).reshape(1, 60, 3, 2)
    with unpatched():
        want = model.x_preprocess({"data": padded.clone(), "mask": torch.zeros_like(padded), "eval_pos": 40})["data"]
    assert torch.allclose(normalise(x, 40), want, atol=1e-5, rtol=1e-5)


def test_labels_reach_the_output_and_query_rows_do_not_see_each_other(case):
    cfg, model = case
    x, y = export.example_inputs(18, 5, 10, cfg.classes, seed=2)
    w = LimiX2Wrapper(model, regression=not cfg.classes)
    with torch.no_grad():
        both = w(x, y)[0, 10:]
        y2 = y.clone(); y2[0, 0] = (y2[0, 0] + 1) % 3 if cfg.classes else y2[0, 0] + 1.5
        assert (w(x, y2)[0, 10:] - both).abs().max() > 1e-4
        alone = torch.stack([w(torch.cat((x[:, :10], x[:, 10 + i:11 + i]), dim=1), y)[0, 10] for i in range(8)])
    assert torch.allclose(both, alone, atol=2e-5)


def test_the_graph_is_dynamic_weight_free_and_uses_ops_every_backend_has(case, tmp_path):
    cfg, model = case
    graph = tmp_path / "g.onnx"
    w = export.export_graph(model, graph, example=cfg.example, classes=cfg.classes)
    tensor_map = export.postprocess(graph, dict(model.state_dict()))
    parity = export.check_parity(graph, w, cfg.parity_shapes + ((300, 6, 260),), cfg.classes)
    assert parity["ok"], parity
    ops = {n.op_type for n in onnx.load(str(graph), load_external_data=False).graph.node}
    mlx = set(re.findall(r'"([A-Za-z0-9_]+)"', MLX_OPS.read_text().split("MlxImplementedOps()", 1)[1].split("};", 1)[0]))
    assert ops <= mlx, sorted(ops - mlx)
    export.delete_weight_data(graph)
    export.assert_weight_free(graph, tensor_map)
    # one checkpoint, two heads: what a graph leaves out is the other task's, the imputation decoder and the missing-cell vector
    left_out = {k.split(".")[0] for k in set(model.state_dict()) - set(tensor_map["initializers"].values())}
    other = {"reg_y_encoder", "reg_post_adapter", "reg_y_decoder", "_reg_borders"} if cfg.classes else {
        "cls_y_encoder", "cls_post_adapter", "cls_y_decoder"}
    assert left_out == other | {"feature_decoder", "feature_post_adapter", "reg_log_widths", "encoder_x"}
