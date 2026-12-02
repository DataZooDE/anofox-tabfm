"""Random weights at the fixture dims: ranks, preprocessing and network are upstream's, and the graph is the wrapper."""

from __future__ import annotations

import pathlib
import re

import numpy as np
import onnx
import pytest
import torch
from causilo.v1_5.data.feature_views import FeatureViews
from causilo.v1_5.execution.runner import ModelRunner
from causilo.v1_5.nn.ecdf import ecdf_ranks, fit_ecdf_context

from export_causilo15 import configs, export
from export_causilo15.causilo15_patches import ExportWrapper, build_model, midranks, normalise, unpatched

MLX_OPS = pathlib.Path(__file__).resolve().parents[3] / "src" / "include" / "tabfm_mlx_ops.hpp"


@pytest.fixture(scope="module", params=("classification", "regression"))
def case(request):
    cfg = configs.get("fixture", request.param)
    return cfg, build_model(cfg.model, seed=3), cfg.model["max_classes"]


def _table(n, seed):
    g = np.random.default_rng(seed)
    x = g.standard_normal((n, 5)).astype(np.float32)
    x[:, 0] = x[:, 0] > 0
    x[:, 1] = np.round(x[:, 1])
    x[:, 2] = np.where(x[:, 2] > 0.5, x[:, 2], 0)
    x[:, 3] = np.exp(3 * x[:, 3])                       # heavy tail: the 4-sigma bounds and the arcsinh
    return x


@pytest.mark.parametrize("s,n", [(1, 4), (2, 9), (50, 80), (700, 1500)])
def test_midranks_are_upstreams_ecdf_ranks(s, n):
    x = torch.from_numpy(_table(n, n))[None]
    want = ecdf_ranks(x, fit_ecdf_context(x, s))
    assert torch.equal(midranks(torch.cat((x[:, :s], x), dim=1), s)[:, s:], want)


@pytest.mark.parametrize("s,n", [(2, 9), (20, 40), (300, 400)])
def test_the_preprocessing_is_upstreams_identity_view(s, n):
    x = _table(n, n)
    views, _ = FeatureViews.fit_transform(x[:s], view_count=1)
    want = views.transform(x)[0]
    got = normalise(torch.from_numpy(x)[None], s)[0].numpy()
    assert np.allclose(got, want, atol=2e-4, rtol=2e-5), np.abs(got - want).max()


@pytest.mark.parametrize("t,h,s", [(30, 7, 20), (12, 4, 5), (9, 1, 2), (17, 2, 10), (20, 3, 19)])
def test_the_wrapper_is_upstreams_runner(case, t, h, s):
    """Upstream's own ModelRunner (its ranks, stage order, attention) on the normalised [context; rows] table."""
    cfg, model, classes = case
    x, y = export.example_inputs(t, h, s, classes, seed=t)
    z = normalise(x, s)
    mean, std = (0.0, 1.0) if classes else (y.mean(), y.std(correction=0))
    with torch.no_grad():
        ours = ExportWrapper(model)(x, y)
        with unpatched():
            raw = ModelRunner(model, torch.device("cpu")).predict(torch.cat((z[:, :s], z), dim=1), (y - mean) / std,
                                                                  num_classes=classes)
        theirs = raw if classes else raw.mean(dim=-1, keepdim=True) * std + mean
    assert ours.shape == theirs.shape == (1, t, classes or 1)
    assert torch.allclose(ours, theirs, atol=3e-5, rtol=3e-5), (ours - theirs).abs().max()


def test_ranks_and_labels_reach_the_output(case):
    cfg, model, classes = case
    from export_causilo15.causilo15_patches import predict
    x, y = export.example_inputs(24, 5, 16, classes, seed=0)
    w = ExportWrapper(model)
    with torch.no_grad():
        y2 = y.clone(); y2[0, 0] = (y2[0, 0] + 1) % classes if classes else y2[0, 0] + 1.5
        assert (w(x, y2) - w(x, y))[0, 16:].abs().max() > 1e-4
        z = normalise(x, 16)
        assert (predict(model, z, torch.full_like(z, 0.9), y) - predict(model, z, torch.full_like(z, 0.1), y)).abs().max() > 1e-4


def test_query_rows_do_not_see_each_other_and_column_order_is_irrelevant(case):
    cfg, model, classes = case
    x, y = export.example_inputs(18, 4, 10, classes, seed=2)
    w = ExportWrapper(model)
    with torch.no_grad():
        both = w(x, y)
        alone = torch.stack([w(torch.cat((x[:, :10], x[:, 10 + i:11 + i]), dim=1), y)[0, 10] for i in range(8)])
        assert torch.allclose(both[0, 10:], alone, atol=2e-5)
        assert torch.allclose(both, w(x[..., [2, 0, 3, 1]], y), atol=2e-5)


def test_the_graph_is_dynamic_weight_free_and_uses_ops_every_backend_has(case, tmp_path):
    cfg, model, classes = case
    graph = tmp_path / "g.onnx"
    w = export.export_graph(model, graph, example=cfg.example, classes=classes)
    tensor_map = export.postprocess(graph, dict(model.state_dict()))
    parity = export.check_parity(graph, w, cfg.parity_shapes + ((300, 6, 260),), classes)
    assert parity["ok"], parity
    ops = {n.op_type for n in onnx.load(str(graph), load_external_data=False).graph.node}
    mlx = set(re.findall(r'"([A-Za-z0-9_]+)"', MLX_OPS.read_text().split("MlxImplementedOps()", 1)[1].split("};", 1)[0]))
    assert ops <= mlx, sorted(ops - mlx)
    export.delete_weight_data(graph)
    export.assert_weight_free(graph, tensor_map)
    assert set(tensor_map["initializers"].values()) == set(model.state_dict())
