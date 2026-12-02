"""Random weights at the fixture dims: the patches are upstream's function and the graph is the wrapper. Offline."""

from __future__ import annotations

import pathlib
import re

import numpy as np
import onnx
import pytest
import torch
from inpriora.features.rank import RankReference

from export_inpriora import configs, export
from export_inpriora.inpriora_patches import ExportWrapper, build_model, midranks, unpatched

TASKS = ("classification", "regression")
MLX_OPS = pathlib.Path(__file__).resolve().parents[3] / "src" / "include" / "tabfm_mlx_ops.hpp"


@pytest.fixture(scope="module", params=TASKS)
def case(request):
    cfg = configs.get("fixture", request.param)
    return cfg, build_model(cfg.model, seed=3), cfg.model.get("native_classes") or 0


def _tied(n, h, seed):
    g = np.random.default_rng(seed)
    x = g.standard_normal((n, h)).astype(np.float32)
    x[:, 0] = x[:, 0] > 0
    x[:, 1] = np.round(x[:, 1])
    x[:, 2] = np.where(x[:, 2] > 0.5, x[:, 2], 0)
    return x


@pytest.mark.parametrize("s,n", [(1, 4), (2, 9), (50, 80), (700, 1500)])
def test_midranks_are_upstreams_ranks(s, n):
    """Every row as a query against the context, with heavy ties: the in-graph ranks equal searchsorted's, exactly."""
    x = _tied(n, 4, n)
    want = RankReference.fit(x[:s].astype(np.float64)).transform(x.astype(np.float64)).astype(np.float32)
    table = torch.from_numpy(np.concatenate([x[:s], x]))[None]
    got = midranks(table, s)[0, s:].numpy()
    assert np.array_equal(got, want), np.abs(got - want).max()


@pytest.mark.parametrize("t,h,s", [(30, 7, 20), (12, 4, 5), (9, 1, 2), (17, 2, 10), (20, 3, 19)])
def test_the_wrapper_is_upstreams_forward(case, t, h, s):
    """Wrapper = upstream's own code end to end: its ranks (numpy), its forward on [context; rows], its summary."""
    cfg, model, classes = case
    x, y = export.example_inputs(t, h, s, classes, seed=t)
    if classes:
        y[0, :classes] = torch.arange(classes).float()[:s]
    ref = RankReference.fit(x[0, :s].double().numpy())
    table = torch.cat((x[:, :s], x), dim=1)
    ranks = torch.from_numpy(ref.transform(table[0].double().numpy()).astype(np.float32))[None]
    with torch.no_grad():
        ours = ExportWrapper(model)(x, y)
        with unpatched():
            raw = model(table, y, ranks=ranks, n_classes=classes or None)
            theirs = raw if classes else model.bucket_distribution.mean(raw).unsqueeze(-1)
    assert ours.shape == theirs.shape == (1, t, classes or 1)
    assert torch.allclose(ours, theirs, atol=2e-5, rtol=2e-5), (ours - theirs).abs().max()


def test_ranks_and_labels_reach_the_output(case):
    """Guards the fixture itself: a random model that ignores its labels or ranks would pass every test above."""
    cfg, model, classes = case
    x, y = export.example_inputs(24, 5, 16, classes, seed=0)
    w = ExportWrapper(model)
    with torch.no_grad():
        base = w(x, y)
        y2 = y.clone(); y2[0, 0] = (y2[0, 0] + 1) % classes if classes else y2[0, 0] + 1.5
        assert (w(x, y2) - base)[0, 16:].abs().max() > 1e-4
        table = torch.cat((x[:, :16], x), dim=1)
        with_ranks = model(table, y, ranks=torch.full_like(table, 0.9), n_classes=1)
        without = model(table, y, ranks=torch.full_like(table, 0.1), n_classes=1)
        assert (with_ranks - without).abs().max() > 1e-4


def test_query_rows_do_not_see_each_other(case):
    cfg, model, classes = case
    x, y = export.example_inputs(18, 4, 10, classes, seed=2)
    w = ExportWrapper(model)
    with torch.no_grad():
        both = w(x, y)[0, 10:]
        alone = torch.stack([w(torch.cat((x[:, :10], x[:, 10 + i:11 + i]), dim=1), y)[0, 10] for i in range(8)])
    assert torch.allclose(both, alone, atol=1e-5)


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
